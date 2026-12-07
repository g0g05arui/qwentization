#!/usr/bin/env python3
"""Compare the packed baseline and transformer-assisted core on paired inputs."""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import re
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_baseline import ROOT, power, run, simulate, synthesize
from summarize import read_run
from vectors import ADD, MASK, MOV, generate, word, workload

BUILD = HERE / "build" / "comparison"
OUT = ROOT / "results" / "asap7_q4k_transformer"
CORE = HERE.parent / "rtl/q4k_baseline.sv"
SOURCES = [CORE, HERE / "q4k_transformer.sv", HERE / "q4k_assisted.sv"]


def assisted_program(directory, seed, blocks, directed):
    manifest = generate(directory, seed, blocks, "predecoded", directed)
    program = directory / "program.hex"
    arithmetic = iter(int(line, 16) for line in program.read_text().splitlines())
    packets = []
    for block, *_ in workload(seed, blocks, directed):
        metadata = int.from_bytes(block[4:16], "little")
        for j in range(8):
            prefix = (metadata << 53) | (j << 50)
            request = prefix | (1 << 49)
            offset = 16 + 32 * (j // 2)
            packed_words = [word(block[i:i + 4]) for i in range(offset, offset + 32, 4)]

            def decoded_move(kind):
                instruction = next(arithmetic)
                assert instruction >> 43 == MOV and instruction & (1 << 33)
                return prefix | (kind << 47) | (instruction & ~MASK)

            # The first word is fetched before reading its scale and minimum.
            packets.extend([request | packed_words[0], decoded_move(1), decoded_move(2)])
            packets.extend(prefix | op for op in islice(arithmetic, 3))  # initialize sums
            for group in range(8):
                packets.append(decoded_move(3))
                packets.extend(prefix | op for op in islice(arithmetic, 4))
                final_add = next(arithmetic)
                assert final_add >> 43 == ADD and (final_add & ((1 << 33) | MASK)) == 0
                # That ADD uses registers only, so its immediate bus is free.
                sideband = request | packed_words[group + 1] if group < 7 else prefix
                packets.append(sideband | final_add)
            packets.extend(prefix | op for op in islice(arithmetic, 2))  # scale the sums
    assert next(arithmetic, None) is None
    assert len(packets) == manifest["cycles"] + 8 * blocks
    program.write_text("".join(f"{packet:038x}\n" for packet in packets))
    manifest.update(mode="assisted", cycles=len(packets),
                    end_ps=manifest["begin_ps"] + manifest["clock_period_ps"] * len(packets))
    del manifest["instructions"], manifest["phases"]  # counts apply to the source program only
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compile_tb(build, sources, testbench, gate):
    binary = build / ("gate" if gate else "rtl")
    if gate:
        sources = [build / "baseline_mapped.v", build / "asap7_functional.v"]
    run(["iverilog", "-g2012", "-s", testbench.stem, "-o", binary, *sources, testbench],
        build / f"{binary.name}_compile.log")
    return binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[471, 472, 473])
    parser.add_argument("--openroad", type=Path, default=ROOT / "tools/eda/install/bin/openroad")
    args = parser.parse_args()
    if args.blocks < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Need positive blocks and distinct seeds")
    OUT.mkdir(exist_ok=True)
    rows, areas, references = [], {}, {}
    for mode in ("packed", "assisted"):
        build = BUILD / mode
        build.mkdir(parents=True, exist_ok=True)
        assisted = mode == "assisted"
        top = "q4k_assisted" if assisted else "q4k_baseline"
        sources = SOURCES if assisted else [CORE]
        testbench = HERE / "assisted_tb.sv" if assisted else HERE.parent / "tb/baseline_tb.sv"
        options = dict(build=build, top=top)
        if assisted:
            options.update(inputs="instruction* metadata* subblock* decode_request operand* rst",
                           scope="assisted_tb/dut")
        libs = synthesize(sources, top, build)
        synthesis = (build / "synthesis.log").read_text()
        areas[mode] = float(re.search(r"Chip area for module.*?:\s*([\d.]+)", synthesis)[1])
        rtl = compile_tb(build, sources, testbench, gate=False)
        gate = compile_tb(build, sources, testbench, gate=True)
        for seed, blocks, directed in [(471, 64, True), *((s, args.blocks, False) for s in args.seeds)]:
            directory = build / ("validation" if directed else str(seed))
            if assisted:
                assisted_program(directory, seed, blocks, directed)
            else:
                generate(directory, seed, blocks, "packed", directed)
            key = seed, directed
            outputs = (directory / "expected.hex").read_bytes()
            if assisted:
                assert outputs == references[key], f"Mismatched workload: {key}"
            else:
                references[key] = outputs
            if directed:
                simulate(rtl, directory)
                simulate(gate, directory)
            else:
                simulate(gate, directory, dump=True)
                power(args.openroad, directory, libs, **options)
                rows.append(read_run(directory))

    with (OUT / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in ("packed", "assisted"):
        runs = [r for r in rows if r["mode"] == mode]
        first = runs[0]
        summary[mode] = {k: first[k] for k in ("cycles_per_block", "worst_slack_ps", "vcd_annotated_pins")}
        for key in ("dynamic_power_w", "dynamic_pj_per_block", "leakage_pj_per_block"):
            summary[mode][key] = mean(r[key] for r in runs)
        summary[mode]["cell_area_um2"] = areas[mode]
    packed, assisted = (summary[m]["dynamic_pj_per_block"] for m in ("packed", "assisted"))
    packed_by_seed, assisted_by_seed = (
        {r["seed"]: r["dynamic_pj_per_block"] for r in rows if r["mode"] == mode}
        for mode in ("packed", "assisted")
    )
    diffs = [energy - assisted_by_seed[seed] for seed, energy in packed_by_seed.items()]
    summary["savings"] = {"dynamic_pj_per_block": packed - assisted,
                          "dynamic_percent": 100 * (packed - assisted) / packed,
                          "paired_stdev_pj_per_block": stdev(diffs) if len(diffs) > 1 else 0}
    summary["clock_period_ps"] = 2000
    summary["blocks_per_mode"] = args.blocks * len(args.seeds)
    summary["asap7_revision"] = json.loads((ROOT / "tools/eda/asap7/manifest.json").read_text())["revision"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
