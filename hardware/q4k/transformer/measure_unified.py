#!/usr/bin/env python3
"""Measure the programmable and dedicated unpacking designs through FP32."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re

from measure_fp import HERE, ROOT, hardfloat, power_sample, simulate, write_results
from quant_vectors import FORMATS, LLAMA_REVISION, generate_program
from run_baseline import power, run, synthesize

BUILD = HERE / "build/programmable_unpacker"
OUT = ROOT / "results/asap7_programmable_fp"
DESIGNS = {
    "packed": ("quant_fp_top", "baseline"),
    "assisted": ("quant_specialized_top", "dedicated"),
}


def compile_tb(mode, sources, includes, mapped=False):
    build = BUILD / mode
    exe = build / ("gate" if mapped else "rtl")
    if mapped:
        sources = [build / "baseline_mapped.v", build / "asap7_functional.v"]
    run(["iverilog", "-g2012", "-s", "quant_tb", f"-Pquant_tb.SPECIALIZED={int(mode == 'assisted')}",
         *(f"-I{p}" for p in includes), "-o", exe, *sources, HERE / "quant_tb.sv"],
        build / f"{exe.name}_compile.log")
    return exe


def profile(mode, target, gate, manifest, args, libs):
    top, scope = DESIGNS[mode]
    simulate(gate, target, manifest, dump=True, options=(f"+uops={target / 'uops.hex'}",))
    inputs = "payload* in_valid cfg_lut rst"
    if mode == "packed":
        inputs += " uop*"
    power(args.openroad, target, libs, build=BUILD / mode, top=top,
          inputs=inputs, scope=f"quant_tb/{scope}/dut")
    return dict(power_sample(target), unpack_uops=manifest["unpack_uops"] if mode == "packed" else 0)


def check_pair(directory):
    for name in ("program.hex", "expected.hex", "uops.hex"):
        if (directory / "packed" / name).read_bytes() != (directory / "assisted" / name).read_bytes():
            raise ValueError(f"Unpaired input stream or reference: {directory / name}")


def exercise(directory, formats, seed, args, binaries, libraries=None, directed=False, options=()):
    results = []
    for mode, exe in binaries.items():
        target = directory / mode
        manifest = generate_program(target, formats, mode, seed, args.period_ps, directed=directed)
        if libraries is None:
            simulate(exe, target, manifest, options=(*options, f"+uops={target / 'uops.hex'}"))
        else:
            results.append(profile(mode, target, exe, manifest, args, libraries[mode]))
    check_pair(directory)
    return results


def compare_area(args, gates, libraries, areas):
    cases = list(FORMATS) * 8
    random.Random(471).shuffle(cases)
    rows = exercise(BUILD / "area_validation", cases, 471, args, gates, libraries, directed=True)
    summary = {"clock_period_ps": args.period_ps, "validation_blocks": len(cases)}
    for name, row in zip(("baseline", "specialized"), rows):
        summary[name] = {
            "cell_area_um2": areas[row["mode"]],
            "worst_slack_ps": row["worst_slack_ps"],
        }
    base, custom = (summary[name]["cell_area_um2"] for name in ("baseline", "specialized"))
    summary.update(area_delta_um2=custom - base, area_delta_percent=100 * (custom / base - 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "area.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def compare(fmt, args, gates, libraries, areas):
    layout = FORMATS[fmt]
    rows = [row for seed in args.seeds for row in
            exercise(BUILD / fmt / str(seed), [fmt] * args.blocks, seed, args, gates, libraries)]
    write_results(rows, areas, args.period_ps, args, OUT / fmt,
                  format=fmt, bytes_per_block=layout.size, weights_per_block=layout.weights,
                  weights_per_integer_group=layout.group, shared_netlist=False,
                  baseline_unpack_uops_per_block=rows[0]["unpack_uops"] // args.blocks,
                  validation_blocks_per_mode=64, llama_cpp_revision=LLAMA_REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formats", metavar="FORMAT", nargs="*", help="power subset (default: all)")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--rtl-only", action="store_true")
    stages.add_argument("--area-only", action="store_true", help="map and compare area without the per-format power runs")
    parser.add_argument("--period-ps", type=int, default=2000)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[471, 472, 473])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--openroad", default=str(ROOT / "tools/eda/install/bin/openroad"))
    args = parser.parse_args()
    formats = args.formats or list(FORMATS)
    if len(formats) != len(set(formats)) or set(formats) - FORMATS.keys():
        parser.error(f"Use distinct formats from {', '.join(FORMATS)}.")
    if len(args.seeds) != len(set(args.seeds)) or args.period_ps < 100 or args.period_ps % 2:
        parser.error("Use distinct seeds and an even period ≥100 ps.")
    if args.blocks < 2 or args.jobs < 1:
        parser.error("Use at least two blocks and one job.")
    sources, includes = hardfloat()
    sources += [HERE / name for name in ("q4k_fp.sv", "quant_decode.sv", "quant_issue.sv", "quant_epilogue.sv",
                                        "quant_fp_top.sv", "quant_specialized_top.sv")]
    for mode in DESIGNS:
        (BUILD / mode).mkdir(parents=True, exist_ok=True)
    workload = list(FORMATS) * 64
    random.Random(471).shuffle(workload)
    if not args.area_only:
        rtl = {mode: compile_tb(mode, sources, includes) for mode in DESIGNS}
        exercise(BUILD / "rtl_validation", workload, 471, args, rtl, directed=True, options=("+bubbles",))
    if args.rtl_only:
        return
    libraries, areas, gates = {}, {}, {}
    for mode, (top, _) in DESIGNS.items():
        build = BUILD / mode
        libraries[mode] = synthesize(sources, top, build, include_dirs=includes)
        log = (build / "synthesis.log").read_text()
        areas[mode] = float(re.search(r"Chip area for module.*?:\s*([\d.]+)", log)[1])
        gates[mode] = compile_tb(mode, sources, includes, mapped=True)
    compare_area(args, gates, libraries, areas)
    if args.area_only:
        return
    exercise(BUILD / "gate_validation", workload, 471, args, gates, directed=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(compare, fmt, args, gates, libraries, areas) for fmt in formats]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
