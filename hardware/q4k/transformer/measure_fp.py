#!/usr/bin/env python3
"""Measure both Q4_K paths through the same HardFloat FP32 epilogue."""
import argparse
import csv
import ctypes
import hashlib
import json
import random
import re
from statistics import mean, stdev
import struct
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

from measure import HERE, ROOT, SOURCES, assisted_program
from run_baseline import power, run, synthesize
from summarize import read_run
from vectors import generate

BUILD = HERE / "build/fp_comparison"
OUT = ROOT / "results/asap7_q4k_fp"
HARD = ROOT / "tools/eda/hardfloat"
ARCHIVE = "HardFloat-1.zip"
SHA256 = "6b3757c9fbfa2230c6a2b84605e39372cb589dd7500e979c4f0b8ecc8a03b14b"
FP_SOURCES = ["HardFloat_primitives", "HardFloat_rawFN", "isSigNaNRecFN", "fNToRecFN",
              "recFNToRecFN", "iNToRecFN", "recFNToFN", "mulAddRecFN", "RISCV/HardFloat_specialize"]
FMA = ctypes.CDLL(None).fmaf
FMA.argtypes = [ctypes.c_float] * 3
FMA.restype = ctypes.c_float


def hardfloat():
    HARD.mkdir(parents=True, exist_ok=True)
    archive = HARD / ARCHIVE
    if not archive.exists():
        with urlopen(f"https://www.jhauser.us/arithmetic/{ARCHIVE}", timeout=30) as response:
            archive.write_bytes(response.read())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("HardFloat archive hash mismatch")
    source = HARD / "HardFloat-1/source"
    files = [f"{name}.v" for name in FP_SOURCES]
    includes = ["HardFloat_consts.vi", "HardFloat_localFuncs.vi", "RISCV/HardFloat_specialize.vi"]
    with ZipFile(archive) as package:
        for path in files + includes:
            if not (source / path).exists():
                package.extract(f"HardFloat-1/source/{path}", HARD)
    return [source / name for name in files], [source, source / "RISCV"]


def half(value):
    raw = struct.pack("<e", value)
    return int.from_bytes(raw, "little"), struct.unpack("<e", raw)[0]


def fp_program(directory, mode, seed, blocks, directed, period):
    if mode == "assisted":
        assisted_program(directory, seed, blocks, directed)
    else:
        generate(directory, seed, blocks, mode, directed)
    program, expected = (directory / name for name in ("program.hex", "expected.hex"))
    pairs = iter(tuple(int(v, 16) for v in line.split()) for line in expected.read_text().splitlines())
    rng = random.Random(seed + 9000)  # independent of integer operand generation
    signed = lambda i: i if i < (1 << 31) else i - (1 << 32)
    scales, outputs = [], []
    for block in range(blocks):
        d_raw, d = half(rng.uniform(.5, 1) * 2**rng.randrange(-12, -5))
        m_raw, dmin = half(rng.uniform(.5, 1) * 2**rng.randrange(-10, -3))
        a = b = 0.0
        for subblock in range(8):
            value = rng.uniform(.5, 1) * 2**rng.randrange(-9, -2)
            if directed and block == 0:
                value = 0.0
            if directed and block == 1:
                value = 2**-24 if subblock % 2 else 65504.0
            x_raw, dx = half(value)
            scales.append((d_raw << 32) | (m_raw << 16) | x_raw)
            a_int, b_int = map(signed, next(pairs))
            a, b = FMA(dx, a_int, a), FMA(dx, b_int, b)
        result = FMA(-dmin, b, FMA(d, a, 0.0))
        outputs.append(f"{int.from_bytes(struct.pack('<f', result), 'little'):08x}\n")
    assert next(pairs, None) is None
    scale_stream = iter(scales)
    held = 0
    encoded = []
    for line in program.read_text().splitlines():
        packet = int(line, 16)
        if packet & (1 << 32):
            held = next(scale_stream)
        encoded.append(f"{(held << 149) | packet:050x}\n")
    assert next(scale_stream, None) is None
    program.write_text("".join(encoded))
    expected.write_text("".join(outputs))
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(outputs=blocks, clock_period_ps=period,
                    workload="synthetic Q4_K/Q8 integer operands and deterministic binary16 scales")
    return manifest


def compile_tb(build, sources, includes, assisted, mapped=False):
    exe = build / ("gate" if mapped else "rtl")
    flags = [f"-Pfp_tb.ASSISTED={int(assisted)}", *(f"-I{path}" for path in includes)]
    if mapped:
        flags = ["-DMAPPED"]
        sources = [build / "baseline_mapped.v", build / "asap7_functional.v"]
    run(["iverilog", "-g2012", "-s", "fp_tb", *flags, "-o", exe, *sources, HERE / "fp_tb.sv"],
        build / f"{exe.name}_compile.log")
    return exe


def simulate(exe, directory, manifest, dump=False, options=()):
    log = directory / ("gate_simulation.log" if dump else f"{exe.name}.log")
    args = ["vvp", exe, f"+program={directory / 'program.hex'}", f"+expected={directory / 'expected.hex'}",
            f"+blocks={manifest['blocks']}", f"+half_period={manifest['clock_period_ps']//2}", *options]
    if dump:
        args.append(f"+vcd={directory / 'activity.vcd'}")
    run(args, log)
    match = re.search(r"PASS outputs=(\d+) cycles=(\d+) begin_ps=(\d+) end_ps=(\d+) first_cycle=(\d+) last_cycle=(\d+)",
                      log.read_text())
    if not match:
        raise ValueError(f"Missing verified run: {log}")
    blocks, cycles, begin, end, first, last = map(int, match.groups())
    if blocks != manifest["blocks"] or cycles != last or end - begin != cycles * manifest["clock_period_ps"]:
        raise ValueError(f"Inconsistent timing: {log}")
    manifest.update(cycles=cycles, begin_ps=begin, end_ps=end, first_result_cycle=first,
                    steady_cycles_per_block=(last - first) / (blocks - 1) if blocks > 1 else None)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def power_sample(directory):
    row = read_run(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    seq = json.loads((directory / "power.json").read_text())["Sequential"]
    return dict(row, steady_cycles_per_block=manifest["steady_cycles_per_block"],
                first_result_cycle=manifest["first_result_cycle"],
                sequential_dynamic_pj_per_block=(seq["internal"] + seq["switching"])
                * row["duration_s"] * 1e12 / row["blocks"])


def write_results(rows, areas, period, args, out=OUT, **metadata):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in ("packed", "assisted"):
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = {key: mean(r[key] for r in group) for key in (
            "cycles_per_block", "dynamic_pj_per_block", "leakage_pj_per_block", "dynamic_power_w",
            "steady_cycles_per_block", "first_result_cycle", "worst_slack_ps", "vcd_annotated_pins",
            "sequential_dynamic_pj_per_block")}
        summary[mode]["cell_area_um2"] = areas[mode]
    a, b = summary["packed"], summary["assisted"]
    packed, assisted = (
        {r["seed"]: r["dynamic_pj_per_block"] for r in rows if r["mode"] == mode}
        for mode in ("packed", "assisted")
    )
    deltas = [energy - assisted[seed] for seed, energy in packed.items()]
    summary.update(
        savings={"dynamic_pj_per_block": mean(deltas),
                 "dynamic_percent": 100 * mean(deltas) / a["dynamic_pj_per_block"],
                 "paired_stdev_pj_per_block": stdev(deltas) if len(deltas) > 1 else 0,
                 "first_block_speedup": a["first_result_cycle"] / b["first_result_cycle"],
                 "stream_speedup": a["steady_cycles_per_block"] / b["steady_cycles_per_block"]},
        clock_period_ps=period, blocks_per_mode=args.blocks * len(args.seeds),
        hardfloat_sha256=SHA256,
        openroad=subprocess.check_output([args.openroad, "-version"], text=True).strip(),
        asap7_revision=json.loads((ROOT / "tools/eda/asap7/manifest.json").read_text())["revision"],
        **metadata,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtl-only", action="store_true")
    parser.add_argument("--period-ps", type=int, default=2000)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[471, 472, 473])
    parser.add_argument("--openroad", type=str, default=str(ROOT / "tools/eda/install/bin/openroad"))
    args = parser.parse_args()
    period = args.period_ps
    if period < 100 or period % 2 or args.blocks < 2 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use an even period ≥100 ps, ≥2 blocks, and distinct seeds.")
    sources, includes = hardfloat()
    sources += [*SOURCES, HERE / "q4k_fp.sv", HERE / "q4k_fp_top.sv"]
    rows, areas, reference = [], {}, {}
    for assisted, mode in enumerate(("packed", "assisted")):
        build = BUILD / mode
        build.mkdir(parents=True, exist_ok=True)
        rtl = compile_tb(build, sources, includes, assisted)
        validation = build / "validation"
        manifest = fp_program(validation, mode, 471, 64, True, period)
        simulate(rtl, validation, manifest)
        if args.rtl_only:
            continue
        libs = synthesize(sources, "q4k_fp_top", build, include_dirs=includes,
                          parameters={"ASSISTED": assisted})
        log = (build / "synthesis.log").read_text()
        areas[mode] = float(re.search(r"Chip area for module.*?:\s*([\d.]+)", log)[1])
        gate = compile_tb(build, sources, includes, assisted, mapped=True)
        simulate(gate, validation, manifest)
        for seed in args.seeds:
            directory = build / str(seed)
            manifest = fp_program(directory, mode, seed, args.blocks, False, period)
            expected = (directory / "expected.hex").read_bytes()
            if assisted:
                assert expected == reference[seed], "Workloads must match"
            else:
                reference[seed] = expected
            simulate(gate, directory, manifest, dump=True)
            power(args.openroad, directory, libs, build=build, top="q4k_fp_top",
                  inputs="packet* scales* rst", scope="fp_tb/dut")
            rows.append(power_sample(directory))
    if not args.rtl_only:
        write_results(rows, areas, period, args)


if __name__ == "__main__":
    main()
