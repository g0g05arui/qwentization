#!/usr/bin/env python3
"""Render the A0 poster from the saved H100 and ASAP7 results."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess

from draw import HERE, INK, MUTED, RESULTS, SVG

GPU_CSV = RESULTS.parent / "h100_all_formats_20261112_173329_summary.csv"
NVBIT = RESULTS.parent / "nvbit_20261112_182338"
UNPACKER = RESULTS.with_name("asap7_programmable_fp")
FORMATS = ("F16", "Q8_0", "Q4_0", "Q4_1", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL")
NAVY, TEAL, PURPLE = "#132746", "#08786f", "#5a3f86"
PALE_TEAL, PALE_PURPLE = "#e7f4f1", "#f1ebf8"
SLATE, GRID = "#637993", "#dbe3ee"


def h100_results():
    groups = defaultdict(list)
    with GPU_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["type"].upper()].append(row)
    for fmt in FORMATS:
        rows = groups[fmt]
        if len(rows) != 3 or len({r["pass"] for r in rows}) != 3:
            raise ValueError(f"Expected three H100 passes for {fmt}")
        yield fmt, {
            "energy": mean(float(r["pj_per_weight_active"]) for r in rows),
            "per_byte": mean(float(r["pj_per_byte_active"]) for r in rows),
            "bandwidth": mean(float(r["gb_per_s"]) for r in rows) / 1000,
            "bytes_per_weight": float(rows[0]["bytes_per_weight"]),
            "weights_per_matrix": int(rows[0]["m"]) * int(rows[0]["k"]),
        }


def instructions_per_weight(stem, weights):
    log = (NVBIT / f"{stem}_instructions.log").read_text()
    counts = set(re.findall(r"^kernel \d+ - void mul_mat_vec_[qf]<[^\n]+?kernel instructions (\d+),", log, re.M))
    if len(counts) != 1:
        raise ValueError(f"Expected one consistent per-launch instruction count for {stem}")
    return int(counts.pop()) / weights


def asap7_results():
    for fmt in FORMATS[1:]:
        directory = UNPACKER / fmt
        result = json.loads((directory / "summary.json").read_text())
        if result["shared_netlist"] or result["blocks_per_mode"] != 48 or "baseline_unpack_uops_per_block" not in result:
            raise ValueError(f"Expected separately mapped results with 48 blocks per design for {fmt}")
        yield fmt, result


def section(p, x, y, w, h, title, color):
    p.box(x, y, w, h)
    p.box(x, y, w, 60, color, color)
    p.text(x+24, y+40, title, 28, "white", bold=True)


def bar(p, x, y, w, h, color):
    p.parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="3" fill="{color}"/>')


def architecture(p):
    section(p, 832, 557, 720, 690, "03  /  Dedicated unpacking datapath", NAVY)
    p.text(856, 653, "One block supports eight weight formats at runtime.", 24, INK, bold=True)
    p.text(856, 685, "Both paths consume the same raw packed operands.", 22)
    p.box(856, 711, 672, 61, "#edf2f8")
    p.text(1192, 750, "Packed GGML weights + Q8_1 activations", 25, INK, "middle", True)
    p.line("1192,772 1192,786 1018,786 1018,800", arrow=True)
    p.line("1192,786 1366,786 1366,800", arrow=True)
    p.box(856, 807, 324, 94, "#edf2f8")
    p.box(1204, 807, 324, 94, PALE_PURPLE, "#d7c9e6")
    p.text(1018, 843, "Programmable", 25, INK, "middle", True)
    p.text(1018, 875, "Shift, logic, byte permute", 21, INK, "middle")
    p.text(1366, 843, "Dedicated", 25, PURPLE, "middle", True)
    p.text(1366, 875, "Weight + metadata decode", 21, INK, "middle")
    p.line("1018,901 1018,918 1173,918 1173,930", arrow=True)
    p.line("1366,901 1366,918 1211,918 1211,930", arrow=True)
    p.box(856, 936, 672, 65)
    p.text(1192, 978, "Integer dot product and group scaling", 25, INK, "middle", True)
    p.line("1192,1001 1192,1029", arrow=True)
    p.box(856, 1036, 672, 65, "#edf2f8")
    p.text(1192, 1078, "Pipelined FMA → FP32 block result", 25, INK, "middle", True)
    p.text(856, 1140, "The baseline issues one 32-bit ALU operation per cycle", 22, INK, bold=True)
    p.text(856, 1168, "to unpack both weights and scales/minimums.", 22, INK, bold=True)
    p.text(856, 1203, "The dedicated path streams four weights per cycle within a group.", 22)
    p.text(856, 1231, "Both overlap operand preparation with dot products.", 22)


def gpu_panel(p, gpu):
    section(p, 48, 557, 760, 690, "02  /  H100 board measurements", TEAL)
    p.text(72, 651, "Four 17,408 × 5,120 matrix–vector products per pass.", 23, INK)
    p.text(72, 680, "NVML board energy above idle; mean of three repeats.", 22)
    p.text(180, 717, "pJ / weight", 22, INK, bold=True)
    p.text(424, 717, "pJ / packed byte", 22, INK, bold=True)
    p.text(779, 717, "TB/s*", 22, INK, "end", True)
    for x, width in ((180, 160), (424, 157)):
        for position in (x, x + width/2, x + width):
            p.line(f"{position},732 {position},1098", color=GRID)
    for i, (fmt, row) in enumerate(gpu.items()):
        y = 760 + 40*i
        color = SLATE if fmt == "F16" else TEAL
        p.text(72, y, fmt, 22, INK, bold=fmt in ("F16", "Q4_0", "Q4_K"))
        bar(p, 180, y-16, 160 * row["energy"] / 400, 18, color)
        bar(p, 424, y-16, 157 * row["per_byte"] / 340, 18, color)
        p.text(393, y, f'{row["energy"]:.1f}', 21, INK, "end")
        p.text(635, y, f'{row["per_byte"]:.1f}', 21, INK, "end")
        p.text(779, y, f'{row["bandwidth"]:.2f}', 21, INK, "end")
    p.text(72, 1122, "*Effective bandwidth: packed weight bytes ÷ time.", 21)
    q40, q4k = gpu["Q4_0"], gpu["Q4_K"]
    gap = 100 * (q4k["energy"] / q40["energy"] - 1)
    n0 = instructions_per_weight("q4_0", q40["weights_per_matrix"])
    nk = instructions_per_weight("q4_K", q4k["weights_per_matrix"])
    p.box(72, 1140, 712, 87, PALE_TEAL, "#b6dcd5")
    p.text(87, 1168, f"Same size, {gap:.0f}% higher board energy for Q4_K.", 24, TEAL, bold=True)
    p.text(87, 1194, f'At {q40["bytes_per_weight"]:g} B/weight each, Q4_K executes {nk:.2f} instructions', 21, INK)
    p.text(87, 1218, f"per weight vs {n0:.2f} for Q4_0 (NVBit).", 21, INK)


def hardware_panel(p, asic, area):
    section(p, 48, 1270, 1504, 682, "04  /  Programmable baseline vs. dedicated unpacker", PURPLE)
    clocks = {row["clock_period_ps"] for row in asic.values()}
    baseline, custom = (area[k]["cell_area_um2"] for k in ("baseline", "specialized"))
    if clocks != {area["clock_period_ps"]} or any(
        row["packed"]["cell_area_um2"] != baseline or row["assisted"]["cell_area_um2"] != custom
        for row in asic.values()
    ):
        raise ValueError("Power and area results must refer to the same two designs and clock.")
    mhz = 1e6 / area["clock_period_ps"]
    p.text(72, 1367, f"ASAP7 RVT typical · 0.7 V · {mhz:g} MHz · 48 synthetic blocks per design", 24, INK)
    bar(p, 72, 1389, 19, 19, SLATE)
    p.text(102, 1406, "Programmable (B)", 22, INK)
    bar(p, 327, 1389, 19, 19, PURPLE)
    p.text(357, 1406, "Dedicated (D)", 22, INK)
    p.box(752, 1379, 776, 42, PALE_PURPLE, "#d7c9e6")
    p.text(771, 1407, f'Mapped area: {baseline:,.1f} → {custom:,.1f} µm² ({area["area_delta_percent"]:+.1f}%), baseline → custom',
           22, PURPLE, bold=True)
    energy_max = ceil(max(r[mode]["dynamic_pj_per_block"] / r["weights_per_block"]
                          for r in asic.values() for mode in ("packed", "assisted")))
    p.text(213, 1454, "Dynamic pJ / weight", 23, INK, bold=True)
    p.text(822, 1454, "pJ / weight (B → D)", 22, INK, "end", True)
    p.text(975, 1454, "Energy saved", 22, INK, "end", True)
    p.text(1167, 1454, "First (cycles)", 22, INK, "end", True)
    p.text(1344, 1454, "Interval¹", 22, INK, "end", True)
    p.text(1528, 1454, "Throughput¹", 22, INK, "end", True)
    x, width = 213, 390
    for tick in range(energy_max + 1):
        at = x + width * tick / energy_max
        p.line(f"{at},1487 {at},1868", color=GRID)
        p.text(at, 1480, tick, 18, MUTED, "middle")
    for i, (fmt, r) in enumerate(asic.items()):
        base, dedicated = r["packed"], r["assisted"]
        count = r["weights_per_block"]
        e0, e1 = (m["dynamic_pj_per_block"] / count for m in (base, dedicated))
        cycles0, cycles1 = (m["steady_cycles_per_block"] for m in (base, dedicated))
        first0, first1 = (m["first_result_cycle"] for m in (base, dedicated))
        savings = round(r["savings"]["dynamic_percent"], 1) or 0.0
        y = 1521 + 47*i
        note = "²" if fmt == "Q8_0" else ""
        p.text(72, y, fmt + note, 24, INK, bold=True)
        bar(p, x, y-23, width * e0 / energy_max, 11, SLATE)
        bar(p, x, y-9, width * e1 / energy_max, 11, PURPLE)
        p.text(822, y, f"{e0:.2f} → {e1:.2f}", 23, INK, "end")
        p.text(975, y, f"{savings:.1f}%", 23, PURPLE, "end", True)
        p.text(1167, y, f"{first0:g} → {first1:g}", 23, INK, "end")
        p.text(1344, y, f"{cycles0:g} → {cycles1:g}", 23, INK, "end")
        p.text(1528, y, f'{r["savings"]["stream_speedup"]:.2f}×', 23, INK, "end")
    p.text(72, 1891, "¹ Sustained interval in cycles per native block (32 or 256 weights). Compare cycles within each row.", 21)
    p.text(72, 1916, "² Q8_0 is a byte-aligned control. Both designs use identical input streams and produce FP32 block results.", 21)
    p.text(72, 1941, "The baseline uses operations from the H100 kernels. Energy includes the full mapped datapath.", 21)


def poster(gpu, asic, area):
    title = "Dedicated unpacking for quantized matrix–vector products"
    p = SVG(1600, 2262, title, "H100 board measurements and paired ASAP7 datapath estimates.", header=False)
    gain = asic["Q4_K"]["savings"]
    p.box(0, 0, 1600, 296, NAVY, NAVY)
    p.text(64, 64, "EPFL  /  CS-471 MICROARCHITECTURE", 24, "#b4d5ea", bold=True)
    p.text(61, 145, "Dedicated unpacking for", 69, "white", bold=True)
    p.text(61, 224, "quantized matrix–vector products", 69, "white", bold=True)
    p.text(64, 268, "Mihai Indreias  ·  Filip Corlan", 28, "#d9e8f4")
    p.box(1190, 91, 338, 157, "#243a5d", "#3e577a")
    p.text(1211, 146, "8 formats", 46, "white", bold=True)
    p.text(1211, 181, "one dedicated block", 23, "#e2edf8", bold=True)
    p.text(1211, 210, "runtime format switching", 22, "#e2edf8")
    p.text(1211, 233, "PRE-LAYOUT ASAP7", 16, "#b4d5ea", bold=True)

    section(p, 48, 321, 1504, 212, "01  /  Why unpacking matters in LLM decode", NAVY)
    p.text(72, 424, "Compressed weights cut traffic but add work before the dot product.", 27, INK, bold=True)
    p.text(72, 464, "We measure the cost on H100 and test whether a dedicated", 24)
    p.text(72, 498, "unpacker improves a programmable matvec datapath.", 24)
    p.box(1166, 395, 362, 117, PALE_TEAL, "#b6dcd5")
    p.text(1187, 441, "84%", 44, TEAL, bold=True)
    p.text(1187, 474, "of decode GPU kernel time", 21, INK, bold=True)
    p.text(1187, 500, "in weight matvecs (Qwen profile)", 19, INK)

    gpu_panel(p, gpu)
    architecture(p)
    hardware_panel(p, asic, area)

    section(p, 48, 1976, 1504, 230, "05  /  What the results show", NAVY)
    p.text(72, 2077, "Compression alone misses cost", 25, TEAL, bold=True)
    p.text(72, 2111, "All quantized formats use less board", 22, INK)
    p.text(72, 2140, "energy per weight than F16, but", 22, INK)
    p.text(72, 2169, "use more per packed byte.", 22, INK)
    p.text(553, 2077, "Q4_K: weights and metadata", 25, PURPLE, bold=True)
    p.text(553, 2111, f'{gain["dynamic_percent"]:.1f}% less dynamic datapath energy.', 22, INK)
    p.text(553, 2140, f'{gain["stream_speedup"]:.2f}× sustained block throughput.', 22, INK)
    p.text(553, 2169, "Baseline executes scale/minimum unpacking.", 22, INK)
    p.text(1034, 2077, "Scope of the RTL estimates", 25, INK, bold=True)
    p.text(1034, 2111, "Models one unpack instruction slot.", 22, INK)
    p.text(1034, 2140, "Excludes memory, instruction fetch,", 22, INK)
    p.text(1034, 2169, "warp scheduling and clock-tree routing.", 22, INK)
    p.text(48, 2242, "Sources: CS-471 status report / H100 data · llama.cpp (a4d4f2fd) · Berkeley HardFloat · ASAP7 / OpenROAD",
           20, INK)
    p.save("draft_poster.svg")


def export_pdf(chrome):
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    html = build / "poster_print.html"
    svg = (HERE / "draft_poster.svg").read_text()
    html.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Dedicated unpacking for quantized matrix–vector products</title>
<style>@page {{ size: 841mm 1189mm; margin: 0 }}
body {{ margin: 0 }} svg {{ display: block; width: 841mm; height: 1189mm }}</style>
{svg}</html>""")
    with (build / "poster_export.log").open("w") as log:
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
                        f"--user-data-dir={build / 'poster_chrome'}",
                        f"--print-to-pdf={HERE / 'draft_poster.pdf'}", html.as_uri()],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also export a vector PDF with Chromium")
    parser.add_argument("--chrome", type=Path, help="path to a Chrome/Chromium executable")
    args = parser.parse_args()
    area = json.loads((UNPACKER / "area.json").read_text())
    poster(dict(h100_results()), dict(asap7_results()), area)
    if args.pdf:
        mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        chrome = args.chrome or shutil.which("chromium") or shutil.which("google-chrome") or mac_chrome
        if not Path(chrome).is_file():
            parser.error("Pass --chrome with the path to a Chrome/Chromium executable.")
        export_pdf(chrome)


if __name__ == "__main__":
    main()
