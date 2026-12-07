#!/usr/bin/env python3
"""Turn raw OpenSTA power reports into checked, per-block energy estimates."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]


def read_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    powers = json.loads((directory / "power.json").read_text())["Total"]
    log = (directory / "openroad.log").read_text()
    simulation = (directory / "gate_simulation.log").read_text()
    expected_pass = f"PASS outputs={manifest['outputs'] if 'outputs' in manifest else manifest['subblocks']} cycles={manifest['cycles']}"
    if expected_pass not in simulation:
        raise RuntimeError(f"No matching successful gate simulation: {directory}")
    window = re.search(r"begin_ps=(\d+) end_ps=(\d+)", simulation)
    if not window or (int(window[1]), int(window[2])) != (manifest["begin_ps"], manifest["end_ps"]):
        raise RuntimeError(f"Simulation/normalization time-window mismatch: {directory}")
    if manifest["end_ps"] - manifest["begin_ps"] != manifest["cycles"] * manifest["clock_period_ps"]:
        raise RuntimeError(f"Clock/duration mismatch: {directory}")
    slack = re.search(r"worst slack max\s+([-+\deE.]+)", log)
    if not slack:
        raise RuntimeError(f"Missing timing slack: {directory}")
    slack = float(slack[1])
    if slack < 0:
        raise RuntimeError(f"Clock target not met: {directory}, slack {slack} ps")
    annotations = {k: int(v) for k, v in re.findall(r"^\s*(vcd|unannotated)\s+(\d+)\s*$", log, re.M)}
    if annotations.get("unannotated", 1) != 0 or annotations.get("vcd", 0) == 0:
        raise RuntimeError(f"Incomplete VCD activity annotation: {directory}, {annotations}")
    seconds = (manifest["end_ps"] - manifest["begin_ps"]) * 1e-12
    dynamic = powers["internal"] + powers["switching"]
    if not math.isfinite(dynamic) or dynamic <= 0:
        raise RuntimeError(f"Nonpositive dynamic power: {directory}")
    return {
        "mode": manifest["mode"], "seed": manifest["seed"],
        "blocks": manifest["blocks"], "cycles_per_block": manifest["cycles"] / manifest["blocks"],
        "duration_s": seconds, "dynamic_power_w": dynamic,
        "leakage_power_w": powers["leakage"],
        "dynamic_pj_per_block": dynamic * seconds / manifest["blocks"] * 1e12,
        "leakage_pj_per_block": powers["leakage"] * seconds / manifest["blocks"] * 1e12,
        "worst_slack_ps": slack, "vcd_annotated_pins": annotations["vcd"],
        "unannotated_pins": annotations["unannotated"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results/asap7_q4k_baseline")
    args = parser.parse_args()
    rows = [read_run(path.parent) for path in sorted(args.results.glob("*/power.json"))]
    if not rows:
        raise RuntimeError("No measurement results")
    with (args.results / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for mode in ["packed", "predecoded"]:
        selected = [r for r in rows if r["mode"] == mode]
        energies = [r["dynamic_pj_per_block"] for r in selected]
        stats[mode] = {
            "samples": len(energies), "mean_dynamic_pj_per_block": statistics.mean(energies),
            "stdev_dynamic_pj_per_block": statistics.stdev(energies) if len(energies) > 1 else 0,
            "mean_dynamic_pj_per_weight": statistics.mean(energies) / 256,
            "mean_leakage_pj_per_block": statistics.mean(r["leakage_pj_per_block"] for r in selected),
            "cycles_per_block": selected[0]["cycles_per_block"],
        }
    packed = {r["seed"]: r for r in rows if r["mode"] == "packed"}
    plain = {r["seed"]: r for r in rows if r["mode"] == "predecoded"}
    if packed.keys() != plain.keys():
        raise RuntimeError("Packed and predecoded seeds must be paired")
    deltas = [packed[s]["dynamic_pj_per_block"] - plain[s]["dynamic_pj_per_block"] for s in packed]
    stats["incremental_unpacking"] = {
        "mean_dynamic_pj_per_block": statistics.mean(deltas),
        "stdev_dynamic_pj_per_block": statistics.stdev(deltas) if len(deltas) > 1 else 0,
        "mean_dynamic_pj_per_weight": statistics.mean(deltas) / 256,
        "fraction_of_packed_dynamic_energy": statistics.mean(deltas) / stats["packed"]["mean_dynamic_pj_per_block"],
    }
    synthesis = (args.results / "synthesis.log").read_text()
    area = re.search(r"Chip area for module.*?:\s*([\d.]+)", synthesis)
    stats["cell_area_um2"] = float(area[1]) if area else None
    stats["clock_period_ps"] = 2000
    (args.results / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
