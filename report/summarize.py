"""Recompute final-report comparisons from archived measurements (Python 3.10+)."""
import csv
import json
import re
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Rounded GGUF traffic shares recorded in poster/figures.py, not file sizes.
SHARES = {"Q5_K": 33.8, "IQ4_XS": 36.8, "Q4_K": 15.7, "Q6_K": 9.5, "IQ4_NL": 2.8}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def board():
    runs = rows(RESULTS / "h100_all_formats_20261112_173329_summary.csv")
    active, total, rates, density = {}, {}, {}, {}
    print("H100: format, us/pass, W, total pJ/w, active pJ/w ± SD, inst/w, active pJ/B")
    for name in dict.fromkeys(row["type"] for row in runs):
        group = [row for row in runs if row["type"] == name]

        def mean(field):
            return stats.mean(float(row[field]) for row in group)

        log = RESULTS / "nvbit_20261112_182338" / f"{name}_instructions.log"
        counts = re.findall(r"kernel \d+ - .*mul_mat_vec.*?kernel instructions (\d+)", log.read_text())
        ipw = stats.mean(map(int, counts)) / (mean("m") * mean("k"))
        bpw = mean("bytes_per_weight")
        f = name.upper()
        active[f] = mean("pj_per_weight_active")
        total[f] = mean("pj_per_weight_total")
        rates[f] = active[f] / bpw
        density[f] = ipw / bpw
        sd = stats.stdev(float(row["pj_per_weight_active"]) for row in group)
        print(f"{f:7} {mean('us_per_pass'):6.1f} {mean('p_avg_w'):4.0f} {total[f]:6.1f}"
              f" {active[f]:6.1f} ± {sd:.2f} {ipw:6.2f} {rates[f]:6.1f}")
    x, y = list(density.values()), list(rates.values())
    slope, intercept = stats.linear_regression(x, y)
    print(f"Fit: {intercept:.2f} + {slope:.2f} I/B, r = {stats.correlation(x, y):.4f}")
    for label, energies in (("active", active), ("total", total)):
        print(f"{label}: Q4_K premium {energies['Q4_K']/energies['Q4_0']-1:.2%},"
              f" F16/Q4_K {energies['F16']/energies['Q4_K']:.3f}x")

    # Only the historical predictions are archived; recompute the measured gaps.
    gaps = json.loads((ROOT / "poster/numbers.json").read_text())["gaps"]
    for pair, (prediction, _) in gaps.items():
        a, b = pair.split("/")
        gap = active[a] - active[b]
        print(f"{a} − {b}: archived {prediction:.2f}, measured {gap:.2f},"
              f" relative error {abs(prediction / gap - 1):.2%}")
    return rates


def scenarios(rates):
    cost = sum(share * rates[f] for f, share in SHARES.items())
    rate = cost / sum(SHARES.values())
    print(f"Covered mix: {rate:.2f} active pJ/B")
    for target in ("F16", "Q4_0"):
        print(f"At {target} rate: {1 - rates[target]/rate:.2%} lower")
    for f, share in SHARES.items():
        print(f"{f}: {100 * share * (rates[f] - rates['Q4_0']) / cost:.2f} pp")


def diagnostics():
    data = rows(RESULTS / "reconstruction_20261112_185350/summary.csv")
    times = {(r["format"], r["variant"]): float(r["mean_us"]) for r in data
             if r["mode"] == "matvec" and r["m"] == "17408"}
    for (f, variant), time in times.items():
        if variant != "full":
            full = times[f, "full"]
            print(f"{f} {variant}: {full:.1f} → {time:.1f} us ({1-time/full:.1%} drop)")


if __name__ == "__main__":
    scenarios(board())
    diagnostics()
