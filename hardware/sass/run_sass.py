#!/usr/bin/env python3
# Verify the SASS baseline (RTL + mapped ASAP7 cells), measure energy/throughput per format and ablation, compare with H100.
import argparse, csv, json, re, shutil, statistics, sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eda import ROOT, hardfloat, power, read_run, run, synthesize  # noqa: E402
from sass import WEIGHTS, Row, cases, encode, execute, kernel, program  # noqa: E402

BUILD, OUT, RES = HERE / "build", HERE / "results", ROOT / "results"

def generate(dir, fmt, variant, seed, period, directed=None):
  dir.mkdir(parents=True, exist_ok=True)
  row = Row(fmt, seed, directed); tagged = program(fmt, variant, row)
  out, off = execute([i for _, i in tagged])
  assert out == row.reference(variant), "emulator disagrees with reference"
  (dir / "program.hex").write_text("".join(encode(i) + "\n" for _, i in tagged))
  (dir / "expected.hex").write_text("".join(f"{v:08x}\n" for v in out))
  n = len(tagged)
  (dir / "manifest.json").write_text(json.dumps(dict(
    mode=f"{fmt}_{variant}", seed=seed, directed=directed, blocks=WEIGHTS // 256, outputs=len(out), cycles=n,
    clock_period_ps=period, begin_ps=4 * period, end_ps=(4 + n) * period, predicated_off=off,
    opcodes=Counter(i.op for _, i in tagged), roles=Counter(r for r, _ in tagged)), indent=1))

def simulate(exe, dir, period, vcd=False):
  log = dir / ("gate_simulation.log" if vcd else f"{exe.name}.log")
  run(["vvp", exe, f"+program={dir}/program.hex", f"+expected={dir}/expected.hex", f"+half_period={period // 2}",
       *([f"+vcd={dir}/activity.vcd"] if vcd else [])], log)
  assert "PASS" in log.read_text(), log

def h100():
  """Per format: board energy above idle, bytes and NVBit thread-level kernel instructions per weight (8 launches of
  17408 x 5120), reconstruction-bench ablation times; plus the status report's fit pJ/byte = a + b * instructions/byte."""
  rows = list(csv.DictReader(open(next(RES.glob("h100_all_formats_*_summary.csv")))))
  energy = {t: {k: statistics.mean(float(r[k]) for r in rows if r["type"] == t) for k in ("pj_per_weight_active", "bytes_per_weight", "gb_per_s")}
            for t in {r["type"] for r in rows}}  # mean of the three passes
  times = [r for r in csv.DictReader(open(RES / "reconstruction_20261112_185350/summary.csv")) if r["mode"] == "matvec" and r["m"] == "17408"]
  gpu = {}
  for log in sorted((RES / "nvbit_20261112_182338").glob("*_instructions.log")):
    name, e = log.name.removesuffix("_instructions.log"), energy[log.name.removesuffix("_instructions.log")]
    n = list(map(int, re.findall(r"kernel \d+ - .*mul_mat_vec.*?kernel instructions (\d+)", log.read_text())))
    t = {r["variant"].removesuffix("_DIAGNOSTIC"): float(r["mean_us"]) for r in times if r["format"] == name}
    gpu[name.upper()] = dict(board_pj_per_weight=float(e["pj_per_weight_active"]), bytes_per_weight=float(e["bytes_per_weight"]),
                             gb_per_s=float(e["gb_per_s"]), instructions_per_weight=sum(n) / (len(n) * 17408 * 5120),
                             ablation_time_saving={v: 1 - x / t["full"] for v, x in t.items() if v != "full"})
  per_byte = lambda k: [g[k] / g["bytes_per_weight"] for g in gpu.values()]
  b, a = statistics.linear_regression(per_byte("instructions_per_weight"), per_byte("board_pj_per_weight"))
  fit = dict(pj_per_byte=a, pj_per_instruction=b, r=statistics.correlation(per_byte("instructions_per_weight"), per_byte("board_pj_per_weight")))
  return gpu, fit

def summarize(period):
  rows = [read_run(d) for d in sorted((BUILD / "runs").iterdir())]
  OUT.mkdir(exist_ok=True)
  for d in (BUILD / "runs").iterdir():
    (OUT / d.name).mkdir(exist_ok=True)
    for f in ("manifest.json", "power.json"): shutil.copy2(d / f, OUT / d.name / f)
  with open(OUT / "samples.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
  res = {}
  for fmt, v in cases():
    g = [r for r in rows if r["mode"] == f"{fmt}_{v}"]
    m = json.loads((BUILD / "runs" / f"{fmt}_{v}_{g[0]['seed']}" / "manifest.json").read_text())
    pj, cyc = statistics.mean(r["dynamic_pj_per_block"] for r in g), g[0]["cycles_per_block"]
    res[f"{fmt}_{v}"] = dict(dynamic_pj_per_256w=pj, stdev_pj=statistics.stdev(r["dynamic_pj_per_block"] for r in g),
                             leakage_pj_per_256w=statistics.mean(r["leakage_pj_per_block"] for r in g), pj_per_instruction=pj / cyc,
                             cycles_per_256w=cyc, weights_per_ns=256 / (cyc * period / 1000), dynamic_mw=1e3 * statistics.mean(r["dynamic_power_w"] for r in g),
                             instructions_per_256w={k: x * 256 / WEIGHTS for k, x in m["roles"].items()},
                             predicated_off_per_256w=m["predicated_off"] * 256 / WEIGHTS)
  gpu, fit = h100()
  def compare(f, base="Q4_0"):  # f vs base: ASAP7 slice, H100 board, and the H100 fit applied to the executed slice
    A, B, G, H = res[f + "_full"], res[base + "_full"], gpu[f.upper()], gpu[base.upper()]
    executed = lambda c: (c["cycles_per_256w"] - c["instructions_per_256w"]["thread"] - c["predicated_off_per_256w"]) / 256
    extra = executed(A) - executed(B)
    return dict(asap7_energy=A["dynamic_pj_per_256w"] / B["dynamic_pj_per_256w"], asap7_cycles=A["cycles_per_256w"] / B["cycles_per_256w"],
                h100_board_energy=G["board_pj_per_weight"] / H["board_pj_per_weight"], h100_time_per_weight=G["bytes_per_weight"] / G["gb_per_s"] / (H["bytes_per_weight"] / H["gb_per_s"]),
                h100_instructions=G["instructions_per_weight"] / H["instructions_per_weight"], slice_extra_instructions_per_weight=extra,
                h100_gap_pj_per_weight=G["board_pj_per_weight"] - H["board_pj_per_weight"],
                predicted_gap_pj_per_weight=fit["pj_per_instruction"] * extra + fit["pj_per_byte"] * (G["bytes_per_weight"] - H["bytes_per_weight"]))
  summary = dict(
    comparisons={"Q4_K/Q4_0": compare("Q4_K"), "Q5_K/Q4_0": compare("Q5_K"), "Q5_K/Q4_K": compare("Q5_K", "Q4_K")},
    ablation_savings={k: dict(asap7_energy=1 - c["dynamic_pj_per_256w"] / res[k[:4] + "_full"]["dynamic_pj_per_256w"],
                              asap7_cycles=1 - c["cycles_per_256w"] / res[k[:4] + "_full"]["cycles_per_256w"],
                              h100_time=gpu[k[:4].upper()]["ablation_time_saving"].get(k[5:]))
                      for k, c in res.items() if not k.endswith("full")},
    cases=res, h100=gpu, h100_fit=fit, clock_period_ps=period, worst_slack_ps=min(r["worst_slack_ps"] for r in rows), registers=56,
    cell_area_um2=float(re.findall(r"Chip area for module.*?:\s*([\d.]+)", (BUILD / "synthesis.log").read_text())[-1]))
  (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
  print(json.dumps({k: summary[k] for k in ("comparisons", "ablation_savings", "h100_fit")}, indent=1))

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--period-ps", type=int, default=5000)  # single-cycle FP32 FMA path needs ~4.8 ns in ASAP7 RVT TT
  p.add_argument("--seeds", type=int, nargs="+", default=[471, 472, 473])
  p.add_argument("--stage", choices=["rtl", "all", "summary"], default="all")
  p.add_argument("--jobs", type=int, default=8)
  p.add_argument("--openroad", type=Path, default=ROOT / "tools/eda/install/bin/openroad")
  args, P = p.parse_args(), p.parse_args().period_ps
  if args.stage == "summary": summarize(P); sys.exit()
  src, inc = hardfloat()
  BUILD.mkdir(exist_ok=True)
  def tb(name, files, flags=()):
    run(["iverilog", "-g2012", "-s", "sass_tb", *flags, "-o", BUILD / name, *files, HERE / "sass_tb.sv"], BUILD / f"{name}_compile.log")
    return BUILD / name
  checks = [(BUILD / "validation" / f"{f}_{v}_{d or s}", f, v, s, P, d) for f, v in cases() for s, d in ((1, "max"), (2, "min"), (3, None))]
  rtl = tb("rtl", [*src, HERE / "sass_baseline.sv"], [f"-I{i}" for i in inc])
  for c in checks: generate(*c); simulate(rtl, c[0], P)
  print(f"RTL matches emulator and references on {len(checks)} rows")
  if args.stage == "rtl": sys.exit()
  libs = synthesize([*src, HERE / "sass_baseline.sv"], "sass_baseline", BUILD, include_dirs=inc, delay=P)
  gate = tb("gate", [BUILD / "baseline_mapped.v", BUILD / "asap7_functional.v"])
  def measure(fmt, v, seed):
    d = BUILD / "runs" / f"{fmt}_{v}_{seed}"
    generate(d, fmt, v, seed, P); simulate(gate, d, P, vcd=True)
    power(args.openroad, d, libs, build=BUILD, top="sass_baseline", scope="sass_tb/dut", inputs="op* dst* ra* rb* rc* b_imm pred mod* data* rst")
  with ThreadPoolExecutor(args.jobs) as ex:
    list(ex.map(lambda c: simulate(gate, c[0], P), checks))
    list(ex.map(lambda c: measure(*c), [(*c, s) for c in cases() for s in args.seeds]))
  summarize(P)
