#!/usr/bin/env python3
# Verify the SASS baseline (RTL + mapped ASAP7 cells), measure energy/throughput per format and ablation, compare with H100.
import argparse, csv, json, re, shutil, statistics, sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "q4k"), str(HERE.parent / "q4k/transformer")]
from measure_fp import hardfloat  # noqa: E402
from run_baseline import ROOT, power, run, synthesize  # noqa: E402
from summarize import read_run  # noqa: E402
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

def h100(fmt):
  "board energy above idle, bandwidth, NVBit thread-level instructions, reconstruction-bench ablation times"
  name, log = "q" + fmt[1:], kernel(fmt)[0]["log"][0]
  e = next(r for r in csv.DictReader(open(next(RES.glob("h100_all_formats_*_summary.csv")))) if r["type"] == name)
  t = {r["variant"].removesuffix("_DIAGNOSTIC"): float(r["mean_us"]) for r in csv.DictReader(open(RES / "reconstruction_20261112_185350/summary.csv"))
       if r["format"] == name and r["mode"] == "matvec" and r["m"] == "17408"}
  n = sum(int(r["count"]) for r in csv.DictReader(open(RES / "llama_pc_20261112_185727/instruction_addresses.csv"))
          if r["log"] == log and "mul_mat_vec_q" in r["function"])
  return dict(board_pj_per_weight=float(e["pj_per_weight_active"]), gb_per_s=float(e["gb_per_s"]),
              kernel_instructions_per_256_weights=256 * n / (8 * 17408 * 5120),  # 8 launches of 17408 x 5120
              ablation_time_saving={v: 1 - x / t["full"] for v, x in t.items() if v != "full"})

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
  gpu = {f: h100(f) for f in ("Q4_K", "Q4_0")}
  K, O = res["Q4_K_full"], res["Q4_0_full"]
  summary = dict(
    q4k_over_q4_0=dict(asap7_energy=K["dynamic_pj_per_256w"] / O["dynamic_pj_per_256w"], asap7_cycles=K["cycles_per_256w"] / O["cycles_per_256w"],
                       h100_board_energy=gpu["Q4_K"]["board_pj_per_weight"] / gpu["Q4_0"]["board_pj_per_weight"],
                       h100_time=gpu["Q4_0"]["gb_per_s"] / gpu["Q4_K"]["gb_per_s"],
                       h100_instructions=gpu["Q4_K"]["kernel_instructions_per_256_weights"] / gpu["Q4_0"]["kernel_instructions_per_256_weights"]),
    ablation_savings={k: dict(asap7_energy=1 - c["dynamic_pj_per_256w"] / res[k[:4] + "_full"]["dynamic_pj_per_256w"],
                              asap7_cycles=1 - c["cycles_per_256w"] / res[k[:4] + "_full"]["cycles_per_256w"],
                              h100_time=gpu[k[:4]]["ablation_time_saving"].get(k[5:]))
                      for k, c in res.items() if not k.endswith("full")},
    cases=res, h100=gpu, clock_period_ps=period, worst_slack_ps=min(r["worst_slack_ps"] for r in rows), registers=56,
    cell_area_um2=float(re.findall(r"Chip area for module.*?:\s*([\d.]+)", (BUILD / "synthesis.log").read_text())[-1]))
  (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
  print(json.dumps({k: summary[k] for k in ("q4k_over_q4_0", "ablation_savings")}, indent=1))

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
