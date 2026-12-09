#!/usr/bin/env python3
# Poster figures (SVG) and numbers.json, computed from the raw result files.
import csv, json, re, statistics
from pathlib import Path
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parent, HERE / "figures"
RES = ROOT / "results"
MM = 1 / 25.4
GROUP = {"F16": "Uncompressed", "Q8_0": "Single scale", "Q4_0": "Single scale", "Q4_1": "Single scale", "IQ4_NL": "Lookup table",
         "IQ4_XS": "Lookup table", "Q4_K": "Two-level", "Q5_K": "Two-level", "Q6_K": "Two-level"}
COLOR = {"Uncompressed": "#8c8c8c", "Single scale": "#4c72b0", "Lookup table": "#e8a33d", "Two-level": "#b5446e", "Other": "#cfcfcf"}
ORDER = ["F16", "Q8_0", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS", "Q6_K", "Q5_K", "Q4_K"]
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False, "svg.fonttype": "path"})
save = lambda fig, name: (fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.02), plt.close(fig))
color = lambda f: COLOR[GROUP.get(f, "Other")]

# ***** data *****
rows = list(csv.DictReader(open(next(RES.glob("h100_all_formats_*_summary.csv")))))
h100 = {}
for t in {r["type"] for r in rows}:  # mean of three passes
  g = [r for r in rows if r["type"] == t]
  m = lambda k: statistics.mean(float(r[k]) for r in g)
  h100[t.upper()] = dict(pj_w=m("pj_per_weight_active"), pj_w_total=m("pj_per_weight_total"), bpw=m("bytes_per_weight"), gbs=m("gb_per_s"))
for f, d in h100.items():
  log = (RES / f"nvbit_20261112_182338/{f.lower().replace('_k', '_K')}_instructions.log").read_text()
  n = list(map(int, re.findall(r"kernel \d+ - .*mul_mat_vec.*?kernel instructions (\d+)", log)))
  d.update(ipw=sum(n) / (len(n) * 17408 * 5120), pj_b=d["pj_w"] / d["bpw"])
x, y = [h100[f]["ipw"] / h100[f]["bpw"] for f in ORDER], [h100[f]["pj_b"] for f in ORDER]
slope, intercept = statistics.linear_regression(x, y)
r = statistics.correlation(x, y)

# decode kernel time (Nsight Systems, UD-Q4_K_M, tg128, unfused); ggml_type ids -> names
TYPES = {"8": "Q8_0", "11": "Q3_K", "12": "Q4_K", "13": "Q5_K", "14": "Q6_K", "20": "IQ4_NL", "21": "IQ3_S", "23": "IQ4_XS"}
decode = {}
for line in (ROOT / "qwen-profiles/ud-q4-k-m-decode-unfused-kernels.txt").read_text().splitlines():
  if m := re.match(r"\s+([\d.]+)\s+[\d,]+\s+[\d,]+.*?\s((?:void )?\S+?)[<(]", line):
    t = re.search(r"ggml_type\)(\d+)", line)
    key = TYPES[t[1]] if t and "mul_mat_vec_q" in line else "quantize_q8_1" if "quantize_q8_1" in line else \
          "attention" if "flash_attn" in line else "deltanet" if "delta_net" in line else "other"
    decode[key] = decode.get(key, 0) + float(m[1])
matvec = sum(v for k, v in decode.items() if k in TYPES.values())

# model composition (GGUF header of Qwen3.8-27B-UD-Q4_K_M: share of the 15.49 GB streamed per decode token)
BYTES = {"IQ4_XS": 36.8, "Q5_K": 33.8, "Q4_K": 15.7, "Q6_K": 9.5, "IQ4_NL": 2.8, "Q8_0+other": 1.6}
measured = {f: s for f, s in BYTES.items() if f in h100}
model_pj_b = sum(s * h100[f]["pj_b"] for f, s in measured.items()) / sum(measured.values())

# reconstruction bench (diagnostic FP32 kernels, 4 x 17408 x 5120)
rec = {(r["format"], r["variant"]): float(r["mean_us"]) for r in csv.DictReader(open(RES / "reconstruction_20261112_185350/summary.csv"))
       if r["mode"] == "matvec" and r["m"] == "17408"}
ablation = {"Q4_0\nno decoding": 1 - rec["q4_0", "codes_only_DIAGNOSTIC"] / rec["q4_0", "full"],
            "Q4_K\nno scales": 1 - rec["q4_K", "no_metadata_DIAGNOSTIC"] / rec["q4_K", "full"],
            "IQ4_XS\nno lookup": 1 - rec["iq4_xs", "no_mapping_DIAGNOSTIC"] / rec["iq4_xs", "full"]}
sass = json.load(open(ROOT / "hardware/sass/results/summary.json"))

# ***** F1: decode time *****
fig, ax = plt.subplots(figsize=(128 * MM, 23 * MM))
ops = {"Weight matvecs": matvec, "Other kernels": decode["deltanet"] + decode["other"],
       "Activation quantization": decode["quantize_q8_1"], "Attention": decode["attention"]}
ax.set_title("Share of decode GPU kernel time", loc="left", fontsize=8)
ax.barh(list(ops), list(ops.values()), height=0.62, color=["#444444", "#b5b5b5", "#b5b5b5", "#b5b5b5"])
for i, value in enumerate(ops.values()):
  ax.annotate(f"{value:.1f}%", (value, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
ax.set_xlim(0, 100)
ax.invert_yaxis()
ax.set_xticks([])
ax.tick_params(axis="y", labelsize=8, length=0)
ax.spines[["left", "bottom"]].set_visible(False)
save(fig, "decode_time")

# ***** F2: model composition *****
fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(128 * MM, 32 * MM), gridspec_kw={"wspace": 0.16})
names = list(BYTES)
time_share = [decode.get(f, decode.get("Q8_0", 0) + decode["IQ3_S"] + decode["Q3_K"] if f.startswith("Q8") else 0) / matvec * 100 for f in names]
colors = [color(f.split("+")[0]) for f in names]
for ax, values, title in [(a1, BYTES.values(), "Bytes streamed per token"), (a2, time_share, "Matvec time in decode")]:
  ax.set_title(title, loc="left", fontsize=8)
  ax.set_axisbelow(True)
  ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
  ax.barh(range(len(names)), values, height=0.62, color=colors)
  for i, value in enumerate(values):
    ax.annotate(f"{value:.0f}%", (value, i), xytext=(3, 0), textcoords="offset points",
                va="center", fontsize=7.5)
  ax.set_xlim(0, 45)
  ax.set_xticks(range(0, 41, 10), [f"{p}%" for p in range(0, 41, 10)])
  ax.tick_params(axis="x", labelsize=7.5, length=0, pad=3)
  ax.tick_params(axis="y", length=0)
  ax.spines[["left", "bottom"]].set_visible(False)
a1.set_yticks(range(len(names)), [n.replace("+other", " + other") for n in names], fontsize=8)
a1.set_ylim(len(names) - 0.5, -0.5)
save(fig, "composition")

# ***** F3: energy and bandwidth per format *****
fig, (a1, a2) = plt.subplots(1, 2, figsize=(200 * MM, 46 * MM))
fig.subplots_adjust(left=0.10, right=0.99, bottom=0.37, top=0.96, wspace=0.27)
for ax, key, label, scale in [(a1, "pj_b", "Energy above idle\n(pJ/byte)", 1), (a2, "gbs", "Bandwidth (TB/s)", 1e-3)]:
  vals = [h100[f][key] * scale for f in ORDER]
  ax.bar(ORDER, vals, color=[color(f) for f in ORDER], width=0.7)
  ax.axhline(vals[0], ls="--", lw=0.8, color="#444444")
  ax.set_ylabel(label)
  ax.tick_params(axis="x", labelsize=7.5, rotation=35, length=0)
  ax.tick_params(axis="y", labelsize=7.5)
  plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
for i, f in enumerate(ORDER[1:], start=1):
  data = h100["F16"]["bpw"] / h100[f]["bpw"]
  energy = h100["F16"]["pj_w"] / h100[f]["pj_w"]
  a1.annotate(f"{data:.1f}×\n{energy:.1f}×", (i, h100[f]["pj_b"]), xytext=(0, 3),
              textcoords="offset points", ha="center", va="bottom", fontsize=7, linespacing=1.05)
a1.set_ylim(0, 450)
a1.set_yticks(range(0, 401, 100))
a2.set_ylim(0, 2.6)
a2.set_yticks([0, 1, 2])
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for g, c in COLOR.items() if g != "Other"],
           labels=[g for g in COLOR if g != "Other"], loc="lower center", ncol=4, fontsize=8)
save(fig, "energy")

# ***** F4: instructions vs energy *****
fig, ax = plt.subplots(figsize=(128 * MM, 37 * MM))
xs = [min(x) - 0.5, max(x) + 0.5]
ax.plot(xs, [intercept + slope * v for v in xs], "--", color="#666666", lw=0.9)
label_offsets = {"F16": (6, 0), "Q4_0": (4, -10), "Q4_K": (4, -10), "IQ4_XS": (-15, 17)}
for f, xi, yi in zip(ORDER, x, y):
  ax.scatter(xi, yi, s=29, color=color(f), edgecolor="white", lw=0.55, zorder=3)
  if f in label_offsets:
    dx, dy = label_offsets[f]
    leader = dict(arrowstyle="-", color="#666666", lw=0.6, shrinkB=3) if f == "IQ4_XS" else None
    ax.annotate(f, (xi, yi), textcoords="offset points", xytext=(dx, dy), arrowprops=leader,
                ha="left" if dx > 0 else "right", va="center", fontsize=8)
ax.set_xlim(min(x) - 0.65, max(x) + 1.15)
ax.set_ylim(175, 355)
ax.set_xlabel("GPU instructions per byte of weights")
ax.set_ylabel("Energy above idle\n(pJ/byte)")
save(fig, "instructions")

# ***** F5: dominant cost per group: H100 ablation + loop instruction anatomy *****
fig, (a1, a2) = plt.subplots(1, 2, figsize=(128 * MM, 43 * MM), gridspec_kw=dict(width_ratios=[1, 1.5]))
cols = [COLOR["Single scale"], COLOR["Two-level"], COLOR["Lookup table"]]
a1.bar(range(3), [v * 100 for v in ablation.values()], color=cols, width=0.65)
for i, v in enumerate(ablation.values()): a1.text(i, v * 100 + 1, f"−{v * 100:.0f}%", ha="center", fontsize=8, fontweight="bold")
a1.set_xticks(range(3), list(ablation), fontsize=7.5); a1.set_ylabel("time saved (%)"); a1.set_ylim(0, 52)
a1.set_title("switch one decoding step off")
ROLES = [("load", "loads", "#bdbdbd"), ("dot", "dot products", "#5b5b5b"), ("weight_unpack", "weight unpacking", "#4c72b0"),
         ("mapping", "centering (−8)", "#8fb3e0"), ("metadata", "scales & mins", COLOR["Two-level"]), ("fp_epilogue", "FP epilogue", "#e0b0c4")]
fmts = ["Q4_0", "Q4_K", "Q5_K"]
seen = set()
for i, f in enumerate(fmts):
  roles = sass["cases"][f"{f}_full"]["instructions_per_256w"]; bottom = 0
  for key, label, c in ROLES:
    v = roles.get(key, 0) / 256 * 16
    a2.bar(i, v, bottom=bottom, color=c, width=0.6, label=label if v and key not in seen else None); bottom += v; seen |= {key} if v else set()
  a2.text(i, bottom + 1, f"{bottom:.0f}", ha="center", fontsize=8)
a2.set_xticks(range(3), fmts); a2.set_ylabel("instructions per 16 weights"); a2.set_xlim(-0.5, 4.4)
a2.set_title("where the instructions go (SASS)")
handles, labels = a2.get_legend_handles_labels()
a2.legend(handles[::-1], labels[::-1], fontsize=6.5, loc="center right", handlelength=0.8, borderaxespad=0)
a2.set_ylim(0, 85); a2.spines["bottom"].set_bounds(-0.5, 2.5)
fig.tight_layout(w_pad=1.5)
save(fig, "cost")

# ***** F6: predicted vs measured board-energy gap *****
fig, ax = plt.subplots(figsize=(128 * MM, 29 * MM))
pairs = [("Q4_K − Q4_0", "Q4_K/Q4_0"), ("Q5_K − Q4_0", "Q5_K/Q4_0"), ("Q5_K − Q4_K", "Q5_K/Q4_K")]
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
for i, (_, key) in enumerate(pairs):
  c = sass["comparisons"][key]
  p, m = c["predicted_gap_pj_per_weight"], c["h100_gap_pj_per_weight"]
  # Stagger the markers so a close prediction does not hide the measurement.
  upper, lower = i - 0.17, i + 0.17
  ax.plot([p, m], [upper, lower], color="#aaa", lw=1.2, zorder=2)
  ax.scatter(p, upper, s=27, marker="D", facecolor="white", edgecolor="#333", zorder=3,
             label="Predicted from inner loop" if i == 0 else None)
  ax.scatter(m, lower, s=27, color="#333", zorder=3, label="Measured on H100" if i == 0 else None)
ax.set_yticks(range(len(pairs)), [label for label, _ in pairs], fontsize=8)
ax.set_ylim(len(pairs) - 0.5, -0.5)
ax.set_xlim(0, 70)
ax.set_xticks(range(0, 71, 10))
ax.tick_params(axis="both", labelsize=8, length=0)
ax.spines[["left", "bottom"]].set_visible(False)
ax.set_xlabel("Energy difference (pJ per weight)", fontsize=8)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=7.5, columnspacing=1.2)
save(fig, "gap")

# ***** numbers used in the text *****
k, o, f16 = h100["Q4_K"], h100["Q4_0"], h100["F16"]
numbers = dict(
  matvec_share=matvec, quantize_share=decode["quantize_q8_1"], tokens_per_s=76.92, gb_per_token=15.49,
  data_reduction_q4k=f16["bpw"] / k["bpw"], energy_reduction_q4k=f16["pj_w"] / k["pj_w"],
  q4k_over_q4_0=k["pj_w"] / o["pj_w"] - 1, q4k_total_over_q4_0=k["pj_w_total"] / o["pj_w_total"] - 1,
  fit_intercept=intercept, fit_slope=slope, fit_r=r, q4k_instruction_share=slope * k["ipw"] / k["pj_w"],
  multi_level_or_lut_bytes=sum(v for f, v in BYTES.items() if f in ("IQ4_XS", "Q5_K", "Q4_K", "Q6_K", "IQ4_NL")),
  model_pj_per_byte=model_pj_b, model_saving_f16=1 - f16["pj_b"] / model_pj_b, model_saving_q4_0=1 - o["pj_b"] / model_pj_b,
  ablation={k_.split("\n")[0]: v for k_, v in ablation.items()},
  q4k_metadata_share=sass["cases"]["Q4_K_full"]["instructions_per_256w"]["metadata"] / sass["cases"]["Q4_K_full"]["cycles_per_256w"],
  asap7_pj_per_instruction=[min(c["pj_per_instruction"] for c in sass["cases"].values()), max(c["pj_per_instruction"] for c in sass["cases"].values())],
  gaps={k_: (c["predicted_gap_pj_per_weight"], c["h100_gap_pj_per_weight"]) for k_, c in sass["comparisons"].items()},
)
(HERE / "numbers.json").write_text(json.dumps(numbers, indent=1))
print(json.dumps(numbers, indent=1))
