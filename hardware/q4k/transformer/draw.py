#!/usr/bin/env python3
"""Draw the architecture and data-backed graphs as SVG; no Python packages."""
import csv
from html import escape
import json
from pathlib import Path
import statistics as stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/asap7_q4k_baseline"
COMPARISON = RESULTS.with_name("asap7_q4k_transformer")
INK, MUTED, BLUE, AMBER = "#172b4d", "#64748b", "#2563eb", "#f59e0b"


class SVG:
    def __init__(self, width, height, title, subtitle, header=True):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
            '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#64748b"/></marker></defs>',
            '<style>text{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}</style>',
            f'<rect width="{width}" height="{height}" fill="#f7f9fc"/>',
        ]
        if header:
            self.text(40, 52, title, 30, INK, bold=True)
            self.text(40, 84, subtitle, 16)

    def text(self, x, y, value, size=16, color=MUTED, anchor="start", bold=False):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{600 if bold else 400}">{escape(str(value))}</text>')

    def box(self, x, y, width, height, fill="white", stroke="#dbe3ee", dashed=False):
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')

    def line(self, points, arrow=False, color=MUTED, dashed=False, width=1.7):
        end = ' marker-end="url(#arrow)"' if arrow else ""
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}"{end}{dash}/>')

    def save(self, name):
        (HERE / name).write_text("\n".join(self.parts + ["</svg>"]) + "\n")


def architecture():
    p = SVG(1280, 890, "Q4_K: unpack at the operand boundary",
            "A small fixed-function front end unpacks operands for the existing dot product.")
    p.box(40, 110, 1200, 64, "#eef2f7", dashed=True)
    p.text(64, 138, "External block buffer · 144 bytes = 4 B global scales + 12 B metadata + 128 B weight codes", 19, INK, bold=True)
    p.text(64, 161, "Storage / address selection are outside the unit. Global FP16 scales bypass the transformer unchanged.", 15)
    p.box(40, 214, 380, 356)
    p.text(64, 243, "PROGRAMMABLE BASELINE", 14, MUTED, bold=True)
    p.text(64, 273, "Instruction-driven decode", 23, INK, bold=True)
    p.box(64, 300, 332, 82, "#fff6e5", "#f5d18b")
    p.text(84, 332, "Shift → mask → merge", 21, INK, bold=True)
    p.text(84, 359, "ALU + 8 × 32-bit register file", 16)
    p.line("230,382 230,414", arrow=True)
    p.box(64, 422, 332, 72, "#eef4ff", "#b9cffb")
    p.text(84, 452, "DP4A + integer scaling", 21, INK, bold=True)
    p.text(84, 478, "Runs on that same programmable core", 15)
    p.text(64, 533, "584 cycles / 256-weight block", 20, BLUE, bold=True)
    p.text(64, 554, "Unpacking + arithmetic; not an H100 model.", 14)
    p.line("230,174 230,207", arrow=True)
    p.box(460, 214, 780, 356, "#eef6ff", "#93b8f4")
    p.text(484, 243, "DEDICATED UNPACKING", 14, BLUE, bold=True)
    p.text(484, 273, "Q4_K operand transformer", 23, INK, bold=True)
    p.line("650,174 650,207", arrow=True)
    p.line("1020,174 1020,207", arrow=True)
    p.text(668, 199, "32-bit packed word", 14)
    p.text(1038, 199, "96-bit metadata", 14)
    p.box(484, 300, 320, 106)
    p.text(504, 330, "4 parallel nibble selectors", 19, INK, bold=True)
    p.text(504, 358, "Even sub-block: low nibble", 16)
    p.text(504, 385, "Odd: high nibble → zero-extend", 16)
    p.box(828, 300, 388, 106)
    p.text(848, 330, "Select bytes + reconnect fields", 19, INK, bold=True)
    p.text(848, 358, "Sub-block index selects packed fields", 16)
    p.text(848, 385, "Recover 6-bit scale + 6-bit minimum", 16)
    p.line("644,406 644,428 735,428 735,442", arrow=True)
    p.line("1022,406 1022,428 965,428 965,442", arrow=True)
    p.box(580, 450, 540, 62, "#dceaff", "#93b8f4")
    p.text(850, 476, "One-entry elastic output register", 19, INK, "middle", True)
    p.text(850, 500, "valid / ready · holds on stall · one-cycle latency", 15, MUTED, "middle")
    p.text(850, 545, "4 unsigned bytes + scale + minimum per accepted cycle", 17, INK, "middle")
    for x in (230, 850):
        p.line(f"{x},570 {x},602", arrow=True)
    p.box(40, 610, 380, 90)
    p.text(64, 645, "A, B: integer results", 22, INK, bold=True)
    p.text(64, 675, "Already included in the baseline energy.", 15)
    p.box(460, 610, 780, 90)
    p.text(484, 643, "Operand select → same DP4A + integer scaling", 21, INK, bold=True)
    p.text(484, 676, "A = s · Σ(qᵢ xᵢ)     B = m · Σxᵢ     ·     448 cycles / block with hardware", 19)
    p.line("230,700 230,732 500,732 500,744", arrow=True, dashed=True)
    p.line("850,700 850,744", arrow=True, dashed=True)
    p.box(300, 752, 680, 70, "#eef2f7", dashed=True)
    p.text(640, 781, "Shared floating-point epilogue · outside measured scope", 18, INK, "middle")
    p.text(640, 807, "y = dₓ · (d · A − dmin · B)", 20, INK, "middle")
    p.text(40, 863, "Both execution paths were measured in ASAP7. Dashed boxes are outside the measured circuit.", 16)
    p.save("design.svg")


def energy():
    with (RESULTS / "summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    paired = {mode: {r["seed"]: float(r["dynamic_pj_per_block"]) for r in rows if r["mode"] == mode}
              for mode in ("packed", "predecoded")}
    values = [list(group.values()) for group in paired.values()]
    values.append([value - paired["predecoded"][seed] for seed, value in paired["packed"].items()])
    labels = [("Packed Q4_K", "Unpacking + arithmetic"),
              ("Predecoded control", "Arithmetic, no unpacking"),
              ("Extra unpacking", "Difference, not a third circuit")]
    packed, _, difference = map(stats.mean, values)
    energy_bars("baseline_energy.svg", "The baseline's unpacking cost",
                "Dynamic energy per 256 weights · same circuit, same arithmetic, three matched synthetic input sets",
                values, labels, f"{difference:.1f} pJ extra = {100*difference/packed:.1f}% of packed-run dynamic energy.")


def energy_bars(name, title, subtitle, values, labels, takeaway):
    p = SVG(1120, 640, title, subtitle)
    for tick in range(0, 551, 100):
        y = 470 - tick * .56
        p.line(f"90,{y} 1050,{y}", color="#dbe3ee")
        p.text(75, y+5, tick, 15, anchor="end")
    p.text(90, 126, "pJ / block", 16, INK)
    for i, (samples, color) in enumerate(zip(values, (BLUE, "#94a3b8", AMBER))):
        x, mean = 170 + i*310, stats.mean(samples)
        y = 470 - mean*.56
        p.box(x, y, 170, mean*.56, color, color)
        p.text(x+85, y-16, f"{mean:.1f} pJ", 23, INK, "middle", True)
        for offset, value in zip((-7, 0, 7), samples):
            p.parts.append(f'<circle cx="{x+85+offset}" cy="{470-value*.56}" r="3" fill="white" stroke="{INK}"/>')
        p.text(x+85, 505, labels[i][0], 20, INK, "middle", True)
        p.text(x+85, 531, labels[i][1], 14, MUTED, "middle")
    p.text(90, 579, takeaway, 18, INK)
    p.text(90, 612, "ASAP7 RVT · 0.7 V · 25 °C · 500 MHz · pre-layout estimates; not GPU energy. Dots: individual input sets.", 15)
    p.save(name)


def savings():
    with (COMPARISON / "samples.csv").open() as source:
        rows = list(csv.DictReader(source))
    packed, assisted = (
        {r["seed"]: float(r["dynamic_pj_per_block"]) for r in rows if r["mode"] == mode}
        for mode in ("packed", "assisted")
    )
    differences = [value - assisted[seed] for seed, value in packed.items()]
    change = stats.mean(differences)
    energy_bars("transformer_energy.svg", "Energy with dedicated Q4_K unpacking",
                "Dynamic energy per 256 weights · paired packed inputs · both circuits compute the same integer results",
                [list(packed.values()), list(assisted.values()), differences],
                [("Programmable", "Unpack with instructions"),
                 ("Transformer-assisted", "Includes hardware and operand selection"),
                 ("Energy saved", "Paired difference")],
                f"{change:.1f} pJ saved per block = {100*change/stats.mean(packed.values()):.1f}% of programmable dynamic energy.")


def cycles():
    p = SVG(1120, 480, "Why the baseline takes longer",
            "Instruction counts from the measured programs · one instruction per cycle · not GPU latency")
    phases = [("metadata", "Metadata", "#14b8a6"),
              ("accumulator_setup", "Setup", "#94a3b8"),
              ("codes", "Weight operands", AMBER),
              ("dot_products", "Dots + loads", BLUE),
              ("scale_correction", "Scale correction", "#8b5cf6")]
    for tick in range(0, 601, 100):
        x = 230 + tick*1.25
        p.line(f"{x},135 {x},300", color="#dbe3ee")
        p.text(x, 326, tick, 15, anchor="middle")
    for y, mode, label in [(160, "packed", "Packed Q4_K"), (250, "predecoded", "Predecoded")]:
        manifest = json.loads((RESULTS / f"{mode}_471/manifest.json").read_text())
        p.text(40, y+31, label, 20, INK, bold=True)
        x = 230
        for phase, _, color in phases:
            count = manifest["phases"][phase] / manifest["blocks"]
            width = count*1.25
            p.box(x, y, width, 48, color, color)
            if width > 26:
                p.text(x+width/2, y+30, int(count), 17, "white" if color in (BLUE, "#8b5cf6") else INK, "middle")
            x += width
        p.text(x+12, y+31, int(manifest["cycles"]/manifest["blocks"]), 20, INK, bold=True)
    p.text(605, 350, "cycles / block", 15, anchor="middle")
    for x, (_, label, color) in zip((40, 230, 380, 620, 850), phases):
        p.box(x, 365, 16, 16, color, color)
        p.text(x+25, 379, label, 16)
    p.text(40, 432, "Extra 144 cycles = 96 for weight operands + 48 for metadata. Integer arithmetic is unchanged.", 19, INK)
    p.save("baseline_cycles.svg")


if __name__ == "__main__":
    architecture()
    energy()
    cycles()
    if (COMPARISON / "samples.csv").is_file():
        savings()
    print(f"Updated SVG diagrams and graphs in {HERE}")
