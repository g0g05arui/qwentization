#!/usr/bin/env python3
"""Build poster graphics from the saved ASAP7 comparison and a shared-FP model."""
import json

from draw import BLUE, COMPARISON, INK, MUTED, SVG

GRAY, PURPLE, PAPER = "#8795a9", "#6941b0", "#ffffff"


def card(p, x, y, w, h, title, *lines, fill=PAPER):
    p.box(x, y, w, h, fill)
    p.text(x + 20, y + 34, title, 21, INK, bold=True)
    for i, line in enumerate(lines):
        p.text(x + 20, y + 63 + 25*i, line, 17)


def architecture():
    p = SVG(1280, 805, "Q4_K transformer-assisted datapath",
            "The dedicated front end unpacks operands; the existing integer core still computes the dot products.")
    card(p, 40, 110, 550, 112, "Packed Q4_K weights",
         "Four packed bytes + 12 B metadata + sub-block index",
         "Two global FP16 scales bypass the unpacker.")
    card(p, 620, 110, 620, 112, "Quantized activations",
         "Four signed INT8 values on the shared 32-bit input bus",
         "One FP16 activation scale per 32 values bypasses the INT8 path.")

    p.box(40, 276, 1200, 272, "#edf4ff", "#90b5f4")
    p.text(1216, 312, "MEASURED · ASAP7 INTEGER DATAPATH", 18, BLUE, "end", True)
    p.line("225,222 225,334", arrow=True)
    p.line("1030,222 1030,248 614,248 614,334", arrow=True)
    card(p, 64, 342, 328, 140, "Q4_K transformer",
         "Select four nibbles; unpack", "6-bit scale and minimum;",
         "register the decoded word.")
    card(p, 458, 342, 312, 140, "Operand multiplexer",
         "Choose decoded data or", "the original immediate", "on the input bus.")
    card(p, 836, 342, 380, 140, "Shared integer core",
         "4-lane dot product + register file", "Aⱼ = sⱼ · Σ(qᵢ xᵢ)", "Bⱼ = mⱼ · Σxᵢ")
    p.line("392,412 449,412", arrow=True)
    p.line("770,412 827,412", arrow=True)
    p.text(64, 521, "448 cycles per 256 weights · emits one (Aⱼ, Bⱼ) pair per 32-weight sub-block", 20, INK, bold=True)

    p.box(40, 608, 1200, 155, "#f5f0ff", "#af94da", dashed=True)
    p.text(64, 642, "PROPOSED · SHARED FLOATING-POINT EPILOGUE", 18, PURPLE, bold=True)
    p.line("1030,548 1030,575 714,575 714,648", arrow=True, dashed=True)
    p.text(780, 567, "Aⱼ, Bⱼ", 17, INK)
    card(p, 64, 656, 318, 90, "Widen FP16 scales",
         "d, dₘᵢₙ per block; dₓ,ⱼ per sub-block")
    card(p, 414, 656, 390, 90, "Convert INT32 and accumulate",
         "Sₐ = Σ dₓ,ⱼ Aⱼ ;  Sᵦ = Σ dₓ,ⱼ Bⱼ")
    card(p, 836, 656, 380, 90, "Emit FP32 block result",
         "y = d · Sₐ − dₘᵢₙ · Sᵦ")
    p.line("382,702 406,702", arrow=True, dashed=True)
    p.line("804,702 828,702", arrow=True, dashed=True)
    p.text(40, 788, "The FP stage is a proposal. Its power, area and timing are not included in the results.", 17, INK)
    p.save("poster_architecture.svg")


def measured(baseline, assisted):
    p = SVG(1200, 515, "Dedicated unpacking saves energy by finishing sooner",
            "Same integer result per 256 weights · ASAP7 RVT typical, 0.7 V, 500 MHz")
    panels = [("Dynamic energy", "dynamic_pj_per_block", "pJ / block", 1),
              ("Execution time", "cycles_per_block", "cycles / block", 0),
              ("Cell area", "cell_area_um2", "µm²", 1)]
    p.box(40, 114, 18, 18, GRAY, GRAY)
    p.text(69, 130, "Programmable", 19, INK)
    p.box(250, 114, 18, 18, BLUE, BLUE)
    p.text(279, 130, "Transformer-assisted", 19, INK)
    for i, (title, key, unit, decimals) in enumerate(panels):
        x = 40 + i*380
        before, after = baseline[key], assisted[key]
        p.box(x, 155, 360, 266, PAPER)
        p.text(x+24, 192, title, 24, INK, bold=True)
        p.text(x+24, 219, unit, 17)
        for value, y, color in [(before, 242, GRAY), (after, 300, BLUE)]:
            p.box(x+24, y, 215*value/max(before, after), 35, color, color)
            p.text(x+252, y+26, f"{value:.{decimals}f}", 24, INK, bold=True)
        p.text(x+24, 388, f"{100*(after/before-1):+.1f}%", 32, BLUE, bold=True)
    p.text(40, 464, "Pre-layout results · 48 paired synthetic blocks per design · all bars start at zero.", 19, INK)
    p.text(40, 490, "Scope: integer core + unpacking. Floating point, memory and instruction sequencing are excluded.", 17)
    p.save("poster_measured.svg")


def sensitivity(baseline, assisted):
    p = SVG(1200, 545, "How much does shared floating point change the result?",
            "Sensitivity analysis · both datapaths pay the same added cost · horizontal axes are scenarios, not measurements")
    c0, c1 = (row["cycles_per_block"] for row in (baseline, assisted))
    e0, e1 = (row["dynamic_pj_per_block"] for row in (baseline, assisted))
    panels = [
        ("Latency speedup", "Extra serial FP cycles / block", BLUE, 1.0, 1.35,
         (1.00, 1.10, 1.20, 1.30), lambda fp: (c0 + fp) / (c1 + fp), ".2f", "×"),
        ("Dynamic energy saved", "Extra FP energy (pJ / block)", PURPLE, 0, 20,
         (0, 5, 10, 15, 20), lambda fp: 100*(e0 - e1)/(e0 + fp), ".1f", "%"),
    ]
    scale_x = 420/400
    for i, (title, unit, color, lo, hi, ticks, fn, fmt, suffix) in enumerate(panels):
        left = 40 + 570*i
        x0, y0 = left + 76, 370
        p.box(left, 116, 550, 344, PAPER)
        p.text(left+24, 154, title, 24, INK, bold=True)
        for tick in ticks:
            y = y0 - 180*(tick-lo)/(hi-lo)
            p.line(f"{x0},{y} {x0+420},{y}", color="#dbe3ee")
            p.text(x0-12, y+6, f"{tick:{fmt}}{suffix}", 16, anchor="end")
        for fp in range(0, 401, 100):
            p.text(x0+fp*scale_x, 396, fp, 16, anchor="middle")
        p.text(x0+210, 432, unit, 18, INK, "middle")
        points = [(x0+fp*scale_x, y0-180*(fn(fp)-lo)/(hi-lo)) for fp in range(0, 401, 4)]
        p.line(" ".join(f"{x:.1f},{y:.1f}" for x, y in points), color=color, width=3)
        for fp, description in [(0, "integer only"), (100, "example")]:
            x, y = points[fp//4]
            p.parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
            p.text(x+10, y-10, f"{fn(fp):{fmt}}{suffix} · {description}", 16, INK, bold=True)
    p.text(40, 506, "Left adds only unhidden cycles. Right adds dynamic energy even when the FP stage overlaps the integer work.", 18, INK)
    p.save("poster_fp_sensitivity.svg")


if __name__ == "__main__":
    summary = json.loads((COMPARISON / "summary.json").read_text())
    architecture()
    measured(summary["packed"], summary["assisted"])
    sensitivity(summary["packed"], summary["assisted"])
