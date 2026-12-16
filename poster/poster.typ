// A0 portrait poster, peace-of-posters template (scaled from A3 by s).
#let n = json("numbers.json")
#import "@preview/peace-of-posters:0.6.0" as pop
#let s = 841 / 297 // A3 -> A0 scale factor

// ***** EPFL theme: red title bar, restrained numbered headings *****
#let epfl-red = rgb("#ff0000")
#let epfl-ink = rgb("#1a1a1a")
#let soft = luma(110)
#let epfl = (
  "body-box-args": (
    inset: (x: 0.9em, y: 0.8em),
    width: 100%,
    fill: white,
    stroke: 0.7pt * s + luma(190),
    radius: (bottom-left: 3pt * s, bottom-right: 3pt * s),
  ),
  "body-text-args": (:),
  "heading-box-args": (
    inset: (x: 0.9em, y: 0.55em),
    width: 100%,
    fill: luma(247),
    stroke: (left: 2.5pt * s + epfl-red, top: 0.7pt * s + luma(190), right: 0.7pt * s + luma(190)),
    radius: (top-left: 3pt * s, top-right: 3pt * s),
  ),
  "heading-text-args": (fill: epfl-ink, weight: "bold"),
  "title-box-args": (
    inset: (x: 1.4em, y: 1.2em),
    width: 100%,
    fill: epfl-red,
    stroke: none,
    radius: 4pt * s,
  ),
  "title-text-args": (fill: white),
)

// ***** layout: A0 portrait *****
#let gap = 2.6mm * s
#set page(width: 841mm, height: 1189mm, margin: (x: 11mm * s, top: 9mm * s, bottom: 11mm * s))
#pop.set-poster-layout(pop.layout-a0 + ("paper": "a0"))
#pop.set-theme(epfl)
#pop.update-poster-layout(spacing: gap, body-size: 11pt * s, heading-size: 15pt * s, title-size: 28pt * s,
  authors-size: 14pt * s, institutes-size: 11pt * s)
#set text(font: "Helvetica Neue", size: 11pt * s, fill: epfl-ink)
#set par(leading: 0.5em)
#set list(indent: 0pt, body-indent: 5pt * s, spacing: 0.45em, marker: text(fill: epfl-red, weight: "bold")[•])
#set block(spacing: gap)

// ***** helpers *****
#let panel(no, title, ..args, body) = pop.column-box(
  heading: [#text(fill: epfl-red)[#no] #h(4pt * s) #title], ..args.named())[#body]
#let fig(name, w: 100%) = align(center, image("figures/" + name + ".svg", width: w))
#let pct(x, d: 0) = str(calc.round(x * 100, digits: d)) + "%"
#let num(x, d: 1) = str(calc.round(x, digits: d))
#let ref(no, body) = grid(
  columns: (1.5em, 1fr), align: top,
  text(weight: "bold", fill: soft)[[#no]],
  par(leading: 0.35em, body),
)

// ***** title *****
#pop.title-box(
  [#text(weight: "bold")[Quantifying Energy Inefficiencies in Local LLM Inference]],
  authors: [Mihai Indreias, Filip Teodor Corlan],
  logo: image("epfl-logo-white.svg", width: 48mm * s),
  text-relative-width: 72%,
)
#v(gap)

// ***** panels 1 and 2 *****
#grid(columns: (1fr, 1fr), column-gutter: gap, align: top,
  panel("1", "Introduction")[
    - Quantization makes it easier to run large language models on edge devices. We investigate how much energy the GPU spends unpacking quantized weights.
    - We use Qwen3.8-27B (UD-Q4_K_M) as a representative open model.
    - Local inference typically uses small batches. At batch size 1, decoding is limited by memory bandwidth.
    - Matrix–vector products (matvecs) dominate decoding: they account for #num(n.matvec_share, d: 0)% of GPU kernel time in our unfused H100 profile.

    #fig("decode_time")
  ],
  panel("2", "The formats people actually run")[
    - llama.cpp, a popular tool for running LLMs locally, uses GGUF to store model weights.
    - Each tensor can use a different quantization format, so hardware must support a mix of formats.
    - The formats fall into three groups: #text(fill: rgb("#4c72b0"))[single scale] (Q8_0, Q4_0), #text(fill: rgb("#b5446e"))[two-level scales plus offsets] (Q4_K, Q5_K, Q6_K), and #text(fill: rgb("#9a5f00"))[lookup table] (IQ4_NL, IQ4_XS).
    - In addition to block scaling, as used by MX and NVFP4, these formats use offsets and non-uniform codes.
    #fig("composition")
  ],
)
#v(gap)

// ***** panel 3, full width *****
#panel("3", "Compression does not translate into energy")[
  #grid(columns: (1fr, 64mm * s), column-gutter: 5mm * s, align: top,
    [
      #fig("energy")
      #align(center, text(size: 9.5pt * s, fill: soft)[])
    ],
    [
      - Every compressed format we tested costs more energy per byte than F16.
      - Q4_0, Q4_K and IQ4_NL use the same number of bytes per weight, but Q4_K uses #pct(n.q4k_over_q4_0) more energy per weight than Q4_0.
      - Two-level formats run more slowly in our tests. Lookup formats run fast but draw more power.
    ],
  )
]

// ***** panels 4-7: two independent columns *****
#v(gap)
#grid(columns: (1fr, 1fr), column-gutter: gap, align: top,
  grid(rows: (auto, auto), row-gutter: gap,
    panel("4", "More GPU instructions, more energy")[
      #fig("instructions")
      We used NVBit to count dynamic GPU instructions per byte of weights. Across nine formats, higher instruction counts per byte correlate with higher H100 board energy per byte ($r = #num(n.fit_r, d: 2)$).
      The linear fit gives a baseline of #num(n.fit_intercept, d: 0) pJ/byte and an incremental cost of #num(n.fit_slope) pJ/instruction. The instruction term accounts for about #pct(n.q4k_instruction_share) of Q4_K’s measured energy above idle.
    ],
    panel("6", "Instruction counts and bytes read predict energy differences")[
      #fig("gap")
      Each row shows how much more energy per weight the first format uses than the second. The inner-loop model from Section 4 predicts the measured H100 gaps with 5–20% relative error.
    ],
  ),
  grid(rows: (auto, auto), row-gutter: gap,
    panel("5", "Each group has one dominant cost")[
      #fig("cost")
      - Left: We disabled one dequantization step at a time in diagnostic kernels. The biggest savings come from skipping scale and offset decoding for Q4_K and skipping the table lookup for IQ4_XS.
      - Right: #pct(n.q4k_metadata_share) of Q4_K’s loop instructions handle scales and offsets. Each thread decodes the packed 6-bit fields again.
    ],
    panel("7", "What it means")[
      - With the model’s weight traffic held fixed, estimated matvec energy drops by #pct(n.model_saving_f16) at F16’s energy per byte or by #pct(n.model_saving_q4_0) at Q4_0’s energy per byte.
      - Hardware could reduce dequantization work across formats by unpacking scales and offsets once for reuse or by accelerating table lookups. Avant-Garde #text(fill: epfl-red)[[1]] supports only power-of-two scales on tensor cores, but llama.cpp runs the quantized matvecs for batch-1 decoding on CUDA cores, not tensor cores.
      - We estimate that a dedicated instruction to unpack the scales and offsets of low-bit-width formats could eliminate about a quarter of the inner-loop instructions and thereby reduce energy use. This remains an open question because we have not measured it.
    ],
    pop.column-box(heading: [References])[
      #set text(size: 9pt * s)
      #grid(
        columns: (1fr, 1fr), column-gutter: 3mm * s, row-gutter: 3pt * s, align: top,
        ref(1)[M. Gil et al., “Avant-Garde: Empowering GPUs with scaled numeric formats,” ISCA 2025.],
        ref(4)[H. Guo et al., “FLUTE,” EMNLP Findings 2024.],
        ref(2)[M. Horowitz, “Computing's energy problem,” ISSCC 2014.],
        ref(5)[Z. Mo et al., “LUT Tensor Core,” ISCA 2025.],
        ref(3)[P. Patel et al., “Splitwise,” ISCA 2024.],
        ref(6)[G. I. Meijer et al., “MX-like Tensor Core on an NPU,” arXiv 2026.],
      )
    ],
  ),
)
