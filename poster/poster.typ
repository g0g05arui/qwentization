// A3 portrait poster, peace-of-posters template.
#let n = json("numbers.json")
#import "@preview/peace-of-posters:0.6.0" as pop

// ***** EPFL theme: red title bar, restrained numbered headings *****
#let epfl-red = rgb("#ff0000")
#let epfl-ink = rgb("#1a1a1a")
#let soft = luma(110)
#let epfl = (
  "body-box-args": (
    inset: (x: 0.9em, y: 0.8em),
    width: 100%,
    fill: white,
    stroke: 0.7pt + luma(190),
    radius: (bottom-left: 3pt, bottom-right: 3pt),
  ),
  "body-text-args": (:),
  "heading-box-args": (
    inset: (x: 0.9em, y: 0.55em),
    width: 100%,
    fill: luma(247),
    stroke: (left: 2.5pt + epfl-red, top: 0.7pt + luma(190), right: 0.7pt + luma(190)),
    radius: (top-left: 3pt, top-right: 3pt),
  ),
  "heading-text-args": (fill: epfl-ink, weight: "bold"),
  "title-box-args": (
    inset: (x: 1.4em, y: 1.2em),
    width: 100%,
    fill: epfl-red,
    stroke: none,
    radius: 4pt,
  ),
  "title-text-args": (fill: white),
)

// ***** layout: A3 portrait, sized down from the template defaults *****
#let gap = 2.6mm
#set page(width: 297mm, height: 420mm, margin: (x: 11mm, top: 9mm, bottom: 11mm))
#pop.set-poster-layout(pop.layout-a3 + ("paper": "a3"))
#pop.set-theme(epfl)
#pop.update-poster-layout(spacing: gap, body-size: 9.5pt, heading-size: 14pt, title-size: 28pt,
  authors-size: 13pt, institutes-size: 11pt)
#set text(font: "Helvetica Neue", size: 9.5pt, fill: epfl-ink)
#set par(leading: 0.5em)
#set list(indent: 0pt, body-indent: 5pt, spacing: 0.45em, marker: text(fill: epfl-red, weight: "bold")[•])
#set block(spacing: gap)

// ***** helpers *****
#let panel(no, title, ..args, body) = pop.column-box(
  heading: [#text(fill: epfl-red)[#no] #h(4pt) #title], ..args.named())[#body]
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
  [#text(weight: "bold")[Smaller Weights, Costlier Bytes: Measuring Energy in Quantized LLM Inference]],
  authors: [Mihai Indreias, Filip Teodor Corlan],
  logo: image("epfl-logo-white.svg", width: 48mm),
  text-relative-width: 72%,
)
#v(gap)

// ***** panels 1 and 2 *****
#grid(columns: (1fr, 1fr), column-gutter: gap, align: top,
  panel("1", "Introduction")[
    - Weight quantization reduces memory traffic but adds instructions to unpack and dequantize weights. We measure the energy cost of that work.
    - We profile batch-1 decoding of Qwen3.8-27B (UD-Q4_K_M) in llama.cpp on an NVIDIA H100. At batch 1, decode is limited by memory bandwidth.
    - Quantized matrix–vector products (matvecs) account for #num(n.matvec_share, d: 0)% of GPU kernel time in the unfused trace.

    #fig("decode_time")
  ],
  panel("2", "The formats people actually run")[
    - GGUF lets llama.cpp use a different quantization format for each tensor. The chart compares each format’s share of weight traffic with its share of matvec time in our model.
    - The formats differ in how they reconstruct weights: #text(fill: rgb("#4c72b0"))[single scale] (Q8_0, Q4_0), #text(fill: rgb("#b5446e"))[two-level scales plus offsets] (Q4_K, Q5_K, Q6_K), or a #text(fill: rgb("#9a5f00"))[lookup table] (IQ4_NL, IQ4_XS).
    #fig("composition")
  ],
)
#v(gap)

// ***** panel 3, full width *****
#panel("3", "Compression does not translate into energy")[
  #grid(columns: (1fr, 64mm), column-gutter: 5mm, align: top,
    [
      #fig("energy")
      #align(center, text(size: 8pt, fill: soft)[Labels: bytes per weight (top) and energy per weight (bottom), as reduction factors vs. F16.])
    ],
    [
      - Every compressed format we tested uses more energy per byte than uncompressed 16-bit weights (F16, dashed line).
      - Q4_0, Q4_K and IQ4_NL have the same bytes per weight, but Q4_K uses #pct(n.q4k_over_q4_0) more energy per weight than Q4_0.
      - In these tests, two-level formats run more slowly; lookup formats run fast but draw more power.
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
      The linear fit (dashed) gives a baseline of #num(n.fit_intercept, d: 0) pJ/byte and an incremental cost of #num(n.fit_slope) pJ/instruction. The instruction term accounts for about #pct(n.q4k_instruction_share) of Q4_K’s measured energy above idle.
    ],
    panel("6", "The GPU’s inner loop explains most of the gap")[
      #fig("gap")
      Each row compares the extra energy per weight of the first format relative to the second. The inner-loop model from Section 4 predicts the measured H100 gaps with 5–20% relative error.
    ],
  ),
  grid(rows: (auto, auto), row-gutter: gap,
    panel("5", "Each group has one dominant cost")[
      #fig("cost")
      - Left: We disabled one dequantization step at a time in diagnostic kernels. The biggest savings come from skipping scale and offset decoding for Q4_K, and table lookup for IQ4_XS.
      - Right: #pct(n.q4k_metadata_share) of Q4_K’s loop instructions handle scales and offsets. Each thread decodes the packed 6-bit fields again.
    ],
    panel("7", "What it means")[
      - Holding the model’s weight traffic fixed, estimated matvec energy drops by #pct(n.model_saving_f16) at F16’s energy per byte or #pct(n.model_saving_q4_0) at Q4_0’s energy per byte.
      - Hardware could reduce dequantization work across formats by unpacking scales and offsets once for reuse, or by accelerating table lookups. Avant-Garde #text(fill: epfl-red)[[1]] supports only power-of-two scales on tensor cores.
      - For Q4_K, we estimate that a dedicated instruction to unpack the 6-bit scales and offsets could eliminate about a quarter of its inner-loop instructions. We have not tested this estimate.
    ],
    pop.column-box(heading: [References])[
      #set text(size: 8pt)
      #grid(
        columns: (1fr, 1fr), column-gutter: 3mm, row-gutter: 3pt, align: top,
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
