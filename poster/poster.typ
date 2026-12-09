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
    - Quantized LLM models are a popular way to run models on edge devices
    - LM are power hungry: We investigate the inefficiencies from unpacking weights.
    - We pick Qwen3.8-27B as a representative open model

    - Running locally -> small batch size -> decode is limited by memory bandwidth -> we focus on energy 
    - Weight matrix–vector products account for #num(n.matvec_share, d: 0)% of decode GPU kernel time.

    #fig("decode_time")
  ],
  panel("2", "The formats people actually run")[
    - GGUF is the weight format of llama.cpp, the engine behind most local-LLM tools
    - in the GGUF format each tensor can have a different quantization -> hardware must be flexible
    - there are three types of formats:
      #text(fill: rgb("#4c72b0"), weight: "bold")[single scale] (Q8_0, Q4_0),
      #text(fill: rgb("#b5446e"), weight: "bold")[two-level scales + minimums] (Q4_K, Q5_K, Q6_K),
      #text(fill: rgb("#e8a33d"), weight: "bold")[lookup table] (IQ4_NL, IQ4_XS).
    - Their features (multi-level scales, offsets, non-uniform codes) are a superset of MX and NVFP4.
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
      - Every compressed format costs more energy per byte than F16.
      - Even though Q4_0, Q4_K and IQ4_NL store the same bytes, Q4_K uses #pct(n.q4k_over_q4_0) more energy because it is more complex.
      - Two-level formats are slower; lookup formats run fast but draw more power.
      - *Complex formats use more power!*
    ],
  )
]

// ***** panels 4-7: two independent columns *****
#v(gap)
#grid(columns: (1fr, 1fr), column-gutter: gap, align: top,
  grid(rows: (auto, auto), row-gutter: gap,
    panel("4", "Instruction count explains the energy")[
      #fig("instructions")
      Thread-level instruction counts (NVBit) predict the energy per byte: about *#num(n.fit_intercept, d: 0) pJ per
      byte* to move data plus *#num(n.fit_slope) pJ per instruction*. For Q4_K, *#pct(n.q4k_instruction_share)* of the
      energy above idle goes into executing instructions.
    ],
    panel("6", "The loop body accounts for the measured gap")[
      #fig("gap")
      Pricing the extra loop instructions at #num(n.fit_slope) pJ and the extra bytes at #num(n.fit_intercept, d: 0) pJ
      predicts the measured board-energy gaps within 5–20%: the loop body, which is what a decoder would touch,
      accounts for most of the format penalty.
      #v(1mm)
      #text(size: 8.5pt, fill: soft)[Cross-check: the same SASS loops replayed on a synthesized ASAP7 core cost a constant
      #num(n.asap7_pj_per_instruction.at(0))–#num(n.asap7_pj_per_instruction.at(1)) pJ per instruction.]
    ],
  ),
  grid(rows: (auto, auto), row-gutter: gap,
    panel("5", "Each group has one dominant cost")[
      #fig("cost")
      - *Left:* one decoding step switched off in a diagnostic kernel. Q4_0's decoding is nearly free; Q4_K's
        overhead is its *scales and minimums*; IQ4_XS's is its *table lookup*.
      - *Right:* in llama.cpp's H100 code, *#pct(n.q4k_metadata_share)* of Q4_K's loop instructions handle scales and
        minimums: every thread re-decodes packed 6-bit fields.
    ],
    panel("7", "What it means")[
      - *For our model:* weighting each format by its bytes, matvec energy would drop
        *#pct(n.model_saving_f16)* if every format cost F16's energy per byte (upper bound), and
        *#pct(n.model_saving_q4_0)* if each cost as little as Q4_0.
      - *For hardware:* the cost is in *decoding scales and lookups*, not in unpacking bits. Support should decode
        metadata once, close to the data, and handle offsets and lookup tables, unlike Avant-Garde
        #text(fill: epfl-red)[[1]] (tensor cores, power-of-two scales only).
      - *Outlook:* one scale-decode instruction would remove about a quarter of Q4_K's loop instructions
        (projected, not yet measured).
      #v(1mm)
      #block(fill: luma(245), inset: 6pt, radius: 3pt, width: 100%)[
        #text(size: 9pt)[*Limitations.* One matrix shape with random weights; board-level power (memory and
        compute not separated); time shares from unfused traces; savings are estimates, not energy per token.]
      ]
    ],
  ),
)

// ***** references *****
#v(gap)
#pop.column-box(heading: [References])[
  #set text(size: 8pt)
  #grid(
    columns: (1fr,) * 3, column-gutter: 5mm, row-gutter: 4pt, align: top,
    ref(1)[M. Gil et al., “Avant-Garde: Empowering GPUs with scaled numeric formats,” ISCA 2025.],
    ref(3)[P. Patel et al., “Splitwise,” ISCA 2024.],
    ref(5)[Z. Mo et al., “LUT Tensor Core,” ISCA 2025.],
    ref(2)[M. Horowitz, “Computing's energy problem,” ISSCC 2014.],
    ref(4)[H. Guo et al., “FLUTE,” EMNLP Findings 2024.],
    ref(6)[G. I. Meijer et al., “MX-like Tensor Core on an NPU,” arXiv 2026.],
  )
]
