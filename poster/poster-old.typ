// A3 portrait poster. Figures and numbers: python3 figures.py; build: typst compile poster.typ
#let n = json("numbers.json")
#let epfl = rgb("#ff0000")
#let ink = rgb("#1a1a1a")
#let soft = luma(110)
#let pct(x, d: 0) = str(calc.round(x * 100, digits: d)) + "%"
#let num(x, d: 1) = str(calc.round(x, digits: d))

#set page(width: 297mm, height: 420mm, margin: (x: 12mm, top: 9mm, bottom: 13mm))
#set text(font: "Helvetica Neue", size: 10pt, fill: ink)
#set par(justify: false, leading: 0.55em)
#set list(indent: 0pt, body-indent: 5pt, spacing: 0.55em, marker: text(fill: epfl, weight: "bold")[•])

#let panel(no, title, body) = block(width: 100%, breakable: false)[
  #text(size: 15pt, weight: "bold")[#text(fill: epfl)[#no] #h(3pt) #title]
  #v(-7pt)
  #line(length: 100%, stroke: 0.7pt + luma(190))
  #v(-2pt)
  #body
]
#let fig(name, w: 100%) = align(center, image("figures/" + name + ".svg", width: w))
#let keynum(big, small) = box(width: 100%, inset: (x: 6pt, y: 5pt), fill: luma(245), radius: 3pt)[
  #align(center)[#text(size: 19pt, weight: "bold", fill: epfl)[#big] \ #v(-3pt) #text(size: 8.5pt, fill: soft)[#small]]
]

// ***** header *****
#grid(columns: (40mm, 1fr), column-gutter: 7mm, align: horizon,
  image("epfl-logo.svg", width: 38mm),
  [
    #text(size: 27pt, weight: "bold")[Towards more energy efficient quantized LLM inference] \
    #v(-4pt)
    #text(size: 11pt)[*Mihai Indreias Filip Corlan* #h(6pt) #text(fill: soft)[EPFL · CS-471 Advanced Multiprocessor Architecture]]
  ],
)
#v(1mm)

// ***** 1 + 2 *****
#grid(columns: (1fr, 1fr), column-gutter: 9mm,
  panel("1", "Introduction")[
    Quantized LLM models are a popular way to run models on edge devices. We investigate what the ineficiencies that contribute to the energy use of the model. 

    We choose a representative model to study.
    LLM are growing, and 
    Each token reads all *#num(n.gb_per_token) GB* of weights of our target model, Qwen3.8-27B (UD-Q4_K_M).
    llama.cpp on an H100 decodes *#num(n.tokens_per_s, d: 0) tokens/s*: about 1.2 TB/s of weights, against
    2.2 TB/s when streaming uncompressed F16.

    - Decode is limited by memory bandwidth, so the metric is *energy*, not speed.
    - Matvecs run on CUDA cores (`dp4a`), not tensor cores, and decode every weight in software.
    #v(1mm)
    #fig("decode_time")
    #align(center, text(size: 8pt, fill: soft)[Nsight Systems, batch-1 decode (tg128), fusion disabled. Unlabeled: Q8_0 (5%), IQ4_NL (2%), \ other formats (1%), Q8_1 activation quantization (#pct(n.quantize_share / 100)), attention (2%).])
  ],
  panel("2", "The formats people actually run")[
    - *GGUF* is the weight format of llama.cpp, the engine behind most local-LLM tools #text(fill: epfl)[[cite]].
    - A model mixes formats *per tensor*. Only 16% of our model's bytes are Q4_K, despite its name.
    - Formats fall into *three groups* by the work needed to decode them:
      #text(fill: rgb("#4c72b0"), weight: "bold")[single scale] (Q8_0, Q4_0),
      #text(fill: rgb("#b5446e"), weight: "bold")[two-level scales + minimums] (Q4_K, Q5_K, Q6_K),
      #text(fill: rgb("#e8a33d"), weight: "bold")[lookup table] (IQ4_NL, IQ4_XS).
    - Their features (multi-level scales, offsets, non-uniform codes) are a superset of MX and NVFP4.
    #fig("composition")
  ],
)
#v(1mm)

// ***** 3 *****
#panel("3", "Compression does not translate into energy")[
  #grid(columns: (1fr, 64mm), column-gutter: 6mm, align: top,
    [#fig("energy")],
    [
      #text(size: 9pt, fill: soft)[The same random 4 × 17408 × 5120 matvec stored in each format; NVML board energy above idle,
      mean of 3 passes. Labels: reduction in bytes and in energy vs F16.]
      - Every compressed format costs *more per byte* than F16 (dashed).
      - Q4_0, Q4_K and IQ4_NL store the *same bytes*; Q4_K uses *#pct(n.q4k_over_q4_0)* more energy.
      - Two-level formats are *slower*; lookup formats run fast but *draw more power*.
      - Layout matters: Q4_1 streams faster than Q4_0 despite 11% more bytes (aligned blocks).
    ],
  )
]
#v(1mm)

// ***** 4-7: two independent columns *****
#grid(columns: (1fr, 1fr), column-gutter: 9mm,
  stack(spacing: 4mm,
  panel("4", "Instruction count explains the energy")[
    #fig("instructions")
    Thread-level instruction counts (NVBit) predict the energy per byte: about *#num(n.fit_intercept, d: 0) pJ per
    byte* to move data plus *#num(n.fit_slope) pJ per instruction*. For Q4_K, *#pct(n.q4k_instruction_share)* of the
    energy above idle goes into executing instructions.
  ],
  panel("6", "The loop body accounts for the measured gap")[
    #fig("gap")
    Pricing the extra loop instructions at #num(n.fit_slope) pJ and the extra bytes at #num(n.fit_intercept, d: 0) pJ predicts
    the measured board-energy gaps between formats within 5–20%.
    #v(1mm)
    #text(size: 8.5pt, fill: soft)[Cross-check: the same SASS loops replayed on a synthesized ASAP7 core cost a constant
    #num(n.asap7_pj_per_instruction.at(0))–#num(n.asap7_pj_per_instruction.at(1)) pJ per instruction.]
  ],
  ),
  stack(spacing: 4mm,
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
      #text(fill: epfl)[[1]] (tensor cores, power-of-two scales only).
    - *Outlook:* one scale-decode instruction would remove about a quarter of Q4_K's loop instructions
      (projected, not yet measured).
    #v(1mm)
    #block(fill: luma(245), inset: 6pt, radius: 3pt, width: 100%)[
      #text(size: 9pt)[*Limitations.* One matrix shape with random weights; board-level power (memory and compute
      not separated); time shares from unfused traces; savings are estimates, not energy per token.]
    ]
  ],
  ),
)

// ***** footer *****
#place(bottom, dy: 9mm, block(width: 100%)[
  #line(length: 100%, stroke: 0.5pt + luma(190))
  #v(-4pt)
  #text(size: 7.5pt, fill: soft)[
    [1] M. Gil et al., "Avant-Garde: Empowering GPUs with scaled numeric formats", ISCA 2025.
    [2] M. Horowitz, "Computing's energy problem", ISSCC 2014.
    [3] P. Patel et al., "Splitwise", ISCA 2024.
    llama.cpp a4d4f2fd · NVBit · Nsight Systems · NVML · Yosys · OpenROAD · ASAP7 · HardFloat.
    #h(1fr) github.com/g0g05arui/qwentization
  ]
])
