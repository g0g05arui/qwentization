#set document(title: "Smaller Weights, Costlier Bytes: The Energy Cost of Quantized LLM Decoding", author: ("Mihai Indreias", "Filip Teodor Corlan"))
#set page(paper: "us-letter", margin: (x: 0.67in, y: 0.68in), numbering: "1", columns: 2)
#set columns(gutter: 0.24in)
#set text(font: ("Times New Roman", "Libertinus Serif"), size: 10pt, lang: "en")
#set par(justify: true, leading: 0.48em, spacing: 0.41em, first-line-indent: 1em)
#set heading(numbering: "I.A.")
#show math.equation: it => math.upright(it)
#show heading.where(level: 1): it => block(above: 10pt, below: 5pt, sticky: true, width: 100%)[#set text(size: 11pt, hyphenate: false)
  #align(center)[#smallcaps[#counter(heading).display("I.") #it.body]]]
#show heading.where(level: 2): it => block(above: 7pt, below: 4pt, sticky: true)[#set text(size: 10pt, weight: "regular")
  #emph[#context numbering("A.", counter(heading).get().last()) #it.body]]
#set figure(gap: 5pt)
#show figure.caption: set text(size: 9pt)
#show figure.caption: set par(leading: 0.38em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure: set block(above: 10pt, below: 10pt)
#set table(stroke: none, inset: (x: 2pt, y: 2.3pt))
#show table: set text(size: 8.8pt)
#let line = table.hline(stroke: 0.55pt)
#let thin = table.hline(stroke: 0.3pt)
#let plot(name) = image("../poster/figures/" + name + ".svg", width: 100%)
#place(top + center, scope: "parent", float: true, clearance: 14pt)[
  #align(center)[
    #text(size: 17pt, weight: "bold")[Smaller Weights, Costlier Bytes:\
    The Energy Cost of Quantized LLM Decoding]
    #v(4pt)
    #text(size: 12pt)[Mihai Indreias #h(2em) Filip Teodor Corlan]\
    EPFL, Lausanne, Switzerland #h(1em) · #h(1em) CS471 Final Report
  ]
]

*Abstract—* Q4_0 and Q4_K both store 256 weights in 144 bytes, yet Q4_K consumes 21% more board energy above idle in a controlled matrix–vector benchmark on an NVIDIA H100. We investigate this gap in the context of a mixed-format 27B-parameter Qwen model. Quantized matrix–vector products occupy 84% of GPU kernel time during unfused, single-sequence decoding. All eight compressed formats save energy per weight relative to F16, but none saves as much as its compression ratio suggests. At equal storage, Q4_K runs longer than Q4_0, while IQ4_NL finishes sooner but draws more power. Across nine representations, executed instructions per stored byte correlate with active board energy per byte ($r = 0.98$). Diagnostic CUDA kernels and instruction traces identify two major costs: repeated reconstruction of scales and offsets in Q4_K and nonlinear lookup in IQ4_XS. Applying Q4_0’s measured energy per byte to the checkpoint’s existing weight traffic reduces estimated matrix–vector energy by 14%. Q5_K and IQ4_XS account for 71% of that reduction.

= Introduction

During autoregressive decoding, each generated token determines the input to the next step. With one active sequence, a dense projection reads a matrix to multiply it by a single vector. Compressing the weights reduces the bytes read per token while preserving the number of multiply-adds.

The difficulty is that a storage format is also a program for reconstructing operands. Four bits can represent a centered integer, a coefficient with a local scale and offset, or an index into a table. The GPU must interpret those bits on every pass. A fused kernel can avoid writing expanded weights to memory, yet still spend instructions and register accesses on every group. Measuring only tokens per second misses work that overlaps memory stalls.

We ask: how much energy does compression save relative to the bytes it eliminates, and which reconstruction steps explain the difference? The distinction affects format selection. In our measurements, the smallest representation by byte count ranks third in energy efficiency per weight.

We make three contributions. First, we trace a real decode workload to select representative formats, then compare them at fixed matrix dimensions, including three formats with identical storage costs. Second, we connect whole-board measurements to dynamic instruction counts, compiled inner loops and targeted removal of reconstruction steps. Third, we combine the per-format measurements with the checkpoint’s tensor mix to identify which formats contribute most to the gap between compression and energy savings.

= Motivation and problem definition

== Why the project changed direction

Our proposal asked whether the operand transformations and tensor-core extensions of Avant-Garde \[1\] would speed up mixed-format GGUF inference. We planned to validate a Hopper simulation and compare kernel cycles over several batch sizes. The first profiles confirmed the importance of linear layers but changed our choice of execution unit and metric.

During prefill, many prompt positions reuse the same weights. During batch-one decode, two useful arithmetic operations per weight give approximately $2 / b$ operations per stored byte for $b$ bytes per weight, ignoring activations and outputs. For Q4_K this is only 3.56 operations/byte. The model streams about 15.49 GB of weight data per step, far more than fits in cache. Faster multiply-adds alone cannot reduce that traffic. Moreover, the observed decode kernels use packed integer dot products on general-purpose execution lanes. A tensor-core modification would miss that path without a change in dispatch and dataflow.

This difference in weight reuse motivates separate treatment of the two phases \[2\]. At low arithmetic intensity, the cost of preparing operands appears in two ways: lower effective bandwidth or higher power at nearly unchanged throughput. Energy captures both because it integrates power over time. We therefore made energy per weight our primary metric, narrowed the study to sustained single-sequence decode and used prefill as a contrast.

== Why measure a local workload on an H100?

Local inference on edge devices motivates both the workload and the metric. A single user generates one sequence at a time, with no unrelated requests to batch together. Limited memory capacity favors compressed checkpoints, while battery and thermal budgets make the energy required to process those weights important. A 27B model puts sustained pressure on memory even at four bits per weight.

We chose the H100 on EPFL’s Kuma cluster to isolate the cost of the representation. The full checkpoint fits on one GPU, eliminating host offload and transfers between GPUs. The H100 runs the same inference library across all nine formats, exposes a cumulative board-energy counter and supports tracing of compiled instructions. Its high memory bandwidth makes operand preparation especially visible: the faster memory delivers packed bytes, the more weights the processor must reconstruct per second to keep pace.

The distinction between workload and platform matters because the energy cost of moving data relative to arithmetic depends on the memory hierarchy \[3\]. An edge processor with shared LPDDR and an H100 with HBM face the same packed fields but different balances of bandwidth and instruction throughput. Holding the platform fixed lets us compare formats under one memory hierarchy while preserving the single-user access pattern that motivated the study.

= Design space and related work

== Where to expand weights

Expanding once before inference amortizes conversion across tokens but gives up much of the traffic advantage. Expanding into a temporary array on every step adds a write and a read. The llama.cpp kernels we study fuse reconstruction into the consuming operation. This avoids the round trip but makes reconstruction invisible as a separate kernel in a timeline.

Avant-Garde supports multi-level representations with power-of-two scaling \[1\]. Folding local scales into elements can simplify the downstream arithmetic interface, but can widen intermediate values. GGUF also uses arbitrary floating-point block factors, integer group factors, affine corrections and nonlinear mappings \[4\]. The Q4_K kernel in llama.cpp retains small integer codes through the dot product and applies shared factors to partial sums. Its instruction mix therefore depends on how the group factors are encoded.

== Which formats require different operations?

GGUF records a type for each tensor. We group formats by the work they require, using F16 as a reference and simple encodings as controls. These groups overlap: IQ4_XS has both hierarchical scaling and lookup.

#figure(table(
  columns: (1fr, auto, 2.3fr), align: (left, right, left),
  line, [*Format*], [*B / weights*], [*Operand preparation*], thin,
  [Q8_0], [34 / 32], [Signed byte, one scale],
  [Q4_0], [18 / 32], [Nibble minus eight, one scale],
  [Q4_1], [20 / 32], [Nibble, scale and offset], thin,
  [Q4_K], [144 / 256], [Six-bit scales and minima],
  [Q5_K], [176 / 256], [Same metadata, fifth bit plane],
  [Q6_K], [210 / 256], [Split codes, signed group scales], thin,
  [IQ4_NL], [18 / 32], [16-entry table, one scale],
  [IQ4_XS], [136 / 256], [Table and split group scales], line,
), caption: [Native GGUF blocks. Byte counts include metadata. F16 stores two bytes per weight.]) <layouts>

Three encodings in @layouts have identical payload sizes. Eight Q4_0 blocks store 128 bytes of codes and 16 bytes of scales. Q4_K devotes the same 16 bytes to two FP16 factors and twelve bytes containing eight pairs of six-bit fields. IQ4_NL has the footprint of Q4_0 but replaces the subtraction with a nonlinear mapping. This comparison holds stored size constant while varying the access pattern and reconstruction arithmetic.

FLUTE \[5\] optimizes lookup-based multiplication in software, while LUT Tensor Core \[6\] explores dedicated support. These alternatives matter here because a scale-only mechanism cannot replace a nonlinear mapping. We examine how both operations affect the cost of a matrix–vector product (matvec).

== A running example: Q4_K

Let $q_i$ be an unsigned nibble, $s_j$ and $m_j$ the scale and minimum codes of a 32-weight group, and $d$ and $d_"min"$ the block factors. For integer activation $a_i$ with group scale $x_j$, the group’s contribution is
$ y_j = x_j (d s_j sum_(i in j) q_i a_i - d_"min" m_j sum_(i in j) a_i). $
Applying the scale after the integer reduction permits one scale application per group instead of 32 per-element applications. The offset still requires an activation sum or its precomputed equivalent. In the compiled Q4_K kernel, multiple threads working on parts of a group each recover its scale and minimum.

= Questions, hypotheses and tests

Workload question. Do linear layers account for more than the proposal’s 30% threshold of GPU time? We sum kernel times separately for prefill and decode. This determines whether matvec optimization is worth pursuing.

H1: Stored size alone underpredicts the cost of complex formats. We compare active energy per weight for three encodings with identical storage requirements. Using Q4_0 as the simple four-bit reference, we measure the energy premium for Q4_K and IQ4_NL.

H2: Reconstruction costs differ by format family. If the main cost is extracting four-bit codes, removing scales or table lookup while retaining extraction should have little effect. We test this prediction in diagnostic kernels and inspect the corresponding instructions in the compiled library.

H3: Reducing reconstruction work saves more than 10% of energy per generated token. We test the feasibility of this target by holding the checkpoint’s packed traffic fixed, substituting measured reference rates, and solving for the share of token energy that matvecs must consume to reach 10%.

= Experimental methodology

== From a checkpoint to an operation

We began with a Qwen3.8-27B Q4_0 checkpoint. An initial unprofiled run reached 84.43 tokens/s in decode. Profiling revealed that even this checkpoint dispatched kernels for several weight types. We switched to the mixed UD-Q4_K_M checkpoint to characterize that diversity, then isolated individual formats in a fixed-shape benchmark.

We ran llama.cpp’s `llama-bench` (build `a4d4f2fd4`) with GPU offload, a 512-token prefill and a separate 128-token generation test, warmup and three repetitions. We disabled surrounding CUDA operator fusion to expose kernel boundaries in Nsight Systems. Weight reconstruction remains inside each matvec. We aggregate cumulative kernel durations, including captured warmup. This denominator excludes host gaps; fusion can change both launch counts and runtime.

We calculate logical weight traffic from streamed tensor dimensions and native block sizes. The resulting 15.49 GB per token counts packed weight codes and metadata. We group those bytes by GGUF tensor type to obtain each format’s traffic share.

== Isolating energy on the board

Our standalone benchmark links against ggml, llama.cpp’s tensor library. Each pass multiplies four separate $17 408 times 5 120$ matrices by the same vector, processing 356,515,840 weights. Q4_K occupies 200.54 MB across the four matrices, four times the H100’s 50 MB L2. Cycling through all four matrices keeps the working set larger than L2 for every format.

We quantize synthetic weights drawn from $[-1, 1]$ on the host before timing. For the first matrix we compare the GPU output with a CPU reference using reconstructed weights and double-precision accumulation. This checks arithmetic on the stored representation, including the GPU’s Q8_1 input conversion for quantized matvecs. The maximum normalized mean squared error across 27 windows was $1.473 times 10^(-5)$.

After warmup we repeat graphs for approximately 20 seconds per format per round, with three rounds and shuffled later orders. We read the NVML cumulative board-energy counter before and after each window. For counter difference $Delta E$, duration $t$, idle power $P_0$, and $N$ processed weights, we report
$ e_w = (Delta E - P_0 t) / N, quad e_B = e_w / b, quad B_"eff" = N b / t. $
Here $e_w$ is active energy per weight, $e_B$ is active energy per stored byte, and $B_"eff"$ is effective weight bandwidth. We also retain total energy $Delta E/N$. The baseline was 119.72 W with the context active. Recorded SM and memory clocks stayed at 1,980 and 1,593 MHz, respectively, with no clock-throttle flags. The NVML counter covers the entire GPU board, including memory and the work of input conversion.

== Locating work inside fused kernels

The cluster restricted access to detailed performance counters. We used NVBit \[7\] in separate runs to count dynamic thread instructions in the compiled matvec kernels. We average counts per launch and divide by the matrix weight count, then by bytes per weight. Per-program-counter traces identify instruction roles. Separating instruction tracing from energy measurement keeps instrumentation overhead out of the board readings.

We also wrote CUDA kernels that expose reconstruction steps separately. We tried writing expanded FP16 weights, reducing them to a checksum, and reading packed bytes as a control. These consumers change output traffic or reduction work. We focus on the fourth variant, which keeps reconstructed values in registers and consumes them in an FP32 matvec. Each 256-thread-block implementation is compared with its own full version at the same streaming shape. Removing a step changes the numerical answer by design.

= GPU results and analysis

== Which operations dominate?

The mixed checkpoint reached 2,806 tokens/s during prefill and 76.92 tokens/s during decode. Quantized matrix kernels including split-work fixups occupied about 76% of prefill kernel time. Quantized matvecs occupied 84% during decode, with another 2.7% in input quantization. Both exceed the original 30% threshold. Multiplying the decode rate by 15.49 GB gives 1.19 TB/s of logical weight traffic averaged over generation, including time outside matvecs.

#figure(plot("composition"), caption: [Mixed checkpoint. The right panel normalizes by quantized matvec time only. The 84% figure uses all GPU kernel time.]) <mix>

IQ4_XS and Q5_K account for 36.8% and 33.8% of bytes, while Q4_K contributes just 15.7% (@mix). The first two alone occupy 28.9% and 26.4% of all decode kernel time. The checkpoint name thus hides the two largest contributors to traffic and time. To separate format cost from differences in matrix shape and launch frequency, we next compare all formats on the same four matrices.

== Equal storage does not imply equal energy

#figure(table(
  columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  line, [*Format*], [*µs*], [*W*], [*Total*], [*Active ± SD*], [*Inst./wt.*], thin,
  [F16], [325.4], [535], [488.7], [379.4 ± 2.7], [10.09],
  [Q8_0], [182.2], [580], [296.6], [235.4 ± 1.9], [6.34],
  [Q4_1], [114.1], [568], [181.8], [143.4 ± 0.6], [4.31],
  [Q4_0], [113.2], [580], [184.2], [146.2 ± 0.9], [4.83],
  [IQ4_NL], [109.9], [668], [205.9], [169.0 ± 2.3], [6.51],
  [IQ4_XS], [114.5], [604], [193.9], [155.4 ± 2.1], [6.17],
  [Q6_K], [157.2], [643], [283.6], [230.8 ± 2.6], [7.49],
  [Q5_K], [136.0], [677], [258.3], [212.6 ± 0.7], [8.01],
  [Q4_K], [131.6], [599], [221.3], [177.1 ± 2.2], [7.16], line,
), caption: [H100 means over three rounds. Time is per four-matrix pass, power is total board power, and both energy columns are pJ/weight. SD is the sample standard deviation across rounds. Instructions come from separate runs.]) <board>

All compressed formats reduce active energy per weight (@board). For Q4_K, a $3.56 times$ reduction in bytes yields a $379.4/177.1 = 2.14 times$ reduction in active energy, or $488.7/221.3 = 2.21 times$ including idle. The two ratios reconcile the active-energy comparison with the total-energy numbers in our status report. Every compressed byte costs more to process than an F16 byte.

At the same 0.5625 B/weight, Q4_K costs 30.91 pJ/weight more than Q4_0, a 21.1% increase above idle and 20.1% including idle. The gap exceeds the round-to-round standard deviations of 2.2 and 0.9 pJ/weight by more than an order of magnitude. Byte count alone fails to explain the difference.

#figure(plot("instructions"), caption: [Each point pairs NVBit matvec counts with uninstrumented H100 board energy. The dashed line is a fit to all nine formats.]) <fit>

The time and power columns reveal two mechanisms. Q4_K takes 16.2% longer than Q4_0 and draws 19 W more. Effective bandwidth falls from 1.77 to 1.52 TB/s, versus 2.19 TB/s for F16. IQ4_NL finishes 2.9% sooner than Q4_0, but draws 88 W more and uses 15.6% more active energy. A throughput ranking puts IQ4_NL first among the three equal-size formats. An energy ranking puts Q4_0 first.

Q4_1 stores 11% more bytes than Q4_0 yet uses 1.9% less active energy per weight. Its 20-byte block preserves four-byte alignment, whereas successive 18-byte Q4_0 blocks alternate alignment. The Q4_0 kernel uses smaller loads and executes 4.83 instructions per weight, compared with 4.31 for Q4_1.

== How well do instructions explain the gap?

For $I_B$ executed thread instructions per stored byte, ordinary least squares gives the following descriptive model (@fit):
$ hat(e)_B = 124.8 + 15.34 I_B quad "pJ/byte", quad r = 0.979. $
Q4_K executes 7.16 instructions per weight versus 4.83 for Q4_0. At equal storage, the fitted difference is 35.8 pJ/weight, compared with 30.91 measured. The instruction term, which includes loads, arithmetic and control, equals 62% of Q4_K’s measured active energy. The slope describes the average change across the nine instruction mixes. The intercept extrapolates the fit to zero instructions per byte.

Both axes share a denominator, and the fit uses only nine formats. For example, converting the fit back to pJ/weight overpredicts F16 by about 25 pJ and underpredicts Q6_K by 13.5 pJ. Within the three equal-size formats, however, the order of instruction counts still matches the order of energy. We therefore use the fit to motivate a closer look at the instructions, rather than to partition board power.

== Which reconstruction steps matter?

#figure(table(
  columns: (auto, 1fr, auto, auto, auto), align: (left,left,right,right,right),
  line, [*Format*], [*Step omitted*], [*Full*], [*Altered*], [*Drop*], thin,
  [Q4_0], [Centering], [531.2], [526.3], [0.9%],
  [Q4_0], [Scale], [531.2], [515.8], [2.9%],
  [Q4_0], [Both], [531.2], [512.3], [3.6%],
  [Q4_K], [Scale and offset], [790.0], [545.0], [31.0%],
  [IQ4_XS], [Scale metadata], [1,243.0], [1,229.9], [1.1%],
  [IQ4_XS], [Table mapping], [1,243.0], [694.1], [44.2%],
  [IQ4_XS], [Both], [1,243.0], [520.7], [58.1%], line,
), caption: [Diagnostic matvec times in µs per pass. Each drop is relative to the full diagnostic kernel of that format.]) <abl>

Omitting Q4_K scale and offset work nearly closes the difference from the simple full Q4_0 diagnostic (@abl). In IQ4_XS, removing the lookup matters much more than removing scales alone. Removing both saves more than the sum of the individual changes, evidence that overlapping work and compiler scheduling make these differences non-additive.

The full diagnostic IQ4_XS kernel takes 1,243 µs per pass versus 114.5 µs for ggml. The diagnostic uses a constant-memory table, whereas the native kernel implements the lookup with byte permutations. We therefore use the within-kernel timing differences to identify expensive steps and inspect the native code to see how ggml implements them.

= Inner-loop analysis and simulation

== What the compiled loop does

We inspected the unrolled H100 machine-code (SASS) bodies for Q4_K and Q4_0 in the NVBit disassembly. We grouped instructions by the operands they produce and normalized the counts to 256 weights. This view focuses on the dot product and its inputs, excluding address setup, loop control and cross-thread reduction. The whole-kernel counts in @board include those costs.

Of 1,056 instructions counted per 256 Q4_K weights, 632 (59.8%) handle group metadata and corrections. Weight unpacking accounts for just 96; loads, dot products, floating-point completion and thread setup account for 128, 64, 112 and 24. Multiple threads reconstruct fields from the same packed metadata. The 632 instructions include downstream uses of those fields, so the share is larger than the cost of extracting the six-bit codes alone.

The corresponding Q4_0 count is 480. Q4_K therefore requires $2.20 times$ as many instructions in the selected loop, but only $1.48 times$ as many in the full kernel. Common work outside the loop dilutes the instruction ratio. On the H100, elapsed time grows by $1.16 times$ and active board energy by $1.21 times$. The extra instructions have a larger effect on energy than on elapsed time.

== Checking pairwise predictions

#figure(table(
  columns: (1fr,auto,auto,auto), align: (left,right,right,right),
  line, [*Difference*], [*Loop estimate*], [*Board*], [*Error*], thin,
  [Q4_K − Q4_0], [32.36], [30.91], [4.7%],
  [Q5_K − Q4_0], [60.65], [66.39], [8.6%],
  [Q5_K − Q4_K], [28.30], [35.49], [20.3%], line,
), caption: [Inner-loop estimates versus measured active energy differences in pJ/weight. Error is relative to the measured gap.]) <gaps>

The inner-loop estimates from our poster use the selected loop instructions in place of whole-kernel counts (@gaps). For the matched-size Q4_K and Q4_0 pair, the estimate differs from measurement by 1.45 pJ/weight, or 4.7%. The largest relative error, 20.3%, occurs between Q5_K and Q4_K, which differ in both stored bytes and instruction mix. The three comparisons form an in-sample consistency check: two pairwise differences determine the third.

== Accel-Sim timing versus the H100

We revisited the original simulation plan with Accel-Sim 2.0.1’s SM90 H100 configuration \[8\]. A separate streaming test used four $6 144 times 5 120$ Q4_K matrices (70.78 MB). The four original simulated launches took 32,324–32,443 cycles, about 16.4 µs at 1.98 GHz, versus a native median of 14.01 µs across 32 launches. For a cache-resident test, the second simulated launch took 10,330 cycles (5.22 µs), versus a warm native median of 3.46 µs. These comparisons use different sample counts and show roughly 17% and 51% timing discrepancies.

The simulator’s 17% streaming timing error exceeds the 16.2% runtime difference we measured between Q4_K and Q4_0. This comparison reinforced our decision to use native H100 timing and board energy as the basis for the format study.

= System implications

== Energy savings at fixed weight traffic

Let $f_i$ be the recorded byte share of format $i$ and $e_(B,i)$ its measured active pJ/byte. We normalize over IQ4_XS, Q5_K, Q4_K, Q6_K and IQ4_NL, which together account for approximately 98.6% of streamed bytes. We omit the mixed Q8_0 and other bucket rather than assign it an arbitrary cost. The estimated rate is
$ overline(e)_B = (sum_i f_i e_(B,i)) / (sum_i f_i) = 301.0 " pJ/byte". $
We keep each tensor in its original format and substitute a common processing cost $e^*$ per stored byte. The fractional reduction in estimated matvec energy is $1 - e^* / overline(e)_B$. F16’s rate of 189.7 pJ/byte gives a 37.0% reduction. Q4_0’s rate of 259.9 pJ/byte gives a 13.6% reduction and provides a reference that already includes four-bit unpacking and scaling.

#figure(table(
  columns: (1fr, auto, auto, auto), align: (left,right,right,right),
  line, [*Format*], [*Byte share*], [*pJ/byte*], [*Saving (pp)*], thin,
  [Q5_K], [33.8%], [309.2], [5.62],
  [IQ4_XS], [36.8%], [292.6], [4.05],
  [Q4_K], [15.7%], [314.9], [2.91],
  [Q6_K], [9.5%], [281.3], [0.69],
  [IQ4_NL], [2.8%], [300.4], [0.38], line,
), caption: [Estimated decrease in covered matvec energy, in percentage points, if only the indicated format reached Q4_0’s 259.9 pJ/byte. Contributions are rounded independently.]) <priority>

The weighted estimate changes the optimization priority (@priority). Q4_K costs the most per byte, but Q5_K contributes more than twice the traffic. Bringing Q5_K alone to the Q4_0 rate reduces estimated matvec energy by 5.62%, nearly twice the 2.91% for Q4_K. Together Q5_K and IQ4_XS account for 71% of the modeled reduction.

== Revisiting the hypotheses

H1: The equal-storage comparison rejects a byte-only energy model. At 144 bytes per 256 weights, Q4_K and IQ4_NL consume 21.1% and 15.6% more active energy than Q4_0, respectively. Both premiums fall within the 15–40% range proposed in the status report.

H2: The dominant reconstruction step differs by format. Omitting metadata reduces diagnostic runtime by 31% for Q4_K but only 1.1% for IQ4_XS. In IQ4_XS, omitting table mapping saves 44.2%. Both formats use four-bit codes, yet the effective optimization targets differ.

H3: The 10% token-energy target translates into a threshold on the matvec share of energy. Let $alpha$ denote the fraction of energy per token spent in the covered matvecs. Holding all other costs fixed, a 13.6% reduction in matvec energy saves $0.136 alpha$ of token energy. Exceeding 10% requires $alpha > 0.735$ using rounded rates. The relevant quantity is the energy share, distinct from the 84% share of kernel time.

== Priorities for kernel optimization

Q4_K and Q5_K share a six-bit scale and minimum layout. The repeated extraction visible in Q4_K makes reuse across threads a natural first experiment for both formats. The tradeoff is between the shifts and masks saved by decoding each pair once and the instructions needed to distribute the result to the threads that consume it.

IQ4_XS calls for a different experiment. Its native kernel uses byte permutations to map four-bit indices to signed values. Comparing alternative mapping sequences with the codebook and numerical outputs fixed directly tests the cost of lookup. In both experiments, the equal-size results make energy per weight the deciding metric: a faster kernel can still draw enough additional power to consume more energy.

#colbreak()
= Conclusion

Compression saved energy for every tested format, but the cost of consuming a byte depended on what the byte encoded. In the equal-size comparison, Q4_K paid primarily in time and IQ4_NL in power. The instruction analysis and diagnostic kernels point to two different priorities: reducing repeated scale and offset work and improving nonlinear lookup. Weighting those costs by the actual checkpoint mix puts Q5_K and IQ4_XS ahead of Q4_K, despite the latter’s higher cost per byte.

Artifact availability. The accompanying implementation includes the ggml energy benchmark, diagnostic CUDA kernels, instruction traces, analysis scripts and saved measurements. The artifact guide maps each experiment to its inputs and commands.

#block(above: 10pt, below: 5pt, sticky: true, width: 100%)[#align(center)[#smallcaps[References]]]
#set text(size: 8.8pt)
#set par(first-line-indent: 0pt, hanging-indent: 1.45em, leading: 0.36em, spacing: 0.28em)
\[1\] M. Gil et al., “Avant-Garde: Empowering GPUs with Scaled Numeric Formats,” ISCA, 2025. doi:10.1145/3695053.3731100.

\[2\] P. Patel et al., “Splitwise: Efficient Generative LLM Inference Using Phase Splitting,” ISCA, 2024.

\[3\] M. Horowitz, “Computing’s Energy Problem (and What We Can Do About It),” ISSCC, 2014.

\[4\] GGML contributors, #link("https://github.com/ggml-org/llama.cpp/tree/a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5/ggml/src")[llama.cpp, revision a4d4f2fd4], block layouts, dequantization routines and CUDA vector dot products.

\[5\] H. Guo et al., “Fast Matrix Multiplications for Lookup Table-Quantized LLMs,” Findings of EMNLP, 2024.

\[6\] Z. Mo et al., “LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference,” ISCA, 2025.

\[7\] O. Villa et al., “NVBit: A Dynamic Binary Instrumentation Framework for NVIDIA GPUs,” MICRO, 2019.

\[8\] M. Khairy et al., “Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling,” ISCA, 2020.
