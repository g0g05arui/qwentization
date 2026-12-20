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

*Abstract—* Q4_0 and Q4_K both store 256 weights in 144 bytes. Does a GPU spend the same energy using them? In a controlled matrix–vector benchmark on an NVIDIA H100, Q4_K costs 21% more board energy above idle. We investigate why, starting from a mixed-format 27B-parameter Qwen model in which quantized matrix–vector products occupy 84% of GPU kernel time during unfused, single-sequence decoding. All eight compressed formats save energy per weight relative to F16, but none saves as much as its compression ratio suggests. At equal storage, Q4_K runs longer than Q4_0, while IQ4_NL finishes sooner but draws more power. Across nine representations, executed instructions per stored byte correlate with active board energy per byte ($r = 0.98$). Diagnostic CUDA kernels and compiled instruction analysis point to repeated reconstruction of group scales and offsets in Q4_K and nonlinear lookup in IQ4_XS. At Q4_0’s measured energy per byte, the model’s existing weight mix would require 14% less estimated matrix–vector energy. Q5_K and IQ4_XS account for 71% of that opportunity. End-to-end savings on an edge device remain unmeasured.

= Introduction

An interactive language model has to produce the next token before it knows the input to the following step. For one active sequence, a dense projection usually reads a matrix to multiply it by just one vector. At this point in inference, a smaller model can be valuable even if every weight still participates in a multiply-add. It reduces both the capacity required to run locally and the bytes that must move for each answer.

The difficulty is that a storage format is also a program for reconstructing operands. Four bits can represent a centered integer, a coefficient with a local scale and offset, or an index into a table. The GPU must interpret those bits on every pass. A fused kernel can avoid writing expanded weights to memory, yet still spend instructions and register accesses on every group. Measuring only tokens per second misses work that overlaps memory stalls.

We ask: how much energy does compression save relative to the bytes it eliminates, and which reconstruction steps explain the difference? The answer matters when choosing a format for local inference. Reducing bit width can increase the energy needed to process a fixed number of weights.

We make three contributions. First, we trace a real decode workload to select representative formats, then compare them at fixed matrix dimensions, including three formats with identical storage costs. Second, we connect whole-board measurements to dynamic instruction counts, compiled inner loops and targeted removal of reconstruction steps. Third, we combine the per-format measurements with the checkpoint’s tensor mix to identify which formats contribute most to the gap between compression and energy savings.

= Motivation and problem definition

== Why the project changed direction

Our proposal asked whether the operand transformations and tensor-core extensions of Avant-Garde \[1\] would speed up mixed-format GGUF inference. We planned to validate a Hopper simulation and compare kernel cycles over several batch sizes. The first profiles confirmed the importance of linear layers but changed our choice of execution unit and metric.

During prefill, many prompt positions reuse the same weights. During batch-one decode, two useful arithmetic operations per weight give approximately $2 / b$ operations per stored byte for $b$ bytes per weight, ignoring activations and outputs. For Q4_K this is only 3.56 operations/byte. The model streams about 15.49 GB of weight data per step, far more than fits in cache. Faster multiply-adds alone cannot reduce that traffic. Moreover, the observed decode kernels use packed integer dot products on general-purpose execution lanes. A tensor-core modification would miss that path without a change in dispatch and dataflow.

This distinction between phases is consistent with prior work on inference provisioning \[2\]. Low arithmetic intensity creates pressure on bandwidth; it does not prove that every kernel saturates memory. Instructions needed to prepare operands can limit achievable bandwidth or raise power at nearly unchanged throughput. In either case energy, the integral of power over time, captures a cost that peak arithmetic throughput cannot explain. We narrowed the study to sustained single-sequence decode and used prefill as a contrast.

== Why measure a local workload on an H100?

Local inference motivates the workload: one user, no unrelated requests to batch together, a compressed checkpoint, and a practical inference engine. It also motivates the objective: reducing energy for a fixed amount of useful work. A 27B model is a demanding example for a memory-rich personal computer, not a claim that every phone can run this checkpoint.

We chose the H100 available on EPFL’s Kuma cluster as an instrumented platform. The entire checkpoint fits on one GPU, avoiding host offload and inter-device transfers. We could run the same library operations across all formats, read a cumulative board-energy counter and trace the compiled instructions. High bandwidth also makes a useful test possible: when data arrives quickly, can the processor supply decoded operands at a comparable rate? Comparing equal-size formats on one board controls for capacity and the nominal bandwidth available to each.

An edge SoC with shared LPDDR, a smaller cache, a different ratio of compute to bandwidth, and a tighter thermal budget can give a different answer. Slower memory might hide more decoding latency. A processor lacking packed dot products or byte permutations might instead execute a longer reconstruction sequence. Even if the instruction sequence were identical, the energy of moving a byte relative to issuing an instruction would change \[3\]. The portable parts of this experiment are the format dependencies, matched-size controls and test procedure. H100 watts, regression coefficients and relative savings are platform results.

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

The most useful control in @layouts is a set of three encodings with identical payload size. Eight Q4_0 blocks store 128 bytes of codes and 16 bytes of scales. Q4_K devotes the same 16 bytes to two FP16 factors and twelve bytes containing eight pairs of six-bit fields. IQ4_NL has the footprint of Q4_0 but replaces the subtraction with a nonlinear mapping. This separates stored size from the work required to interpret it. It does not force identical physical transactions or identical numerical quality.

FLUTE \[5\] optimizes lookup-based multiplication in software, while LUT Tensor Core \[6\] explores dedicated support. These alternatives matter here because a scale-only mechanism cannot replace a nonlinear mapping. We examine how both operations affect the cost of a matrix–vector product (matvec).

== A running example: Q4_K

Let $q_i$ be an unsigned nibble, $s_j$ and $m_j$ the scale and minimum codes of a 32-weight group, and $d$ and $d_"min"$ the block factors. For integer activation $a_i$ with group scale $x_j$, the group’s contribution is
$ y_j = x_j (d s_j sum_(i in j) q_i a_i - d_"min" m_j sum_(i in j) a_i). $
Applying the scale after the integer reduction permits one scale application per group instead of 32 per-element applications. The offset still requires an activation sum or its precomputed equivalent. Even when the weight codes are easy to extract, multiple threads working on parts of a group may each have to recover its scale and minimum.

= Questions, hypotheses and tests

Workload question. Do linear layers account for more than the proposal’s 30% threshold of GPU time? We sum kernel times separately for prefill and decode. This determines whether matvec optimization is worth pursuing.

H1: Software reconstruction has a material energy cost. The status report hypothesized a 15–40% component beyond the cost of moving bytes. We test the simpler null prediction that equal stored bytes cost equal energy, then use instruction counts and diagnostic kernels to investigate departures. A board counter alone cannot assign a precise fraction to reconstruction.

H2: Reconstruction costs differ by format family. If the main cost is extracting four-bit codes, removing scales or table lookup while retaining extraction should have little effect. We test this prediction in diagnostic kernels and inspect the corresponding instructions in the compiled library.

H3: Reducing reconstruction work could save more than 10% of energy per generated token. We estimate how much matvec energy could change at fixed traffic and derive the whole-model conditions required to meet this threshold. A final test would require measuring joules per token with numerically equivalent kernels.

= Experimental methodology

== From a checkpoint to an operation

We began with a Qwen3.8-27B Q4_0 checkpoint. An initial unprofiled run reached 84.43 tokens/s in decode; even this checkpoint dispatched other weight types. We switched to the mixed UD-Q4_K_M checkpoint to study the range of representations actually consumed in one model. Differences between these runs include checkpoint composition and profiling conditions, so we do not use their throughput ratio to measure format cost.

We ran llama.cpp’s `llama-bench` (build `a4d4f2fd4`) with GPU offload, a 512-token prefill and a separate 128-token generation test, warmup and three repetitions. We disabled surrounding CUDA operator fusion to expose kernel boundaries in Nsight Systems. Weight reconstruction remains inside each matvec. We aggregate cumulative kernel durations, including captured warmup. This denominator excludes host gaps; fusion can change both launch counts and runtime.

We estimate logical weight traffic from streamed tensor dimensions and native block sizes. The 15.49 GB estimate counts packed weights and metadata, not every byte in the checkpoint or physical HBM traffic. It excludes activation and attention-state traffic. We use the recorded rounded GGUF shares for this checkpoint throughout.

== Isolating energy on the board

Our standalone benchmark links against ggml, llama.cpp’s tensor library. Each pass multiplies four separate $17 408 times 5 120$ matrices by the same vector, processing 356,515,840 weights. Q4_K occupies 200.54 MB across the four matrices, well above the H100’s 50 MB L2. Even the smallest tested representation exceeds cache capacity. Cycling through this working set discourages cache-resident reuse without requiring assumptions about exact cache hit rates.

We quantize synthetic weights drawn from $[-1, 1]$ on the host before timing. For the first matrix we compare device output with a CPU reference using reconstructed weights and double-precision accumulation. The maximum normalized mean squared error across 27 windows was $1.48 times 10^(-5)$ or less. This check permits the quantized path’s Q8_1 input conversion; it tests the computation on stored weights, not the language quality lost in quantization.

After warmup we repeat graphs for approximately 20 seconds per format per round, with three rounds and shuffled later orders. We read the NVML cumulative board-energy counter before and after each window. For counter difference $Delta E$, duration $t$, idle power $P_0$, and $N$ processed weights, we report
$ e_w = (Delta E - P_0 t) / N, quad e_B = e_w / b, quad B_"eff" = N b / t. $
Here $e_w$ is active energy per weight, $e_B$ is active energy per stored byte, and $B_"eff"$ is effective weight bandwidth. We also retain total energy $Delta E/N$. The baseline was 119.72 W with the context active. Recorded SM and memory clocks stayed at 1,980 and 1,593 MHz, respectively; no clock-throttle flags were reported. These measurements include memory, other board components and input conversion. They do not measure host energy.

== Locating work inside fused kernels

The cluster restricted access to detailed performance counters. We used NVBit \[7\] in separate runs to count dynamic thread instructions in the compiled matvec kernels. We average counts per launch and divide by the matrix weight count, then by bytes per weight. We use per-program-counter traces to identify instruction roles. Instrumented executions do not supply the energy data; the counter windows include a small input conversion that the matvec instruction counts exclude.

We also wrote CUDA kernels that expose reconstruction steps separately. We tried writing expanded FP16 weights, reducing them to a checksum, and reading packed bytes as a control. These consumers change output traffic or reduction work. We focus on the fourth variant, which keeps reconstructed values in registers and consumes them in an FP32 matvec. Each 256-thread-block implementation is compared with its own full version at the same streaming shape. Removing a step changes the numerical answer by design.

= GPU results and analysis

== Which operations dominate?

The mixed checkpoint reached 2,806 tokens/s during prefill and 76.92 tokens/s during decode. Quantized matrix kernels including split-work fixups occupied about 76% of prefill kernel time. Quantized matvecs occupied 84% during decode, with another 2.7% in input quantization. Both exceed the original 30% threshold. Multiplying the decode rate by 15.49 GB gives 1.19 TB/s of logical weight traffic averaged over generation, including time outside matvecs.

#figure(plot("composition"), caption: [Mixed checkpoint. The right panel normalizes by quantized matvec time only. The 84% figure uses all GPU kernel time.]) <mix>

IQ4_XS and Q5_K account for 36.8% and 33.8% of bytes, while Q4_K contributes just 15.7% (@mix). The first two alone occupy 28.9% and 26.4% of all decode kernel time. A design chosen solely from the checkpoint name would overlook most of the workload. Time and byte shares need not agree: matrix shape, launch frequency and utilization also vary. This motivates the controlled experiment.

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

At the same 0.5625 B/weight, Q4_K costs 30.91 pJ/weight more than Q4_0, a 21.1% increase above idle and 20.1% including idle. The difference is large relative to the observed round-to-round variation. Three rounds do not characterize other boards or workloads. The matched storage comparison rejects byte count alone as a sufficient explanation, while allowing differences in access granularity and executed code.

#figure(plot("instructions"), caption: [Each point pairs NVBit matvec counts with uninstrumented H100 board energy. The dashed line is a fit to all nine formats.]) <fit>

The time and power columns reveal two mechanisms. Q4_K takes 16.2% longer than Q4_0 and draws about 19 W more. Effective bandwidth falls from 1.77 to 1.52 TB/s, versus 2.19 TB/s for F16. IQ4_NL finishes 2.9% sooner than Q4_0, but draws 88 W more and uses 15.6% more active energy. Timing alone would favor the more energy-intensive representation. Q5_K also draws high power, so these tendencies are not strict format classes.

Q4_1 is a useful exception to a bit-width rule. It stores 11% more bytes than Q4_0 but uses slightly less energy. Its 20-byte block preserves four-byte alignment, whereas successive 18-byte blocks alternate alignment. Smaller loads in Q4_0 and its higher instruction count are consistent with that difference. We did not independently vary alignment.

== How well do instructions explain the gap?

For $I_B$ executed thread instructions per stored byte, ordinary least squares gives the following descriptive model (@fit):
$ hat(e)_B = 124.8 + 15.34 I_B quad "pJ/byte", quad r = 0.979. $
Q4_K executes 7.16 instructions per weight versus 4.83 for Q4_0. At equal storage, the fitted difference is about 35.8 pJ/weight, compared with 30.91 measured. The instruction term alone equals about 62% of Q4_K’s measured active energy. This term includes loads, arithmetic and control. The intercept extrapolates to a kernel with no instructions; it is not a memory-energy measurement. The slope is an average association across different instruction mixes, not the price of a particular instruction.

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

The full diagnostics are much slower than ggml. In particular, our lookup uses constant memory whereas the compiled native kernel uses byte permutations. The altered variants are sensitivity tests, not correct replacements or estimates of joules saved. Their value is in distinguishing the mechanisms to investigate in native code.

= Inner-loop analysis and simulation

== What the compiled loop does

We inspected the unrolled H100 machine-code (SASS) bodies for Q4_K and Q4_0 in the NVBit disassembly. We grouped instructions by the operands they produce and normalized the counts to 256 weights. This view focuses on the dot product and its inputs, excluding address setup, loop control and cross-thread reduction. The whole-kernel counts in @board include those costs.

Of 1,056 instructions counted per 256 Q4_K weights, 632 (59.8%) handle group metadata and corrections. Weight unpacking accounts for just 96; loads, dot products, floating-point completion and thread setup account for 128, 64, 112 and 24. Multiple threads reconstruct fields from the same packed metadata. The 632 instructions include downstream uses of those fields, so the share is larger than the cost of extracting the six-bit codes alone.

The corresponding Q4_0 count is 480. Q4_K therefore requires $2.20 times$ as many instructions in the selected loop, but only $1.48 times$ as many in the full kernel. On the H100, elapsed time grows by $1.16 times$ and active board energy by $1.21 times$. Common work outside the loop dilutes the instruction ratio, and some extra instructions can overlap memory access. The 60% metadata share cannot be read as a share of board energy.

== Checking pairwise predictions

#figure(table(
  columns: (1fr,auto,auto,auto), align: (left,right,right,right),
  line, [*Difference*], [*Loop estimate*], [*Board*], [*Error*], thin,
  [Q4_K − Q4_0], [32.36], [30.91], [4.7%],
  [Q5_K − Q4_0], [60.65], [66.39], [8.6%],
  [Q5_K − Q4_K], [28.30], [35.49], [20.3%], line,
), caption: [Archived poster estimates versus measured active energy differences in pJ/weight. Error is relative to the measured gap.]) <gaps>

The poster also used selected loop work rather than whole-kernel counts to estimate differences (@gaps). Subtraction can cancel common costs, but not differences in traffic or scheduling. The largest relative miss is between the two hierarchical formats. These are in-sample checks: the formats contributed to the fit and only two gaps are independent. The archived estimates lack the original prediction breakdown. We can recompute the measured gaps and errors, but the predictions are not an independent validation of the model.

== What the simulator could establish

We revisited the original simulation plan with Accel-Sim 2.0.1’s SM90 H100 configuration \[8\]. A separate streaming test used four $6 144 times 5 120$ Q4_K matrices (70.78 MB). The four original simulated launches took 32,324–32,443 cycles, about 16.4 µs at 1.98 GHz, versus a native median of 14.01 µs across 32 launches. For a cache-resident test, the second simulated launch took 10,330 cycles (5.22 µs), versus a warm native median of 3.46 µs. These comparisons use different sample counts and show roughly 17% and 51% timing discrepancies.

The streaming timing discrepancy alone is comparable to the measured 16.2% time difference between Q4_K and Q4_0. The pilot does not establish the simulator’s accuracy for comparing these formats, and agreement on timing would still leave power unvalidated. We therefore use the H100 board counter as our energy reference.

= System implications and limitations

== What could the model save?

Let $f_i$ be the recorded byte share of format $i$ and $e_(B,i)$ its measured active pJ/byte. We normalize over IQ4_XS, Q5_K, Q4_K, Q6_K and IQ4_NL, which together account for approximately 98.6% of streamed bytes. We omit the mixed Q8_0 and other bucket rather than assign it an arbitrary cost. The estimated rate is
$ overline(e)_B = (sum_i f_i e_(B,i)) / (sum_i f_i) = 301.0 " pJ/byte". $
Holding packed traffic fixed and substituting a target rate $e^*$ gives a fractional matvec saving $1 - e^* / overline(e)_B$. At F16’s 189.7 pJ/byte the saving is 37.0%; at Q4_0’s 259.9 pJ/byte it is 13.6%. The former is an optimistic reference, not a physical lower bound. Actually converting weights to F16 would increase traffic and invalidate the calculation.

#figure(table(
  columns: (1fr, auto, auto, auto), align: (left,right,right,right),
  line, [*Format*], [*Byte share*], [*pJ/byte*], [*Saving (pp)*], thin,
  [Q5_K], [33.8%], [309.2], [5.62],
  [IQ4_XS], [36.8%], [292.6], [4.05],
  [Q4_K], [15.7%], [314.9], [2.91],
  [Q6_K], [9.5%], [281.3], [0.69],
  [IQ4_NL], [2.8%], [300.4], [0.38], line,
), caption: [Estimated decrease in covered matvec energy, in percentage points, if only the indicated format reached Q4_0’s 259.9 pJ/byte. Contributions are rounded independently.]) <priority>

The weighted estimate changes the optimization priority (@priority). Q4_K costs the most per byte, but Q5_K offers nearly twice as much potential saving because it contributes more than twice the traffic. Together Q5_K and IQ4_XS account for about 71% of the modeled opportunity. Focusing on Q4_K alone would miss most of the potential benefit in this checkpoint.

== Revisiting the hypotheses

H1 is supported in direction. Equal storage does not predict active energy, and the control, instruction traces and ablations implicate reconstruction. The 21% premium relative to Q4_0 is about 17.5% of Q4_K’s own active energy. Neither number isolates pure dequantization. The proposed universal 15–40% attribution is not established.

H2 is supported for the tested kernels. Omitting metadata reduces diagnostic runtime by 31% for Q4_K but only 1.1% for IQ4_XS. In the latter, omitting table mapping saves 44.2%. The common four-bit code width therefore tells us little about which operation dominates.

H3 remains open. If the covered matvecs account for fraction $alpha$ of token energy and all other costs stay fixed, the 13.6% scenario saves $0.136 alpha$ of token energy. Exceeding 10% would require $alpha > 0.735$ using rounded rates. The measured 84% is a time share and cannot supply $alpha$.

#colbreak()
== Next experiments

The next software experiment is to compare repeated extraction of shared fields with exchanging decoded values among GPU threads. Any instruction reduction has to outweigh communication and register costs. For IQ4_XS, the corresponding comparison is between lookup strategies that preserve the same codebook and numerical outputs.

For local deployment, the decisive experiment is to repeat the matched-size sweep on a target SoC, then compare numerically checked kernels under identical prompts, context lengths and thermal conditions. Report sustained tokens/s, energy per generated token at a stated system boundary, and model quality. Longer contexts increase attention-state traffic; batching increases weight reuse. Either can change the fraction of energy attributable to reconstruction. Our single checkpoint and fixed matvec shape cannot resolve these effects.

= Conclusion

Compression saved energy for every tested format, but the cost of consuming a byte depended on what the byte encoded. In the equal-size comparison, Q4_K paid primarily in time and IQ4_NL in power. The instruction analysis and diagnostic kernels point to two different priorities: reducing repeated scale and offset work and improving nonlinear lookup. Weighting those costs by the actual checkpoint mix puts Q5_K and IQ4_XS ahead of Q4_K, despite the latter’s higher cost per byte.

Artifact availability. The accompanying implementation includes the ggml energy benchmark, diagnostic CUDA kernels, instruction traces, analysis scripts and saved measurements. The artifact guide maps the experiments to their inputs and records reproduction limits.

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
