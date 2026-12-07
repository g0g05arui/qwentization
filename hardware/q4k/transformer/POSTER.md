# Dedicated unpacking for quantized matrix–vector products

[A0 portrait PDF](draft_poster.pdf) · [Editable vector SVG](draft_poster.svg)

From the repository root:

```sh
python3 hardware/q4k/transformer/draft_poster.py --pdf
```

Omit `--pdf` to regenerate only the editable SVG. PDF export uses Chrome or
Chromium (pass `--chrome <path>` if needed).

## H100: measured board energy

The [status report](../../../report/status_report.pdf) found that weight
matvecs account for 84% of GPU kernel time during decode in the profiled Qwen
run. That figure is a time breakdown. The separate matvec experiment in the
[saved H100 measurements](../../../results/h100_all_formats_20261112_173329_summary.csv)
used four matrices of 17,408 × 5,120 weights per pass. The poster averages
three repeats per format. It shows NVML board energy after subtracting idle
power over the run, normalized by weights and by packed weight bytes, and
effective weight bandwidth (packed weight bytes divided by elapsed time).
The pJ/byte denominator includes the format’s scales and other block
metadata. It does not isolate memory, arithmetic or unpacking energy.

All eight quantized formats used less board energy per weight than F16 and
more per packed byte. Q4_0, Q4_K and IQ4_NL all store 0.5625 B per weight,
but used 146.2, 177.1 and 169.0 pJ per weight above idle, respectively.
In the separate [NVBit profiling runs](../../../results/nvbit_20261112_182338/),
the Q4_K matvec kernel executed 7.16 thread-level instructions per weight
versus 4.83 for Q4_0. Across the nine formats, instructions per packed byte
and board pJ per packed byte had a Pearson correlation of 0.98. The kernels
also differ in their memory behavior and arithmetic, so the board measurements
do not isolate unpacking energy.

## ASAP7: programmable baseline versus dedicated unpacker

Each mapped design handles all eight quantized formats. Runtime descriptors
give field positions and masks, grouping, and the scale/offset reduction
recipe. Both designs process byte-for-byte identical packets, support
switching formats at block boundaries, and share the same four-lane integer
dot product, scale multiplier, and FP32 FMA.

The **programmable baseline** uses one 32-bit ALU with a register file
for generic shifts, logic, byte permutations and integer addition. It
executes instructions for both weights and packed metadata. Byte-aligned
operands bypass the ALU, and scale/minimum codes are computed once per
group and reused across its dot products. A finishing instruction can
overlap the next raw operand's arrival, and the integer dot can run
concurrently with instruction issue. **Dedicated unpacking** decodes the
metadata on input and produces four weights per input word in one
pipeline stage. Both designs use the same raw data packets and have a
writable codebook.

The operation mix is grounded in the saved H100 disassembly of the
original llama.cpp kernels. In the [Q4_K NVBit log](../../../results/llama_pc_20261112_185727/q4_K_pc.log#L348),
`SHF` and `LOP3` extract nibbles and reconstruct packed scales/minimums
alongside `IDP.4A`, integer scale products, and FP conversions/FMAs.
The [IQ4_XS log](../../../results/llama_pc_20261112_185727/iq4_xs_pc.log#L368)
shows `PRMT` for the codebook. The baseline uses the pinned
[`vecdotq.cuh`](https://github.com/ggml-org/llama.cpp/blob/a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5/ggml/src/ggml-cuda/vecdotq.cuh)
lowering that maps eight IQ nibbles from one 32-bit load with byte permutations.
The saved ASIC counts cover this datapath's operand-preparation instructions,
without loads or explicit register moves. Metadata is decoded once per group.

The Q4_K baseline executes 96 weight operations per 256-weight block
(32 masks for the low nibbles and 32 shift/mask pairs for the high
nibbles) and 24 metadata operations (one packed mask for each of the
first four groups and five instructions per remaining scale/minimum pair).
The same 24 metadata operations apply to Q5_K. That program uses
216 weight operations because it also aligns and joins the fifth bit.

Separating the decode and MAC stages allows one word per clock within a
group, the limit of the measured four-lane input interface. Metadata,
group scaling and the shared FP32 controller can still limit the rate of
completed blocks. The measured design targets sustained throughput at
500 MHz; the estimates do not establish an optimal area or clock for wider
interfaces or different FP pipelines.

| Weight format | Bytes / weights per native block | Integer grouping and FP32 scaling |
|---|---:|---|
| [Q8_0](../../../results/asap7_programmable_fp/Q8_0/summary.json) | 34 / 32 | Signed byte dot; one activation scale and one block scale. |
| [Q4_0](../../../results/asap7_programmable_fp/Q4_0/summary.json) | 18 / 32 | Nibble minus 8; one activation scale and one block scale. |
| [Q4_1](../../../results/asap7_programmable_fp/Q4_1/summary.json) | 20 / 32 | Unsigned nibble dot; add FP16 weight offset × FP16 Q8_1 scaled activation sum. |
| [Q4_K](../../../results/asap7_programmable_fp/Q4_K/summary.json) | 144 / 256 | Eight 32-weight groups with packed 6-bit scale and minimum codes; two FP32 sums. |
| [Q5_K](../../../results/asap7_programmable_fp/Q5_K/summary.json) | 176 / 256 | Adds a fifth weight bit; same scale/minimum rule as Q4_K. |
| [Q6_K](../../../results/asap7_programmable_fp/Q6_K/summary.json) | 210 / 256 | Join four low and two high bits, subtract 32, apply a signed 8-bit group scale; two 16-weight groups share an activation scale. |
| [IQ4_XS](../../../results/asap7_programmable_fp/IQ4_XS/summary.json) | 136 / 256 | Eight 32-weight groups; IQ lookup, signed local scale from split 6-bit fields, one global scale. |
| [IQ4_NL](../../../results/asap7_programmable_fp/IQ4_NL/summary.json) | 18 / 32 | IQ lookup, followed by activation and block scaling. |

The layouts follow pinned llama.cpp
[`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5/ggml/src/ggml-common.h)
and
[`ggml-quants.c`](https://github.com/ggml-org/llama.cpp/blob/a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5/ggml/src/ggml-quants.c).
The binary32 reference computes the dot and reduction from logical codes and
scales before packing them. The packer was also checked on 64 blocks per
format against the pinned upstream dequantizers with exact scales. CUDA's
thread-local reduction order and, for
some formats, use of half-precision intermediates can differ.

From the repository root, run:

```sh
python3 hardware/q4k/transformer/measure_unified.py --jobs 4
```

The flow checks a shuffled 512-block stream (64 per format, including
directed cases) in both RTL and zero-delay mapped simulations for each design.
It estimates power using three paired 16-block streams per format and design.
Yosys/ABC map to ASAP7 RVT typical at 0.7 V, and OpenROAD checks timing and
complete switching annotation. Dynamic energy includes register clock-pin
activity and is divided by completed weights. First latency and sustained
block interval are reported separately. In the result files, `packed` is the
programmable baseline and `assisted` is the dedicated design. Area, cycle,
and energy values on the poster come from these same two netlists.

This is a GPU-inspired execution datapath with one unpack instruction slot,
one four-weight dot pipeline, and a common block FP32 reduction. The measured
baseline assumes uninterrupted instruction delivery and permits integer
instruction issue to overlap the MAC. The interface receives raw packed
fragments from an external address generator. Memory, instruction fetch,
warp scheduling, activation quantization, row reduction and clock-tree
routing are outside the estimate. The comparison does not estimate GPU
speedup or energy per generated token.

## Baseline versus custom cell area

The [area comparison](../../../results/asap7_programmable_fp/area.json) maps
both designs independently with the same library and constraints, and checks
both on the same 64-block mixed-format stream.

| At 500 MHz | Programmable baseline | Dedicated unpacker |
|---|---:|---:|
| Mapped cell area | 1,737.85 µm² | 1,463.12 µm² |
| Worst setup slack | 624 ps | 348 ps |

The dedicated implementation is 274.73 µm² smaller (15.8%) and meets
the clock target. The area difference is between complete datapaths: the
baseline includes the generic ALU and operand registers, and the dedicated
design includes weight and metadata unpacking logic. It excludes physical
routing and the baseline's external instruction supply. This measures a
replacement of the operand-preparation lane in a matvec datapath; it does
not estimate the incremental area of adding an unpacker to a GPU SM.

| Format | Baseline unpack instructions / block | Sustained cycles / block (baseline → dedicated) | Dynamic energy saved |
|---|---:|---:|---:|
| Q8_0 | 0 | 13 → 13 | 11.8% |
| Q4_0 | 12 | 18 → 13 | 39.6% |
| Q4_1 | 12 | 19 → 19 | 25.4% |
| Q4_K | 120 | 171 → 116 | 43.0% |
| Q5_K | 240 | 281 → 116 | 63.9% |
| Q6_K | 208 | 289 → 133 | 59.6% |
| IQ4_XS | 451 | 508 → 97 | 80.5% |
| IQ4_NL | 52 | 61 → 13 | 77.5% |

Q4_K drops from 416.9 to 237.7 pJ per block (256 weights). Q8_0 issues no
unpack instructions and its interval is unchanged; its energy difference
reflects the different mapped datapaths. The FP stage limits Q4_1's block
rate even though the unpacker reduces time to the first result.

The large Q5_K and IQ savings primarily come from running the entire
datapath for fewer clock cycles. For Q5_K, the baseline issues 240 unpacking
instructions, and the dedicated design completes blocks 2.42× as fast while
averaging about 13% less dynamic power. For IQ4_XS, the dedicated design
draws about 1% more dynamic power and completes blocks 5.24× as fast. These
ratios depend on the one-slot issue model and the shared arithmetic pipeline.

To rerun just area:

```sh
python3 hardware/q4k/transformer/measure_unified.py --area-only
```

## Earlier Q5_K comparisons

The [prior Q5_K run](../../../results/asap7_formats_fp/Q5_K/summary.json)
reported 44.9% less dynamic energy and a 768 → 376 cycle interval.
Both paths produced the checked FP32 result, but the baseline spent
392 additional instruction slots per block on operand preparation:

| Retired operations per 256 weights | Prior programmable | Prior assisted |
|---|---:|---:|
| Move | 176 | 104 |
| Shift, mask or OR | 320 | 0 |
| DP4A, add or multiply | 272 | 272 |

The prior design was effectively comparing a long unpack program with a
fused operand path; the energy difference included hundreds of cycles
clocking the entire datapath. In fact, the earlier assisted design drew
12.3% more dynamic power and ran for only 49.1% as long. It was not a
measurement of the energy intrinsic to unpacking the fifth bit.

The [intermediate single-netlist test](../../../results/asap7_unified_fp/Q5_K/summary.json) accepts both raw
bitplanes together and uses one field extraction plus one optional join,
so for a 256-weight Q5_K block the serial mode issues **64 extra join
cycles**. Group-scale/minimum unpacking is common now. The first FP32 result
moves from 250 to 186 cycles; the sustained interval moves from 225 to 165
cycles because the faster schedule waits four cycles at the next block’s FP
handoff.

That experiment estimated **434.1 → 345.0 pJ per block (20.5%)**.
Fused execution draws 8.3% more dynamic power while active, but completes
the stream sooner. OpenROAD attributes 82.4 pJ of the 89.0 pJ saved per
block to sequential cells, consistent with fewer cycles of clock activity.
That experiment compared two schedules for a generic decoder. The current
poster compares a generic instruction lane with dedicated unpacking.

## Earlier Q4_K comparisons

An [earlier streaming comparison](../../../results/asap7_unpacker_fp/Q4_K/summary.json)
already used a four-weight hardware field extractor and the same packed
scale/minimum decoder in both paths. That comparison kept the 116-cycle
interval and saved 3.0% dynamic energy. It isolated specialization of the
weight decoder once metadata unpacking was already accelerated.

The earlier Q4_K-only prototype instead replaced programmable bit
manipulation for both weights and metadata with dedicated logic:

| Per 256 weights at 500 MHz | Programmable | Transformer-assisted |
|---|---:|---:|
| Dynamic energy | 1,001.3 pJ | 806.2 pJ |
| First FP32 output | 609 cycles | 473 cycles |
| Sustained interval | 584 cycles | 448 cycles |
| Mapped cell area | 1,453.92 µm² | 1,489.89 µm² |

The transformer saves **195.1 pJ per block (19.5%)**, gives a **1.29×**
first-block speedup and **1.30×** sustained block throughput, and adds **2.5%**
cell area. The FP stage adds **25 cycles** to the first result in both
designs. It overlaps the next block’s integer work, so it does not lengthen
the interval between steady-state outputs for this schedule. The refreshed
mapping of the extended RTL preserved the Q4_K cycle counts and moved the
previous 19.8% energy estimate to 19.5%.

Relative to the earlier same-seed integer-only runs, FP integration adds
about **510 pJ** to the programmable design and **401 pJ** to the assisted
design per block.
These are differences between separately mapped datapaths, including registers,
control and the time they spend running. They are not isolated FMA energy.
OpenROAD attributes 140.1 pJ of the 195.1 pJ difference between the full designs
to sequential cells, consistent with the shorter time spent clocking the
registered datapath. The assumption of an equal energy add-on did not hold.

Both mapped designs pass the 2 ns setup target (684 ps and 557 ps of slack)
and have complete waveform annotation. Both match the binary32 reference on
64 validation blocks, plus all 48 synthetic blocks per design used for power.
This is a pre-layout estimate for one quantized block dot product; it excludes
memory, instruction sequencing, clock-tree routing and accumulation across a row.

## Earlier figures

| Figure | What it shows |
|---|---|
| [Modified block architecture](poster_architecture.svg) | Packed operands, the integrated transformer and integer core, and the proposed shared floating-point stage. |
| [Measured integer-path comparison](poster_measured.svg) | 17.5% less dynamic energy, 23.3% fewer cycles and 4.1% more standard-cell area in ASAP7. |
| [Floating-point sensitivity](poster_fp_sensitivity.svg) | How the projected savings change as the common FP cost grows. The points at 100 are examples, not measurements. |

All three files are vector SVGs. Regenerate them from the repository root with
`python3 hardware/q4k/transformer/poster.py`. The measured panel uses the saved
[ASAP7 comparison](../../../results/asap7_q4k_transformer/summary.json).

## What the floating-point stage does

For each 32-weight sub-block `j`, the measured circuit returns
`A[j] = s[j] × dot(q, x)` and `B[j] = m[j] × sum(x)`. The symbols `s` and `m`
are the integer scale and minimum codes. There is one Q8_1 activation scale
`dx[j]` per sub-block and two Q4_K global scales `d`, `dmin` per 256 weights.
All ten scales in this example arrive as FP16. An FP32 stage can compute:

```text
SA = Σj dx[j] × float(A[j])
SB = Σj dx[j] × float(B[j])
y  = d × SA − dmin × SB
```

The implemented stage groups the floating-point work into two running sums and
applies the global scales once per block. The pinned
[llama.cpp vector-dot implementation](https://github.com/ggml-org/llama.cpp/blob/a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5/ggml/src/ggml-cuda/vecdotq.cuh#L509-L532)
uses the same scaling pattern within each thread’s partial dot. Its CUDA
reduction order differs from this block-wide proposal.

Each block uses **16 integer-to-FP32 conversions, 18 FP16 widenings, and 18
FP32 fused multiply-adds**. The current RTL widens each activation scale twice
to reuse one converter, once for each sum. The final two FMA operations
multiply `d × SA` with a zero addend, then subtract `dmin × SB`. This is the
schedule of this RTL, not a CUDA instruction count or a cycle count.

## Measurement method

1. **Start with an operator-level estimate.** Multiply the counts above by
   activity-based energy for each operation in one ASAP7 FP implementation.
   Include the registers, clocked buffering, and control. Use this only as a
   first estimate: sharing a unit and holding values across cycles changes its
   switching activity.
2. **Measure both complete datapaths.** The FP32 stage uses
   [Berkeley HardFloat](https://www.jhauser.us/arithmetic/HardFloat.html) and
   was checked against a binary32 reference with fused rounding. OpenROAD
   reports power from mapped-cell activity with the same ASAP7 library, clock
   and output loads. Energy is normalized by *completed blocks*. Subtracting
   each integer-only result estimates the added cost of FP integration,
   including any change in idle cycles and the mapping.
3. **Separate latency from throughput.** Measure first-block latency and
   sustained cycles per block on a stream, including backpressure. Add only
   cycles that cannot overlap integer work. For independent, well-buffered
   blocks, steady-state throughput approaches the slower stage’s block rate;
   a short stream, bursty arrivals or accumulator dependencies can reduce it.
   Overlapping operations still consume energy. The measurements use synthetic
   weights, activations and FP16 scales; relaying real model operands could
   change the switching activity.

## Sensitivity model used before measurement

At 500 MHz the integer-path cycle ratio is **584 / 448 = 1.30×**, with **86.3
pJ per block** of dynamic energy saved. For a shared non-overlapped FP cost
`C_FP` cycles and a shared FP energy cost `E_FP` pJ per block:

```text
Latency speedup  = (584 + C_FP) / (448 + C_FP)
Energy saved %   = 100 × (491.6 − 405.3) / (491.6 + E_FP)
```

For illustration, **100 extra serial cycles** would give **1.25× latency
speedup**. Separately, **100 pJ of extra dynamic energy** would leave **14.6%
savings**. The two assumptions are independent. If integration changes the
clock or the FP stage consumes different energy on the two paths, use each
design’s measured time and energy instead of a common add-on.

Suggested poster caption: *Dedicated Q4_K unpacking reduced dynamic energy
by 17.5% and cycles per block by 23.3% in a matched pre-layout ASAP7 integer
datapath comparison. Floating-point scaling and memory were outside the
measured circuit.*
