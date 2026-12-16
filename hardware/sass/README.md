# SASS baseline: H100 Q4_K / Q5_K / Q4_0 loops on an ASAP7 core

A single-issue core that runs the **actual H100 instruction stream** of llama.cpp's
`mul_mat_vec_q` loop body. The goal is to measure, in ASAP7, the same comparisons
that were measured on the H100: formats against each other, and the reconstruction-bench ablations.

| File | Contents |
|---|---|
| `kernels/q4_k.sass`, `q5_k.sass`, `q4_0.sass` | Literal loop body from the NVBit disassembly, with annotations (checked against the log on every load) |
| `sass.py` | Kernel parser, bit-exact ISA emulator, synthetic rows, independent references from `vecdotq.cuh` |
| `sass_baseline.sv`, `sass_tb.sv` | Core and testbench |
| `run_sass.py` | RTL/gate validation, Yosys → ASAP7, VCD activity, OpenROAD power, H100 comparison |
| `results/` | `summary.json`, `samples.csv`, per-run `manifest.json` / `power.json` |

## Kernel file format

```
.log nvbit_20261112_182338/q5_K_instructions.log   # disassembly under results/
.acc R29                                           # per-thread accumulator
.thread R16 lane meta                              # prologue value (lane = iqs/2, 2g = bq8_offset)
.unroll 1                                          # body = 1 call (run per call) or 2 calls A, B
.variants full no_metadata
 1376 LDG.E.U16.CONSTANT R28, desc[UR10][R4.64+-0x4] ; load sc A 0 meta
 1808 IADD3 R31, R31, 0x8, RZ ;                        skip
 2640 I2FP.F32.S32 R5, R5 ;                            meta -> I2FP.F32.S32 R5, R8
```

Each instruction line is `pc SASS ;` followed by optional annotations:

- `skip`: an address or loop-control instruction that the core does not execute.
- `load KIND CALL ARGS`: what a global load reads (`Row.load`). The core writes the loaded word into the register.
- `meta` / `map`: the instruction is deleted in the `no_metadata` / `no_mapping` ablation, or replaced if `-> SASS` follows.

## Core

- **ISA:** `LOP3`, `SHF` (`.R.U32/.R.S32.HI` with an immediate or register shift amount, `.L.U32`), `PRMT`, `IMAD` (including `.SHL`/`.MOV`), `IMAD.HI`, `IDP.4A.S8.S8`, `ISETP.GT`, `MOV`, `I2FP`, `HADD2.F32` (fp16→fp32), and `FFMA`/`FMUL`/`FADD` with `.FTZ` (one HardFloat FMA). Loads (`LDG`) and stores (`STS`) appear as register writes and output.
- **Registers:** 56 × 32 bits, with R63 as RZ, plus predicate P0. sm_90 allocates registers in granules of 8, and the Q4_K kernel uses R0..R53.
- **Predication:** predicated-off instructions still issue but do not write back.
- **Single cycle, one instruction per cycle,** with operand isolation on the multiplier, dot-product and FP units.
- **Clock:** 5 ns (200 MHz), with 39 ps slack. The single-cycle FMA path sets this; dynamic energy per instruction hardly depends on the clock.

## Workload

- One row is 4096 weights handled by 128 threads. Each thread makes two `vec_dot` calls of 16 weights, with the thread mapping of `mul_mat_vec_q`.
- Q4_K and Q4_0 compile to a 2× unrolled body; Q5_K runs its single-call body twice.
- Each thread also runs its prologue values (`.thread`), its accumulator clear and its partial-sum store (STS).
- Not executed: prologue address setup, address and loop control (`skip`), and the cross-thread reduction.
- **Ablations** match `bench/reconstruction-bench`:
  - `no_metadata`: scales set to 1 and offsets to 0. This removes the metadata loads and math, and for the K formats also the activation sums.
  - `no_mapping`: Q4_0 without the −8 centering.
  - `codes_only`: both.
- The ablated programs are derived by deleting dead SASS and re-pointing consumers, not by recompiling.

## Validation

All of the following pass:

- The emulator agrees with the independent references for every case.
- RTL and the mapped ASAP7 netlist both agree with the emulator on 24 rows (8 cases × {max, min, random}).
- The power runs check every output and have full VCD annotation.

## Results (ASAP7 RVT TT 0.7 V, pre-layout, 3 seeds × 4096 weights, area 2947 µm²)

| Case | Dynamic pJ / 256 w | Cycles / 256 w | pJ / instruction | Metadata | Weight unpack | Loads |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K full | 3930 | 1056 | 3.72 | 632 | 96 | 128 |
| Q4_K no_metadata | 1558 | 416 | 3.74 | – | 96 | 128 |
| Q5_K full | 4940 | 1280 | 3.86 | 656 | 256 | 160 |
| Q5_K no_metadata | 2267 | 616 | 3.68 | – | 256 | 160 |
| Q4_0 full | 1798 | 480 | 3.75 | 32 (+32 mapping) | 128 | 144 |
| Q4_0 no_mapping | 1653 | 448 | 3.69 | 32 | 128 | 144 |
| Q4_0 no_metadata | 1674 | 448 | 3.74 | – (+32 mapping) | 128 | 144 |
| Q4_0 codes_only | 1526 | 416 | 3.67 | – | 128 | 144 |

The seed-to-seed standard deviation is ≤ 9 pJ. The last three columns are instructions per 256 weights.

### Comparison with the H100

The H100 columns come from the following sources:

- **Board energy:** above idle, mean of three passes.
- **Kernel instructions:** NVBit thread-level counts.
- **Fit:** the status report's line, recomputed from the raw files: pJ/byte = 124.8 + 15.3 × instructions/byte, r = 0.98.

| | ASAP7 slice energy (cycles) | H100 board energy | H100 time/weight | H100 kernel instructions |
|---|---:|---:|---:|---:|
| Q4_K / Q4_0 | 2.19× (2.20×) | 1.21× | 1.16× | 1.48× |
| Q5_K / Q4_0 | 2.75× (2.67×) | 1.45× | 1.20× | 1.66× |
| Q5_K / Q4_K | 1.26× (1.21×) | 1.20× | 1.03× | 1.12× |

**Closing the gap.** The extra loop-slice instructions the core executes (excluding thread setup and predicated-off ones) are priced with the H100 fit: 15.3 pJ per instruction plus 124.8 pJ per extra byte. The predicted extra energy is then compared with the measured board gap:

| | Extra slice instructions / weight | Predicted gap | Measured gap |
|---|---:|---:|---:|
| Q4_K − Q4_0 | 2.11 | 32.4 pJ/w | 30.9 pJ/w |
| Q5_K − Q4_0 | 2.94 (+0.125 B) | 60.7 pJ/w | 66.4 pJ/w |
| Q5_K − Q4_K | 0.83 (+0.125 B) | 28.3 pJ/w | 35.5 pJ/w |

| Ablation saving | ASAP7 energy (cycles) | H100 time |
|---|---:|---:|
| Q4_K no_metadata | 60% (61%) | 31% |
| Q5_K no_metadata | 54% (52%) | – (not run on the H100) |
| Q4_0 no_mapping | 8% (7%) | 1% |
| Q4_0 no_metadata | 7% (7%) | 3% |
| Q4_0 codes_only | 15% (13%) | 4% |

**Reading the results:**

- Energy per instruction is nearly constant (3.7–3.9 pJ). Datapath energy is proportional to the number of issued instructions.
- **Metadata dominates both K formats** (632 and 656 instructions per 256 weights). Every thread re-decodes the packed 6-bit scales and minimums and computes activation sums for the minimum term.
- **Q5_K's extra cost over Q4_K is mostly the fifth bit:** 160 more weight-unpacking instructions (shift, position, merge) and 32 more loads per 256 weights.
- **The loop slice explains most of the measured H100 gaps** once priced with the H100's per-instruction and per-byte energy: within 5% for Q4_K − Q4_0, and 9% and 20% short for the two Q5_K gaps.
- The raw ASAP7 ratios are larger than the H100 ones because the slice leaves out format-independent costs: HBM, address arithmetic, the prologue and the reduction.
- These are core energy estimates, not GPU joules. Excluded: instruction fetch and scheduling, the LSU, caches, wires, the clock tree, and glitches (zero-delay simulation).

## Reproduce

Run from the repository root, with the tools in `tools/eda/` (`hardware/setup_asap7.py`, `hardware/eda.py`):

```sh
python3 hardware/sass/sass.py                  # emulator vs references
python3 hardware/sass/run_sass.py --stage rtl  # RTL validation only
python3 hardware/sass/run_sass.py              # full flow, ~40 min with 8 jobs
```
