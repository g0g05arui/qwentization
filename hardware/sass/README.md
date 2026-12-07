# SASS baseline: H100 Q4_K / Q4_0 loops on an ASAP7 core

A single-issue core that runs the **actual H100 instruction stream** of llama.cpp's
`mul_mat_vec_q` loop body. The goal is to measure, in ASAP7, the same comparisons
that were measured on the H100: Q4_K vs Q4_0, and the reconstruction-bench ablations.

| File | Contents |
|---|---|
| `kernels/q4_k.sass`, `kernels/q4_0.sass` | Literal unrolled loop body from the NVBit disassembly, with annotations (checked against the log on every load) |
| `sass.py` | Kernel parser, bit-exact ISA emulator, synthetic rows, independent references from `vecdotq.cuh` |
| `sass_baseline.sv`, `sass_tb.sv` | Core and testbench |
| `run_sass.py` | RTL/gate validation, Yosys → ASAP7, VCD activity, OpenROAD power, summary |
| `results/` | `summary.json`, `samples.csv`, per-run `manifest.json` / `power.json` |

## Kernel file format

```
 3072 LDG.E.U16.CONSTANT R35, desc[UR10][R6.64+-0x4] ;  load sc A 0 meta
 3584 IADD3 R29, P1, R29, 0x900, RZ ;                    skip
 4192 I2FP.F32.S32 R9, R6 ;                              meta -> I2FP.F32.S32 R9, R39
```

Each line is `pc SASS ;` followed by optional annotations:

- `skip`: an address or loop-control instruction that the core does not execute.
- `load KIND CALL ARGS`: what a global load reads (`Row.load`). The core writes the loaded word into the register.
- `meta` / `map`: the instruction is deleted in the `no_metadata` / `no_mapping` ablation, or replaced if `-> SASS` follows.

## Core

- **ISA:** `LOP3`, `SHF.R.HI`, `PRMT`, `IMAD`, `IMAD.HI`, `IDP.4A.S8.S8`, `ISETP.GT`, `MOV`, `I2FP`, `HADD2.F32` (fp16→fp32), and `FFMA`/`FMUL`/`FADD` with `.FTZ` (one HardFloat FMA). Loads (`LDG`) and stores (`STS`) appear as register writes and output.
- **Registers:** 56 × 32 bits, with R63 as RZ, plus predicate P0. sm_90 allocates registers in granules of 8, and the Q4_K kernel uses R0..R53.
- **Predication:** predicated-off instructions still issue but do not write back.
- **Single cycle, one instruction per cycle,** with operand isolation on the multiplier, dot-product and FP units.
- **Clock:** the single-cycle FMA path needs 4.8 ns, so the core runs at 5 ns (200 MHz). Dynamic energy per instruction hardly depends on the clock.

## Workload

- One row is 4096 weights handled by 128 threads. Each thread runs one unrolled body: two calls covering 32 weights, with the thread mapping of `mul_mat_vec_q`.
- Each thread also runs its accumulator clear and partial-sum store. For Q4_K it additionally loads the lane index used by `ISETP`.
- Not executed: prologue address setup, address and loop control (`skip`), and the cross-thread reduction.
- **Ablations** match `bench/reconstruction-bench`:
  - `no_metadata`: scales set to 1 and offsets to 0. This removes the metadata loads and math, and for Q4_K also the activation sums.
  - `no_mapping`: Q4_0 without the −8 centering.
  - `codes_only`: both.
- The ablated programs are derived by deleting dead SASS and re-pointing consumers, not by recompiling.

## Validation

All of the following pass:

- The emulator agrees with the independent references for every case.
- RTL and the mapped ASAP7 netlist both agree with the emulator on 18 rows (6 cases × {max, min, random}).
- The power runs check every output and have full VCD annotation.

## Results (ASAP7 RVT TT 0.7 V, pre-layout, 3 seeds × 4096 weights)

| Case | Dynamic pJ / 256 w | Cycles / 256 w | pJ / instruction |
|---|---:|---:|---:|
| Q4_K full | 3868 | 1056 | 3.66 |
| Q4_K no_metadata | 1535 | 416 | 3.69 |
| Q4_0 full | 1766 | 480 | 3.68 |
| Q4_0 no_mapping | 1622 | 448 | 3.62 |
| Q4_0 no_metadata | 1645 | 448 | 3.67 |
| Q4_0 codes_only | 1498 | 416 | 3.60 |

Area is 2931 µm² and slack at 5 ns is 187 ps. The seed-to-seed standard deviation is ≤ 9 pJ.

| Comparison | ASAP7 slice energy (cycles) | H100 |
|---|---:|---:|
| Q4_K / Q4_0 | 2.19× (2.20×) | 1.22× board energy, 1.16× time, 1.48× kernel instructions |
| Q4_K no_metadata saving | 60% (61%) | 31% time |
| Q4_0 no_mapping saving | 8% (7%) | 1% time |
| Q4_0 no_metadata saving | 7% (7%) | 3% time |
| Q4_0 codes_only saving | 15% (13%) | 4% time |

**Reading the results:**

- Energy per instruction is nearly constant (3.6–3.7 pJ). In this core, energy is proportional to the number of issued instructions.
- In Q4_K, 632 of the 1056 instructions per 256 weights handle metadata. Every thread re-decodes the packed 6-bit scales and minimums and computes activation sums for the minimum term.
- The ASAP7 ratios are larger than the H100 ones because the slice leaves out format-independent costs: HBM and memory-system energy, address arithmetic, the prologue and the reduction. The H100 also hides part of the extra instruction time behind memory bandwidth.
- These are core energy estimates, not GPU joules. Excluded: instruction fetch and scheduling, the LSU, caches, wires, the clock tree, and glitches (zero-delay simulation).

## Reproduce

Run from the repository root, with the tools in `tools/eda/` (see `../q4k/README.md`):

```sh
python3 hardware/sass/sass.py                  # emulator vs references
python3 hardware/sass/run_sass.py --stage rtl  # RTL validation only
python3 hardware/sass/run_sass.py              # full flow, ~30 min with 8 jobs
```
