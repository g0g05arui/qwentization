# Q4_K baseline: what was built and measured

For the current eight-format comparison, see the
[poster and methods](../hardware/q4k/transformer/POSTER.md). The
[Q4_K transformer results](../hardware/q4k/transformer/README.md#measuring-the-dedicated-path)
document the earlier Q4_K-only design.

## Result in brief

**OpenROAD and ASAP7 are installed, and the baseline is verified and measured.**
In this experiment, unpacking adds about **110 picojoules per 256-weight block**,
or **22.3% of the baseline's dynamic energy**. A picojoule is one trillionth of
a joule.

These are estimates for the small circuit described below—not H100 energy
measurements or demonstrated savings from a dedicated decoder.

## What this work covers

This is the baseline experiment only. A dedicated decompression block has **not**
been built, and hardware savings have **not** yet been measured.

The aim is to find out how much extra energy a small programmable circuit uses
when it must unpack Q4_K weights before calculating with them.

## What was installed

- **OpenROAD**, built natively for this Apple Silicon Mac, including its OpenSTA
  timing and power-analysis engine.
- **ASAP7**, a predictive 7 nm standard-cell library. A pinned subset contains
  the cells' logic, timing, power and physical descriptions.
- **Yosys/ABC** for synthesis and **Icarus Verilog** for simulation.

OpenROAD is installed at `tools/eda/install/bin/openroad`. Downloads, build
dependencies and libraries are kept under ignored `tools/eda/`; existing
project files were not replaced. Homebrew installed the synthesis, simulation
and Bazel build tools and their dependencies. No shell-profile changes were made.

## What was built

The circuit behaves like a tiny programmable calculator: it has eight 32-bit
registers and can shift, mask, merge, add, multiply and compute four-element
integer dot products. Instructions are supplied from outside the circuit.
Unlike a dedicated Q4_K decoder, it must execute a sequence of instructions to
extract the packed weight codes and scale/minimum fields.

It processes a full 256-weight Q4_K block as eight groups of 32 weights. For each
group it computes the weight–activation dot product and the activation sum,
then applies the integer scale and minimum codes. It does not perform the final
floating-point scaling.

Two programs run on **exactly the same synthesized circuit**:

1. **Packed weights:** unpack Q4_K and then do the arithmetic.
2. **Already-unpacked weights:** supply the same values without unpacking and
   do the same arithmetic.

The second run is a control experiment. Their energy difference estimates the
extra cost of instruction-based unpacking in this particular circuit.

## How correctness and energy were checked

The tests exercise every metadata value at every sub-block position and every
four-bit code at every weight position. Directed extrema and randomized blocks
check the complete program against an independent integer reference.

The design is synthesized into real ASAP7 cell types. Both the original RTL
and that mapped cell network are simulated and checked for exact integer
agreement. The energy runs use switching traces from the mapped cells, not
assumed random switching probabilities.

Power analysis uses the typical RVT library at **0.7 V and 25 °C**, with a
**500 MHz clock**. Average dynamic power is multiplied by execution time and
divided by completed blocks. Leakage is accounted for separately. Reset is
excluded from the measurement.

## Measured baseline estimates

The two programs used the same three fixed random seeds, with eight blocks per
seed: **24 blocks, or 6,144 weights, per mode**.

| Run | Dynamic energy per 256 weights | Dynamic energy per weight | Clock cycles per block |
|---|---:|---:|---:|
| Packed Q4_K, including unpacking | 492.1 pJ | 1.922 pJ | 584 |
| Already-unpacked control | 382.3 pJ | 1.493 pJ | 440 |
| **Extra cost of unpacking** | **109.8 pJ** | **0.429 pJ** | **144** |

At 500 MHz, these programs take 1.168 microseconds and 0.880 microseconds per
block respectively. The extra energy includes the additional instructions,
register accesses and clock cycles. **Both runs retain the integer scale and
minimum arithmetic**, so this difference isolates unpacking, not every operation
that might be called decompression.

The standard deviation across the three input sets was 2.5 pJ for packed blocks
and 1.9 pJ for the control; the paired difference varied by 0.65 pJ. This describes
variation in synthetic inputs, not uncertainty in ASAP7's predictive models.
Leakage adds approximately 0.71 pJ and 0.53 pJ per block respectively.

The mapped circuit contains **6,707 standard cells**, with a total cell area of
**641.01 square micrometres**. This is cell area, not a routed chip footprint.
The pre-layout timing check passes the 2 ns period with **649 ps of setup margin**,
using 100 ps input/output delay assumptions. All **23,260 signal pins** received
VCD switching activity; none were left unannotated.

All seven automated unit tests passed. For each program, **256 validation blocks**
passed both RTL and mapped-cell simulation, including directed extreme values.
Every output matched the integer reference.

The tools reported upstream timing-arc warnings for two library cells that are
not used in the synthesized circuit, plus a physical-geometry rounding warning
when reading the LEF. No extracted geometry or wire parasitics are used in these
energy estimates.

## Important limits

These are **pre-layout, library-based energy estimates**, not measurements of
a physical chip. Wire parasitics, placement/routing, clock-tree distribution,
memory, instruction fetch/sequencing, and the floating-point epilogue are
excluded. Zero-delay simulation does not reproduce physical glitch timing.
The inputs are synthetic valid Q4_K blocks and signed INT8 activations, not
captured Qwen tensors.

This circuit is not an H100 model, and its instruction schedule is not a replay
of H100 machine code. Its results must not be subtracted directly from H100
energy or converted into GPU joules per token.

The already-unpacked control does not pay for creating or storing its expanded
operands. It therefore does not establish achievable hardware savings. A
dedicated decoder must still be built, verified and charged its own energy.

## Where to find the work

- Implementation and reproducible commands: `hardware/q4k/README.md`
- Circuit: `hardware/q4k/rtl/q4k_baseline.sv`
- Reference, program generation and tests: `hardware/q4k/vectors.py`,
  `hardware/q4k/test_vectors.py`, `hardware/q4k/tb/baseline_tb.sv`
- Synthesis/simulation/power flow: `hardware/q4k/run_baseline.py`
- Raw evidence and numerical summaries: `results/asap7_q4k_baseline/`

Tool commits, library hashes, workload manifests and machine-readable power
reports are versioned. Input programs, expected outputs, mapped cells,
simulation logs and compressed waveforms are generated locally.
