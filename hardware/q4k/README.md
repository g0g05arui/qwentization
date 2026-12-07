# Q4_K programmable baseline in ASAP7

This experiment estimates the energy of handling Q4_K through instructions on
a small programmable circuit. **It is not an H100 model or a measurement of a
manufactured chip.** No dedicated decoder has been implemented yet.

## What the circuit does

`rtl/q4k_baseline.sv` contains eight 32-bit registers, instruction decoding,
bitwise AND/OR, shifts, addition, multiplication, and a four-lane dot product.
The dot product treats its first operand as four unsigned bytes and its second
as four signed bytes. Expensive arithmetic inputs are isolated when unused.
One instruction executes per cycle.

The instruction sequence reads the actual Q4_K packed layout and processes all
eight 32-weight sub-blocks of a 256-weight block. For each sub-block it returns:

```
A = local_scale * sum(weight_code[i] * activation[i])
B = local_min   * sum(activation[i])
```

Activations are signed INT8. Codes are unsigned 4-bit. Scale and minimum codes
are unsigned 6-bit. All intermediate values fit signed INT32 for this workload.

The final floating-point calculation would be
`activation_scale * (global_scale * A - global_min * B)`.
That floating-point epilogue is **outside** the measured circuit.

## The two runs

- **packed:** execute explicit instructions to unpack weight codes and the
  packed scale/minimum fields, followed by dot products and scale corrections.
- **predecoded:** execute the same circuit on the same logical values, but
  supply already unpacked operands and metadata. This is an arithmetic control,
  not a deployable free decoder.

The difference in energy estimates the incremental cost of software-style
unpacking **in this circuit and instruction schedule**. It includes the extra
register accesses, instruction decoding and extra clock cycles. It does not
isolate the scale/minimum arithmetic, which is present in both runs.

Programs are based on the Q4_K format used by llama.cpp revision
`a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5`. They are deliberately simple and
are not the H100's exact instruction schedule.

## Tools and data

- Homebrew Yosys/ABC: synthesize RTL into standard cells.
- Icarus Verilog: verify RTL and simulate the actual mapped cells.
- OpenROAD with its OpenSTA engine: static timing and activity-based power.
- ASAP7 RVT, typical corner, 0.7 V, 25 degrees C, NLDM libraries.
- 2 ns clock period (500 MHz); 20 ps input/clock transition; 1 fF output loads.
- Zero estimated interconnect parasitics: pre-layout analysis, no placement,
  routing, clock tree, or extracted wires.

`setup_asap7.py` downloads a pinned subset of the official OpenROAD flow's
ASAP7 platform, retains its license notices, and records file SHA-256 hashes.
Downloaded files and the locally built OpenROAD stay under ignored `tools/eda/`.

## Reproduce

From the repository root, with Homebrew available:

```sh
HOMEBREW_NO_AUTO_UPDATE=1 brew install yosys icarus-verilog bazelisk
python3 hardware/q4k/setup_asap7.py
git clone --depth 1 https://github.com/The-OpenROAD-Project/OpenROAD.git tools/eda/OpenROAD
```

Use the OpenROAD and OpenSTA revisions recorded in the results' `environment.json`
when reproducing existing numbers rather than using a new upstream revision.
Build the CLI-only tool:

```sh
git -C tools/eda/OpenROAD submodule update --init --recursive
```

From `tools/eda/OpenROAD`:

```sh
bazelisk run --//:platform=cli --jobs=8 //:install -- "$PWD/../install"
```

Then from the repository root:

```sh
python3 hardware/q4k/test_vectors.py
python3 hardware/q4k/test_summarize.py
python3 hardware/q4k/run_baseline.py
python3 hardware/q4k/summarize.py
```

The flow can be split with `--stage synth`, `--stage validate`,
`--stage activity`, and `--stage power`. The default measurement uses three
different fixed seeds and eight random blocks per seed, in both modes.

## Evidence and interpretation

`results/asap7_q4k_baseline/` contains the versioned summaries, workload
manifests, machine-readable power reports and tool/library identity. The
measurement flow generates the instruction streams, expected outputs, mapped
netlists, simulation logs and compressed waveforms locally.

Energy is computed as:

```text
dynamic_energy_per_block =
    (internal_power + switching_power) * measured_duration / completed_blocks
```

Leakage energy is reported separately. Reset and initialization are outside the
VCD measurement window. The reader's time bounds are in VCD ticks (1 ps).
Switching is taken from the flat mapped netlist, not from uncorrelated input
probabilities. The flow reports annotation coverage and timing slack.

Important exclusions:

- Instruction fetch/sequencing and operand storage/address generation are
  external; their energy is not counted. Operand input pin loads are counted.
- No HBM, cache, GPU scheduler or complete GPU register file.
- No floating-point epilogue or activation quantization.
- Synthetic codes/metadata/activations, not captured Qwen tensors.
- Zero-delay functional cell simulation, not timing-accurate glitch simulation.
- ASAP7 is predictive; these are library-based estimates, not silicon results.

The predecoded control changes the supplied operand representation. It does not
pay for generating or storing those expanded operands, so it is a counterfactual
energy reference, not an achievable hardware saving. A future dedicated decoder
must be charged its own energy and compared at a clearly matched interface.
