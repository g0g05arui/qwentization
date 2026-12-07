# Q4_K operand transformer

Q4_K stores **256 four-bit weight codes** in a 144-byte block. Eight sub-blocks
of 32 weights each have their own six-bit scale and minimum codes. In our
programmable baseline, ordinary shift, mask and merge instructions unpack those
fields before the dot product. This fixed-function front end uses multiplexers
and wiring to do the same unpacking.

![Architecture: programmable Q4_K baseline and dedicated operand transformer](design.svg)

See [the research poster and FP32 comparisons](POSTER.md) for the unified
ASAP7 datapath and measured H100 baseline. The Q4_K-specific experiments
below are earlier work.

## Interface

1. An upstream buffer selects a 32-bit word (four packed bytes) and supplies the
   block’s 96-bit metadata and a sub-block index `j` from 0 to 7. For word index
   `w` from 0 to 7, the byte offset within the weight payload is `32*(j/2) + 4*w`,
   with integer division. Byte 0 of each input goes in the least-significant bits.
2. The transformer selects the low or high nibble from each byte and
   zero-extends the four codes to bytes for the baseline’s four-lane integer dot
   product. It also extracts the sub-block’s scale and minimum codes.
3. An input is accepted on a rising edge when `in_valid && in_ready`. Its output
   is registered and can be consumed on the next rising edge when
   `out_valid && out_ready`. The output holds during a stall, and an output can
   be consumed while its replacement is accepted. Synchronous reset discards a
   pending output; output data is meaningful only while `out_valid` is set.

A full block takes 64 accepted input words. **One word per cycle** describes
the transformer itself. The integrated datapath uses the baseline’s integer
core; an operand multiplexer selects the transformer’s registered outputs
instead of the instruction’s immediate operand. The two global FP16 scales
stay with the original block for the final floating-point calculation.

## Measuring the dedicated path

![Transformer-assisted energy: 405.3 pJ per block versus 491.6 pJ for programmable unpacking](transformer_energy.svg)

The dedicated path saves **86.3 pJ per 256 weights (17.5% dynamic energy)**.
Both designs fit the 2 ns clock period before layout.

| Per 256-weight block at 500 MHz | Programmable | Transformer-assisted |
|---|---:|---:|
| Dynamic energy | 491.6 pJ | 405.3 pJ |
| Energy including leakage | 492.3 pJ | 405.9 pJ |
| Average dynamic power | 0.421 mW | 0.452 mW |
| Clock cycles | 584 | 448 |
| Standard-cell area | 641.01 µm² | 667.06 µm² |

The transformer draws more power while running, but finishes in **23.3% fewer
cycles**. The shorter runtime more than offsets the extra power. Standard-cell
area is **4.1% larger**.
The paired energy difference had a standard deviation of 0.28 pJ across three
fixed random seeds (48 blocks per path); this describes input variability, not
the accuracy of the library model.

The packed programs run on two separately mapped circuits at 500 MHz with
the same ASAP7 cell library. Both compute the same two integer results per
sub-block and execute the same dot products, sums and scale corrections. The
transformer path issues one initial decode request per sub-block and sends
the next seven packed words during register-only additions, when the existing
32-bit immediate bus would otherwise be unused. It pays eight initial request
cycles per block, for **448 cycles** total versus **584 cycles** for the baseline.

The comparison includes the decoder, pipeline registers and operand
multiplexer. The sequencer and operand storage are external: the programmable
path receives the packed metadata bytes it requests, and the dedicated path
receives the block’s full 96-bit metadata on a sideband. This estimates core
energy before physical layout or clock-tree insertion, using synthetic Q4_K
inputs and zero-delay switching traces. It does not estimate J/token.

Both RTL and mapped-cell simulations matched the reference on 64 directed and
random validation blocks per design. The power runs also checked every output.
OpenROAD reported complete switching activity coverage and setup slack of
649 ps (programmable) and 586 ps (assisted).

See the [per-run measurements](../../../results/asap7_q4k_transformer/samples.csv)
and [summary](../../../results/asap7_q4k_transformer/summary.json).
The paired test programs and full OpenROAD logs are generated locally under
`build/comparison/`.

## Baseline results

![Baseline dynamic energy: 492.1 pJ packed, 382.3 pJ predecoded, 109.8 pJ difference](baseline_energy.svg)

![Baseline cycle breakdown: 584 packed versus 440 predecoded](baseline_cycles.svg)

The graphs use the saved [ASAP7 baseline results](../../../results/asap7_q4k_baseline/).
The predecoded control supplies the arithmetic operands without charging for
unpacking. It measures the baseline’s unpacking cost separately from the
dedicated-path comparison.

## Floating-point integration

[`q4k_fp_top.sv`](q4k_fp_top.sv) connects the same
[`q4k_fp.sv`](q4k_fp.sv) to both integer paths. A single pipelined FP32 fused
multiply-add unit updates both partial sums, then applies the two Q4_K global
scales. An FP16 activation scale accompanies every pair of integer results.
The top-level `overrun` output catches a missed operand transfer. The
benchmark checks it and consumes each FP32 result as soon as it is valid.
There is no general-purpose scheduler or row-result accumulator.

Run `python3 hardware/q4k/transformer/measure_fp.py` from the repository root.
It downloads the pinned Berkeley HardFloat release into ignored `tools/eda/`
and uses the existing ASAP7 tools. Both paths are checked against a binary32
`fmaf` reference before reporting power. The reference deliberately follows
this circuit’s block-level reduction order.

## Unified datapath

[`quant_fp_top.sv`](quant_fp_top.sv) is the runtime-configured programmable
baseline. [`quant_issue.sv`](quant_issue.sv) issues one ALU instruction per
cycle from a separate ready/valid port. The lane computes on 32-bit
registers with shift, bitwise logic, add, and byte-permutation instructions.
[`quant_program.py`](quant_program.py) lowers both the weight and metadata
fields to that instruction set. Byte-aligned operands can bypass the ALU.
[`quant_specialized_top.sv`](quant_specialized_top.sv) replaces the integer
instruction lane with dedicated weight and metadata unpacking.
The MAC, group scaling and [`quant_epilogue.sv`](quant_epilogue.sv) are shared.
The runtime descriptor contains no format ID.

The ready/valid input consumes an optional codebook write at a block boundary,
then a block descriptor followed by one metadata packet and the raw
low-plane/high-plane and activation words per group. The sender holds each
packet until accepted. Decoder selection occurs at synthesis; format
selection occurs at runtime in both builds. The external address generator
selects unmodified packed bytes. The baseline can execute the last
instruction for one word while accepting the next raw word, and the MAC
can consume a previous result while the ALU issues. The IQ program reuses
both nibble planes from one packed load. The sink samples `result` when
`out_valid` is asserted. The FP stage can overlap processing of the next
integer group.

| 128-bit payload | Fields from least significant to most significant |
|---|---|
| Codebook (`cfg_lut=1`) | Sixteen signed bytes indexed by the four-bit code. |
| Block descriptor | FP16 block scale and offset, 8-bit weight bias, 8-bit low and high masks, 4-bit low field width, 5-bit group count minus one, 4-bit word count minus one, signed/lookup/minimum/affine flags. |
| Group metadata | Two 48-bit integer scale fields followed by FP16 activation scale and scaled activation sum. |
| Four-lane word | Raw low plane, raw high plane, and four signed activation bytes (32 bits each); 3-bit low and high extraction positions; 1-bit flag to reuse the other nibble plane from the preceding instruction sequence. |

Each integer scale field contains raw 8-bit low and 16-bit high fragments,
3-bit and 4-bit positions, 8-bit and 2-bit masks, a 6-bit bias, and a signed
flag. Upper fragments are joined at bit four for the supported layouts.

The baseline's `uop` input is 52 bits: 32-bit immediate, three 4-bit source
selectors (C, B, A), 4-bit destination, 3-bit opcode, and 1-bit last-in-sequence
flag, from least to most significant. `uop_ready` is asserted while executing
the current operand's sequence. The producer holds the instruction until
accepted. Register selectors and opcode values are defined in `quant_issue.sv`
and `quant_program.py`. For a paired IQ word, the two final instructions
write the first weight result and the reusable second result in that order.
Instruction generation and fetching are external.

[`quant_vectors.py`](quant_vectors.py) defines the upstream byte addressing
as data and generates a reference from the logical codes. Run
`python3 hardware/q4k/transformer/measure_unified.py --jobs 4` to synthesize
both designs, check mixed-format streams, and measure their power.
Results go to [`results/asap7_programmable_fp/`](../../../results/asap7_programmable_fp/).
`--rtl-only` runs the mixed-format reference check with data and instruction
stalls and without mapping.
`--area-only` compares mapped cell area and setup slack without the
per-format power runs.

## Source and verification

- [`q4k_transformer.sv`](q4k_transformer.sv): standalone synthesizable RTL.
- [`q4k_assisted.sv`](q4k_assisted.sv): transformer connected to the baseline core.
- [`check.py`](check.py) and [`testbench.sv`](testbench.sv): tests and ASAP7 mapping.
- [`measure.py`](measure.py) and [`assisted_tb.sv`](assisted_tb.sv): paired RTL,
  mapped-cell verification and OpenROAD power analysis.
- [`draw.py`](draw.py): editable source for the diagram and graphs.

From the repository root:

```sh
python3 hardware/q4k/transformer/check.py
python3 hardware/q4k/transformer/measure.py
python3 hardware/q4k/transformer/draw.py
```

The drawing script uses only Python’s standard library. Verification uses the
[baseline’s tool setup](../README.md#reproduce). Both RTL and mapped-cell
simulations check 16,384 packets against the repository’s Q4_K packer and input
values, covering every sub-block, consecutive transfers, bubbles, stalls and
reset. Logs and the mapped netlist are written to the local `build/` directory.
