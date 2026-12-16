# Hardware options for Q4_K/Q5_K instruction overhead

These are estimates from the instruction counts in `kernels/q4_k.sass`. **None of them is implemented or measured yet.**
Energy is converted with the H100 fit from `results/summary.json` (15.3 pJ per thread-level instruction).

## Metadata

Quantized weights are small integer codes. *Metadata* is the extra per-block data needed to turn the codes back into values:

- **Q4_0:** one FP16 scale `d` per 32 weights, so `w = d · (q − 8)`.
- **Q4_K:** blocks of 256 weights split into 8 sub-blocks.
  - Each block has FP16 `d` and `dmin`.
  - Each sub-block has a 6-bit scale `sc_j` and a 6-bit minimum `m_j`. All 16 are packed into 12 bytes.
  - `w = d · sc_j · q − dmin · m_j`.
- **Q5_K:** the same metadata as Q4_K. The fifth weight bit (`qh`) is weight data, not metadata.

In the results, **metadata** counts every instruction tagged `meta`. That is all the work that disappears when scales are 1 and offsets are 0.

Q4_K's 79 metadata instructions per thread body of 32 weights (632 per 256 weights) break down as:

| Work | Instructions |
|---|---:|
| Load metadata bytes | 8 |
| Decode the packed 6-bit fields (masks, shifts, `IMAD.HI`, the `j ≥ 2` predicated path) | 38 |
| Activation sums for the minimum term (`IDP4A` against `0x01010101`, `UMOV`) | 9 |
| Integer dot × `sc_j` / `m_j` (`IMAD`) | 8 |
| FP scaling (convert, `d8`, `d`, `dmin`, subtract the minimum term) | 16 |

It is expensive for three reasons:
- There are two scale levels.
- The minimum term needs a second dot product, over the activations.
- Every thread decodes the same scale bytes; four threads share each sub-block.

## Where Q4_K's 132 instructions per body go, and what could remove them

| Work | Instructions | Hardware option | Removed (est.) |
|---|---:|---|---:|
| Decode 6-bit scales/minimums | 38 | 1. Scale-decode instruction | ~34 |
| Activation sums for the minimum term | 9 | 2. Dot product that also returns Σx | ~9 |
| Integer dot × scale/minimum (`IMAD`) | 8 | 3. Scaled dot product | ~8 |
| Nibble unpacking (`LOP3`, `SHF`) | 12 | 4. 4-bit dot product | ~12 |
| FP: convert, FP16→FP32, FFMA chain | 30 | 5. Mixed-format FMA | ~10 |
| Loads | 24 | – | – |
| Weight dot products | 8 | – (the useful work) | – |
| Thread setup / store | 3 | – | – |

### 1. Scale-decode instruction (build first)

- **What it does:** takes the three 16-bit scale words and the sub-block index, and returns the packed `{sc0, sc1, m0, m1}` in one instruction.
- **Hardware:** only byte selects and 2-bit merges, similar to the earlier `quant_decode.sv`.
- **Removes:** about 34 of 132 instructions per body (−26%).
- **Formats:** Q4_K and Q5_K have the same scale layout, and Q6_K could be covered with a mode bit. Together these are 59% of the model's bytes.

### 2. Dot product that also returns the activation sum

- **What it does:** `IDP4A` writes Σq·x and Σx together, either in two destination registers or as packed 16-bit halves.
- **Removes:** about 9 instructions per body.
- **Check software first.** Q8_1 activation blocks already store `s = d·Σx` for exactly the 32 values of a sub-block. Each thread only covers part of the sub-block, so using `s` means reorganising the threads. If that works, these instructions are free in software and hardware should not get credit for them.

### 3. Scaled dot product

- **What it does:** `IDP4A` multiplied by a 6-bit scale and accumulated, using a small 6×16-bit multiplier. This folds the `IMAD` into the dot product.
- **Removes:** about 8 instructions per body.

### 4. 4-bit dot product

- **What it does:** `IDP4A` picks the low or high nibbles of a packed word internally, so the `LOP3`/`SHF` unpacking disappears.
- **Removes:** about 12 instructions per body. It also helps Q4_0.
- **Q5_K:** a variant that also takes the `qh` bit would remove most of the fifth-bit work, about 20 more instructions per body.

### 5. Mixed-format FMA

- **What it does:** an FFMA that accepts an FP16 operand and an integer input, so the separate `HADD2.F32` and `I2FP` conversions go away.
- **Removes:** about 10 instructions per body.
- **Caveat:** it is less specific to quantization, and less novel.

### 6. Decoder in the load path (design point only)

- **What it does:** decodes each block once in the L1 or load unit, and gives threads ready-to-use bytes and scales.
- **Benefit:** it also removes the repeated decoding across threads.
- **Why it isn't built here:** it changes the memory interface, and the single-lane core can't model it well. Present it as a design point.

## Estimated effect on the H100

At 15.3 pJ per instruction:

| Package | Instructions removed per weight | Energy (Q4_K board: 177 pJ/weight) |
|---|---:|---:|
| Option 1 | ≈ 1.1 | ≈ 16 pJ/weight (~9%) |
| Options 1–4 | ≈ 2.0 | ≈ 31 pJ/weight |
| Options 1–5 | ≈ 2.3 | ≈ 35 pJ/weight (~20%) |

- **Options 1–4 together:** about the same as the measured Q4_K − Q4_0 gap of 31 pJ/weight. In other words, Q4_K would cost roughly what Q4_0 costs.
- **Lower bound:** the `no_metadata` program, at 52 instructions per body.
- **Unit cost:** these numbers don't yet subtract the energy of the units themselves. That has to be measured.

## Plan

1. **Software counterfactual (emulator only):** a SASS variant that uses the Q8_1 sums and decodes scales once. This is the bar any hardware has to beat.
2. **Scale-decode opcode (option 1):**
   - Add a new opcode to `sass_baseline.sv` and `->` replacements in the kernel files.
   - Measure, in the same netlist, the unit's energy and area next to the instructions it saves.
3. **Options 3 and 4** if option 1 holds up, then the Q5_K fifth-bit variant.
4. **Map to the H100:** removed instructions × 15.3 pJ, minus the unit energy taken relative to the core's per-instruction energy.
