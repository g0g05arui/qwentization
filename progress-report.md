# Progress Report: Making Local Quantized LLMs More Energy Efficient

Mihai Indreias, Filip Corlan (CS471)

> Markers: **TODO** = unknown or unverified, still to check. **FEEDBACK** = a decision or wording that needs your input.
> *FEEDBACK: keep this title, or use something closer to the hardware contribution (e.g. "Format-aware decode-on-load
> for energy-efficient local LLM inference")?*

---

## Response to Feedback

**"Your hypothesis is that linear layers are 30% of GPU execution time, but you do not provide any insights to support this claim."**

The 30% was a rough prior. We have now measured it on our target model, Qwen3.8-27B **UD-Q4_K_M**, with llama.cpp
(build `a4d4f2fd4`) on an H100 using Nsight Systems: `pp512` for prefill and `tg128` for decode, with FlashAttention on
and kernel fusion disabled (`GGML_CUDA_DISABLE_FUSION=1`), so that each matmul kernel corresponds to one weight tensor.

| Phase | Linear-layer kernels | Share of GPU kernel time |
|---|---|---|
| Decode (batch 1) | `mul_mat_vec_q` (one per weight format) | **84.1%** (86.7% incl. the Q8_1 activation quantization they need) |
| Prefill (512 tokens) | `mul_mat_q` (int8 MMQ) + stream-K fixup | **76.2%** (78.5% incl. activation quantization) |

The hypothesis is confirmed with a large margin.
- **Rest of decode (~13%):** many small kernels: elementwise mul/add, norms, RoPE, activations, FlashAttention (1.7%)
  and the DeltaNet recurrence (1.1%).
- **Rest of prefill:** mostly the DeltaNet recurrence (9.6%).

*TODO: these shares come from the unfused traces. Fusion merges some elementwise work into the matvecs, so the fused
shares will differ slightly; we have not profiled UD-Q4_K_M with fusion on.*

**"Half this report is explaining the numerical formats and lacks discussion on why these formats were chosen… Is it
necessary to evaluate all these formats? … Can preliminary experiments identify similar arch implications so you can
generalize across groups of formats?"**

- **Why GGUF.** GGUF is the model format of llama.cpp, the engine under most local-LLM tools
  (Ollama, LM Studio, …). *TODO: find a citation that Ollama / LM Studio use llama.cpp / GGUF.* llama.cpp has ~134k GitHub stars and Ollama ~187k. Our target checkpoint,
  `unsloth/Qwen3.8-27B-GGUF`, is among the most downloaded GGUF repositories on Hugging Face, with ~6.1M recent downloads.
  *(Numbers from the GitHub and HF APIs. TODO: add the exact access date. TODO: check what time window HF's
  `downloads` field covers; we believe it is the last 30 days, but are not sure.)* Local inference runs batch-1 and is
  energy-constrained, which is our target regime.
- **Why these formats.** GGUF formats cover a superset of the features in hardware-supported block formats
  (MX, NVFP4). They have fp16 *and* integer multi-level scales, affine offsets (mins), non-uniform LUT codes
  (IQ4) and per-tensor mixed precision inside one model. Hardware that handles these features also covers
  MX/NVFP4/AWQ-style formats.
- **Formats in our target model.** We parsed the GGUF header of `Qwen3.8-27B-UD-Q4_K_M.gguf` (16.56 GB, 866 tensors,
  27.3B parameters, 4.85 bits/weight on average). Despite its name, only a small part of the weights is Q4_K.
  Unsloth's "UD" recipe picks the format per tensor, guided by an importance matrix:

  | Format | Group | Weight bytes | Share of streamed bytes* |
  |---|---|---|---|
  | IQ4_XS | Non-uniform LUT, 2-level scales | 5.70 GB | **36.8%** |
  | Q5_K | Two-level K-quant + mins | 5.23 GB | **33.8%** |
  | Q4_K | Two-level K-quant + mins | 2.43 GB | 15.7% |
  | Q6_K | Two-level K-quant | 1.46 GB | 9.5% |
  | IQ4_NL | Non-uniform LUT, single scale | 0.43 GB | 2.8% |
  | Q8_0, Q3_K, IQ3_S, F32 | (various) | 0.25 GB | 1.6% |

  \* Bytes read per decode token: all weights except `token_embd` (Q4_K, looked up per token) and the extra
  multi-token-prediction layer `blk.64` (`nextn.*`), 15.49 GB in total. *TODO: confirm that llama.cpp does not run
  `blk.64` in normal decode.*

  Every weight family uses several formats. For example, the 64 `ffn_gate` tensors are 37 IQ4_XS, 13 Q5_K, 10 Q4_K,
  3 IQ4_NL, 1 Q3_K and 1 Q6_K. **About 98% of the streamed bytes are multi-level K-quants or LUT-based IQ4 formats.**
  The simple single-scale formats (Q4_0, Q8_0) are almost absent. So a hardware decoder for this model must handle
  both the K-quant group and the IQ4 (LUT) group.
  *FEEDBACK: this moves IQ4 (A3) from "stretch goal" to a core design variant. It is the largest share of bytes. Agree?*
- **Grouping formats.** We ran a preliminary per-format energy microbenchmark (Section 3). It groups the formats by the
  features that affect the architecture, rather than treating each format separately:

  | Group | Formats | Feature | Measured excess energy over pure streaming (active) |
  |---|---|---|---|
  | Single scale | Q8_0, Q4_0, Q4_1 | 1 fp16 scale (+ min), 32-element blocks | 14–27% |
  | Non-uniform codes | IQ4_NL, IQ4_XS | 16-entry LUT | 35–37% |
  | Two-level K-quants | Q4_K, Q5_K, Q6_K | fp16 super-scale + 6/8-bit sub-scales (+ mins) | 33–40% |

  *FEEDBACK: do you agree with narrowing the detailed study to these three formats? Given the formats our model actually
  uses (below), IQ4_XS and Q5_K, which together make up ~70% of its bytes, may be better representatives than IQ4_NL
  and Q4_K. Q4_0 would remain the simple baseline.*
  So we will evaluate one representative per group in detail: **Q4_0, Q4_K, IQ4_NL**. Q5_K and Q6_K only
  confirm the K-quant group.
  *TODO: this grouping is based on one shape with random weights. Confirm it holds for other shapes and real
  Qwen tensors before dropping formats.*

---

## Update on Problem Definition

We study the microarchitectural cost of running quantized LLMs on local hardware, with **energy per token (J/token)**
as the main metric.

During decode, which is most of the time in interactive use, every generated token streams all weights from DRAM
(15.5 GB per token for UD-Q4_K_M, from the GGUF header). Batch-1 decode is therefore memory-bandwidth-bound. Quantization reduces the bytes moved, but no
current GPU supports the GGUF formats natively, so every kernel dequantizes in software (unpack, scale, offset) on the
CUDA cores.

*FEEDBACK: is the change in direction stated strongly enough? The feedback asked for insights, so we could open with the
NQ1 number (bytes ÷3.56 but energy ÷2.2).*

This is a change from our initial direction. Because decode is bandwidth-bound, a faster quantized datapath would not
increase throughput much. However, the software dequantization still costs **energy** (instructions, register-file
traffic, ALU work) and can lower the achieved bandwidth, which adds **static energy**. Our first measurements show this
cost is large (Section 3). Quantizing F16 → Q4_K cuts bytes by 3.56× but energy per weight by only 2.2×.

Supporting evidence for the claims above:
- **Decode is bandwidth-bound.**
  - Our own measurement: 76.9 tok/s × 15.5 GB/token ≈ 1.19 TB/s of weight traffic end to end. Counting only the
    matvec kernel time, it is ≈ 1.43 TB/s, about 65% of the 2.19 TB/s F16 streaming rate measured in Section 3.2.
  - Literature: e.g. Patel et al., *Splitwise*, ISCA 2024.
- **Data movement dominates energy over arithmetic.**
  - Literature: Horowitz, *Computing's energy problem*, ISSCC 2014. A DRAM access costs orders of magnitude more than an 8-bit MAC.
  - Our own measurement: pure F16 streaming costs ~190 pJ/byte (active) on the H100.
  - *TODO: double-check both citations.*

---

## 1. Update on Design Space

### New dimensions we found

1. **Which execution unit runs the matmul.** Batch-1 decode in llama.cpp does **not** use tensor cores. It runs
   `mul_mat_vec_q` on CUDA cores with `dp4a` (int8×int8 → int32). Tensor cores (`mma.sync` int8, FP16 for attention)
   are used only in prefill, batched decode and attention. *TODO: we read this from the llama.cpp source at a newer
   commit than the one we benchmarked (`a4d4f2fd4`); confirm with the SASS (`cuobjdump -sass`) of our build.* Hardware support must therefore target the **matvec / load
   path**, not only the tensor core.
2. **Where weights are stored decompressed.** Avant-Garde flattens operands and keeps them flattened (8-bit elements)
   **in the register file and memory**. For a bandwidth-bound workload this roughly doubles DRAM bytes compared with
   4.5-bit storage. *TODO: this is our reading of the paper text; check whether weights are also stored flattened in
   their evaluation, or only activations.* A second option is **decode-on-load**: weights stay compressed in DRAM and are expanded right before
   the dot product.
3. **Where the decoder sits.** The weight data path is DRAM → L2 → NoC → SM. The H100 L2 (50 MB) has ~0 reuse for
   decode weights, and all bytes still cross L2 and the NoC. Decoding late (in the SM load path) keeps every hop compressed.
4. **Where the sub-scale is applied.** Avant-Garde style: multiply `q·s_j` into each element (32 multiplies, wider
   elements; a 4-bit × 6-bit product is 10 bits). Alternative: apply `s_j` to the **int32 partial sum** of each
   32-element block (1 multiply per 32 MACs, 4/8-bit multipliers stay unchanged).
5. **Affine offsets.** Q4_1, Q4_K and Q5_K have mins (`−dmin·m_j`). These need a per-block activation-sum correction.
   llama.cpp gets it from the Q8_1 activation format, which stores `d·Σq`. Avant-Garde does not model offsets.
6. **Activation format.** Activations stay fp32 between operations and are re-quantized to Q8_1 before **every** matvec
   (a separate kernel, 2.7% of decode time for UD-Q4_K_M, 191k calls for 385 tokens ≈ 500 per token). Sometimes the same input may be quantized
   twice (attention K and V; *TODO: check in the new traces*).
7. **Memory layout and alignment.** At the same arithmetic, Q4_1 (20-byte blocks, 4-byte aligned) streams **faster**
   than Q4_0 (18-byte blocks, 2-byte aligned): 1.95 vs 1.77 TB/s, although Q4_1 moves 11% more bytes. So part of the
   "dequant overhead" may be about load granularity, not arithmetic. *TODO: alignment is our guess for the cause;
   not yet tested (see H5).*
8. **Batch size.** Batch 1 → matvec on CUDA cores. Small batches (≤8) → `mul_mat_vec_q` with several columns. Larger
   batches and prefill → MMQ on tensor cores. The crossover to compute-bound is around B ≈ 75–150 for 4-bit weights
   (roofline estimate). *TODO: this used datasheet peak numbers (≈1000 TFLOPS FP16 / 2000 TOPS INT8, 3.35–3.9 TB/s);
   redo it with our measured 2.19 TB/s and the actual SKU's peak compute. The exact batch thresholds where llama.cpp
   switches kernels also need checking (`MMVQ_MAX_BATCH_SIZE`, `ggml_cuda_should_use_mmq`).*
9. **Static vs. dynamic energy.** Idle power is ~120 W of the ~540–680 W drawn during the benchmark. A format that
   streams slower pays more static energy per weight. So "total" and "active" energy must be reported separately.

### New related work

- **Avant-Garde** (Gil et al., ISCA 2025). We read it in detail.
  - What it does: an Operand Transformer flattens multi-level scaled formats into a single-level one, plus a custom
    tensor core.
  - How it was evaluated: HBFP, MX9 and MXFP8 on ViT/BERT/GPT-2 (GEMM), in Accel-Sim + AccelWattch.
  - **Gaps for our problem:**
    - scales are power-of-two exponents only (8-bit fixed-point exponent adder), but GGUF uses fp16 and integer multipliers;
    - no affine offsets;
    - no LUT codes;
    - only GEMM was evaluated, no batch-1 matvec;
    - flattened operands are stored in memory.
- **MX-like tensor core on an NPU** (Zhao et al., arXiv 2610.26083; *TODO: read the paper, we only read the abstract;
  check the venue, which appeared as ASP-DAC '27 in the PDF header*). An HW/SW co-design exploration of block-scaled formats
  (scale formats, asymmetric weight/activation precision) on the open SNAX NPU. It is the closest RTL-level work.
- **LUT Tensor Core** (Mo et al., ISCA 2025) and **FLUTE** (Guo et al., EMNLP Findings 2024). LUT-based low-bit
  matmul, relevant to the IQ4 group. *(Already cited.)*
- **NVIDIA Blackwell** has native NVFP4 / MXFP4 tensor-core support (FP4 with per-16/32-element scales). This shows
  hardware is moving toward block-scaled formats, but it covers only single-level power-of-two/FP8 scales.
  *TODO: verify the details against NVIDIA's documentation (block sizes, scale formats, the NVFP4 per-tensor scale).*
- *TODO, to read:* QServe (W4A8 serving), Marlin (W4A16 GPU kernels), and FIGNA / BitMoD (mixed INT/FP MAC units). These are
  the software and hardware baselines for "4-bit weights × 8-bit activations".

---

## 2. Update on Questions, Hypotheses, and Tests

### Status of the original questions

| # | Question | Status | Notes |
|---|---|---|---|
| Q1 | What limits prefill and decode on the H100? | **Tested** (UD-Q4_K_M, unfused) | Decode: matvecs 84% of GPU time on CUDA cores, ~1.4 TB/s effective weight bandwidth. Prefill: int8 MMQ 76%, DeltaNet recurrence 10%. "Bandwidth-bound" is inferred from timing, not hardware counters. |
| Q2 | How much overhead comes from handling quantized formats? | **Partly tested** (energy, one shape) | See Section 3. Still to do: instruction mix (NVBit), more shapes, real weights. |
| Q3 | Which hardware changes reduce this overhead without unacceptable error? | **Planned** | Now as an RTL study instead of Accel-Sim (see the methodology for T5). |
| H0 | Linear layers > 30% of GPU time | **Tested, confirmed** | 84% decode / 76% prefill (UD-Q4_K_M, unfused). |
| — | Evaluate Avant-Garde as-is in Accel-Sim | **Discarded** | AccelWattch is validated only for Volta, Pascal and Turing, so Hopper power numbers would not be defensible. We use real-hardware energy measurements and an RTL study instead. |
| — | Throughput as the main metric | **Replaced** | Decode is bandwidth-bound, so the main metric is now J/token. |
| — | LUT-based IQ formats | **Stretch → planned (light)** | The microbenchmark shows IQ4 costs as much as the K-quants, so it is worth one design variant. |

### New questions

| # | New question | Why urgent |
|---|---|---|
| NQ1 | Why does energy per weight drop less than bytes per weight? (F16 → Q4_K: bytes ÷3.56, energy ÷2.21) | This is the core motivation. The gap is the cost of the compressed format. |
| NQ2 | How much of the excess is **dynamic** (dequant instructions) vs. **static** (lower bandwidth → longer time)? | It decides whether the hardware should save instructions or restore bandwidth. |
| NQ3 | What does a hardware decoder (K-quant scales, mins, LUT) cost in area and energy compared with the arithmetic it feeds? Is sub-scale-on-partial-sum cheaper than flattening? | This is the hardware contribution. |
| NQ4 | What is the energy breakdown per format for a real mixed model (UD-Q4_K_M) end to end, and what is the upper bound on savings? | It turns kernel results into a J/token claim. |
| NQ5 | How much does the data layout (alignment, block size) explain, independent of arithmetic? (Q4_1 vs Q4_0) | It may enable a cheaper, layout-only fix. |
| NQ6 | How much decode energy goes to tiny, latency-bound matvecs (Q8_0: 5.3% of time for 0.5% of bytes)? | A decoder does not help these; batching or fusing small projections might. This bounds what a format-only fix can achieve. *FEEDBACK: include or leave out of scope?* |

### Hypotheses and insights

- **H1 (for NQ1/NQ2):** At equal bytes, more complex formats cost more energy per byte, and the excess
  (~25–40% of the active matvec energy) is caused by software dequantization.
  *Insight:* if true, a decoder can save up to ~40% of matvec active energy without changing DRAM traffic.
  *Preliminary result: supported* (Q4_K uses +21% active energy per weight compared with Q4_0 at the same bytes).
  *TODO: we cannot yet tell how much of the excess is dequant instructions vs. other per-weight work (dot product,
  reduction, Q8_1 activation quantization). T3 is needed for that.*
- **H2 (NQ2):** Both effects contribute. Complex formats draw more power **and** stream slower (Q4_K: +3% power, −14%
  bandwidth compared with Q4_0).
  *Insight:* the hardware should run at line rate to recover the static part as well.
- **H3 (NQ3):** A dedicated K-quant decoder costs a small fraction of the int8 dot-product energy. Applying the sub-scale
  to the partial sum is cheaper than flattening into wider elements.
  *Insight:* native multi-level support is cheap in hardware but expensive in software.
- **H4 (NQ4):** The upper bound on savings is the measured software-dequant share. In UD-Q4_K_M most weight bytes are
  K-quants or IQ4 (~59% K-quants, ~40% IQ4 by bytes; see "Formats in our target model"), so the end-to-end decode J/token reduction should be noticeable, i.e. >10%. *(To be tested.)*
- **H5 (NQ5):** Part of the Q4_0 overhead is caused by 2-byte-aligned loads. *(Cheap test: repacked layout.)*

### Methodology per test

**T1: Workload characterization (in progress, UD-Q4_K_M)**
- `llama-bench` pp512/tg128, `-ngl 999 -fa on`, on 1× H100, using `nsys profile --trace=cuda --cuda-graph-trace=node`.
- Kernel summary by type and shape (`nsys stats`, SQLite queries), per-token counts, and weight bytes per token
  from `gguf-dump`.
- Fusion was disabled for a second trace (`GGML_CUDA_DISABLE_FUSION=1`, `scripts/profile-unfused.sh`), so that each
  matvec maps to one tensor. *TODO: analyse the unfused traces; not done yet.*

**T2: Per-format matvec energy (done for one shape)**
- Standalone benchmark `bench/matvec_energy` (links against ggml, llama.cpp unmodified).
- Shape 17408×5120 (MLP gate/up: 64 per token, ~35% of decode time). 4 separate matrices (~200 MB at 4.5 bpw > 50 MB L2),
  batch 1, the real llama.cpp CUDA kernels.
- Formats: F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.
- 20 s measurement per format after warmup. Energy comes from the NVML cumulative energy counter. Idle power is measured
  with the context held. Power, clocks, temperature and throttle reasons are sampled every 20 ms.
- 3 passes in different orders. Output correctness is checked against a host reference (NMSE ~1.4e-5).
- Metrics: GB/s, pJ/weight (total, and active = minus idle), pJ/byte. "Excess" = active energy − bytes × F16 pJ/byte.
- *Next:* other shapes (5120×17408, 10240×5120, 1024×5120, 248320×5120), real Qwen tensors instead of random ones,
  and a repacked Q4_0 layout (H5).

**T3: Instruction mix (planned)**
- NVBit (`instr_count`, `opcode_hist`). This needs no profiler permissions. We run it on the same benchmark kernels
  to get instructions per weight by class (unpack/LOP3/shift, `dp4a`, FMA, loads).
- An NVML energy microbenchmark per instruction class gives pJ per instruction class on the H100 (the AccelWattch
  approach, done by hand). *TODO: check that NVBit supports our CUDA 12.4 / driver on the H100 node, and that
  instruction-class energy can be isolated cleanly with NVML (board-level, ~ms resolution).*
- Fit: `E_active ≈ bytes·e_byte + Σ n_class·e_class`, then compare against T2.

**T4: End-to-end J/token (planned)**
- UD-Q4_K_M, plus `--pure` single-format models made with `llama-quantize` (one per representative format).
  *FEEDBACK: do we have the disk space and time to create the `--pure` models (requires the BF16 checkpoint, ~54 GB)?*
- `llama-bench` tg128 / pp512 with NVML energy read before and after, using J/token = (E − P_idle·t) / tokens. Also report
  perplexity or KL divergence vs. BF16.
- Break J/token down by format, using per-kernel times (nsys) × per-format coefficients (T2). Check that the sum matches.

**T5: RTL decoder + dot-product slice (planned; replaces Accel-Sim)**
- *FEEDBACK: standalone SystemVerilog slice (lower risk) vs. integrating into Gemmini (system-level, higher risk).
  This report assumes standalone. Who on the team owns the RTL part?*
- SystemVerilog variants of one "tensor-core / matvec slice" (32-wide int8 dot product → int32 → fp32 scale and accumulate):
  - **A0** baseline;
  - **A1** + Q4_0 front end;
  - **A2** + K-quant front end (6-bit scales/mins, sub-scale on the partial sum, min correction with Σx);
  - **A2′** Avant-Garde-style flattening (`q·s_j` into wider elements);
  - **A3** + IQ4 LUT (light).
- Flow: Yosys + OpenROAD/OpenSTA on ASAP7 (close to the H100's node) and IHP SG13G2 or Nangate45 (the same node as
  Avant-Garde). Power from the switching activity (VCD/SAIF) of simulations driven by **real Qwen weight blocks and
  activations**. Bit-exact checks against ggml's `vec_dot_*_q8_1`.
- *TODO: check that ASAP7 and IHP SG13G2 (or Nangate45) work with our OpenROAD/LibreLane version, and how to get
  SAIF/VCD-based power from OpenSTA in that flow.*
- **Cross-node bridge.** We cannot measure the H100's process node, so we compare *deltas*:
  - GPU side: software dequant cost, measured in T2/T3 (in the H100's node).
  - RTL side: the decoder's cost relative to A0, which is the same in any node, then scaled with (a) Stillmaker & Baas
    scaling equations and (b) anchoring to an int8 MAC measured on both platforms.
    *TODO: we are unsure how to measure a clean per-MAC energy on the GPU (tensor-core int8 MMA microbenchmark?);
    to be designed.*
  - A sensitivity analysis (decoder energy ×0.3–10) shows whether the conclusion holds.

**T6: System estimate (planned)**
- `J/token_new = J/token_measured − Σ_format N_weights × (ΔE_sw − E_hw)`, bounded by the measured software-dequant share.
  The ~12% of time outside the linear layers is left unchanged.

---

## 3. Results and Progress (Workload Characterization)

### 3.1 Profile of Qwen3.8-27B UD-Q4_K_M on the H100 (T1)

- **Performance:** pp512 **2806 ± 36 tok/s**, tg128 **76.9 ± 0.03 tok/s** (`llama-bench`, `-ngl 999 -fa on -b 512
  -ub 512`). *TODO: check whether this `llama-bench` table was run with fusion disabled (it was captured by the unfused
  profiling script) and whether the nsys overhead is included.*
- **Architecture (from the GGUF metadata, `qwen35` arch):** 65 blocks (64 layers + 1 multi-token-prediction layer),
  hidden size 5120, MLP 17408, 24 query / 4 KV heads, full attention every 4th layer (16 layers), the other 48 are
  Gated-DeltaNet (state size 128, conv kernel 4, inner size 6144, 48 heads), context 262,144.
  *TODO: vocabulary size (not read yet).*
- **Formats used:** see "Formats in our target model" in the response to feedback.
- **Decode time per format** (unfused trace, 385 tokens, 12.9 ms of GPU time per token). The effective bandwidth is
  the weight bytes of that format divided by its matvec time per token:

  | Format | Share of decode GPU time | ms/token | Weight bytes/token | Effective GB/s |
  |---|---|---|---|---|
  | IQ4_XS | 28.9% | 3.73 | 5.70 GB | 1528 |
  | Q5_K | 26.4% | 3.41 | 5.23 GB | 1534 |
  | Q4_K | 14.0% | 1.81 | 2.43 GB | 1341 |
  | Q6_K (incl. LM head) | 6.3% | 0.82 | 1.46 GB | 1783 |
  | **Q8_0** | **5.3%** | 0.69 | **0.08 GB** | **116** |
  | IQ4_NL | 2.0% | 0.26 | 0.43 GB | 1672 |
  | IQ3_S, Q3_K | 1.1% | 0.15 | 0.08 GB | ~550 |

  Other decode kernels: Q8_1 activation quantization 2.7%, elementwise mul/add 2.8%, FlashAttention 1.7%, DeltaNet
  recurrence 1.1%, plus norms, RoPE and activations.

  **Observations:**
  - The large formats reach 1.3–1.8 TB/s, i.e. 60–80% of the F16 streaming rate. **Q4_K is the slowest per byte**
    (1.34 TB/s), which matches the microbenchmark, where Q4_K was also the slowest 4-bit format.
  - **Q8_0 takes 5.3% of decode time for 0.5% of the bytes.** These are ~105 tiny matvecs per token (`ssm_alpha`,
    `ssm_beta` with 48 output rows, and some `attn_k`/`attn_v`). They are latency- and launch-bound, not
    bandwidth-bound. *TODO: check the per-tensor shapes to confirm.*
- **Prefill time:** int8 MMQ: IQ4_XS 27.1%, Q5_K 25.2%, Q4_K 13.6%, IQ4_NL 2.0%, Q6_K 1.4%, plus stream-K fixups.
  DeltaNet recurrence 9.6%, activation quantization (`quantize_mmq_q8_1`) 2.3%.
- *TODO: regenerate the decode-ops plot (`plot_decode.py`) for the new model. The script currently only knows the Q4_0
  model's formats.*

The architecture shapes (5120 hidden, 17408 MLP) used for the microbenchmark in Section 3.2 come from the same
Qwen3.8-27B model, so they do not depend on the quantization file (confirmed in the UD-Q4_K_M metadata).

### 3.2 Per-format matvec energy (T2): 17408×5120, batch 1, 4 matrices, mean of 3 passes

The coefficient of variation between passes is ≤1.4%. There was no throttling: SM clock 1980 MHz and memory clock
1593 MHz were constant, and no throttle reasons were reported. Idle power was 119.7 W.

| Format | B/weight | GB/s | Power (W) | pJ/weight total | pJ/weight active | pJ/byte active | Excess over streaming* | Bytes ↓ vs F16 | Energy ↓ vs F16 (total) |
|---|---|---|---|---|---|---|---|---|---|
| F16    | 2.000 | 2191 | 535 | 488.7 | 379.4 | 190 | — (reference) | 1.00× | 1.00× |
| Q8_0   | 1.063 | 2079 | 580 | 296.6 | 235.4 | 222 | 14% | 1.88× | 1.65× |
| Q6_K   | 0.820 | 1860 | 643 | 283.6 | 230.8 | 281 | 33% | 2.44× | 1.72× |
| Q5_K   | 0.688 | 1802 | 677 | 258.3 | 212.6 | 309 | 39% | 2.91× | 1.89× |
| Q4_1   | 0.625 | 1952 | 568 | 181.8 | 143.4 | 229 | 17% | 3.20× | 2.69× |
| Q4_0   | 0.563 | 1771 | 580 | 184.2 | 146.2 | 260 | 27% | 3.56× | 2.65× |
| Q4_K   | 0.563 | 1524 | 599 | 221.3 | 177.1 | 315 | 40% | 3.56× | 2.21× |
| IQ4_NL | 0.563 | 1825 | 668 | 205.9 | 169.0 | 300 | 37% | 3.56× | 2.37× |
| IQ4_XS | 0.531 | 1654 | 604 | 193.9 | 155.4 | 293 | 35% | 3.76× | 2.52× |

*TODO: `gb_per_s` counts weight bytes only and uses 1e9 (check). F16 reaching 2.19 TB/s looks high for an HBM2e H100
at 1593 MHz memory clock; check the SKU and whether L2 still serves part of the 713 MB working set.*

\* Excess = (active energy − bytes × F16 active pJ/byte) / active energy. This is the share of active energy above
what pure F16 weight streaming would cost for the same bytes. F16 itself also does some work (fp FMAs), so this is an
approximation.

**Findings**
1. **Quantization saves less energy than it saves bytes.** Q4_K moves 3.56× fewer bytes than F16 but saves only
   2.21× energy per weight. Energy per byte rises from 190 pJ/B (F16) to 315 pJ/B (Q4_K).
2. **At equal bytes, format complexity costs energy.** Q4_0, Q4_K and IQ4_NL all use 0.5625 B/weight. Compared with
   Q4_0, Q4_K needs +21% active energy per weight and IQ4_NL +16%.
3. **Both power and time increase.** Q4_K streams 14% slower than Q4_0 (1.52 vs 1.77 TB/s) and draws slightly
   more power. IQ4_NL streams about as fast but draws +15% power. K-quants and IQ formats therefore lose energy
   through different mechanisms (time vs. dynamic power).
4. **Layout matters.** Q4_1 moves more bytes than Q4_0 but streams faster and uses less energy per weight.
   A likely cause is 4-byte-aligned vs. 2-byte-aligned blocks (H5).
5. **Upper bound for a hardware decoder (this shape)** *(TODO: this assumes F16 streaming is a clean "bytes only"
   reference, which it is not entirely: it also does fp FMAs and uses a different kernel)*: if Q4_K cost only "bytes × streaming energy", its active energy
   would drop by ~40% (177 → 107 pJ/weight). A more conservative target is Q4_0's cost: −17%.

Correction to our earlier estimate: we had assumed a ~3.9 TB/s peak and estimated the decode kernels at ~40% of
peak. The measured F16 streaming rate on our node is 2.19 TB/s, so in the microbenchmark the 4-bit matvecs reach
~70–80% of the achievable bandwidth. In the real UD-Q4_K_M decode, the large-format matvecs reach 60–80% (Section 3.1). *TODO: F16 streaming may itself be below the true peak; a plain copy/stream kernel would give a
better ceiling.* *TODO: confirm the exact H100 SKU and memory type with `nvidia-smi -q`.*

### 3.3 Infrastructure built
- Profiling scripts (`scripts/`), Nsight traces for prefill and decode, fused and unfused (`qwen-profiles/`).
- `bench/matvec_energy`: a reproducible NVML energy benchmark (per-format, per-shape, with power traces), plus results in `results/`.
- Analysis scripts (`plot_decode.py`).

---

## 4. Challenges

- **No Nsight Compute on the H100 (no performance-counter permission).** We cannot get hardware DRAM bytes,
  stall reasons or instruction mix directly. *Workarounds:* DRAM bytes computed from tensor sizes (weights have no reuse
  in decode), NVBit for instruction counts, NVML for energy. `nsys --gpu-metrics-devices` is still to be tried.
- **Energy can only be measured for the whole board.** NVML includes HBM, so we cannot separate DRAM from SM energy.
  We use F16 streaming as the reference cost per byte, plus instruction-class microbenchmarks.
- **Cross-node comparison.** We cannot measure energy in the H100's process node, so RTL numbers must be bridged
  (see the T5 methodology). The conclusion has to survive the sensitivity analysis.
- **The simulator's power model is not validated for Hopper.** AccelWattch is tuned for Volta, which is why we dropped
  Accel-Sim.
- **The H100 is not local hardware.** Our measurements characterize the mechanism. Results on consumer GPUs or Apple
  Silicon would strengthen the "local" claim. *FEEDBACK: should we add an Apple Silicon (Metal + `powermetrics`) data
  point to the plan? Do we have access to a consumer NVIDIA GPU?*
- **Random vs. real weights.** The benchmark uses random weights, and switching activity (power) may differ for real tensors.
- **Help we would like:**
  - (1) performance-counter access (`NVreg_RestrictProfilingToAdminUsers=0`) or a node with Nsight Compute enabled;
  - (2) access to a consumer NVIDIA GPU for a "local" data point;
  - (3) feedback on the cross-node methodology;
  - (4) advice on the open-PDK power flow (ASAP7 vs. IHP).

---

## 5. Update on the Plan

- **Reprioritization:**
  1. Finish the GPU characterization: T2 for all shapes and real weights, T3 instruction mix, T4 end-to-end J/token for UD-Q4_K_M.
  2. RTL study T5, focused on three representative formats (Q4_0, Q4_K, IQ4_NL) and the A2 vs. A2′ comparison.
  3. System estimate T6.
  4. Accel-Sim is dropped.
- **Milestones (revised, relative to the proposal):**

  *TODO: align the weeks with the actual course calendar and deadlines.*

  | Weeks | Milestone |
  |---|---|
  | 1–2 *(done)* | H100 profiling of prefill and decode; per-format matvec energy benchmark (one shape) |
  | 3 | T2 on all shapes and real Qwen tensors; repacked-layout test (H5); NVBit instruction mix (T3) |
  | 4 | End-to-end J/token for UD-Q4_K_M, Q4_0 and `--pure` models (T4) |
  | 4–6 | RTL A0/A1/A2/A2′ + verification against ggml; synthesis and power on ASAP7 + one real PDK |
  | 7 | A3 (IQ4 LUT, light); cross-node bridge + sensitivity analysis |
  | 8 | System J/token estimate (T6), write-up |

- *FEEDBACK: is the milestone plan realistic for the time left? Possible cuts if needed: A3 (IQ4 LUT), the second PDK,
  T3 instruction-class energy.*
- **Updated final goal.** *(FEEDBACK: check the wording; it is the one-sentence pitch of the project.)*
  - Original goal: compare software-only quantization handling against Avant-Garde in Accel-Sim, measured in
    throughput.
  - New goal: **quantify the energy cost of software dequantization in local (batch-1) LLM decode on real hardware,
    and evaluate how much a format-aware decode-on-load hardware block, extending Avant-Garde with K-quant integer
    scales, mins and LUT codes, would reduce J/token, together with its area and power cost.**
