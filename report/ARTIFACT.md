# Smaller Weights, Costlier Bytes — source and evidence

Read `report/final_report.pdf`. Run commands from the directory containing
`bench/`, `report/`, and `results/`.

## Inspect the results without a GPU

With Python 3.10+ and its standard library:

```sh
python3 report/summarize.py
```

This command recomputes the board table, fit, comparisons, weighted
scenarios and ablations from the saved H100 runs.

To rebuild the paper with Typst 0.15 and Times New Roman (or the included
Typst fallback Libertinus Serif), use the two saved SVGs in `poster/figures/`:

```sh
typst compile --root . report/final_report.typ report/final_report.pdf
```

## Experiment map

| Evidence | Location and reproduction |
|---|---|
| Qwen profiling | `initial_benchmark.txt` is the preliminary Q4_0 run. `qwen-profiles/ud-q4-k-m-*.txt` contains the mixed-checkpoint throughput and kernel summaries. `scripts/profile-unfused.sh` is a cluster-specific template: change its Q4_0 model path to the UD-Q4_K_M checkpoint and adapt paths and allocation settings before reuse. |
| H100 energy | Build ggml and the standalone benchmark as in `bench/README.md`. Run `./build/matvec_energy -r 3 --seed 1 -o results/new_run` on an allocated GPU with NVML. Compare with `results/h100_all_formats_*`. |
| Instruction counts | `results/nvbit_20261112_182338/*_instructions.log` contains whole-kernel counts. Per-address logs are in `results/llama_pc_20261112_185727/`. Do not use instrumented power for the board comparison. |
| CUDA diagnostics | See `bench/reconstruction-bench/README.md` for ggml, CUDA and NVBit dependencies and scripts. `results/reconstruction_20261112_185350/summary.csv` includes the additional consumer and small-shape controls. |
| Simulator pilot | `results/accel_sim_q4k/summary.json` records the baseline timing. Divide simulated cycles by 1,980 to obtain microseconds. New runs require external Hopper traces and Accel-Sim. |

The submission omits model weights, raw Nsight databases, external toolchains,
third-party libraries and generated build trees. Rounded GGUF shares are
transcribed from the project’s checkpoint analysis in `report/summarize.py`.
Changing the checkpoint requires a fresh tensor inventory. `poster/numbers.json`
retains the three historical loop predictions, including Q5_K. The summary
script recomputes the measured gaps and errors, not the original predictions.
