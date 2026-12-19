# Configs

One script per reported configuration. Each experiment's settings are its command line, so each
script is the exact command. Run from the repository root; set `SEED` (default 42) and `TOKENS`
(`1M` default, or `10M`). Extra arguments are passed through to the trainer.

| Script | Configuration | Archived result |
| --- | --- | --- |
| `upstream.sh` | Public DUST code (full replay) | `results/baseline-three-seed`, `results/fast-stack` (`upstream`) |
| `cached_suffix_A.sh` | Variant A, the paper's method (cached suffix) | `results/baseline-three-seed` |
| `optimized.sh` | Fast path + running reward baseline + site resume | `results/fast-stack` (`stack`) |
| `backprop.sh` | Backprop SGD, same model and data | `results/baseline-three-seed` |

Every other campaign (B, C, D, P1–P5, exact credit, profiling) has its command in
[`EXPERIMENTS.md`](../EXPERIMENTS.md) and its Slurm job in [`scripts/`](../scripts/).
