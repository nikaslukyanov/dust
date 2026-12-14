> **Superseded by the [three-seed summary](../batchgrid-three-seed/README.md).**

# Approach 1, seed 42: more, smaller updates at the same tokens (2026-12-07)

Slurm job 14286036, `scripts/batchgrid.sbatch` at `d6c0e4f`, one NVIDIA L40S, 29 min. Every arm:
1M tokens (the same 488 sequences in the same order), population 256, `--fast`, bf16. `--batch-size B`
splits the paper's 8-sequence update into 8/B updates of B sequences; the draw counts are per update,
so total FLOPs are unchanged at full draws. Probes, checkpoints and validation checks fall at the same
token positions in every arm. Test loss is at the best validation checkpoint.

**Why:** every earlier run's best checkpoint was its last step and the draw-count curve is flat at
1M tokens, which suggests DUST at 61 updates is limited by the number of updates, not by the quality
of each gradient estimate.

| Arm | Batch | Updates | Draws | LR | FLOPs | Train time | Peak memory | Test | vs b8 |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| b8 (control) | 8 | 61 | full | recipe | 100% | 256 s | 6.63 GiB | 6.0598 | — |
| b8-half | 8 | 61 | 0.5× | recipe | 63% | 167 s | 6.63 GiB | 6.1034 | +0.044 |
| **b4** | 4 | 122 | full | recipe | 100% | 239 s | 3.63 GiB | **5.9048** | **−0.155** |
| b4-lr07 | 4 | 122 | full | ×0.7 | 100% | 234 s | 3.63 GiB | 5.9458 | −0.114 |
| b2 | 2 | 244 | full | recipe | 100% | 258 s | 2.13 GiB | 5.9404 | −0.119 |
| b4-half | 4 | 122 | 0.5× | recipe | 63% | 159 s | 3.63 GiB | 5.9291 | −0.131 |

- **Batch 4 at equal FLOPs: −0.155 test**, about 10× the 3-seed spread of A (~0.014), with 7% less
  training time and 45% less peak memory.
- **Batch 4 with half the draws** got 5.929 here (−0.131 at 63% of the FLOPs), but it was unstable
  on seeds 43 and 44 (6.198, 6.902). See the [three-seed summary](../batchgrid-three-seed/README.md).
- **Batch 2 is past the optimum** (−0.119): better than 8, worse than 4. Its best checkpoint is step
  232 of 244, and batch 4's is 120 of 122. These are the first runs whose best checkpoint is not the
  last step.
- **Learning rate ×0.7 hurts** (+0.041 vs b4). The recipe learning rate stays.
- Backprop at batch 4 and 2 was run afterwards (`scripts/backprop_batch.sbatch`); it also improves
  at smaller batches. See the [three-seed summary](../batchgrid-three-seed/README.md).

**Limits:** one seed; seeds 43/44 are in `../batchgrid-seed43/` and `../batchgrid-seed44/`. The `max |val diff|` lines at the end of
`comparison.txt` pair validation records by step number, which are different token positions when
the batch differs; ignore them. Step time is not comparable to `results/baseline-three-seed` (those
ran without `--fast`).

Files: `comparison.txt`, `<arm>/{config.json,metrics.jsonl,result.json}`, `<arm>.log`, the job log,
`commit.txt`, `gpu.txt`, `nvidia-smi.txt`. Checkpoints were deleted after the run. Also in W&B
(`dyf2101-columbia-university/dust-hpml`, group `batchgrid-seed42`).
