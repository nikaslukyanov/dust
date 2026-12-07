# Fast path on GPU and c-hubs seeds 43/44 (2026-12-06/07)

Three Slurm jobs at `main` `d09d38d`: 1M tokens, population 256, batch 8 × 2,048, 61 updates, bf16.
Each job ran its arms one after another on one GPU, so times compare within a job, not across jobs.
Test loss is at the best validation checkpoint. Seed-to-seed spread of test loss is about 0.014 (A,
3 seeds), so single-seed gaps under ~0.03 are not resolved.

| Job | GPU | Seed | Arms |
| --- | --- | --- | --- |
| `fastgrid-any-seed42` | L40S | 42 | plain vs `--fast` at full draws; `--fast` at 0.75/0.5/0.25× draws, ± `--antithetic` |
| `chubs-any-seed43` | RTX A6000 | 43 | fixed, uniform 0.75/0.5/0.25× draws, `c-hubs` |
| `chubs-any-seed44` | RTX A6000 | 44 | the same |

## `--fast`: the same loss in about half the time

`fast-check` (before training, one batch): fast vs plain gradient-estimate cosine is ≥ 0.994 for every
group except keys 0.943 and queries 0.967 (gate 0.9). Two different seeds give cosine ~0 for these
groups, so this is the same estimate with bf16 kernel noise, not a different one. Clean loss
8.318515 vs 8.318519. Step time 1.97× faster (median), compile 27 s.

| Arm (seed 42, L40S) | FLOPs | Step (median) | Train time | Test |
| --- | ---: | ---: | ---: | ---: |
| plain, full draws | 100% | 8.04 s | 491 s | 6.0601 |
| `--fast`, full draws | 100% | 4.08 s | 250 s | 6.0599 |
| `--fast --antithetic` | 100% | 4.09 s | 251 s | 6.0778 |
| `--fast`, 0.75× draws | 81% | 3.39 s | 208 s | 6.0866 |
| `--fast`, 0.5× | 63% | 2.73 s | 168 s | 6.1009 |
| `--fast --antithetic`, 0.5× | 63% | 2.75 s | 169 s | 6.0766 |
| `--fast`, 0.25× | 45% | 2.05 s | 126 s | 6.2226 |
| `--fast --antithetic`, 0.25× | 45% | 2.05 s | 127 s | 6.2290 |

- `--fast` cuts step time 49% at the same FLOPs and the same loss (−0.0002). Peak memory is
  unchanged (6.63 GiB). Every phase that runs the transformer is ~2× faster; the head (cross-entropy
  on cached logits) is not.
- `--antithetic` is mixed: +0.018 at full draws, −0.024 at half, +0.006 at a quarter. One seed;
  no consistent gain.

## c-hubs on three seeds

`c-hubs` uses 56.7% of the fixed FLOPs. The uniform draw-scaling curve brackets it with 0.5× (63.3%)
and 0.25× (44.6%) draws; "curve" is the straight line between those two points at 56.7%.

| Seed | GPU | fixed | uniform 0.75 | uniform 0.5 | uniform 0.25 | c-hubs | curve at 56.7% | c-hubs − curve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 (`../midpoint-seed42/bc2`) | L40S | — | 6.0953 | 6.1023 | 6.1965 | 6.1116 | 6.1356 | −0.024 |
| 43 | A6000 | 6.0643 | 6.0999 | 6.1111 | 6.1815 | 6.1112 | 6.1360 | −0.025 |
| 44 | A6000 | 6.0838 | 6.0681 | 6.1124 | 6.1675 | 6.0882 | 6.1319 | −0.044 |

- c-hubs sits below the straight line on all three seeds (mean −0.031). Against the nearest measured
  point it is weaker: it ties uniform 0.5 on seeds 42/43 (+0.009, +0.000) and wins on seed 44 (−0.024)
  while using 10% fewer FLOPs.
- Caveat: the draw-scaling curve is convex (flat near full draws, steep near a quarter), so a straight
  line between 0.5 and 0.25 overstates the curve's loss and flatters c-hubs. The honest statement is
  "c-hubs matches uniform 0.5× draws at ~10% fewer FLOPs", not a clear win.
- Seeds 43/44 ran on A6000 (no L40S was free); the loss comparison is within each job.

## Files

`*/comparison.txt` (all arms of a job, from `compare_runs.py`), `*/<arm>/{config.json,metrics.jsonl,
result.json}`, `*/<arm>.log`, `commit.txt`, `gpu.txt`, `nvidia-smi.txt`, the job logs, and the sbatch
scripts that ran them (`fastgrid_any.sbatch`, `chubs_seed_any.sbatch`; "any" = any of
A6000/L40S/L40). Checkpoints were deleted after the runs finished (`cleanup_checkpoints.sh`). All runs
are also in W&B (`dyf2101-columbia-university/dust-hpml`, groups by directory).
