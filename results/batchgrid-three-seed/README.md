# Approach 1, three seeds: smaller DUST updates at the same tokens and FLOPs (2026-12-08)

`scripts/batchgrid.sbatch` and `scripts/backprop_batch.sbatch` at `2e367ac`. Population 256, 1M tokens
(the same 488 sequences in the same order for every arm of a seed), `--fast`, bf16. `--batch-size B`
splits the paper's 8-sequence update into 8/B updates of B sequences. Draw counts are per update, so
total DUST FLOPs are unchanged at full draws, and validation checks fall at the same token positions.
Test loss is at the best validation checkpoint. Per-seed files: [seed 42](../batchgrid-seed42/README.md),
`../batchgrid-seed43/`, `../batchgrid-seed44/`, `../bp-batch/`.

## DUST (the result)

| Arm | Batch | Updates | Draws | FLOPs | Seed 42 | Seed 43 | Seed 44 | Mean ± SD | Paired vs b8 | Best step |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| b8 (paper) | 8 | 61 | full | 100% | 6.0598 | 6.0508 | 6.0597 | 6.057 ± 0.005 | — | 61/61/61 |
| b8-half | 8 | 61 | 0.5× | 63% | 6.1034 | 6.1102 | 6.0968 | 6.103 ± 0.007 | +0.047 ± 0.011 | 61/60/61 |
| **b4** | 4 | 122 | full | 100% | 5.9048 | 5.8822 | 5.8658 | **5.884 ± 0.020** | **−0.172 ± 0.020** | 120/120/122 |
| b2 | 2 | 244 | full | 100% | 5.9404 | 5.9060 | 5.9476 | 5.931 ± 0.022 | −0.125 ± 0.017 | 232/240/244 |
| b4-half | 4 | 122 | 0.5× | 63% | 5.9291 | 6.1983 | 6.9024 | 6.343 ± 0.503 | unstable | 122/122/120 |

- **Batch 4 improves DUST by 0.172 ± 0.020 test at equal tokens and FLOPs, on all three seeds**
  (−0.155, −0.169, −0.194). That is about 12× the 3-seed SD of the baseline. Peak memory falls 45%
  (6.63 → 3.63 GiB, seed 42), and step count doubles at half the work per step.
- **Batch 2 is past the optimum** on every seed: better than batch 8, worse than batch 4.
- **Halving the draws at batch 4 is unstable.** Seed 42 was fine (5.929), but on seeds 43 and 44
  validation loss rose from about 7.5 at step 8 to 7.8–8.1 around step 30 before recovering slowly.
  The seed-42 claim that b4-half beats full DUST does not hold.
- **Learning rate ×0.7 at batch 4 hurt on seed 42** (+0.041) and was not repeated.

## Backprop at the same batch sizes (context, not a competitor)

| Batch | Seed 42 | Seed 43 | Seed 44 | Mean ± SD | Paired vs b8 | Best step |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 5.9407 | 5.9399 | 5.9459 | 5.942 ± 0.003 | — | 61/61/61 |
| 4 | 5.6630 | 5.6492 | 5.6519 | 5.655 ± 0.007 | −0.287 ± 0.009 | 120/122/122 |
| 2 | 5.6223 | 5.6259 | 5.6076 | 5.619 ± 0.010 | −0.324 ± 0.013 | 244/244/244 |

The batch-8 row reproduces our earlier backprop baseline (5.9423 ± 0.0033). Backprop also gains from
smaller batches at this budget, so the paper's batch of 8 is too large at 1M tokens for both methods.
Our goal is a better DUST, and the DUST gain above stands on its own. This table only shows the
mechanism: at 1M tokens, both methods are limited by the number of updates.

## Limits

- Seeds 43 and 44 ran as one job per arm on whichever GPU was free: L40S, L40 and RTX A6000 (see
  each job log). Losses are comparable across GPU types; **step times are not**, so timing comes from
  seed 42 only (one L40S job, [seed-42 README](../batchgrid-seed42/README.md)).
- 1M tokens only. At 10M (610 updates at batch 8) the update-count argument is weaker; untested.
- The `max |val diff|` lines in each `comparison.txt` pair validation records by step number, which
  are different token positions when the batch differs; ignore them.
- Checkpoints were deleted after the runs. All runs are in W&B
  (`dyf2101-columbia-university/dust-hpml`, groups `batchgrid-seed{42,43,44}` and `bp-batch`).
