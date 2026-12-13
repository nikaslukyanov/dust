# P2 training: reward baselines at population 256

At equal forward passes and equal training time, replacing the stock chunk-mean reward baseline
lowered held-out loss on all three paired seeds. `running` lowered selected-checkpoint test loss by
0.057 ± 0.013 and `clean` by 0.064 ± 0.010 (mean ± sample SD of paired deltas).

The pass rule was written before the jobs were submitted ([protocol](PROTOCOL.md)). `running` meets it:
best validation loss within the stock arm's training time is lower on 3/3 seeds, and the mean delta
(−0.0511) is 5.4 times its standard error (0.0095).

## Protocol

Three L40S jobs (14385138–14385140), one per seed, each ran all three arms on the same GPU with the arm
order rotated. Source: a frozen archive of `eaa7954`. Every arm used the stock 1M recipe at population
256 (learning rate 0.25, momentum 0.95), 61 updates, cached suffix and no `--fast`. Within a seed the
configurations differ only in `--reward-baseline`; `scripts/p2_training.py` checks this.

- `mean`: stock chunk-mean centering (control).
- `running`: per-token mean of earlier chunks in the same call (treatment).
- `clean`: no centering beyond the clean loss (ablation).

Both alternatives are scaled by (1 − 1/n) to match the expected step size of `mean`.

CPU job 14385137 gated the training jobs. It passed 27 tests, bit-for-bit checkpoint/resume for `running`
and `clean`, and the leave-one-out identity r_i − mean(r_−i) = n/(n−1) × (r_i − mean(r)).

## Results

| Seed | Arm | Best val | Val within stock time | Test at best val | Training, s |
|---|---|---:|---:|---:|---:|
| 42 | mean | 6.0751 | 6.0751 | 6.0602 | 492.5 |
| 42 | running | 6.0101 | 6.0209 | 5.9945 | 492.8 |
| 42 | clean | 6.0062 | 6.0192 | 5.9898 | 492.7 |
| 43 | mean | 6.0989 | 6.0989 | 6.0837 | 492.7 |
| 43 | running | 6.0330 | 6.0330 | 6.0208 | 492.6 |
| 43 | clean | 6.0271 | 6.0271 | 6.0137 | 492.6 |
| 44 | mean | 6.0724 | 6.0724 | 6.0601 | 491.2 |
| 44 | running | 6.0289 | 6.0391 | 6.0173 | 491.7 |
| 44 | clean | 6.0197 | 6.0197 | 6.0075 | 491.1 |

Paired deltas, mean ± sample SD over three seeds. Negative is better.

| Comparison | Best val | Val within stock time | Test | Seeds lower |
|---|---:|---:|---:|---:|
| running − mean | −0.0581 ± 0.0127 | −0.0511 ± 0.0165 | −0.0571 ± 0.0125 | 3/3 |
| clean − mean | −0.0645 ± 0.0103 | −0.0601 ± 0.0102 | −0.0643 ± 0.0102 | 3/3 |
| clean − running | −0.0064 ± 0.0026 | not computed | −0.0072 ± 0.0025 | 3/3 |

Mean training time differs from stock by 0.05% or less and analytic FLOPs are identical. Where an arm ran
a fraction of a second longer than stock, its last evaluation falls outside the time cap, so the capped
column uses the one before it.

## Limits

- One model, one training horizon (1M tokens) and one population (256). The frozen diagnostics show much
  smaller gains at 1024 and 4096, and `clean` loses writer and hidden alignment there on a trained
  checkpoint. [Frozen diagnostics](../p2-reward-baselines/README.md)
- The learning rate and momentum were tuned for `mean` and not retuned for any arm.
- `clean` beating `running` was not a planned test. The gap is small, though consistent in sign.
- The planned frozen check at the 10M backprop checkpoint has not run, and the frozen diagnostics use one
  batch. The training result does not depend on either.
- Best checkpoints fall at step 60 or 61 of 61, so no arm had converged.

## Files and reproduction

Each `seed<S>/<arm>/` holds `config.json`, `metrics.jsonl` and `result.json`. Checkpoints stay on the
cluster. `sha256.txt` records the source, data and script hashes, and `jobs.txt` the Slurm job IDs.

```bash
python scripts/p2_training.py results/p2-training --json comparison.json
```
