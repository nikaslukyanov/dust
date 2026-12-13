# GPU-aware B and C: protocol (written before any GPU result)

Branch `gpu-aware-bc-v2`, on top of `main` with P2's reward baselines. Two changes are tested:

- **F2, `--site-resume`**: a writer, hidden or hub draw re-enters its start block at the first perturbed
  site from the clean pass's cached attention output, instead of rerunning that block's attention.
  The estimate is the same; only the time should change.
- **C1, `--multiplex-shared0`**: with c-hubs, the token embedding and the residual scalars ride block 0's
  coded passes (H8 columns 1, 2, 4, 7, 3), so the embedding and scalars phases disappear. This changes
  the estimate of those two groups.

Dropped before this run: the step-wide `global` baseline (P2's `running` is the same idea, merged and
tested) and the time budget B' (P5 and the batch-size results say draw counts are not the lever at 1M).

## Setup shared by every arm

- Source: a frozen `git archive` of one commit of the branch (`source/`, hash in `commit.txt`).
- One NVIDIA L40S per job, checked at job start. 8-layer, 512-wide GPT, FineWeb 1M, population 256,
  batch 8, 61 updates, stock recipe (lr 0.25, momentum 0.95), cached suffix, bf16, `--fast`.
- Same data order, perturbation seed, eval cadence (every 2 updates), probe and checkpoint intervals.
- The learning rate was tuned for stock DUST and is not retuned for any arm.

## Arms

| Arm | Flags | Role |
|---|---|---|
| `mean` | (none) | stock DUST, the paper's chunk centering |
| `running` | `--reward-baseline running` | **control**: the team's best merged estimator (P2) |
| `running-site` | `--reward-baseline running --site-resume` | F2 |
| `chubs` | `--multiplex hadamard --multiplex-hubs --multiplex-match-lr --direct-multiple 4` | C reference, as run at the midpoint |
| `cprime` | `chubs` flags `+ --multiplex-shared0 --site-resume` | C1 + F2 |

P2's baselines are only built for uncoded draws, so the coded arms keep the code's own centering.

## Stage 0: CPU gate (`scripts/bc_preflight.sbatch`)

Tests for site resume, pass sharing, reward baselines, training and checkpoints, and a bit-for-bit
resume check for `running-site` and `cprime` on the toy model. The GPU jobs depend on it (`afterok`).

## Stage 1: systems, 16 updates per arm (`scripts/bc_systems.sbatch`, seed 42)

Arms `mean`, `site`, `running`, `running-site`, `chubs`, `chubs-site`, `shared0`, `cprime`, each changing
one thing against its neighbour. Median step time over updates 4-16 and the per-phase seconds.
(Changed before any GPU result: runs write their weights to node-local scratch and keep only config,
metrics and result, because the cluster's shared disk was nearly full. No arm, metric or rule changed.)

- **F2 is exact** if `site` matches `mean`, and `running-site` matches `running`, to within 0.005
  validation loss at every evaluation (bf16 rounding; the noise is the same).
- **F2 saves time** if the median step time of `site` < `mean`, `running-site` < `running` and
  `chubs-site` < `chubs`.
- **C1 removes two phases** if `shared0` reports no embedding or scalars phase and its median step time
  is below `chubs`.

Stage 1 is one seed on one GPU: it gates stage 2 and gives the phase breakdown, not the final claim.

## Stage 2: training, seeds 42, 43, 44 (`scripts/bc_training.sbatch`)

One job per seed runs all five arms on the same L40S. Arm order rotates by seed (42: as listed;
43: starts at `running-site`; 44: starts at `cprime`).

Per run: best validation loss, test loss at that checkpoint, training seconds, median step time
(first 3 updates dropped), and **seconds to target**: training seconds at the first evaluation whose
validation loss is at or below the `mean` arm's best validation loss for the same seed.
All comparisons are paired by seed and reported as each delta, the mean, the sample SD and the SE
(`scripts/bc_compare.py`).

Decision rules, fixed now:

1. **F2 (`running-site` vs `running`)** passes if median step time is lower on 3/3 seeds, the mean
   saving exceeds 2x its SE, and best validation loss differs by at most 0.01 on every seed.
   It fails if any seed's validation loss differs by more than 0.02 (then it is not exact on GPU).
2. **C1 (`cprime` vs `chubs`)** passes if median step time is lower on 3/3 seeds with mean saving above
   2x its SE, and the mean best validation loss is not higher by more than 0.01.
3. **C against the new control (`cprime` vs `running`)**: `cprime` advances if it reaches the target on
   3/3 seeds and its seconds to target are lower on 3/3 seeds with mean saving above 2x its SE.
   If it is faster to target but its final best validation loss is higher than `running`'s by more than
   0.01 on average, the result is reported as a speed-for-loss trade, not a win.
   If it is not faster to target, C is negative against `running`.
4. `running` vs `mean` replicates P2 under `--fast`; it is reported, not decided here.

Test loss at the validation-selected checkpoint is secondary and does not affect the decisions.

## Limits known in advance

- One model, one horizon (1M tokens), one population (256), three seeds.
- Evaluations fall every 2 updates, so seconds to target has a resolution of about two step times.
- Best checkpoints at 1M tokens usually fall at the last update: no arm will have converged.
- The frozen-weight checks (`scripts/bc_frozen.sbatch`: code rate against `running/3`, and the bf16
  noise floor) need a trained checkpoint and are not part of this run.
