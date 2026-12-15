# P5 decision step: budget-matched reallocation (hidden.0 -> embedding)

Source: the 10-update multi-step probe (`results/p5-marginal`, first 8 seeds) ranked the token
embedding at ~0.00048 dev-loss drop per TFLOP, about 3x any other group, and early MLP hidden layers
lowest (0.00003). One embedding draw and one block-0 draw cost the same (1.117 TFLOP, both rerun the
whole stack), so moving draws between them keeps modeled FLOPs identical (checked with
`accounting.analytic_cost`, and in `test_marginal_allocation.py`).

| Arm | embedding | hidden.0 | Everything else |
| --- | ---: | ---: | --- |
| base (paper recipe, 1M / p256) | 10 | 38 | unchanged |
| shift10 | 20 | 28 | unchanged |
| shift20 | 30 | 18 | unchanged |

## Reserved-row check (passed)

Setup: seed 42 model after 30 stock updates; each arm runs 10 updates on the next training batches
with per-group noise streams (paired across arms); dev loss on the **reserved** validation rows
32..63, which the probe never used. 32 noise seeds (jobs 14398059 and 14398060, L40S, 35 min each,
`--fast`). Pass rule set before the run: a shift lowers loss with z <= -2.

| Arm | Dev-loss change vs base after 10 updates | z | Seeds better | Estimate time vs base (10 updates) |
| --- | ---: | ---: | ---: | ---: |
| shift10 | -0.00271 ± 0.00013 | -20.4 | 32 / 32 | -0.11 s |
| shift20 | -0.00340 ± 0.00017 | -19.7 | 32 / 32 | -0.23 s |

Both shifts pass. The gain grows less than linearly (shift20 is not twice shift10), as diminishing
returns predict. The shifted recipes are also slightly faster on the GPU at equal modeled FLOPs.

Caveat: this is a 10-update window from one training state. Method B's variance policy also moved
draws to the embedding and lost over full training (+0.093 test). The 3-seed training runs
(`train-seed{42,43,44}`: base, shift10, shift20, `scripts/p5_realloc.sbatch REPO train SEED`) decide
whether the gain survives 61 updates.

## Full training (shift20 confirmed)

61 updates at 1M tokens, `--fast`, L40S, identical FLOPs per update in every arm. Change = arm test
loss - base test loss on the same seed (test at the best validation checkpoint).

| Runs | Seeds | shift10 change | shift20 change | shift20 better |
| --- | --- | ---: | ---: | ---: |
| Insomnia (`train-seed*`, this folder) | 42-44 | -0.0250 ± 0.0203 | **-0.0467 ± 0.0080** | 3 / 3 |
| Modal ([`results/p5-verify`](../p5-verify/summary.txt)) | 42-46 | -0.0229 ± 0.0209 | **-0.0460 ± 0.0076** (t -13.6) | 5 / 5 |

(mean ± SD over seeds.) On Modal, the pass rule fixed in advance (`p5_summary.py`) confirms shift20
and not shift10 (t -2.44, needed -2.78), although shift10 was better on all 5 seeds. Base test loss
on the same seed agrees across the two run sets to within 0.001 (seed 43: 6.0856 vs 6.0846). Step
time is 0.4-0.9% lower in the shifted arms. Unlike method B, which also moved draws to the
embedding but cut others, this keeps the budget exactly and takes the draws from the group the
probe ranked lowest per TFLOP.

W&B: every run is in `dyf2101-columbia-university/dust-hpml`. The Insomnia runs are in group
`p5-realloc` (ids in each `wandb_id.txt`). The Modal runs are in groups `p5-verify/seed*`.
`scripts/p5_wandb_organize.py --apply` (needs a W&B admin role) puts them all in `p5-realloc` with
shared tags and fields.

Merge: `python new_implementation/marginal_allocation.py --merge results/p5-realloc/check-merged
results/p5-realloc/check-seeds0-15/probe results/p5-realloc/check-seeds16-31/probe`.
