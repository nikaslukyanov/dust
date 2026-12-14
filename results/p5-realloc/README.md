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

Merge: `python new_implementation/marginal_allocation.py --merge results/p5-realloc/check-merged
results/p5-realloc/check-seeds0-15/probe results/p5-realloc/check-seeds16-31/probe`.
