# P4, a learned prior for the reward baseline: protocol (written before any GPU result)

Branch `p4-learned-baseline`, on `main` with P2's reward baselines. One thing is learned: the starting
point of P2's `running` baseline (`--reward-baseline prior`, `new_implementation/learned_baseline.py`).
Per token, chunk k of a group's draws is centered on

    (kappa * f + rewards of the chunks before k) / (kappa + their count)

where f is a prediction of the token's mean reward made from the clean pass and kappa is a pseudo-count.
Neither sees the current chunk's noise, so the estimate's expectation is the same as `clean`'s and
`running`'s. Nothing else about the estimator, the recipe or the optimizer changes.

## Arms

| Arm | Flags | Role |
|---|---|---|
| `running` | `--reward-baseline running` | control: P2's default |
| `clean` | `--reward-baseline clean` | control: better than `running` at population 256 in P2 |
| `const` | `--reward-baseline prior --baseline-model prior-const.json` | the fixed rule: one level per group and block that follows the batch's mean loss, no token information |
| `token` | `--reward-baseline prior --baseline-model prior-token.json` | the learned rule: ridge regression on nine clean-pass token features |
| `oracle` | diagnostic only | the per-token mean reward measured from 64 extra draws as the prior: the ceiling |

Both priors are fitted once, on the development split, and their files are hashed and frozen before
any held-out estimate. Standardized features are clamped to +-4 and kappa to at most 256, so a batch
unlike the fitted ones moves the prediction by a bounded amount. (On the toy model an unclamped token
prior fitted at initialization wrecked training; the clamp was added before any GPU run.) The fixed rule is fitted offline too (two numbers per group); it replaces the
running per-site average of the plan, which would have needed new state in every checkpoint.

## Setup shared by every stage

One NVIDIA L40S per job, checked at job start. Source: a frozen `git archive` of one commit.
8-layer, 512-wide GPT, FineWeb 1M, population 256, batch 8, stock recipe (lr 0.25, momentum 0.95),
cached suffix, bf16, `--fast`. The learning rate was tuned for stock DUST and is not retuned.

## Split

| Role | Checkpoints | Validation rows | Perturbation seeds |
|---|---|---|---|
| Development (tape, fit, stage 0) | seed 42: initialization and after 20, 40 and 61 `running` updates | 0-7, 8-15, 16-23 | tape 500+, stage 0: 0-4 |
| Held-out (stage 2) | seeds 43 and 44 after 10, 30 and 61 `running` updates | 80-87, 88-95, 96-103 | 1000-1004 |

The checkpoints are made inside the frozen job by training `running` with `--fast`.

## Stage 0: is there anything to gain? (no learning)

Tape: 64 diagnostic draws per group, block and token on the 12 development units. Report per group
x = E[m^2] / E[V] (the share of reward variance a perfect baseline removes from `clean`), how much of
it is a per-group constant, the excess kurtosis of the rewards and the share of the squared centered
reward carried by the top 1% of (draw, token) pairs.

Then, at seed 42's last checkpoint, score `clean`, `running` and `oracle` from the same perturbation
seeds at the recipe's draw counts, and take each group's per-coordinate variance over the five seeds.

- **Stop** unless `oracle`'s variance is at or below 0.90 of the better control's in writers or in
  hidden. Prediction from P2's table: about 0.82 and 0.85.
- The biased reward-weighting branch is not built. It would open only if some group's excess kurtosis
  exceeds 1 or its top 1% of pairs carry more than 10% of the squared reward. Stage 0 reports both.

## Stage 1: fit (inside the frozen job)

Ridge regression per group from the tape's sufficient statistics; kappa from leave-one-unit-out
residuals. The fit's seconds and the tape's GPU seconds are reported apart from every timed update.

## Stage 2: frozen held-out gate

Every arm is scored on the six held-out checkpoints, three batches and five perturbation seeds, with
identical noise in every arm, against a strict FP32 backprop reference.

- **Primary metric:** relative squared error of the weight-gradient estimate (divided by its known
  shrink 1 - 1/nrep), equal-weight mean over the 24 writer and hidden matrices.
- For a treatment and a control, each perturbation seed gives the mean over checkpoints and batches of
  (control error - treatment error) / control error; the 95% Student-t interval is over the five seeds.
- A treatment **passes** if that interval is strictly above zero against `clean` **and** against
  `running`, no single checkpoint's interval lies entirely below zero, and the 95% interval of its
  estimate time over `running`'s is at or below 1.02.
- `token` goes forward only if its interval against `const` is also above zero. Otherwise the fixed
  rule is enough and the learned rule stops.
- **Stop** if no treatment passes. Bias is reported for every arm as the seed-mean estimate against
  backprop next to its own noise level.

## Stage 3: training

Arms: `running`, `clean` and whichever treatments passed stage 2. Seeds 42-46, one job per seed, all
arms on one L40S, arm order rotated by seed. 1M tokens, 61 updates. Seed 42 supplied the development
checkpoints, so it is reported but **the decision uses seeds 43-46**.

- **Primary metric:** best validation loss among evaluations finished within the `running` arm's
  training time for the same seed, treatment minus `running`, paired by seed.
- **Pass:** mean delta at or below -0.01, lower on all four decision seeds, and beyond 2x its SE.
- **Negative:** mean delta above -0.01. Otherwise inconclusive.
- Test loss at the validation-selected checkpoint is secondary.

## Limits known in advance

- One model, one horizon (1M tokens), one population (256).
- The expected ceiling is about -0.02 validation loss. With P2's paired SD of 0.013, four seeds give a
  standard error near 0.0065: an effect of -0.02 can pass, an effect of -0.01 cannot.
- Held-out checkpoints come from the same recipe as the development ones. The 10M backprop checkpoint
  the plan named as an out-of-distribution check is not on this account and is not scored.
- P2's baselines, and so this one, are only built for uncoded direct draws.
