# Exact credit inside a block: protocol (written before any result of this run)

Branch `exact-local-credit`, from `main` at `2432c11`.

## Question

DUST spends draws on three things that can be computed in closed form from what the estimator already
holds. Does computing them exactly give a lower loss, a faster update, or both?

| Part (`--exact`) | Stock estimate | Exact replacement |
|---|---|---|
| `head` | 1,024 draws on vocabulary slabs | softmax minus target through the logit cap |
| `hidden` | 110 draws per update on the 2,048-wide `mlp.c_fc` outputs | each block's `mlp.c_proj` writer error through `c_proj`'s transpose and the relu² derivative |
| `hubs` | 26 draws per update on the attention outputs | each block's `attn.c_proj` writer error through `c_proj`'s transpose |

No backward pass crosses a block boundary: credit across blocks is still estimated by perturbation only.
This is the same kind of step as `--local-credit exact` (P3, merged) and `reassemble()`. It is reported
as "exact credit inside a block, perturbation across blocks", separately from the pure estimator.

Why it might help (from measurements already in the repo, not from this run):
- The noise of a perturbed site grows with its width. At population 256 the 2,048-wide hidden layers reach
  cosine 0.23 to backprop and the 512-wide writers 0.35 with the same draws (probes, update 61).
- Hidden draws are half of the direct phase's draws, the largest phase of the update.
- The attention internals are scored against targets built from 2 to 6 draws per block; the writers of
  the same blocks have 2 to 38. P3 found exact attention credit improves when its targets improve.

## Setup shared by every arm

- One NVIDIA L40S per job, checked at job start. One job per seed; every arm of a seed runs in that job.
- 8-layer, 512-wide GPT, FineWeb 1M tokens, population 256, stock recipe, bf16 autocast, gradient probe
  against fp32 backprop every 10 updates. Batch 8 × 2,048 and 61 updates unless the arm says batch 4
  (then 122 updates over the same sequences in the same order).
- Every arm runs from one frozen `git archive` of this commit with
  `--fast --reward-baseline running --site-resume` (the stack of `results/fast-stack`).
- Arm order rotates by seed. Before the timed arms, each arm's configuration runs 2 discarded updates.

## Job 1: training arms (seeds 42–46)

| Arm | Extra flags | Question |
|---|---|---|
| `base` | none | control |
| `head` | `--exact head` | exact head alone |
| `hidden` | `--exact hidden` | hidden from the writer error alone |
| `local` | `--local-credit exact` | control for `hubs`: P3's exact attention credit with the stock targets |
| `hubs` | `--local-credit exact --exact hubs` | attention targets from the writer error |
| `all` | `--local-credit exact --exact head hidden hubs` | the three together |
| `all2x` | `all` + `--direct-scale 2` | the freed time spent on twice the writer draws |
| `b4` | `--batch-size 4` | control for the batch-4 arms |
| `all-b4` | `all` + `--batch-size 4` | the freed time spent on twice the updates |
| `all2x-b4` | `all2x` + `--batch-size 4` | both |

Outcome: test loss at the best validation loss (`result.json`), paired with `base` of the same seed.
Time: `train_seconds` at the last update, and the median `step_host_ms` over updates 5 onward.

Rules, fixed now. With five seeds the paired t threshold is 2.776.
1. **Lower loss.** An arm is confirmed better than its control if the mean paired change is negative,
   t ≤ −2.776, and at most one seed is worse. Controls: `base` for every arm; also `local` for `hubs`
   and `b4` for `all-b4` and `all2x-b4`.
2. **Same loss, less time.** `hidden` and `all` pass if the mean paired change plus 2.776 standard errors
   is at most +0.015 (about one seed-to-seed SD of `base`) and the median update time is lower than
   `base` by at least 20% (`hidden`) or 30% (`all`) on every seed.
3. **Dominates.** An arm dominates `base` if rule 1 holds against `base` and its `train_seconds` is no
   larger than `base`'s on every seed.
4. An arm with fewer than five finished seeds gets no verdict.

Predictions (to be compared with the result, not used by the rules): `head` cosine 1.00; `hidden` cosine
near the writers' (about 0.33); `all` update time about 40% below `base`.

## Job 2: what is each group's gradient worth? (seeds 42–44, descriptive)

Same setup as `base`. For each group G in head, embedding, writers, hidden, attention (q, k, v, gate, ve
together) and scalars, two runs: `oracle-G` gives G the fp32 backprop gradient (`--oracle`), `freeze-G`
gives it a zero gradient (`--freeze`); every other group keeps DUST's estimate. Plus `base` and
`oracle-all`. An oracle run is not forward-only and its time is not reported.

Reported per group: loss change against `base` when frozen and when exact, and the share captured,
(frozen − base) / (frozen − oracle). No pass rule. The table ranks where a better gradient can still buy
loss, and where it cannot. Caveat: the learning rates were tuned for DUST's noisy estimates.

## Job 3: is there signal to pool or to filter? (seed 42, gate for two further changes)

`new_implementation/stream_structure.py` on the initial weights and on `base`'s best weights, validation
rows 0–23 in three batches (fit on two, score on the third), against autograd.

- **Pooling across depth** is built and tested only if the forward-only Wiener weights raise the mean
  squared cosine of the stream-site errors by at least 1.25× on the trained weights.
- **Low-rank filtering** is built and tested only if projection on the top-k directions of other batches'
  estimates does the same for k = 16, 32 or 64.

## Later stages, each with its own addendum before it runs

Filters that pass job 3; the speed changes from the profiler trace (one matmul for q, k, v; remaining
eager operations compiled; a measured GEMM ceiling); the best arm against `base` at 10M tokens.

## Cost accounting

`--exact` sets the replaced parts' draw counts to 0, so the analytic FLOP columns count no work for them.
The exact steps themselves (one matmul per block for `hidden` and `hubs`, one softmax for `head`) are not
in the analytic model. Wall time on the L40S is the cost measure of this protocol.

## Addendum 1: pooling across depth (written after job 3, before any pooling run)

Job 3 finished first (`structure-seed42`). On the trained weights the true errors of neighbouring stream
sites have cosine 0.958, and the forward-only Wiener weights raise the mean squared cosine of the
per-token error estimates 9.25× (gate: 1.25×), the same as weights fitted against the truth (9.31×). The
gain is largest where the recipe gives few draws: block 7's writers go from cosine 0.03 to 0.29. Low-rank
projection also passes on the trained weights (4.36× at rank 8) but loses on the initial weights (0.12×),
so it is not built now.

`--pool-stream` builds the pooling filter into the estimator (`DUST.pool_stream`): weights from the
statistics of earlier updates, each pooled row rescaled so that its component along the site's own true
error keeps the plain estimate's expected size. With `--exact hidden hubs` the hidden and attention-target
errors are computed from the pooled writer errors.

Job 4 (seeds 42–46, same setup and rules as job 1):

| Arm | Extra flags | Controls |
|---|---|---|
| `base` | none | |
| `pool` | `--pool-stream` | `base` |
| `all` | as in job 1 | `base` |
| `all-pool` | `all` + `--pool-stream` | `base`, `all` |
| `b4` | `--batch-size 4` | |
| `all-pool-b4` | `all-pool` + `--batch-size 4` | `base`, `b4` |

Rule 1 (lower loss) and rule 3 (dominates `base`) apply to `pool`, `all-pool` and `all-pool-b4`.
Prediction: writer cosine at the probes at least 1.5× `base`'s; the largest loss gain of the campaign.
Known limit: the pooling statistics are not checkpointed, so these runs are not resumed.

## Addendum 2: exact gradients at the stock estimate's size (written after seeing part of jobs 1 and 2)

This addendum is a correction made after looking at results, so it is stated as one. While jobs 1 and 2
were running, their finished arms showed:

- `oracle-all` and `oracle-writers` diverge (validation loss near 10) on every seed that had finished.
- The exact head is unstable early on seed 43 in `head`, `all` and `oracle-head`, and `all-b4` blew up
  early on seed 45, while the same arms train well on other seeds (`all-b4` seed 46: test 5.695, against
  5.837 for `b4`).

Cause: step size, not direction. The stock estimators are smaller than the true gradient by a known
factor, and the learning rates were tuned with them. `head_error` centers every reward on the batch mean
at its position, which removes 1/batch of each token's own signal (expected size 0.875 at batch 8, 0.75
at batch 4). The direct draws keep the chunk-mean factor 1 − 1/nrep = 0.5 under every reward baseline.
Measured on the toy model over 40 estimates: head 0.87 at batch 8 and 0.73 at batch 4; writers, hidden
and embedding 0.37 to 0.45. So the exact head stepped 14% (batch 8) or 33% (batch 4) further than the
tuned size, and the oracle's backprop gradients about twice as far.

Change (commit of this addendum): `exact_head_error` is scaled by 1 − 1/batch, and `--oracle` gradients
by the size of the estimate they replace (1 − 1/batch for the head, 1 for the scalars, 1 − 1/nrep
otherwise). `hidden`, `hubs` and `--pool-stream` were already at the stock size, because they are computed
from the writer estimates. A test checks the head's factor against the mean of 30 stock estimates.

Job 1's `hidden`, `local`, `hubs` and `b4` arms and job 2's `freeze-G` arms do not use the changed code
and stand. Job 1's arms with the exact head, and job 2's oracle arms, are reported as measured, labelled
"full-size", and are not used for verdicts. Job 4 (addendum 1) was stopped before it finished, because
its `all` arms had the full-size head.

Job 5, `train2` (seeds 42–46, same setup and rules as job 1): the verdicts for the exact head, the three
parts together and pooling come from this job only.

| Arm | Extra flags | Controls |
|---|---|---|
| `base` | none | |
| `head` | `--exact head` | `base` |
| `all` | `--local-credit exact --exact head hidden hubs` | `base` |
| `all2x` | `all` + `--direct-scale 2` | `base` |
| `pool` | `--pool-stream` | `base` |
| `all-pool` | `all` + `--pool-stream` | `base`, `all` |
| `b4` | `--batch-size 4` | |
| `all-b4` | `all` + `--batch-size 4` | `base`, `b4` |
| `all-pool-b4` | `all-pool` + `--batch-size 4` | `base`, `b4` |

Rules 1, 3 and 4 apply to every arm; rule 2 (same loss, at least 30% less update time) to `all`.

Job 6, `oracle2` (seeds 42–44, descriptive): `base`, `oracle-all` and `oracle-G` for the six groups, with
the scaled gradients. The frozen column of the table comes from job 2.

If an arm is still unstable at the stock size, that is a result: it is reported, and no further change to
the estimator is made under this protocol.

## Addendum 3: spending the cheaper, cleaner update (written after jobs 1–5, before job 7)

Job 5 finished: every arm passed rule 1 on all five seeds, and the best, `all-pool-b4`, reached test
5.660 against 6.008 for `base` (−0.349 ± 0.013) in 88 s of training against 189 s. Job 2's frozen runs
show where the loss comes from at this scale: freezing the head costs 2.27, the embedding 0.18, the 16
mixing scalars 0.13, the hidden layers 0.02, the attention internals 0.00, and the writers −0.02.

Two questions follow.

1. **Can the update's lower cost and noise buy more?** Smaller batches (more updates over the same
   tokens), twice the writer draws, or a learning rate 1.5× the recipe's.
2. **How much of the gain is the blocks learning, and how much is more and better head and embedding
   updates?** Two controls at batch 4: the exact head alone, and the exact head with every block matrix
   frozen.

Job 7, `train3` (seeds 42–46, same setup as job 1; batch B runs 61 × 8 / B updates over the same sequences):

| Arm | Flags on top of the shared ones | Compared with |
|---|---|---|
| `base` | none | |
| `all-pool-b4` | `--local-credit exact --exact head hidden hubs --pool-stream --batch-size 4` | `base` (repeat of job 5) |
| `all-pool-b2` | the same at `--batch-size 2` | `all-pool-b4`, `base` |
| `all-pool-b1` | the same at `--batch-size 1` | `all-pool-b4`, `base` |
| `all2x-pool-b4` | `all-pool-b4` + `--direct-scale 2` | `all-pool-b4`, `base` |
| `all-pool-b4-lr15` | `all-pool-b4` + `--lr-scale 1.5` | `all-pool-b4`, `base` |
| `all-pool-b2-lr15` | `all-pool-b2` + `--lr-scale 1.5` | `all-pool-b4`, `base` |
| `head-b4` | `--exact head --batch-size 4` | `all-pool-b4`, `base` |
| `frozen-b4` | `--exact head --freeze writers hidden q k v gate ve --batch-size 4` | `all-pool-b4`, `base` |

Rules: rule 1 against `all-pool-b4` and against `base`, and rule 3 (dominates `base`), as in job 1. The two
controls are descriptive: `all-pool-b4` − `frozen-b4` is what block learning is worth with this estimator,
`head-b4` − `frozen-b4` what it is worth with the stock one. A frozen arm still runs its draws, so its
time is not a result. An unstable arm is reported as unstable; nothing is retuned.

Notes fixed now: at batch 1 the stock head estimate has no batch centering, so the exact head is at full
size there, as the stock one is. The 10M-token check of the best arm is not in this job: the 10M training
file is not on this machine.

### Job 7, first attempt, and its rerun (written after the first attempt stopped)

`all-pool-b1` ended in a non-finite estimate on seeds 42, 44, 45 and 46 (validation loss rising from
about update 170 to 250 of 488) and finished only on seed 43 (test 5.704). The job script stopped at the
first failed arm, so those four seeds lost the arms that came after it in their order. That is a flaw of
the script, not of the arms. The estimator source is unchanged; `scripts/exact_credit.sbatch` now marks a
failed arm (`ARM/FAILED`), keeps its log and continues. Job 7 is rerun from this commit on all five seeds
with the same nine arms and rules. The first attempt's finished arms are kept as `train3-attempt1` and
are not used for verdicts. `all-pool-b1` is reported as unstable, as the addendum said it would be.

## Addendum 4: the best arm at 10M tokens (written after jobs 1–7, before any 10M run)

Every result so far is one pass over 1M tokens, where the freeze runs show the output head doing almost all
of the learning (frozen head +2.27, every block matrix frozen about +0.09 at batch 4). At 10M tokens the
run is ten times longer and the blocks have time to matter, so the 1M ranking may not hold. This job asks
whether it does.

Job 8, `train10m` (seeds 42–44, one L40S per seed, arm order rotated by seed):

| Arm | Flags on top of the shared ones | Compared with |
|---|---|---|
| `base` | none | |
| `b4` | `--batch-size 4` | `base` |
| `all-pool` | `--local-credit exact --exact head hidden hubs --pool-stream` | `base` |
| `all-pool-b4` | the same at `--batch-size 4` | `base`, `b4` |

Setup: `--tokens 10M --population 256` with that scale's stock recipe (learning rate 0.175, momentum 0.95,
610 updates at batch 8, 1,220 at batch 4 over the same sequences in the same order) and the shared flags
`--fast --reward-baseline running --site-resume`. The gradient probe runs every 100 updates at batch 8
and every 200 at batch 4, six per run. Nothing is retuned for this scale: draw counts, the exact head's
size, the pooling decay of 0.7 and the batch-4 learning rate are the ones used at 1M. `train_10M.pt` is
built with the repo's `prepare_data.py` and must match the SHA-256 in
`results/baseline-three-seed/data-manifest.json` (`eae3a22f…1d45`) before any run starts.

Rules, fixed now:

1. **Lower loss.** As rule 1, at three seeds: the mean paired difference in test loss at the best
   validation loss is below 0, t ≤ −4.303 (two-sided 95% for 3 seeds), and the arm is worse on no seed.
2. **Dominates `base`.** Rule 1 and no more training time than `base` on every seed.
3. **The 1M result carries over** if `all-pool-b4` passes rule 1 against `base` and against `b4`. If it
   passes against `base` only, the gain at 10M is the smaller batch's and the estimator's part is not
   confirmed. If it fails against `base`, the 1M result does not carry over, and that is reported.

`all2x-pool-b4`, the lowest loss at 1M, is left out: it was 0.023 better than `all-pool-b4` for 66% more
training time, and three seeds would not resolve a difference of that size here. An arm that diverges is
reported as unstable and nothing is retuned.

Three seeds can only confirm a large effect: with the paired SD of 0.013 seen at 1M, a mean difference
has to be beyond about 0.03 to pass. A smaller true gain will read as "not confirmed", not as "absent".
