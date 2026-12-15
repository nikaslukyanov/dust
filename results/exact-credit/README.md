# Exact credit inside a block, and pooling across depth

Branch `exact-local-credit`. [Protocol](PROTOCOL.md), written before the runs, with three addenda written
before the runs they cover. Every job ran on one NVIDIA L40S from a frozen `git archive`; the commit is in
each folder's `commit.txt`. Model: the 8-layer, 512-wide GPT; data: FineWeb 1M tokens; population 256;
every arm on top of `--fast --reward-baseline running --site-resume`.

**This is not the pure forward-only estimator.** Credit across blocks is still estimated by perturbation
only. Inside a block, three quantities are computed in closed form from what the estimator already holds,
the same kind of step as `--local-credit exact` (P3).

## Result

| Arm (5 seeds) | Test loss | Change vs `base` | Training time | Update time |
|---|---:|---:|---:|---:|
| `base` | 6.008 | | 189 s | 3,079 ms |
| `all` (exact head, hidden, attention targets) | 5.986 | −0.022 ± 0.011 | 89 s | −52.8% |
| `pool` (pooling across depth) | 5.940 | −0.068 ± 0.010 | 194 s | +2.6% |
| `all-pool` | 5.917 | −0.092 ± 0.009 | 95 s | −50.1% |
| `b4` (batch 4, stock estimator) | 5.838 | −0.170 ± 0.023 | 175 s | |
| `all-pool-b4` | **5.660** | **−0.349 ± 0.013** | **88 s** | |
| `all2x-pool-b4` (twice the writer draws, job 7) | **5.636** | **−0.372 ± 0.011** | 146 s | |

Every arm of job 5 passes the protocol's rule for a lower loss (paired t ≤ −2.776, no seed worse). All but
`pool` also take no more training time than `base` on any seed. `all-pool-b4` is lower than `b4` by
0.179 ± 0.013 in half of `b4`'s time.

## What was changed

| Flag | Stock estimate | Replacement |
|---|---|---|
| `--exact head` | 1,024 draws on vocabulary slabs | softmax minus target through the logit cap |
| `--exact hidden` | 110 draws per update on the 2,048-wide MLP hidden layers | each block's `mlp.c_proj` writer error through `c_proj`'s transpose and the relu² derivative |
| `--exact hubs` | 26 draws per update on the attention outputs | each block's `attn.c_proj` writer error through `c_proj`'s transpose |
| `--pool-stream` | each stream site's error estimated on its own | each replaced by a weighted sum of all 17 sites' estimates |

Each exact map reproduces backprop when it is given the exact writer error
(`new_implementation/test_exact_credit.py`).

**Why pooling works.** The embedding and each block's two writers all write into the same residual
stream. On trained weights the true errors of neighbouring sites have cosine 0.958, while their noise is
independent. The pooling weights are fitted forward-only: two half estimates from the same draws give the
signal's covariance without noise, the full estimate gives signal plus noise. Fitted that way they match
weights fitted against the truth.

## Job 3: is there signal to pool or to filter? (`structure-seed42`)

Per-token error estimates at the 17 stream sites against autograd, fitted on two validation batches and
scored on a third.

| Weights | Cosine of neighbouring true errors | Plain estimate, mean cosine | Pooled, mean cosine | Signal fraction, pooled / plain | With truth-fitted weights | Rank-8 projection |
|---|---:|---:|---:|---:|---:|---:|
| initial | 0.905 | 0.093 | 0.256 | 5.99× | 6.01× | 0.12× |
| trained (`base`, 61 updates) | 0.958 | 0.088 | 0.313 | 9.25× | 9.31× | 4.36× |

The gate was 1.25×. The gain is largest where the recipe gives few draws: block 7's writers go from cosine
0.03 to 0.29. Low-rank projection helps on trained weights but loses on the initial ones, so it was not
built. [Table](structure-seed42/stream_structure.txt).

## Job 1: single changes, with the exact head at full size (`train-seed42` … `46`)

| Arm | Change vs `base` | Update time | Verdict |
|---|---:|---:|---|
| `hidden` | +0.005 ± 0.010 | −35.7% | time rule passes; loss margin missed by 0.0015 (upper bound +0.0165, limit +0.015) |
| `local` (P3's exact attention credit) | +0.011 ± 0.010 | −8.7% | not lower; worse on 5 of 5 seeds |
| `hubs` | +0.004 ± 0.026 | −15.2% | not lower than `base` or `local` |
| `b4` | −0.170 ± 0.025 | | lower, and no more training time |

The arms with the exact head (`head`, `all`, `all2x`, `all-b4`, `all2x-b4`) diverged or stalled early on
seeds 43 and 45 (`head` seed 43: test 6.964) and are not used for verdicts. Cause, in addendum 2: the stock
head estimate is 1 − 1/batch of the true gradient and the learning rate was tuned with that size.

## Job 5: the verdicts (`train2-seed42` … `46`)

The exact head scaled to the stock estimate's size. Gradient cosines are to fp32 backprop, averaged over
the probes.

| Arm | Test loss | vs `base` | t | Update ms | Train s | head | writers | hidden | q | v |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 6.0083 | | | 3,079 | 189 | 0.861 | 0.373 | 0.249 | 0.038 | 0.031 |
| `head` | 5.9882 | −0.0200 ± 0.0114 | −3.92 | 3,013 | 185 | 1.000 | 0.391 | 0.264 | 0.037 | 0.036 |
| `all` | 5.9860 | −0.0222 ± 0.0114 | −4.36 | 1,453 | 89 | 1.000 | 0.379 | 0.308 | 0.323 | 0.536 |
| `all2x` | 5.9709 | −0.0374 ± 0.0157 | −5.32 | 2,479 | 152 | 1.000 | 0.467 | 0.393 | 0.419 | 0.633 |
| `pool` | 5.9400 | −0.0682 ± 0.0095 | −15.99 | 3,160 | 194 | 0.860 | 0.677 | 0.228 | 0.038 | 0.028 |
| `all-pool` | 5.9166 | −0.0916 ± 0.0086 | −23.70 | 1,535 | 95 | 1.000 | 0.694 | 0.638 | 0.541 | 0.759 |
| `b4` | 5.8381 | −0.1702 ± 0.0233 | −16.34 | 1,423 | 175 | 0.782 | 0.325 | 0.235 | 0.034 | 0.026 |
| `all-b4` | 5.7723 | −0.2360 ± 0.0210 | −25.14 | 680 | 84 | 1.000 | 0.295 | 0.257 | 0.272 | 0.442 |
| `all-pool-b4` | 5.6596 | −0.3487 ± 0.0125 | −62.14 | 711 | 88 | 1.000 | 0.521 | 0.476 | 0.441 | 0.608 |

Paired against other controls: `all-pool` − `all` = −0.069 ± 0.008; `all-b4` − `b4` = −0.066 ± 0.022;
`all-pool-b4` − `all-b4` = −0.113 ± 0.015.

Where the update's time goes (median seconds per update, mean over seeds, job 1):

| Arm | direct | local | scalars | embedding | hubs | head | update |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 2.126 | 0.363 | 0.163 | 0.112 | 0.203 | 0.073 | 3.060 |
| `all` | 1.036 | 0.104 | 0.163 | 0.113 | 0.000 | 0.009 | 1.444 |

## Jobs 2 and 6: what is each group's gradient worth? (`oracle-seed*`, `oracle2-seed*`, 3 seeds)

One group at a time gets a zero gradient (frozen) or the backprop gradient at the stock estimate's size
(exact); everything else keeps DUST's estimate. Test loss change against `base`.

| Group | Frozen | Exact |
|---|---:|---:|
| head | +2.273 ± 0.014 | −0.032 ± 0.005 |
| embedding | +0.180 ± 0.008 | −0.062 ± 0.008 |
| scalars (16 parameters) | +0.128 ± 0.010 | −0.002 ± 0.012 |
| hidden | +0.024 ± 0.010 | −0.007 ± 0.004 |
| attention (q, k, v, gate, ve) | +0.000 ± 0.002 | −0.008 ± 0.010 |
| writers | −0.023 ± 0.019 | unstable on 2 of 3 seeds (5.979, 7.215, 7.117) |
| every group | | unstable on 1 of 3 seeds (5.926, 7.457, 5.981) |

Reading:
- With the stock estimator at this scale, almost all of the loss comes from the head, the embedding and
  the 16 mixing scalars. Freezing the writers changes nothing and the hidden layers are worth 0.02, although
  their draws are about 70% of the update's time.
- The backprop gradient of the writers is unstable at the recipe's learning rate even at half size, so
  these runs give no ceiling for the writers.
- At full size (job 2) `oracle-all` diverged on all three seeds (+1.718 ± 0.017) and `oracle-writers`
  ended at +1.021 ± 0.782. Those runs are in `oracle-seed*` and are not in this table.

## Job 7: spending the cheaper, cleaner update (`train3-seed42` … `46`)

| Arm | Test loss | vs `base` | vs `all-pool-b4` | Train s | Verdict |
|---|---:|---:|---:|---:|---|
| `all-pool-b4` | 5.6596 | −0.3484 ± 0.0116 | | 87 | repeats job 5 (5.6596 there too) |
| `all2x-pool-b4` | 5.6361 | −0.3718 ± 0.0114 | −0.0234 ± 0.0036 | 146 | lower than `all-pool-b4` on 5 of 5 seeds; still less time than `base` |
| `all-pool-b2` | 5.6387 | −0.3693 ± 0.0383 | −0.0209 ± 0.0330 | 95 | not confirmed against `all-pool-b4` (t −1.41) |
| `all-pool-b2-lr15` | 5.6576 | −0.3503 ± 0.0852 | −0.0020 ± 0.0809 | 96 | not lower |
| `all-pool-b4-lr15` | 4 seeds: 7.361, 7.648, 7.649, 5.912 | | | | unstable: one seed non-finite, three far worse |
| `all-pool-b1` | 2 seeds: 5.778, 5.674 | | | 161 | unstable: non-finite on seeds 44, 45, 46 |
| `head-b4` (exact head, stock blocks) | 5.7578 | −0.2501 ± 0.0195 | | | control |
| `frozen-b4` (exact head, blocks frozen) | 5.7533 | −0.2546 ± 0.0165 | | | control |

What the controls say, at batch 4:
- **The stock estimator's block learning is worth nothing here.** `head-b4` − `frozen-b4` = +0.005 ± 0.008:
  training the blocks with the stock draws is no better than freezing them.
- **With exact credit and pooling the blocks do learn.** `all-pool-b4` − `frozen-b4` = −0.094 ± 0.011, and
  −0.117 ± 0.011 with twice the writer draws.
- So of the 0.349 gained over `base`, about 0.17 is batch 4, about 0.08 the exact head, and about 0.09 the
  blocks learning from better gradients.

The learning rate has no headroom: 1.5× is unstable at batch 4 and no better at batch 2. Batch 1 diverges on
most seeds. In the first attempt (`train3-attempt1`) batch 1 failed on seeds 42, 44, 45, 46 and the job
script stopped there; the rerun failed on 44, 45, 46, so which seeds survive is not reproducible run to run.

## GEMM ceiling on the L40S (`gemm-ceiling`)

The same bf16 `F.linear` calls the model makes, timed alone (`new_implementation/gemm_ceiling.py`).

| Matmul, 32,768 rows | TFLOP/s alone | TFLOP/s in the update's trace |
|---|---:|---:|
| q / k / v / attn.c_proj (512 → 512) | 176 | 164 |
| mlp.c_fc (512 → 2,048) | 181 | 192 |
| mlp.c_proj (2,048 → 512) | 185 | 197 |
| lm_head (512 → 4,096) | 158 | 193 |
| q, k and v as one matmul (512 → 1,536) | 139 | not built |
| 8,192² square (the card's practical ceiling) | 226 | |

The update's matmuls already run at what their shapes reach alone, about 80% of the card's practical
bf16 ceiling (226 TFLOP/s, against a nominal 362). Merging q, k and v into one matmul would be slower per
FLOP, so it was dropped. The time saved in this work comes from removing passes, not from faster kernels.

## Limits

- One scale: 1M tokens, population 256, 61 updates at batch 8. At 10M tokens the blocks matter more; that
  check has not been run (the 10M training file was not on the machine that launched these jobs).
- The exact steps use the transpose of `c_proj` inside a block. They are not forward-only in the strict
  sense, and the results are reported separately from the pure estimator for that reason.
- The pooling statistics are not checkpointed, so a pooled run cannot be resumed exactly.
- The analytic FLOP columns count nothing for the exact steps. Wall time on the L40S is the cost measure.
- In the failed runs' logs, the launcher's storage path is shortened to `ROOT/`.
