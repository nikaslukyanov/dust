# Exact credit inside a block, and pooling across depth

Branch `exact-local-credit`. [Protocol](PROTOCOL.md), written before the runs, with four addenda written
before the runs they cover. Every job ran on one NVIDIA L40S from a frozen `git archive`; the commit is in
each folder's `commit.txt`. Model: the 8-layer, 512-wide GPT; data: FineWeb 1M tokens, and 10M tokens in job 8; population 256;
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

At 10M tokens (job 8, 3 seeds, the 10M recipe) the result carries over by the protocol's rule, at a
smaller size:

| Arm (3 seeds, 10M tokens) | Test loss | Change vs `base` | Training time | Update time |
|---|---:|---:|---:|---:|
| `base` | 5.206 | | 1,899 s | 3,115 ms |
| `b4` | 5.228 | +0.021 ± 0.003 | 1,850 s | |
| `all-pool` | 5.118 | −0.088 ± 0.003 | 934 s | −50.9% |
| `all-pool-b4` | **5.102** | **−0.105 ± 0.003** | **919 s** | |

Two things differ from 1M: batch 4 on its own is worse than `base` on all three seeds, and the pooled
writer estimate degrades during the longer run (see job 8).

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

## Job 8: the best arm at 10M tokens (`train10m-seed42` … `44`)

`--tokens 10M` with that scale's recipe (learning rate 0.175, 610 updates at batch 8, 1,220 at batch 4).
`train_10M.pt` was rebuilt with `prepare_data.py`; its SHA-256 equals the one in
`results/baseline-three-seed/data-manifest.json`. Nothing was retuned for this scale.

| Arm | Test loss | vs `base` | t | Worse | Train s | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `base` | 5.2064 | | | | 1,899 | |
| `b4` | 5.2276 | +0.0212 ± 0.0028 | +13.0 | 3 of 3 | 1,850 | worse than `base` |
| `all-pool` | 5.1181 | −0.0883 ± 0.0034 | −45.3 | 0 | 934 | lower loss, dominates `base` |
| `all-pool-b4` | 5.1017 | −0.1047 ± 0.0028 | −64.9 | 0 | 919 | lower loss than `base` and than `b4`, dominates `base` |

By addendum 4's rule 3 the 1M result carries over: `all-pool-b4` passes rule 1 against `base` and against
`b4` (−0.1259 ± 0.0003). Not in the rules, so descriptive: `all-pool-b4` − `all-pool` = −0.0164 ± 0.0010.

What changed against 1M:
- **The gain is smaller**: −0.105 against −0.349. At 1M about half of the gain was batch 4; here batch 4
  alone costs 0.021, so almost all of the 10M gain comes from the estimator (`all-pool` alone: −0.088).
- **The time saving is the same**: about half the training time of `base`.
- **The pooled writer estimate degrades in the long run.** Mean cosine with the backprop gradient over
  the three seeds, probes at updates 100–300 against probes at 400–600 (batch-8 updates; doubled at batch 4):

  | Arm | writers early | writers late | hidden early | hidden late | writers norm ratio, late |
  |---|---:|---:|---:|---:|---:|
  | `base` | 0.318 | 0.286 | 0.257 | 0.267 | 1.7 |
  | `all-pool` | 0.692 | 0.384 | 0.684 | 0.411 | 1.4 |
  | `all-pool-b4` | 0.214 | 0.138 | 0.234 | 0.084 | 4.2 (up to 9.3) |

  In `all-pool` the writers start at 0.69, as at 1M, and fall to about the stock level after update 300–500
  on every seed, with the estimate's norm growing from 0.7 to 1.4 times the true gradient's. At batch 4
  the pooled writer and hidden estimates are below the stock ones for the whole run. The embedding, which
  is pooled too, holds (0.63 → 0.60), and so do the attention internals. The loss still improves in both
  arms, so at 10M the gain is carried by the exact head, the embedding and the attention internals more
  than by the writers. The pooling weights were fitted and checked on 1M-scale weights only
  (`structure-seed42`); why they fail later in training has not been diagnosed.

## Loss per time at both scales (analysis of the runs above, no new runs)

**Time to reach the loss `base` ends at.** For each seed, the training seconds until an arm's validation
loss first reaches `base`'s best validation loss on that seed, as a speedup over `base`:

| Arm | 1M tokens (5 seeds) | 10M tokens (3 seeds) |
|---|---:|---:|
| `pool` | 1.05× | not run |
| `b4` | 1.46× | never reaches it |
| `all` | 2.16× | not run |
| `all-pool` | 2.22× (85 s against 189 s) | 3.43× (547 s against 1,878 s) |
| `all-pool-b4` | 3.82× (50 s) | 4.24× (448 s; per seed 4.66×, 4.35×, 3.70×) |

At 10M the lower final loss is worth more time than at 1M, because `base`'s curve is flat by then:
`all-pool` passes `base`'s final loss at about update 360 of 610.

**Where the 10M gain is made.** Validation loss minus `base`'s after the same number of tokens (mean of 3
seeds; the column is the batch-8 update):

| Arm | 50 | 100 | 200 | 300 | 400 | 500 | 610 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b4` | −0.248 | −0.160 | −0.061 | −0.017 | +0.005 | +0.016 | +0.020 |
| `all-pool` | −0.059 | −0.104 | −0.110 | −0.099 | −0.095 | −0.091 | −0.090 |
| `all-pool-b4` | −0.408 | −0.320 | −0.187 | −0.129 | −0.101 | −0.103 | −0.106 |

- **Batch 4 is an early-training gain.** It leads by 0.25 after 50 updates, the lead is gone by update 400,
  and it ends behind. A 1M run is 61 updates, which is why batch 4 looked like half of the gain there.
  With the stock learning rate, twice as many noisier updates stop paying once the loss flattens.
- **The estimator's lead is made in the first 200 updates and then held, not extended**: −0.110 at update
  200, −0.090 at the end. Those are the updates in which the pooled writer estimate is still accurate
  (cosine 0.69); the lead stops growing when it degrades. This is a coincidence in time across three
  seeds, not a tested cause.
- Two untested consequences: a batch size that grows during the run (4, then 8) should keep the early
  lead without the late cost, and a pooling that stays accurate should keep widening the gap after update
  200.

**GPU use and energy at 10M** (`gpu-samples.csv`, one sample a second over each arm's whole run, including
evaluation and probes; mean of 3 seeds):

| Arm | Wall time | GPU utilisation | Mean power | Energy per run |
|---|---:|---:|---:|---:|
| `base` | 1,995 s | 97% | 325 W | 180 Wh |
| `b4` | 1,936 s | 90% | 311 W | 167 Wh |
| `all-pool` | 1,018 s | 97% | 325 W | 92 Wh |
| `all-pool-b4` | 998 s | 90% | 315 W | 87 Wh |

The GPU is as busy in the faster arms as in `base`: the saving is fewer passes at the same utilisation,
so energy per run falls with time, by about half. Batch 4 runs at lower utilisation on two of three seeds
(86–87%), the cost of twice as many host-side update steps.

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

- Two scales, 1M tokens (5 seeds) and 10M tokens (3 seeds, four arms), both at population 256. Three
  seeds confirm only large effects, and the single changes (`all`, `pool`, `head`) were not run at 10M, so
  the 10M gain is not split by cause.
- Pooling across depth loses its writer and hidden accuracy late in a 10M run (job 8). It is not fixed here.
- The exact steps use the transpose of `c_proj` inside a block. They are not forward-only in the strict
  sense, and the results are reported separately from the pure estimator for that reason.
- The pooling statistics are not checkpointed, so a pooled run cannot be resumed exactly.
- The analytic FLOP columns count nothing for the exact steps. Wall time on the L40S is the cost measure.
- In the failed runs' logs, the launcher's storage path is shortened to `ROOT/`.
