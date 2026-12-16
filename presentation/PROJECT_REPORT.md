---
title: "Compute-Efficient DUST: everything we did and what we found"
subtitle: "Team 27. Nikas Lukyanov, David Fu, Junyang Ma, Patrick Shen, Srabon Nath. Status: December 15, 2026"
---

## 1. Summary

DUST trains a transformer **without a backward pass**. It adds random noise inside the network, checks how the loss changes, and turns that into a gradient estimate. It works, but costs far more compute than backprop. We forked the public code and asked: **can DUST reach the same or better loss for less compute?**

We sort our work into two kinds of change:

- **Part A, saving time and compute.** The same update, computed faster or with less work. The test is that loss must not get worse.
- **Part B, better loss per update.** The same compute, spent so that each update helps more. The test is lower loss at equal FLOPs.
- **Both at once (section 6).** Exact credit inside each block plus pooling across depth halves training time *and* lowers loss. It uses the transpose of one matrix per block, so it is a hybrid, not purely forward-only, and we report it apart from the rest.

**What we found**

1. **Part A: an update now runs 3.02× faster** than with the public code's method (9.17 s to 3.04 s, 5 seeds). The speed work itself left loss unchanged.
2. **Part B: three changes clearly lower test loss at the same FLOPs.** Smaller batches: −0.172 (3 of 3 seeds). A better reward baseline: −0.057 (3 of 3). Moving 20 draws from block 0 to the token embedding: −0.046 (5 of 5, plus 3 of 3 in an earlier run).
3. **Our two original ideas did not work,** one of each kind. Shared forward passes saved a third of the time but cost loss. Adaptive draws made gradients look better on average but gave worse loss.
4. **Backprop still wins.** At 10M tokens it reached 4.990 test loss against stock DUST's 5.232, in about 1/88 of the training time. Our best 10M run (5.102, section 6) still takes about 16 times backprop's time.
5. **Both at once: exact credit inside a block plus pooling across depth (PR #22, hybrid).** On top of the fast path and running baseline, it lowered test loss by **−0.105 at 10M tokens in half the training time** (3 of 3 seeds), and by −0.349 at 1M with batch 4 (5 of 5). It reaches the control's final loss 4.2× sooner at 10M. This narrows the 10M gap to backprop from 0.242 to 0.112.
6. **The part B winners have not all been trained together.** No run combines the P5 draw shift with the others, so separate gains must not be added.

### Scoreboard, part A: saving time and compute

| Idea | Time or compute | Test loss | Seeds | Verdict |
|---|---:|---:|---:|---|
| Cached suffix (A) | 13.5% less step time | same | 3 | **Keep** |
| Fast path (`--fast`) | 49% less step time | same | 1 | **Keep** |
| Three later speed fixes | 24.1% less step time | same | 5 | **Keep** |
| Exact attention credit (P3) | 5.7% to 5.9% less time | same at 1M; −0.005 at 10M | 3 | **Keep** |
| Shared passes (C) | 34% less step time | +0.090 | 3 | Rejected |
| Shared passes with adaptive draws (D) | slightly more than C | worse than C | 3 | Rejected |
| Rewards from the next few layers only | about 3.5× cheaper draws | training unstable | toy | Rejected |

### Scoreboard, part B: better loss per update

| Idea | Test loss | Compute | Seeds | Verdict |
|---|---:|---:|---:|---|
| Batch 4 instead of 8 | **−0.172** | same FLOPs | 3 | **Keep** |
| Running reward baseline (P2) | **−0.057** | same | 3 | **Keep** |
| 20 draws moved to the embedding (P5) | **−0.046** | same FLOPs | 5 + 3 | **Keep** |
| Learned reward baseline (P4) | −0.009 vs `running` | 0.4% more time | 4 | Real, but below its preset bar |
| Adaptive draws (B) | +0.020 to +0.210 | 17% less to 3% more time | 3 | Rejected |
| Adaptive noise scale (P1) | not trained | same | gate only | Failed gate |

### Scoreboard, both at once: exact credit inside a block (hybrid)

Each row against `base` = fast path + running baseline + site resume, at batch 8.

| Idea | Test loss | Training time | Seeds | Verdict |
|---|---:|---:|---:|---|
| Exact credit + pooling + batch 4, 10M | **−0.105** | **−52%** | 3 | **Keep** |
| Exact credit + pooling, 10M | −0.088 | −51% | 3 | **Keep** |
| Exact credit + pooling + batch 4, 1M | **−0.349** | −53% | 5 | **Keep** |
| Exact credit + pooling, 1M | −0.092 | −50% | 5 | **Keep** |
| Pooling across depth alone, 1M | −0.068 | +3% | 5 | Keep, as part of the pair |
| Exact credit alone, 1M | −0.022 | −53% | 5 | Keep, as part of the pair |
| Batch 4 alone, 10M | +0.021 | −3% | 3 | Worse at 10M |

![Every multi-seed loss comparison, split by kind. Each row is measured against its own control, so rows cannot be added together.](figures/all-loss-results.png)

## Three-minute script

About 450 spoken words: about three minutes at a normal pace. Cut part 5 to its first two sentences if time is short. Show the headline chart below for parts 1 to 3, the exact-credit chart in section 6 for part 4, then the all-results chart in section 1 for parts 5 and 6.

**1. The question (20 s)**

> DUST trains a transformer without a backward pass. It adds random noise inside the network, checks whether the loss went up or down, and estimates a gradient from that. The problem is cost: each update needs hundreds of these noise trials. So we asked: can we get the same or better loss for less compute?

**2. Saving time (35 s)**

> First, make each update cheaper without changing what it computes. With the public code's method, one update took 9.2 seconds on an L40S. Ours takes 3.0.
>
> If the noise enters at layer five, layers one to four don't change, so we reuse them. Then we profiled. The GPU was busy 99 percent of the time, but ran at only about 13 percent of its peak. Much of the time went to copying data and tiny kernels. So we fused kernels and removed wasted conversions, with no change in loss.

**3. Better loss per update (40 s)**

> Second, spend the same compute better. Three changes lowered test loss at identical FLOPs, on every seed.
>
> DUST scores each noise sample against an average of just two samples, which is very noisy. Using all earlier samples lowered loss by 0.057. Moving 20 samples from the first block to the token embedding, where one sample is worth about three times more, lowered it by 0.046. And half the batch with twice the updates lowered it by 0.17 at one million tokens.

**4. Both at once (45 s)**

> Our last change does both. Inside each block, some quantities DUST estimates with noise can be computed exactly from what it already has. And every layer writes into the same residual stream, whose errors at neighbouring layers point almost the same way, while their noise is independent. So we pool the estimates across depth.
>
> Together, at ten million tokens, that lowers test loss by 0.105 in half the training time, on all three seeds, and reaches the old final loss four times sooner. One honest caveat: it uses one matrix transpose per block, so it is a hybrid, not pure forward-only.

**5. What didn't work (25 s)**

> Our two original ideas both failed. Sharing one forward pass between layers saved a third of the time, but cost 0.09 in loss. Moving samples to the noisiest layers made gradients look better on average, but loss got worse. Choose by measured effect on loss, not by how good the gradient looks.

**6. Where that leaves us (25 s)**

> Backprop still wins. At ten million tokens it reaches 4.99; we went from 5.23 to 5.10, and from 88 times its training time to about 16. Batch 4 alone helped at one million tokens but hurt at ten million, so short runs can mislead.
>
> The takeaway: DUST is three times faster per update, and exact local credit with pooling halves training time again while lowering loss.

![Headline chart for the talk: the two kinds of gain.](figures/headline.png)

### If someone asks

- **Why not compare with the paper's speed?** Our 3.02× is against the public code's method, run from our repo. The public code leaves out the paper's speed optimizations, so we could not time that system.
- **Why is batch 4 better?** Our reading is that short runs are limited by the number of updates. We have not proven that.
- **Doesn't batch 4 help backprop too?** Yes, by more: 0.287 against 0.172. Batch 4 gives our best DUST loss at 1M tokens but widens the gap.
- **Adaptive draws also gave the embedding more samples. Why did P5 work?** B cut other layers chosen by gradient noise and changed the budget over time. P5 took draws only from the layer with the lowest measured loss gain per FLOP, kept FLOPs exactly equal, and fixed its pass rule before training.
- **How sure is P5?** Moving 20 draws beat the control on all 8 training runs, on two sets of machines. Moving 10 draws was better on every seed too, but missed its preset bar.
- **Why `running` and not `clean`?** `clean` is about 0.005 better at 256 draws. `running` is safer at larger sample counts: on the 10M model at 1,024 draws `clean` loses about twice as much gradient accuracy.
- **Does the P2 gain hold on unseen data and a better-trained model?** Yes, at 256 draws. On the 10M checkpoint and three held-out batches both baselines beat stock on every check and every seed. The gain is smaller on the 10M model (+0.03 to +0.05 writer cosine, against +0.06 to +0.09 at 1M).
- **Isn't exact credit just backprop?** Only inside a block: three quantities computed with the transpose of `c_proj`. Credit across blocks is still estimated by noise alone. We report it separately for that reason.
- **Why is the 10M gain smaller than at 1M?** At 1M about half the gain was batch 4, which only helps early in training; at 10M batch 4 alone ends 0.021 worse. Also, the pooled writer estimate loses accuracy after about update 300 of a 10M run. That is not diagnosed yet.
- **Why does pooling work?** Neighbouring residual-stream sites have true errors with cosine 0.958, but independent noise. The weights are fitted without backprop, from two half estimates of the same draws.
- **What about exact attention credit?** At 1M tokens it saves 5.7% of time with no clear loss change, and freezing those layers did the same. At 10M it is 5.9% faster and 0.005 better on 3 of 3 seeds, while freezing now costs 0.010.

### What not to say

- Do not add the gains together, or say backprop has been matched.
- Do not call exact credit plus pooling purely forward-only. It is a hybrid.
- Do not say gradient accuracy does not matter. The reward-baseline gain came from reducing gradient variance.
- Do not quote batch-size timings across seeds. Those runs used different GPU models.
- Do not claim a result from the equal-GPU-time runner (PR #16). Its comparison has not been run.

## 2. What we started from and what we added

**The original repo** held one estimator (`dust.py`), the model, data preparation, a tokenizer and a simple backprop baseline. Its README says it leaves out the execution optimizations used in the paper's full experiments. It had no tests, profiling, cost accounting or resumable checkpoints.

**Our fork** started on November 4, 2026. It now has over 380 non-merge commits, over 40 result folders and roughly 1,300 automated tests. We added:

- **Measurement:** gradient quality against backprop, FLOP counting, per-phase timing, a roofline model, profiler tools and W&B logging.
- **Safety:** exact resume, multi-GPU checkpoints, GPU preflight checks and archived evidence with checksums.
- **Methods:** every idea in the scoreboard, each behind its own option.

### How DUST works

1. Run the model once, normally. This is the **clean pass**.
2. Add random noise to one layer's output, rerun the rest of the model, and record how the loss changed. This is one **draw**.
3. Draws that lowered the loss point in a useful direction. Average many draws to estimate the gradient.
4. Take a normal SGD step.

| Term | Meaning |
|---|---|
| Population | Direct-loss draws per update. We mostly use 256; the paper goes up to 16,384 |
| Writers, hidden | The main projection layers of each block, where most draws go |
| Hubs | Attention outputs |
| Attention internals | Query, key, value and value-gate layers |
| Reward baseline | What a draw's result is compared against |
| Cosine | How closely the estimated gradient points the same way as backprop's. 1 is perfect, 0 is unrelated |
| Frozen test | Measures gradient quality on fixed weights, with no training |

### Setup

Unless stated otherwise: 8-layer, 512-wide GPT; FineWeb data with a 4,096-token vocabulary; batch 8 × 2,048 tokens; population 256; 1M training tokens (61 updates); one NVIDIA L40S; bf16. Test loss is taken at the best validation checkpoint. "±" is the sample standard deviation across training seeds.

**Project labels.** Our proposal used A (cached suffix), B (adaptive allocation), C (shared passes) and D (B plus C). The later round used P0 to P5.

## 3. Baselines: where DUST stands

### Our split of the update matches the original exactly

We split the original update into "estimate" and "apply" so each could be measured. On an L40S, two consecutive updates matched the original code **bit for bit**: losses, gradients, weights, momentum and random state.

### 1M tokens, three seeds

| Method | Step time | Test loss | Peak memory |
|---|---:|---:|---:|
| DUST, full replay (public code's method) | 9.273 ± 0.095 s | 6.068 ± 0.013 | 6.63 GiB |
| DUST, cached suffix | 8.018 ± 0.077 s | 6.067 ± 0.014 | 6.63 GiB |
| Backprop | 0.092 ± 0.001 s | 5.942 ± 0.003 | 4.88 GiB |

### 10M tokens, three seeds

| Method | Test loss | Training time | Needed compute |
|---|---:|---:|---:|
| Stock DUST | 5.232 ± 0.003 | 4,912 s | 163.9 PFLOP |
| Backprop | 4.990 ± 0.023 | 56 s | 2.0 PFLOP |

DUST was 0.242 ± 0.021 worse and took 87.6 ± 0.5 times as long. At 10M we later trained P3 (section 8) and exact credit with pooling (section 6), which reached 5.102 in 919 s.

![Training curves from the November campaigns, including the 10M-token comparison with backprop.](figures/training-comparisons.png)

### More draws give better gradients

Average cosine to backprop for the MLP layers:

| Population | Untrained model | After 1M tokens | After 10M tokens |
|---:|---:|---:|---:|
| 256 | 0.162 | 0.134 | 0.076 |
| 1,024 | 0.381 | 0.278 | 0.190 |
| 4,096 | 0.594 | 0.398 | 0.330 |
| 16,384 | 0.774 | 0.515 | 0.495 |

- **Cost grows with draws:** about 8 s per estimate at 256 and 528 s at 16,384, before the fast path.
- **At a given population, our trained checkpoints were harder** to estimate gradients for than the untrained model.
- **Our curves follow the paper's direction**, but not exactly. The largest gap is +0.119, for value layers at 16,384 draws. The paper's exact checkpoint and batch are not public, so we cannot test exact agreement.

![Gradient quality at the 10M checkpoint compared with the paper's published fitted curves.](figures/gradient-quality-10m.png)

## 4. Part A, saving time: 9.17 s to 3.04 s per update

| Stage | Median step | Change from previous | Energy, 61 updates |
|---|---:|---:|---:|
| Public code's method | 9.170 s | | 50.0 Wh |
| + cached suffix, fast path, running baseline | 4.005 s | −56.3% | 21.3 Wh |
| + keep relu² in bf16 | 3.360 s | −16.1% | 18.0 Wh |
| + compiled head phase | 3.158 s | −6.0% | 17.0 Wh |
| + site resume | **3.038 s** | −3.8% | **16.3 Wh** |

Five seeds, each comparison on the same GPU. The last three steps together cut step time by 24.1% ± 0.8 points and changed validation loss by only +0.0003 ± 0.0008. The rules were written before the run, and all passed. Across the whole chain loss also fell by 0.055, but that comes from the running baseline, not from the speed work.

**What each change does**

- **Cached suffix (A).** Noise at layer 5 cannot change layers 1 to 4, so reuse their saved results. This restores an optimization the paper used but the public code left out. Alone it saves 13.54% ± 0.13 points.
- **Fast path.** Compiles small operations together and uses faster attention kernels. Step time fell from 8.04 to 4.08 s with the same loss (6.0601 and 6.0599, one seed).
- **relu² in bf16.** Profiling showed one operation converting a large tensor to 32-bit and straight back, costing 0.48 s of a 3.58 s estimate.
- **Compiled head phase.** This phase launched 18,446 tiny GPU kernels, so the GPU sat waiting. It fell from 0.288 to 0.074 s.
- **Site resume.** Skips attention that a draw cannot affect. It removes 6.8% of FLOPs but saves only about 3 to 4% of time, because attention is already cheap on the fast path.

### What profiling taught us

- **The GPU was busy, but not mostly with matrix math.** In the original path it was active for about 99% of each estimate, yet reached only about 13% of its peak compute rate. The fast path raised it to about 25%, and the later fixes to about 30%.
- **Data movement dominated.** Copies and simple elementwise operations took most of the time. Direct draws were 59% to 74% of GPU time.
- **FLOPs do not predict time well.** Site resume is the clearest example.
- **Not resolved:** the cluster blocked hardware counters, so we cannot say exactly how the limit splits between compute and memory bandwidth.

![Where each update's time goes, for each speed change in order.](figures/profile-phases.png)

![How busy the GPU was, how much of its peak compute rate it reached, and energy per run.](figures/profile-utilization.png)

![GPU time by kind of kernel, before and after the fast path.](figures/profile-kernels.png)

![Real GPU activity from the profiler. In the output head, tiny kernels leave the GPU waiting.](figures/gpu-snapshots.png)

![Validation loss over training time, and for batch 4 against batch 8.](figures/training-curves.png)

## 5. Part B, better loss per update at the same compute

### 5.1 A better reward baseline (P2)

**Problem.** Stock DUST compares each draw with the average of its chunk. At population 256 a chunk holds only two draws, so that average is very noisy.

**Change.** `running` compares with the average of earlier chunks. `clean` uses only the clean loss.

| Seed | Stock | `running` | `clean` |
|---|---:|---:|---:|
| 42 | 6.0602 | 5.9945 | 5.9898 |
| 43 | 6.0837 | 6.0208 | 6.0137 |
| 44 | 6.0601 | 6.0173 | 6.0075 |
| **Change from stock** | | **−0.057 ± 0.013** | **−0.064 ± 0.010** |

- **FLOPs were identical** and training time matched within 0.1%.
- **`running` passed a rule fixed before launch.** `clean` was slightly better, but that comparison was not planned.
- **Why it works:** on frozen models, both cut gradient variance by 37% to 49% in the main layer groups.
- **It held on the fast path:** −0.057 ± 0.015 on the same three seeds.
- **It held on unseen data and at 10M (December 15).** A frozen check fixed before the runs tested the 10M backprop checkpoint, the 1M DUST checkpoint and an untrained model on three held-out validation batches. At 256 draws both `running` and `clean` beat stock on writer and hidden cosine in all 40 checks, each on 5 of 5 seeds. The gain shrinks as the model trains: +0.03 to +0.05 writer cosine at 10M, against +0.06 to +0.09 at 1M and at initialization. Two separate runs (outside L40S GPUs and the course cluster) agreed to 1e-9.
- **Limit:** the gain is a small-population effect. At 1,024 draws on the 10M model both baselines are worse than stock on every batch: `running` by 0.010 to 0.016 cosine, `clean` by 0.022 to 0.033. At 4,096 `running` is better again (+0.010) and `clean` is still worse (−0.035). So `running` is the safer choice at larger populations. At 256, P4 later confirmed that `clean` is about 0.005 better in training.
- **Also tested:** paired opposite noise (antithetic) gave little or no frozen gain at 256 and was clearly worse at larger populations.

### 5.2 Smaller, more frequent updates

Split each 8-sequence update into smaller ones. Data, order and total FLOPs stay the same.

| Batch | Updates | DUST test loss | Change | Backprop test loss |
|---:|---:|---:|---:|---:|
| 8 | 61 | 6.057 ± 0.005 | | 5.942 ± 0.003 |
| **4** | 122 | **5.884 ± 0.020** | **−0.172 ± 0.020** | 5.655 ± 0.007 |
| 2 | 244 | 5.931 ± 0.022 | −0.125 ± 0.017 | 5.619 ± 0.010 |

- **Batch 4 is best for DUST** on all three seeds and uses 45% less memory (measured on one seed).
- **Backprop gains even more**, so the DUST-to-backprop gap grows from 0.115 to 0.230.
- **Batch 4 with half the draws is unstable.** It looked good on seed 42 (5.929), then gave 6.198 and 6.902 on the others. This is why we repeat seeds.
- **Limit:** tested only at 1M tokens, with the stock reward baseline. Two seeds used mixed GPU types, so only their losses are comparable.

### 5.3 Moving draws to where they help most (P5)

**Question.** Which layer group lowers the loss most per extra draw, measured per FLOP?

**Probe.** Over 10 updates, an extra draw for the token embedding lowered held-out loss about 3 times more per TFLOP than any other group. Block 0's MLP hidden layer was lowest. Both kinds of draw rerun the whole network, so they cost exactly the same (1.117 TFLOP each). Moving draws from one to the other keeps FLOPs identical.

| Version | Embedding draws | Block-0 MLP hidden draws | Change in test loss | Seeds better |
|---|---:|---:|---:|---:|
| Stock recipe | 10 | 38 | | |
| Move 10 draws | 20 | 28 | −0.023 ± 0.021 | 5 of 5 |
| **Move 20 draws** | 30 | 18 | **−0.046 ± 0.008** | **5 of 5** |

- **Checked three ways:** a 10-update test on held-out rows (32 of 32 noise seeds better), three training seeds on the course cluster (−0.047 ± 0.008), then five seeds on rented L40S GPUs under a pass rule fixed before the runs (above).
- **Moving 20 passed that rule** (t = −13.6). Moving 10 was better on every seed but missed the bar (t = −2.4, needed −2.8).
- **FLOPs and update count were identical** in every pair, and step time was 0.4% to 0.9% lower.
- **Limits:** 1M tokens, batch 8 and the stock reward baseline only. It has not been combined with P2 or batch 4.

### Gap to backprop at matched settings

| Setting | DUST test loss | Backprop test loss | Gap |
|---|---:|---:|---:|
| 1M tokens, batch 8, stock DUST | 6.068 | 5.942 | 0.126 |
| 1M tokens, batch 8, `running` | 6.011 | 5.942 | **0.069** |
| 1M tokens, batch 4, stock baseline | 5.884 | 5.655 | 0.230 |
| 10M tokens, batch 8, stock DUST | 5.232 | 4.990 | 0.242 |
| 10M tokens, batch 4, exact credit + pooling (hybrid) | 5.102 | 4.990 | **0.112** |

## 6. Both at once: exact credit inside a block and pooling across depth (PR #22)

**This is not the pure forward-only estimator.** Credit across blocks is still estimated by noise alone. Inside a block, three quantities are computed in closed form from what the estimator already holds, using the transpose of `c_proj`, the same kind of step as P3. Each exact map reproduces backprop when given the exact writer error.

| Flag | Stock estimate | Replacement |
|---|---|---|
| `--exact head` | 1,024 draws on vocabulary slabs | softmax minus target through the logit cap |
| `--exact hidden` | 110 draws per update on the MLP hidden layers | each block's writer error through `mlp.c_proj`'s transpose and the relu² derivative |
| `--exact hubs` | 26 draws per update on the attention outputs | each block's writer error through `attn.c_proj`'s transpose |
| `--pool-stream` | each residual-stream site estimated on its own | a weighted sum of all 17 sites' estimates |

**Why pooling works.** The embedding and each block's two writers all write into the same residual stream. On trained weights the true errors of neighbouring sites have cosine 0.958, while their noise is independent. A diagnostic fixed before training found pooling raised the signal fraction 9.25× (gate: 1.25×). The weights are fitted without backprop: two half estimates from the same draws give the signal's covariance, the full estimate gives signal plus noise.

All arms run on top of `base` = fast path + running baseline + site resume, population 256, one L40S per seed, under a protocol written before the runs.

| Arm | 1M, 5 seeds: test loss | vs `base` | Train time | 10M, 3 seeds: test loss | vs `base` | Train time |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 6.008 | | 189 s | 5.206 | | 1,899 s |
| Batch 4, stock estimator | 5.838 | −0.170 ± 0.023 | 175 s | 5.228 | +0.021 ± 0.003 | 1,850 s |
| Exact credit | 5.986 | −0.022 ± 0.011 | 89 s | not run | | |
| Pooling | 5.940 | −0.068 ± 0.010 | 194 s | not run | | |
| Exact credit + pooling | 5.917 | −0.092 ± 0.009 | 95 s | 5.118 | −0.088 ± 0.003 | 934 s |
| **Exact credit + pooling + batch 4** | **5.660** | **−0.349 ± 0.013** | **88 s** | **5.102** | **−0.105 ± 0.003** | **919 s** |

- **Every arm passed the preset lower-loss rule at 1M.** At 10M both combined arms passed against `base`, and the batch-4 one also against batch 4 alone (−0.126).
- **Time to reach `base`'s final loss:** 3.8× faster at 1M and 4.2× at 10M with batch 4; 2.2× and 3.4× without.
- **The saving is fewer passes at the same GPU use** (about 97%). Energy per 10M run fell from about 180 Wh to about 90 Wh.
- **Batch 4 is an early-training gain.** At 10M it leads `base` by 0.25 after 50 updates, the lead is gone by update 400, and it ends 0.021 behind on all three seeds. A 1M run is only 61 updates.
- **The estimator's 10M lead is made in the first 200 updates, then held** (−0.110 at update 200, −0.090 at the end).
- **Open defect: pooling loses accuracy late in a 10M run.** The writers' cosine to backprop starts at 0.69 and falls to about 0.38 after update 300 to 500 on every seed (stock: 0.29). The embedding and attention internals hold. Not yet diagnosed.
- **What the blocks learn.** At batch 4 on 1M, training the blocks with stock draws was no better than freezing them (+0.005 ± 0.008). With exact credit and pooling the blocks learn: −0.094 against frozen blocks.
- **Not better:** `--exact hidden` alone missed its same-loss margin by 0.0015; learning rate 1.5× and batch 1 were unstable; batch 2 was not confirmed better than batch 4. Merging q, k and v into one matmul was slower per FLOP on the L40S, and the update's matmuls already run at about 80% of the card's practical bf16 ceiling.
- **A correction made after seeing results, disclosed in the protocol:** the first exact-head runs diverged on two seeds, because the stock head estimate is smaller than the true gradient by design. The exact head was scaled to match, and verdicts come from the reruns.

![Validation loss over training time, at 1M and 10M tokens.](figures/exact-credit.png)

## 7. Our original ideas, which did not work

### 7.1 Adaptive draw allocation (B, a part B idea)

**Idea.** Measure which layers have noisy gradients and move draws there. We tried a *variance* policy and an *agreement* policy.

| Version | Change in test loss | Training time |
|---|---:|---:|
| Variance, stock settings | +0.093 ± 0.015 | +2.7% |
| Agreement, stock settings | +0.210 ± 0.051 | −17.2% |
| Variance, after tuning | +0.020 ± 0.013 | +1.0% |

All were worse on 3 of 3 seeds. A 30-run pilot of budgets and update intervals, two rounds of single-seed variants and an optimizer search found no setting that reliably beat fixed allocation.

**Why it failed.** The variance policy sent most spare draws to the token embedding, whose learning rate is very high. Average gradient quality rose while loss got worse, so **that average was the wrong target**.

### 7.2 Shared forward passes (C, a part A idea)

**Idea.** Perturb several layers in one forward pass using sign codes, then separate their effects afterward.

- **Frozen tests were mixed.** At one matched setting, coding was worse than separate draws on an untrained model (−0.051 cosine) and better on a trained one (+0.038).
- **Simply using fewer draws was better.** On one seed at identical FLOPs, coding scored 6.125 and plain half-draw DUST 6.106.
- **The best version, `c-hubs`,** roughly matched half-draw DUST with about 10% fewer FLOPs. Against the running baseline it saves 33.9% of step time but loses 0.090 ± 0.018.
- **Adding block-0 pass sharing** cut step time another 11.5%, but missed its preset loss limit (+0.0113 against 0.01).

**Why it failed.** Each coded sequence reuses one noise direction per layer group. Fewer passes also means fewer independent directions.

### 7.3 Both together (D)

In a 16-update test on three seeds, adaptive coding was worse than fixed coding by 0.059 ± 0.048 test loss and took 2.2% more time. Our gate stopped a longer run. D did pass its correctness checks, including exact recovery on two GPUs.

### 7.4 Rewards from only the next few layers

Rerunning only the next two blocks would cut the cost of most draws about 3.5×. The math is correct when given the exact target, but DUST's own target is too noisy. Toy training reached a best validation loss of 6.03 against 2.07 for stock, so we never ran it on GPU.

## 8. The second round: P0 to P5

| Label | Question | Outcome | Status |
|---|---|---|---|
| **P0** | Can we screen ideas before spending training time? | Built a paired gradient-quality and cost gate | Merged, PR #14 |
| **P1** | Should noise size adapt during training? | Failed the gate, not trained | Merged, PR #15 |
| **P2** | Is there a better reward baseline? | Yes, −0.057 loss | Merged, PR #17 |
| **P3** | Can attention credit be exact? | 5.7% faster; at 10M also −0.005 | Merged, PRs #18 and #21 |
| **P4** | Can the reward baseline be learned? | Small, steady gain; missed its preset bar | Merged, PR #20 |
| **P5** | Which layers benefit most from extra draws? | The embedding; moving 20 draws there gave −0.046 | Merged |
| **Exact credit** | Can more credit be exact inside a block, and pooled across depth? | −0.105 at 10M in half the time (section 6) | Merged, PR #22 |

### P1: adaptive noise size

The controller was meant to adjust noise from how often rewards were exactly zero. That happened for under 1% of tokens, far below its thresholds (35% and 65%), so it dropped to the smallest size (0.1) and stayed there. On the 10M checkpoint its relative squared error was about 1,110, against 448 for stock (0.2) and 212 for a fixed 0.4.

**Takeaway:** this controller failed, but a *larger fixed* noise size looks worth testing. At initialization 0.4 was slightly worse than stock, and it has not been trained. The test used one RTX 3090, frozen weights and five noise seeds.

### P3: exact attention credit

Stock DUST uses 48 extra random draws per layer for the attention internals. P3 replaces them with an exact local calculation.

| Version | Change in test loss | Training time |
|---|---:|---:|
| Exact credit | −0.009 ± 0.012 | −5.7% |
| Exact credit + twice the hub draws | −0.010 ± 0.008 | +1.1% |
| Attention internals frozen | −0.003 ± 0.015 | −6.0% |

Query and value gradients became roughly 5 to 11 times closer to backprop, but loss did not clearly change. **Freezing those layers gave similar loss and the same speedup**, so the saving comes from removing draws, not from better gradients. Exact credit also uses the chain rule inside each attention layer, so it is a hybrid, not purely forward-only. **At 10M tokens (3 seeds, 610 updates),** exact credit beat stock on all three seeds (test −0.005 ± 0.004, validation −0.004 ± 0.002) and was 5.9% faster. Freezing the attention layers now cost +0.010 against exact credit. So at the longer horizon, exact credit is the better time saver.

### P4: a learned reward baseline

P4 builds on P2. Instead of starting `running` from zero, it predicts each token's typical reward from the clean pass. The predictor was fitted once, then frozen. All versions below ran on the fast path, and the decision used seeds 43 to 46.

| Version | Test loss | Change from `running` |
|---|---:|---:|
| `running` (control) | 6.0111 | |
| `clean` | 6.0058 | −0.005 ± 0.001 |
| Simple prior, no token information | 6.0043 | −0.007 ± 0.002 |
| Learned prior, uses token information | 6.0025 | **−0.009 ± 0.001** |

- **The gain is consistent:** every version beat `running` on 4 of 4 seeds, at 0.4% extra estimate time.
- **It is still a negative result by its own rule,** which required at least −0.01 validation loss within the control's training time.
- **Little room is left here.** Even a perfect baseline would remove only 12% to 13% of the remaining variance in the main layers.
- **It also shows `clean` beating `running` at population 256**, as in P2. The team should decide which one is the default.

### P5: the value of one extra draw

A one-step test first found almost nothing: tripling a group's draws changed the next loss by under 0.00005. Measuring over 10 updates instead gave a clear ranking, with the token embedding on top. Moving draws there lowered test loss at equal FLOPs; see section 5.3.

### PR #16: comparison at equal GPU time

A runner for comparing methods under the same GPU-time limit. The real GPU comparison has not been run, so it has **no scientific result yet**.

## 9. What we learned

1. **In short runs, the number of updates matters a lot.** Doubling updates at the same FLOPs gave our largest loss gain.
2. **Gradient accuracy still matters, but it is not a reliable score.** P2's variance cut lowered loss, and halving writer and hidden draws raised it by 0.047. Yet B and P3 improved some gradient measures without improving loss.
3. **Measure the effect on loss, over more than one step.** B moved draws by gradient noise and lost; P5 moved them by measured loss gain per FLOP and won. P5's one-step test missed the effect that its 10-update test found.
4. **Compare with the simple alternative.** C looked promising until we compared it with using fewer draws. P3 looked promising until we froze the same layers.
5. **Profile before optimizing.** The last two kernel fixes came directly from traces.
6. **One seed can mislead.** Batch 4 with half the draws looked like a win, then failed on the next two seeds.

7. **Results at 1M do not always carry to 10M.** Batch 4 helped at 1M and hurt at 10M; exact credit with pooling held up, at a smaller size.
8. **Structure in the model is worth exploiting.** Pooling worked because neighbouring layers' errors point almost the same way.

Points 1 and 2 are our interpretation of these runs, not proven causes.

## 10. Limits

- **One small model, mostly 1M tokens and population 256.** The paper uses populations up to 16,384.
- **Three seeds for most results.** Small differences, such as P3's at 1M, are not resolved.
- **Learning rates were not retuned** for the running baseline. Batch 4 was tried with one lower rate on one seed, which hurt.
- **Most best checkpoints fell at or near the final step**, so runs had not converged.
- **Step times vary by about 10%** between L40S cards. Compare times only within the same job.
- **Exact credit plus pooling is a hybrid** and was run at two scales only. At 10M its single parts were not run, so the gain is not split by cause. Pooling statistics are not checkpointed, so a pooled run cannot be resumed exactly.
- **"3.02× faster" compares with the public code's method run from our repo**, not with the paper's own optimized system.
- **The fast-path and block-0 sharing runs from December 14** and the P4 and P5 verification runs used L40S GPUs outside the course cluster queue.

## 11. What is still open

1. **Fix pooling's late loss of accuracy at 10M.** The writers' estimate degrades after about update 300; the gain stops growing at the same time.
2. **Add the P5 draw shift to exact credit plus pooling,** and try a batch size that grows during the run (4, then 8) to keep batch 4's early lead without its late cost.
3. **Repeat P2 and P5 alone at 10M tokens.**
4. **Check `running` at larger populations in training.** The frozen check found that at 1,024 draws on the 10M model, both baselines lose gradient accuracy against stock.
5. **Choose the default baseline at population 256:** `clean` beat `running` in both P2 and P4.
6. **Test the P5 shift with other recipes,** and look for other groups worth moving draws between.
7. **Try a larger fixed noise size** in training.
8. **Run the equal-GPU-time comparison.** The runner (PR #16) is on `main`, but its GPU campaign has not been run.

## 12. Timeline

| Date (2026) | Milestone |
|---|---|
| Nov 4 | Project plan added to the fork |
| Nov 7–11 | Update split, measurement tools, cached suffix, adaptive and shared-pass methods |
| Nov 13 | First GPU baseline: cached suffix 13.5% faster |
| Nov 18 | Three-seed baseline with backprop |
| Nov 21 | First GPU tests of B and C; both lose to controls |
| Nov 22 | Fast path written |
| Nov 28–30 | Three-seed B campaign, tuning, D, 10M training, gradient ladders and profiling |
| Dec 6–7 | Fast path and `c-hubs` tested on GPU; batch-size option; local-horizon test |
| Dec 8–12 | P1 gate, P3 training, P5 probe, batch-size runs |
| Dec 13 | P2 training result merged |
| Dec 14 | Profiling-led speed fixes merged: 3.02× overall. All remaining branches merged. P5 draw shift confirmed on 5 seeds |
| Dec 15 | P3 at 10M merged; P5 merged; report split into parts A and B; last P2 check passed (10M checkpoint, held-out batches); exact credit with pooling merged (PR #22): −0.105 at 10M in half the time |

## 13. Where the evidence is

| Topic | Location |
|---|---|
| Baselines | `results/baseline-three-seed`, `results/upstream-equivalence-verification` |
| 10M training, tuned B, D | `results/final-training-verification` |
| Gradient quality | `results/gradient-quality-verification`, `results/quality-10m-verification` |
| Speed | `results/fast-stack`, `fast-profile`, `fast-relu2`, `fast-head`, `fast-chubs-followup`, `bc-gpu` |
| Profiling | `results/gpu-calibration`, `results/nsys-verification` |
| P2 | `results/p2-training`, `results/p2-reward-baselines`, `results/p2-frozen-extra` |
| Batch size | `results/batchgrid-three-seed`, `results/bp-batch` |
| B | `results/ab-three-seed`, `b-pilot`, `tuning-verification`, `midpoint-seed42` |
| C and D | `results/multiplex-pilot-verification`, `multiplex-code-rates-verification`, `adaptive-multiplex-pilot-verification` |
| Local horizon | `results/local-horizon-cpu` |
| P0, P1 (PRs #14, #15) | `results/p0-decision-gate-verification`, `results/p1-adaptive-sigma-ironman` |
| P3 (PRs #18, #21) | `results/p3-attention-credit` |
| P4 (PR #20) | `results/p4-learned-baseline` |
| P5 | `results/p5-marginal`, `results/p5-realloc`, `results/p5-verify` |
| Exact credit and pooling (PR #22) | `results/exact-credit` (protocol with four addenda, README with every table) |

**Weights & Biases.** Runs are in the public project [dyf2101-columbia-university/dust-hpml](https://wandb.ai/dyf2101-columbia-university/dust-hpml). On December 14 we matched it against the 276 archived runs and profiler traces: 273 are online, and the 259 training runs among them match the archive on every final value compared. The other three are toy checks. Some older or short runs were uploaded afterwards from the archive, so W&B may show the uploading computer instead of the GPU; the real hardware is in `results/`. Frozen gradient tests are mostly kept as files in `results/`.

**How these numbers were checked.** The training losses for the baselines, 10M runs, tuned B, D, P2, P4, batch size, coding and speed chain were recomputed from the archived run files for this report. P1 and P3 headline numbers were recomputed during PR review. Detailed tables are in the appendix. Stock B, frozen gradient tests, profiling, energy, local-horizon and P5 numbers come from the team's archived reports. The P2 frozen check at 10M was summarized from its raw result files for this report. Exact-credit test losses and paired differences were recomputed from `results/exact-credit/*/result.json` for this report; time-to-target, cosine and energy figures come from that folder's README.

## Appendix: detailed results

All losses are test loss at the best validation checkpoint unless marked otherwise. Compare rows only within a table.

### A1. Speed chain, five seeds

| Seed | Public method | Fast path + running | + relu² | + head | + site resume |
|---|---:|---:|---:|---:|---:|
| 42 | 6.0601 | 5.9933 | 5.9945 | 5.9946 | 5.9946 |
| 43 | 6.0833 | 6.0206 | 6.0203 | 6.0202 | 6.0202 |
| 44 | 6.0600 | 6.0173 | 6.0169 | 6.0169 | 6.0172 |
| 45 | 6.0702 | 6.0182 | 6.0160 | 6.0184 | 6.0189 |
| 46 | 6.0421 | 5.9888 | 5.9884 | 5.9899 | 5.9898 |

Where each update spends its time, in seconds:

| Phase | Public method | Fast path | + relu² | + head | + site resume |
|---|---:|---:|---:|---:|---:|
| Direct draws | 6.763 | 2.737 | 2.219 | 2.219 | 2.111 |
| Hubs | 0.781 | 0.265 | 0.214 | 0.214 | 0.202 |
| Local (attention internals) | 0.559 | 0.356 | 0.354 | 0.356 | 0.356 |
| Head | 0.273 | 0.276 | 0.278 | 0.075 | 0.076 |
| Scalars | 0.459 | 0.210 | 0.162 | 0.162 | 0.163 |
| Embedding | 0.300 | 0.142 | 0.112 | 0.113 | 0.112 |

The local phase is now the second largest and has not improved since the fast path.

### A2. Fast path with fewer draws and antithetic noise (seed 42)

| Version | FLOPs | Step time | Test loss |
|---|---:|---:|---:|
| Original path, full draws | 100% | 8.04 s | 6.0601 |
| Fast path, full draws | 100% | 4.08 s | 6.0599 |
| Fast path, full draws, antithetic | 100% | 4.09 s | 6.0778 |
| Fast path, 0.75× draws | 81% | 3.39 s | 6.0866 |
| Fast path, 0.5× draws | 63% | 2.73 s | 6.1009 |
| Fast path, 0.5× draws, antithetic | 63% | 2.75 s | 6.0766 |
| Fast path, 0.25× draws | 45% | 2.05 s | 6.2226 |
| Fast path, 0.25× draws, antithetic | 45% | 2.05 s | 6.2290 |

### A3. P2 frozen gradient quality

Cosine to backprop for writer layers, with variance relative to stock in parentheses. Five noise seeds.

| Model | Population | Stock | `clean` | `running` | Antithetic |
|---|---:|---:|---:|---:|---:|
| Untrained | 256 | 0.186 | 0.251 (0.51) | 0.241 (0.56) | 0.190 (1.00) |
| Untrained | 1,024 | 0.427 | 0.446 (0.89) | 0.444 (0.90) | 0.340 (1.72) |
| Untrained | 4,096 | 0.640 | 0.656 (0.89) | 0.654 (0.91) | 0.564 (1.73) |
| Trained 1M | 256 | 0.257 | 0.326 (0.61) | 0.321 (0.63) | 0.270 (0.89) |
| Trained 1M | 1,024 | 0.579 | 0.567 (1.06) | 0.573 (1.02) | 0.492 (1.55) |
| Trained 1M | 4,096 | 0.800 | 0.793 (1.06) | 0.809 (0.93) | 0.738 (1.56) |

**Follow-up check (December 15): 10M checkpoint and held-out batches.** Writer cosine, seed mean of five, with variance relative to stock in parentheses. `val0`, `val8` and `val16` are three batches of the validation set, which no model trained on. Antithetic was not rerun.

| Model | Batch | Population | Stock | `clean` | `running` |
|---|---|---:|---:|---:|---:|
| Untrained | val0 | 256 | 0.216 | 0.293 (0.50) | 0.283 (0.55) |
| Untrained | val0 | 1,024 | 0.485 | 0.505 (0.89) | 0.502 (0.90) |
| Trained 1M | val0 | 256 | 0.361 | 0.451 (0.59) | 0.444 (0.62) |
| Trained 1M | val0 | 1,024 | 0.709 | 0.701 (1.04) | 0.706 (1.02) |
| 10M backprop | val0 | 256 | 0.255 | 0.307 (0.68) | 0.310 (0.67) |
| 10M backprop | val0 | 1,024 | 0.579 | 0.546 (1.20) | 0.563 (1.09) |
| 10M backprop | train | 256 | 0.128 | 0.156 (0.68) | 0.158 (0.66) |
| 10M backprop | train | 1,024 | 0.329 | 0.303 (1.20) | 0.316 (1.10) |
| 10M backprop | train | 4,096 | 0.568 | 0.534 (1.20) | 0.578 (0.95) |

Batches `val8` and `val16` show the same pattern. Every batch is in `results/p2-frozen-extra`.

### A4. Batch size, every seed

| Version | FLOPs | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|---:|
| DUST, batch 8 | 100% | 6.0598 | 6.0508 | 6.0597 | 6.057 ± 0.005 |
| DUST, batch 8, half draws | 63% | 6.1034 | 6.1102 | 6.0968 | 6.103 ± 0.007 |
| DUST, batch 4 | 100% | 5.9048 | 5.8822 | 5.8658 | 5.884 ± 0.020 |
| DUST, batch 2 | 100% | 5.9404 | 5.9060 | 5.9476 | 5.931 ± 0.022 |
| DUST, batch 4, half draws | 63% | 5.9291 | 6.1983 | 6.9024 | 6.343 ± 0.503 |
| Backprop, batch 8 | | 5.9407 | 5.9399 | 5.9459 | 5.942 ± 0.003 |
| Backprop, batch 4 | | 5.6630 | 5.6492 | 5.6519 | 5.655 ± 0.007 |
| Backprop, batch 2 | | 5.6223 | 5.6259 | 5.6076 | 5.619 ± 0.010 |

### A5. Adaptive allocation with stock settings, three seeds

The "fixed, matched" rows use each policy's starting recipe without adapting. "Measure only" adds the measurement but never moves draws.

| Version | Test loss | Training time | Needed compute |
|---|---:|---:|---:|
| Fixed (stock) | 6.067 ± 0.014 | 489.7 s | 16.39 PFLOP |
| Adaptive, variance | 6.160 ± 0.029 | 502.7 s | 17.04 PFLOP |
| Adaptive, agreement | 6.277 ± 0.044 | 405.5 s | 13.11 PFLOP |
| Fixed, matched to variance | 6.062 ± 0.010 | 480.1 s | 16.01 PFLOP |
| Measure only, variance | 6.064 ± 0.013 | 483.7 s | 16.01 PFLOP |
| Fixed, matched to agreement | 6.083 ± 0.024 | 473.4 s | 15.67 PFLOP |
| Measure only, agreement | 6.081 ± 0.023 | 477.3 s | 15.67 PFLOP |

Measuring alone cost under 1% of time. The harm came from moving the draws.

### A6. Single-seed variants of B and C (seed 42)

The first group uses the stock recipe as its control (6.0601).

| Version | FLOPs vs stock | Test loss |
|---|---:|---:|
| Stock fixed | 100% | 6.0601 |
| 0.75× draws | 81% | 6.0953 |
| 0.5× draws | 63% | 6.1023 |
| 0.25× draws | 44% | 6.1965 |
| B: variance, default | 104% | 6.1427 |
| B: agreement, default | 81% | 6.2834 |
| B: variance, gradient objective | 91% | 6.1083 |
| B: variance, FLOP budget | 100% | 6.1984 |
| B: variance, gradient objective + FLOP budget | 100% | 6.1226 |
| B: agreement, FLOP budget | 100% | 6.2203 |
| B: measure only | 98% | 6.0532 |
| B: capped at 2×, gradient objective | 94% | 6.0831 |
| B: ramped budget | 72% | 6.1025 |
| B: half budget, gradient objective | 59% | 6.1750 |
| B: noise-based budget | 44% | 6.1965 |
| C: matched step size | 64% | 6.1090 |
| C: `c-hubs` | 57% | 6.1116 |

The second group rounds draw counts so coding can run, so its control differs.

| Version | FLOPs/step | Step time | Test loss |
|---|---:|---:|---:|
| Fixed, rounded recipe | 2.797e14 | 8.41 s | 6.0923 |
| Fixed, half draws | 1.721e14 | 5.35 s | 6.1056 |
| Hadamard coding | 1.721e14 | 5.47 s | 6.1251 |

### A7. `c-hubs` against fewer draws, three seeds

| Seed | 0.5× draws (63% FLOPs) | 0.25× draws (45%) | `c-hubs` (57%) |
|---|---:|---:|---:|
| 42 | 6.1023 | 6.1965 | 6.1116 |
| 43 | 6.1111 | 6.1815 | 6.1112 |
| 44 | 6.1124 | 6.1675 | 6.0882 |

### A8. Coding and site resume on the fast path, three seeds

| Version | Test loss | Step time |
|---|---:|---:|
| Stock baseline | 6.0672 | 4.028 s |
| Running baseline (control) | 6.0102 | 4.040 s |
| Running + site resume | 6.0105 | 3.924 s |
| `c-hubs` | 6.0999 | 2.669 s |
| `c-hubs` + block-0 sharing | 6.1108 | 2.361 s |

The coded versions cannot use the running baseline.

### A9. A, B, C and D together (16 updates, seeds 95 to 97)

| Version | Test loss |
|---|---:|
| A: fixed | 6.844 ± 0.017 |
| B: agreement | 6.870 ± 0.010 |
| C: Hadamard | 6.933 ± 0.060 |
| D: Hadamard + agreement | 6.992 ± 0.083 |

C took 31.6% less time than A. D took 2.2% more time than C.

### A10. Optimizer tuning (16 updates, best validation loss, two seeds)

| Learning rate | Momentum | Fixed | Adaptive variance |
|---:|---:|---:|---:|
| 0.175 | 0.90 | 6.944 | 6.945 |
| 0.175 | 0.95 | 6.992 | 6.984 |
| **0.250** | **0.90** | **6.898** | **6.901** |
| 0.250 | 0.95 | 6.943 | 6.918 |

| Coding test | Learning rate 0.125 | Learning rate 0.25 |
|---|---:|---:|
| Fixed, full draws | 7.018 | 6.886 |
| Fixed, half draws | 7.012 | 6.875 |
| Hadamard | 7.007 | 6.978 |
| Rademacher | 7.011 | 6.890 |

On fresh seeds 42 to 44 with the chosen B settings, fixed reached 6.171 ± 0.002 and adaptive 6.191 ± 0.015.

### A11. Coding on frozen weights

Cosine over three layer matrices of block 3. "Separate/3" uses the same number of forward rows as the codes. H4 and H8 are Hadamard codes; R4 and R8 are random sign codes. Eight noise seeds.

| Model | Separate (3× the rows) | Separate/3 | Joint | H4 | H8 | R4 | R8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untrained | 0.417 | 0.278 | 0.225 | 0.326 | 0.239 | 0.221 | 0.185 |
| Trained 1M | 0.180 | 0.107 | 0.147 | 0.211 | 0.184 | 0.170 | 0.147 |

H4 looked good here, but better frozen quality did not become better training loss.

### A12. P3, every seed

| Version | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Stock credit | 6.0601 | 6.0837 | 6.0601 |
| Exact credit | 6.0599 | 6.0610 | 6.0567 |
| Exact credit + 2× hub draws | 6.0568 | 6.0651 | 6.0519 |
| A quarter of the attention draws | 6.0859 | 6.0548 | 6.0560 |
| No attention draws (frozen) | 6.0507 | 6.0704 | 6.0736 |

Cosine to backprop for the attention internals:

| Layer | Untrained, stock | Untrained, exact | Trained, stock | Trained, exact |
|---|---:|---:|---:|---:|
| Query | 0.021 | 0.098 | 0.010 | 0.050 |
| Value | 0.027 | 0.251 | 0.009 | 0.101 |
| Gate | −0.035 | 0.165 | 0.002 | 0.091 |
| Key | 0.001 | 0.100 | 0.000 | 0.066 |
| Value embedding | 0.003 | 0.165 | −0.001 | 0.067 |

### A13. P1 gate

Positive means the adaptive noise size had lower gradient error than the control. All four had to pass.

| Model | Control | Improvement, 95% interval | Result |
|---|---|---:|---|
| Untrained | Stock (0.2) | −0.095 to −0.076 | Fail |
| Untrained | Fixed 0.4 | +0.102 to +0.153 | Pass |
| Trained 10M | Stock (0.2) | −666 to −658 | Fail |
| Trained 10M | Fixed 0.4 | −905 to −892 | Fail |

### A14. P4, every seed

| Version | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---:|---:|---:|---:|---:|
| `running` | 5.9933 | 6.0206 | 6.0173 | 6.0179 | 5.9888 |
| `clean` | 5.9893 | 6.0161 | 6.0099 | 6.0130 | 5.9843 |
| Simple prior | 5.9878 | 6.0158 | 6.0076 | 6.0118 | 5.9821 |
| Learned prior | 5.9869 | 6.0127 | 6.0073 | 6.0096 | 5.9803 |

Seed 42 supplied the fitting data, so it is shown but was not used for the decision.

### A15. P5 draw shift, every seed

Five seeds on rented L40S GPUs (`results/p5-verify`), 1M tokens, fast path, stock reward baseline. Test loss at the best validation checkpoint.

| Seed | Stock | Move 10 | Move 20 | Move 20 − stock |
|---:|---:|---:|---:|---:|
| 42 | 6.0599 | 6.0583 | 6.0157 | −0.0443 |
| 43 | 6.0846 | 6.0429 | 6.0311 | −0.0536 |
| 44 | 6.0602 | 6.0324 | 6.0211 | −0.0391 |
| 45 | 6.0683 | 6.0254 | 6.0140 | −0.0543 |
| 46 | 6.0410 | 6.0409 | 6.0023 | −0.0387 |

Course-cluster runs, seeds 42 to 44 (`results/p5-realloc`): move 20 −0.0467 ± 0.0080, move 10 −0.0250 ± 0.0203. Stock test loss agreed across the two sets of machines to within 0.001.

### A16. Exact credit and pooling, every seed (test loss)

| Arm, 1M tokens | 42 | 43 | 44 | 45 | 46 |
|---|---:|---:|---:|---:|---:|
| `base` | 5.9938 | 6.0199 | 6.0176 | 6.0198 | 5.9903 |
| Batch 4 | 5.8490 | 5.8270 | 5.8208 | 5.8586 | 5.8349 |
| Exact credit | 5.9849 | 5.9853 | 5.9914 | 5.9899 | 5.9788 |
| Pooling | 5.9315 | 5.9462 | 5.9372 | 5.9510 | 5.9344 |
| Exact credit + pooling | 5.9063 | 5.9287 | 5.9164 | 5.9212 | 5.9106 |
| Exact credit + pooling + batch 4 | 5.6601 | 5.6615 | 5.6543 | 5.6809 | 5.6411 |

| Arm, 10M tokens | 42 | 43 | 44 |
|---|---:|---:|---:|
| `base` | 5.2068 | 5.2097 | 5.2026 |
| Batch 4 | 5.2248 | 5.2320 | 5.2260 |
| Exact credit + pooling | 5.1153 | 5.1213 | 5.1178 |
| Exact credit + pooling + batch 4 | 5.0991 | 5.1057 | 5.1003 |
