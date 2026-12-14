# Priority 3: exact attention-internal credit

Branch `p3-attention-credit`. All GPU work on Insomnia from clean checkouts (`0a69e78`; seed 44 and the
hub sweep at `7b89351`, which changes only the diagnostic and result files). Training and the first
frozen job ran on one NVIDIA L40S each; the hub sweep ran on an RTX A6000 (gradient quality only, its
timings are not used). Model: the 8-layer, 512-wide GPT; data: FineWeb 1M (`data/` verified against the
team's manifest hashes); recipe: 1M tokens, population 256, cached suffix, bf16 autocast.

**Result.** Exact credit trains to the same or slightly lower held-out loss (test −0.0088 ± 0.0122 over
3 paired seeds, lower on all three; not significant) while cutting training time 5.7% ± 0.2 pp and
needed FLOPs 3.5%. On frozen weights it raises the attention internals' gradient cosine 5–10× over the
paper's γ credit, and unlike γ it improves further when the hubs get more draws.

## Idea

DUST trains the attention internals (q, k, v, gate, value embeddings) against ĝ, its estimate of each
block's attention-output error (the o@ hubs). The paper perturbs those internals with random draws and
credits a jitter at token t with the scores of later receivers s, discounted by γ^(s−t). For v, the
expected result is Σ_s γ^(s−t) A[s,t] ĝ_s, a biased, noisy estimate of the exact local error Aᵀĝ.

`--local-credit exact` instead computes Jᵀĝ in closed form: one local vector-Jacobian product through each
block's attention op (rotary, q/k norm, value-embedding gate, masked SDPA), with no draws. It is the
same kind of exact local map `reassemble()` already applies (error ⊗ input). Given the true ĝ it equals
backprop; given DUST's ĝ it removes the draw noise and the γ bias, but keeps the target's own noise.
Two diagnostic controls: `uniform` (γ = 1, unbiased for v) and `attention` (receiver weight A[s,t],
which double-counts attention: expectation Σ_s A[s,t]² ĝ_s).

Code: `DUST.exact_local_errors` and the credit modes in `DUST.local_errors` (`dust.py`);
`new_implementation/attention_credit.py`, `attention_credit_diagnostic.py`, `test_attention_credit.py`.

## Frozen gradient quality (job 14353700)

One batch of 8 × 2048 tokens from `train_1M.pt`, 3 perturbation seeds, cosine to FP32 backprop
(each seed averages a kind's matrices equally; mean over seeds). "DUST target" is the realistic case:
the same ĝ the estimator produced. Full tables, norms and per-matrix samples:
[init](frozen-init/attention_credit.txt), [trained](frozen-bp1M/attention_credit.txt).

| Kind | Init, γ | Init, exact | 1M backprop ckpt, γ | 1M backprop ckpt, exact |
|---|---:|---:|---:|---:|
| q | 0.021 | **0.098** | 0.010 | **0.050** |
| v | 0.027 | **0.251** | 0.009 | **0.101** |
| gate | −0.035 | **0.165** | 0.002 | **0.091** |
| k | 0.001 | **0.100** | 0.000 | **0.066** |
| ve | 0.003 | **0.165** | −0.001 | **0.067** |

- At K = 256, γ credit gives these parameters essentially noise (cosine ≈ 0.00–0.03; on the trained
  checkpoint its norms are 15–143× backprop's). Exact credit gives 5–10× higher cosine and norms 3–25×
  closer to backprop's, from the same target.
- Local phase: 0.56 s → 0.10 s per estimate.
- Limit: DUST's ĝ itself is nearly noise on the trained checkpoint (cosine to the exact ĝ 0.001–0.073,
  falling with depth), so exact credit is capped by the target.
- Check: exact credit with the exact target reproduces backprop (min cosine 0.9999 on GPU).
- The checkpoint is a 1M-token backprop run, seed 43 (best val 5.9535, test 5.9399), [bp-1M](bp-1M/).

## Paired training (jobs 14354315, 14354316, 14354317)

61 updates each, same seed and data order within a pair; the order of the two runs alternates by
seed. Test loss is at the validation-selected checkpoint. [Comparisons](train/).

| Seed | Credit | Best val | Test at best val | Train s | Median step s | FLOPs / step |
|---|---|---:|---:|---:|---:|---:|
| 42 | γ | 6.07518 | 6.06012 | 484.1 | 7.936 | 2.687e14 |
| 42 | exact | 6.07584 | 6.05992 | 457.6 | 7.499 | 2.591e14 |
| 43 | γ | 6.09886 | 6.08373 | 486.7 | 7.978 | 2.687e14 |
| 43 | exact | 6.07415 | 6.06096 | 459.3 | 7.527 | 2.591e14 |
| 44 | γ | 6.07238 | 6.06005 | 492.1 | 8.066 | 2.687e14 |
| 44 | exact | 6.06938 | 6.05670 | 463.2 | 7.594 | 2.591e14 |

Exact minus γ, mean ± sample SD over the three paired seeds:

| Best val | Test at best val | Training time | Needed FLOPs |
|---:|---:|---:|---:|
| −0.00902 ± 0.01371 | −0.00877 ± 0.01223 | −5.67% ± 0.19 pp | −3.54% ± 0.00 pp |

Per seed, test: −0.00020, −0.02278, −0.00335 (exact lower on all three); validation: +0.00065,
−0.02471, −0.00300. Training time: −5.49%, −5.64%, −5.87%. Seed 42's γ run reproduces the team's
earlier fixed-recipe result exactly (test 6.06012, `results/midpoint-seed42/bc2-comparison.txt`).

**Reading:** a consistent ~5.7% wall-clock saving with no loss penalty. The loss gain is not
established: the mean is smaller than its spread (t ≈ 1.2 on 2 degrees of freedom), and the
attention internals are a small share of the update.

## W&B

Project `dyf2101-columbia-university/dust-hpml`, group `p3-attention-credit`: frozen runs `er43bzaz`
(init), `kupinh0e` (trained); training runs `1b8b38b1` (42 γ), `224e2515` (42 exact), `2e413a40`
(43 γ), `e4653721` (43 exact), `7dcbbc66` (44 γ), `bf8493f3` (44 exact); hub sweep `njro52ai`,
`v1mdgetq` (init ×2, ×4), `zotmue1m`, `n4wzbhxe` (trained ×2, ×4).

On 2026-12-13 `scripts/p3_wandb_organize.py` renamed these runs to `P3 <tokens> | <arm letter> <arm> | seed N`
(arms A = γ control, B = exact, C = exact + hubs ×2, D = local ×0.25, E = local ×0), added a note to each run
saying what it tests and its paired result, and added `p3_arm` / `p3_original_name` to each run's config.
Run IDs did not change. Walkthrough report: [Priority 3 results walkthrough](https://forge.coreweave.com/wandb/dyf2101-columbia-university/dust-hpml/reports/Priority-3:-attention-aware-credit-—-results-walkthrough--VmlldzoxODQ0MDAwNA==).

## Reproduce

`frozen.sbatch`, `train.sbatch`, `train-hubs.sbatch` and `train-local.sbatch` (here) are the exact job scripts; run from the repo root on Insomnia
with `.venv/baseline-cu128` and prepared `data/` (`SEED=42 sbatch train.sbatch`). CPU tests:
`python -m pytest new_implementation/test_attention_credit.py`.

## Limits

- One recipe (1M tokens, K = 256, 61 updates), three seeds; the loss effect is unresolved.
- The frozen result uses one batch and two weight states.
- The attention internals are a small share of parameters; the target ĝ, not the credit rule, now
  limits their gradient quality.
- `exact` uses a local transpose-Jacobian through softmax: forward-only in the sense that no global
  backward pass runs, but closer to local backprop than the paper's draws. Report it as such.
- `roofline.py` does not model the exact rule yet.

## CPU follow-up: draws vs target (toy model, not report evidence)

`attention_credit_diagnostic.py --toy --seeds 6 --credits gamma exact` with `--scale N` (local draws ×N)
or `--hub-scale N` (hub draws ×N, i.e. a better target ĝ). Initial weights, batch 8 × 64, DUST's own
target, mean cosine to backprop over 6 seeds; [tables](cpu-loop/) (per-matrix samples omitted).

| Setting | hub ĝ cosine | γ: q / v / gate / k / ve | exact: q / v / gate / k / ve |
|---|---:|---|---|
| recipe | 0.118 | .07 / .07 / .03 / .02 / .02 | .19 / .26 / .20 / .20 / .23 |
| local draws ×4 | 0.118 | .12 / .08 / .07 / .03 / .05 | same (no draws) |
| local draws ×16 | 0.118 | .16 / .13 / .16 / .05 / .08 | same |
| local draws ×64 | 0.118 | .18 / .19 / .17 / .12 / .13 | same |
| hub draws ×2 | 0.164 | .09 / .07 / .10 / .02 / .03 | .25 / .35 / .29 / .27 / .30 |
| hub draws ×4 | 0.229 | .11 / .08 / .17 / .03 / .04 | .35 / .43 / .31 / .35 / .39 |
| hub draws ×8 | 0.315 | .17 / .12 / .19 / .04 / .06 | .46 / .58 / .49 / .48 / .53 |

- γ with 64× the local draws is still below exact with none.
- A better target barely helps γ (its own draw noise dominates) but lifts exact almost in proportion:
  exact credit is what makes spending on the hubs worthwhile.
- Cost on the real model: the hubs phase is ~0.58 s for the K = 256 recipe's 26 hub draws, and exact
  credit saves ~0.45 s, so "exact + hubs ×2" costs about the same wall-clock as stock γ.
  Next GPU test: that pairing at equal time (frozen first, then training).

## Real-model hub sweep (job 14356420, RTX A6000)

Same batch, seeds and recipe as job 14353700, with the hub draws ×2 and ×4 (`hubs.sbatch`). DUST's
own target; cosine to FP32 backprop, mean of 3 seeds; norm = estimate / backprop for exact.

| Weights | Hubs | ĝ cosine (mean over blocks) | γ: q / v / gate / k / ve | exact: q / v / gate / k / ve | exact norm |
|---|---|---:|---|---|---|
| init | ×1 | 0.053 | .02 / .03 / −.04 / .00 / .00 | .10 / .25 / .17 / .10 / .17 | 4.1 / 1.3 / 2.0 / 4.0 / 2.0 |
| init | ×2 | 0.075 | .02 / .04 / −.01 / .00 / .00 | .14 / .34 / .22 / .14 / .25 | 3.1 / 1.1 / 1.7 / 3.0 / 1.6 |
| init | ×4 | 0.106 | .04 / .05 / .04 / .00 / .01 | .20 / .44 / .30 / .20 / .32 | 2.2 / 0.8 / 1.3 / 2.2 / 1.2 |
| 1M bp | ×1 | 0.021 | .01 / .01 / .00 / .00 / .00 | .05 / .10 / .09 / .07 / .07 | 21 / 6.8 / 12 / 22 / 12 |
| 1M bp | ×2 | 0.030 | .01 / .01 / .02 / .01 / .00 | .05 / .14 / .09 / .05 / .09 | 15 / 4.8 / 8.7 / 15 / 8.9 |
| 1M bp | ×4 | 0.042 | .02 / .00 / .02 / .00 / .00 | .09 / .19 / .10 / .08 / .13 | 11 / 3.5 / 6.3 / 11 / 6.3 |

- The toy pattern holds: more hub draws lift exact credit (at init ×4: v 0.25 → 0.44, ve 0.17 → 0.32)
  and leave γ near zero. On the trained checkpoint the gain is smaller and noisier (k dips at ×2).
- More hub draws also bring exact's norms toward backprop's (target noise shrinks).
- L40S cost (from the training runs): hubs ×2 adds ~0.58 s per update and exact credit saves ~0.46 s,
  so "exact + hubs ×2" is about +0.1 s (≈ +1.5%) over stock γ; ×4 is about +1.3 s (≈ +16%).

## Training: exact credit + hubs ×2 (jobs 14377232, 14377233, 14377234)

`train-hubs.sbatch`: `--local-credit exact --hub-scale 2`, same recipe, seeds and data order as the
paired runs above, which are reused as controls (source 4abf5af; `dust.py` differs from the controls'
revision only by the `--hub-scale` flag, which is a no-op at its default). All three ran on one node
(ins060, L40S); the controls ran in different jobs, so timing pairs are cross-job.
[Comparisons](train/) (`seed*-hubs2-comparison.txt`).

| Seed | Best val | Test at best val | Train s | Median step s | FLOPs / step |
|---|---:|---:|---:|---:|---:|
| 42 | 6.07435 | 6.05675 | 493.4 | 8.066 | 2.799e14 |
| 43 | 6.07741 | 6.06510 | 492.6 | 8.074 | 2.799e14 |
| 44 | 6.06391 | 6.05185 | 492.4 | 8.069 | 2.799e14 |

Paired differences, mean ± sample SD over the three seeds:

| Case − control | Best val | Test at best val | Training time | Needed FLOPs |
|---|---:|---:|---:|---:|
| exact + hubs ×2 − γ | −0.01025 ± 0.01042 | −0.01007 ± 0.00780 | +1.06% ± 0.94 pp | +4.17% |
| exact + hubs ×2 − exact | −0.00123 ± 0.00437 | −0.00129 ± 0.00478 | +7.13% ± 0.78 pp | +8.00% |

Per seed, test vs γ: −0.00337, −0.01863, −0.00820 (lower on all three); vs exact: −0.00317,
+0.00414, −0.00485. The hub phase doubles (0.58 → 1.16 s per update); the local phase stays at
~0.10 s.

**Reading:** the doubled hubs buy nothing measurable on top of exact credit: the loss difference vs
exact is about zero, and it costs ~7% more time. Against stock γ the arm is lower on all three seeds
(t ≈ 2.2 on 2 degrees of freedom, not significant) at about equal time, but that gain is no larger
than plain exact's (−0.0088), which is also ~5.7% faster. The frozen sweep's better attention-internal
cosines at ×2 do not show up in 61-update loss, consistent with the attention internals being a small
share of the update. Plain exact credit remains the recommended setting.

W&B: these three ran offline (the stored API key had been revoked) and were synced afterwards with
`wandb sync`: `4430d293` (42), `788c0f55` (43), `d4e68277` (44), same project and group.

## Training: fewer attention-internal draws, backprop-free (jobs 14386157–14386162)

`train-local.sbatch`: stock γ credit with the q/v/gate/k/ve draws scaled by `--local-scale` (source
6d228d8). ×0.25 keeps 2/4/2/4/2 draws per block (14 of 48); ×0 takes none, so those weights get a zero
estimate and, with plain SGD and no weight decay, stay at their init. Same recipe, seeds and data order;
the paired γ and exact runs above are the controls (cross-job timing; nodes ins059/ins061, L40S).
[Comparisons](train/) (`seed*-local*-comparison.txt`). W&B (online): ×0.25 `2abae03d`, `6d32483b`,
`11669bbe`; ×0 `20e086ed`, `0a0a74b8`, `758c359b` (seeds 42, 43, 44).

| Seed | Local draws | Best val | Test at best val | Train s | Local s / update | FLOPs / step |
|---|---|---:|---:|---:|---:|---:|
| 42 | ×0.25 | 6.10066 | 6.08591 | 472.6 | 0.224 | 2.621e14 |
| 43 | ×0.25 | 6.06721 | 6.05475 | 472.5 | 0.224 | 2.621e14 |
| 44 | ×0.25 | 6.07042 | 6.05599 | 470.9 | 0.223 | 2.621e14 |
| 42 | ×0 | 6.06714 | 6.05074 | 459.0 | 0.004 | 2.585e14 |
| 43 | ×0 | 6.08288 | 6.07036 | 457.1 | 0.004 | 2.585e14 |
| 44 | ×0 | 6.08572 | 6.07363 | 458.7 | 0.004 | 2.585e14 |

Paired differences, mean ± sample SD over the three seeds:

| Case − control | Best val | Test at best val | Training time | Needed FLOPs |
|---|---:|---:|---:|---:|
| ×0.25 − γ | −0.00271 ± 0.02857 | −0.00242 ± 0.02742 | −3.20% ± 1.00 pp | −2.44% |
| ×0 − γ | −0.00356 ± 0.01516 | −0.00306 ± 0.01455 | −6.02% ± 0.81 pp | −3.79% |
| ×0 − exact | +0.00546 ± 0.01284 | +0.00572 ± 0.01344 | −0.38% ± 0.66 pp | −0.26% |

Per seed, test vs γ: ×0.25 +0.02579, −0.02898, −0.00406; ×0 −0.00938, −0.01337, +0.01358.

**Reading:** at this recipe (1M tokens, K = 256, 61 updates) the attention internals' updates do not
measurably matter. Freezing q, k, v, the gate and value embeddings at init (×0) matches stock γ loss
within noise and is ~6% faster, about the same as exact credit (−5.7%); exact vs frozen is +0.006 ±
0.013 on test, also within noise. ×0.25 is in between on time and noisier on loss (seed 42 +0.026,
seed 43 −0.029). So exact credit's speedup is the removed draws, and its small loss edge over γ is not
distinguishable from not training these weights at all. This is a statement about a short run: with
random, frozen q/k/v the attention pattern never adapts, which should cost loss over longer training
(e.g. the 10M recipe); that is the test that would separate frozen, γ and exact.
