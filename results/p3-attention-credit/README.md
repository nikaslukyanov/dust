# Priority 3: exact attention-internal credit (interim, 2 of 3 seeds)

Branch `p3-attention-credit`. All GPU work on Insomnia, one NVIDIA L40S per job, from a clean checkout at
`0a69e78`. Model: the 8-layer, 512-wide GPT; data: FineWeb 1M (`data/` verified against the team's
manifest hashes); recipe: 1M tokens, population 256, cached suffix, bf16 autocast. Seed 44 is queued
(job 14354317); this README is interim until it lands.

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

## Paired training (jobs 14354315, 14354316; seed 44 pending)

61 updates each, same seed and data order within a pair; the order of the two runs alternates by
seed. Test loss is at the validation-selected checkpoint. [Comparisons](train/).

| Seed | Credit | Best val | Test at best val | Train s | Median step s | FLOPs / step |
|---|---|---:|---:|---:|---:|---:|
| 42 | γ | 6.07518 | 6.06012 | 484.1 | 7.936 | 2.687e14 |
| 42 | exact | 6.07584 | 6.05992 | 457.6 | 7.499 | 2.591e14 |
| 43 | γ | 6.09886 | 6.08373 | 486.7 | 7.978 | 2.687e14 |
| 43 | exact | 6.07415 | 6.06096 | 459.3 | 7.527 | 2.591e14 |

Exact minus γ: test −0.00020 (seed 42), −0.02277 (seed 43); training time −5.5% and −5.6%; needed
FLOPs −3.5% (identical by construction). Seed 42's γ run reproduces the team's earlier fixed-recipe
result exactly (test 6.06012, `results/midpoint-seed42/bc2-comparison.txt`).

**Reading so far:** a consistent ~5.5% wall-clock saving at equal or slightly lower loss. Two seeds
cannot establish a loss difference; seed-to-seed spread (≈0.02) is the size of the seed-43 gain.

## W&B

Project `dyf2101-columbia-university/dust-hpml`, group `p3-attention-credit`: frozen runs `er43bzaz`
(init), `kupinh0e` (trained); training runs `1b8b38b1` (42 γ), `224e2515` (42 exact), `2e413a40`
(43 γ), `e4653721` (43 exact).

## Reproduce

`frozen.sbatch` and `train.sbatch` (here) are the exact job scripts; run from the repo root on Insomnia
with `.venv/baseline-cu128` and prepared `data/` (`SEED=42 sbatch train.sbatch`). CPU tests:
`python -m pytest new_implementation/test_attention_credit.py`.

## Limits

- One recipe (1M tokens, K = 256, 61 updates), two seeds so far; loss effect unresolved.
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
