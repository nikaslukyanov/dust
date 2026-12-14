# GPU-aware B and C: design and build plan

Team 27 (DUST). Written 2026-12-07 against `main` d09d38d; first built on branch `gpu-aware-bc`, then
ported to `gpu-aware-bc-v2` on top of `main` 854aee8 (with P2's reward baselines) on 2026-12-13.

## Build status (2026-12-14)

| Item | Status | Where | Flag |
|---|---|---|---|
| F1 global baseline | **dropped**: P2's `running` baseline is the same idea, merged and GPU-tested (test loss -0.057 +- 0.013, 3/3 seeds). The first build stays on `gpu-aware-bc` | — | `--reward-baseline running` |
| F2 site-level resume | **passed on GPU** (`results/bc-gpu`): same loss, median step 2.9% lower on 3/3 seeds | `GPT.forward_from_site`, `Block.forward(entry=...)`, `DUST._resume` | `--site-resume` |
| F3 / E0 fast path | done by Srabon: 4.08 vs 8.04 s/step, same loss (`results/fast-chubs-followup`) | — | `--fast` |
| C1 block-0 pass sharing | built; on GPU the step is 11.5% lower than c-hubs but it **fails its loss rule** (mean best validation +0.011, limit 0.01). Coding stays negative against `running` (+0.09 loss) | `DUST.multiplexed_errors`, `GPT.mix` | `--multiplex-shared0` |
| C2 noise floor | diagnostic built (`new_implementation/noise_floor.py`); placement waits on E2 | — | — |
| C3 Triton kernels | not built (optional) | — | — |
| C4 token windows | not built (gate first) | — | — |
| B1, B2 time budget | **parked** on `gpu-aware-bc` (`budget.py`): P5 found that tripling a group's draws moves the next loss by at most 3e-5, and halving draws at batch 4 was unstable | — | — |
| B4 sync removal | partial: `apply()` checks finiteness with one sync per step instead of one per parameter | `DUST.apply` | — |
| E1 harness | `running/3`, `clean/3`, `antithetic/3`, `running` methods added to the frozen code-rate diagnostic | `multiplex_rate_experiment.py`, `scripts/bc_frozen.sbatch` | — |
| GPU experiment | **run**, seeds 42-44 | `results/bc-gpu/README.md`, `results/bc-gpu/decisions.txt` | — |
| Fast-path profile | done: `results/fast-profile` ranks what is left after `--fast` | `scripts/fast_profile.sbatch`, `new_implementation/kernel_breakdown.py` | — |
| relu² in bf16 | done: update 16.6% faster before/after on one L40S; over three seeds, loss unchanged (-0.0001 +- 0.0003) and update 16.1% faster (`results/fast-relu2`) | `model._relu2` | `--fast` |
| Head phase compiled | done: head 0.288 -> 0.074 s, update 6.1% faster before/after on one L40S (`results/fast-head`); over five seeds loss unchanged (+0.0005 +- 0.0011) and step 6.0% lower (`results/fast-stack`) | `dust._head_chunk` | `--fast` |
| All three together | **passed** on five seeds (`results/fast-stack`): relu², head phase and site resume make the fast path 24.1% faster per step at the same loss (+0.0003 +- 0.0008); 3.02x faster than the public code's update | — | `--fast --site-resume` |
| Time to target | `compare_runs.py --target LOSS`, `scripts/bc_compare.py` | — | — |

The sections below are the original plan. Where they say "global baseline" or F1, read P2's `running`;
where they describe B', read "parked".

What `--fast` changed in the numbers below: the fixed phases fall from 2.2 s to about 1.29 s per step
(clean 0.016, embedding 0.143, hubs 0.269, head 0.284, local 0.364, scalars 0.214); direct falls from
5.8 to 2.8 s. The head phase did not speed up (cached-logit cross-entropy in a 512-iteration loop of
small kernels) and is now the largest fixed phase: the next fusion target. C1 + c-hubs would remove
embedding, hubs and scalars, about 0.63 s of the 1.29 s.

Lecture references are written as L*n* p*m*. "L5s" is the scanned Lecture 5 deck. Repo paths are relative to `dust/`.

---

## 0. How one draw uses the GPU today

The numbers below are from the seed-42 midpoint runs at 1M tokens, population 256, on one L40S, eager path:
- `results/midpoint-seed42/bc2-comparison.txt`
- `results/midpoint-seed42/profile/cached-suffix/table_cuda.txt`
- `results/gpu-calibration/README.md`

**One fixed step** takes 8.00 s:
- **direct** 5.78 s: 220 writer and hidden draws, run as 110 forwards of 2 draws each, about 52 ms per forward.
- **Fixed phases** 2.22 s: hubs 0.58, local 0.56, scalars 0.46, embedding 0.30, head 0.28, clean 0.03.

**One forward of 2 draws** is a replay of blocks *l*..7 plus the head:
- It covers 2 × 8 sequences × 2048 tokens = 32,768 token rows.
- The average replay depth is 6.5 blocks.

What the GPU spends its time on (self CUDA time, whole step):
- **Matrix multiplies:** 15%.
- **Attention:** 18%, in the memory-efficient kernel with a dense mask, so no tiles are skipped.
- **Elementwise, memory-bound work:** 64%.
  - dtype copies 18.7%
  - relu² (clamp_min + pow) about 14%
  - mul 9.8%, add 5.5%, rms_norm 4.9%, div 3.6%, tanh 3.1%, log_softmax 2.8%, cat 1.5%
- **Host:** the CPU sits in "Command Buffer Full" for 5.8 s, so the run is GPU-bound and not launch-bound (L3 p37, p77 pattern 5).
- **Efficiency:** analytic MFU is 9–12%.
- **Roofline:** with d = 512, even the GEMMs reach only about 256 FLOP/B, below the L40S ridge of about 420 FLOP/B (362 TFLOP/s ÷ 864 GB/s). The elementwise ops are near 1 FLOP/B. A draw's cost is bytes, not FLOPs (L2 p49–57).

### What is redundant or wasted, and where in the code

1. **Statistics are tied to the GPU batch.**
   - `DUST.direct_errors` centres rewards within each forward of `nrep` draws (`reward - reward.mean(0)`).
   - At population 256, `nrep` = 2 (`DRAW_CHUNK_SIZES`). It was chosen for divisibility and memory, not statistics.
   - Centering a pair turns 2 draws into 1 usable direction. Each forward therefore carries 0.5 directions instead of about 1.
   - This is not new code: it is the upstream estimator.
2. **The unchanged half of the start block is recomputed on every draw.**
   - A writer, hub or hidden draw at block *l* resumes at the block's *input* (`forward_from(start)`).
   - So each draw recomputes block *l*'s norm, Q/K/V matmuls, rotary embedding and attention, which are identical to the clean pass.
3. **Noise makes about 9–10 trips through GPU memory per site per forward.** The chain is: generate (`randn`) → `sigma * a` → hook add → einsum read → `.float()` → `/sigma` → `-=`.
   - C also keeps each code sequence's noise and `torch.stack`s copies of it on every pass.
   - My estimate is only about 2–3% of direct time for plain draws, but stored noise memory grows with the code length, which caps how long C's codes can be.
4. **The fixed phases sit outside B and C entirely.**
   - They are 28% of the step at the fixed recipe, and 58% of the step at 0.25× draws (Amdahl, L2 p37–39).
   - Scalars runs 16 full forwards to estimate 16 numbers. Head and local are Python loops of small kernels.
5. **B prices draws in analytic FLOPs** (`allocation.draw_costs`).
   - The calibration shows kernel time is 1.46–1.54× the modelled roofline floor, and the error is not uniform across phases.
   - B also reads its statistics back with a host sync every step.

---

## 1. Why B and C stall: the GPU-level reading

**C: count directions per forward, not draws per forward.**
- One code sequence of M passes gives each coded group a single direction.
- Stock C (2 groups, H4 sum-free columns 1 and 2) therefore gets 2/4 = 0.5 directions per pass. That is the same as plain DUST at `nrep` 2.
  - This explains `c-match-lr` landing on the fewer-draws curve: half the passes, half the directions.
- `c-hubs` (3 groups on H4 columns 1–3) gets 0.75 directions per pass. It is the only variant that beat the curve.

Prediction: once the plain estimator stops discarding half of each pair (F1 below), it reaches about 0.93 directions per forward, and C's direct-phase advantage disappears.

The general rule: with orthogonal codes, M passes carry at most M − 1 groups, so C is limited to (M − 1)/M. Sign-coding only beats well-baselined separate draws when the reward noise is **signal-independent**: noise that doesn't come from the perturbations themselves. This is Fellgett's multiplex advantage, the same reason Hadamard spectroscopy helps when detector noise dominates and not when shot noise dominates.

In DUST, most reward noise comes from the random direction itself (shot-noise-like). The one detector-like source is **bf16 rounding** of small loss differences, which matters most in deep layers and on trained weights.
- This fits the frozen results: Hadamard beat separate on the trained checkpoint (+0.038) and lost at initialisation (−0.051).
- The frozen separate controls run through the same chunk-centred `direct_errors`. If they used small `nrep`, they carry the same 0.5 handicap.

What C is good for:
- sharing passes so whole fixed phases disappear (the Amdahl win that `c-hubs` started);
- layers whose reward is limited by the number format's noise floor.

**B: it reallocates a fixed budget, priced in FLOPs, in a run where the step count is the limit.**
- The fixed-steps curve is flat: 0.5× draws costs +0.04 test loss.
- Time-to-target favours fewer draws per step. Seed 42, time to reach val 6.15: fixed 432 s, uniform-0.5 306 s, c-hubs 287 s.
- Srabon's batch 4 gained −0.155 at equal FLOPs.
- B should choose *how much time to spend on draws each step*, given the measured fixed cost and the measured noise. Where those draws go comes second (L3 p113, L7 p80).

---

## 2. Shared foundation (helps B and C; build first)

### F1. Global baseline: decouple the estimator from the GPU batch

- **What.** Centre each group's rewards over *all* its draws in the step, not within each forward of `nrep`.
  - Keep two accumulators per site: S1 = Σᵢ rᵢ aᵢ and S0 = Σᵢ aᵢ.
  - Keep a per-token reward sum R. Then the error is S1 − r̄ ⊙ S0, with r̄ = R / N.
  - This is linear, so it needs no second pass and no stored noise.
- **Why.** A group with N draws keeps N − 1 directions instead of N/2.
  - Pop-256 recipe: writers and hidden go from 110 to 204 effective directions out of 220 rows, about 1.85×.
  - The forward count, kernels and shapes are all unchanged.
- **Step size.** Today's estimate has expectation (1 − 1/nrep)·g, and the learning rate was tuned to that shrink.
  - Default to `scale = (1 - 1/nrep) / (draws * (1 - 1/N))`. The expected step then matches the tuned one, and only the variance changes.
  - Add a flag to drop the shrink.
- **Code** (`dust.py`, `DUST.direct_errors`):
  - New attribute `self.baseline = 'chunk' | 'global'`.
  - Per chunk: `reward = clean - perturbed` (no `mean(0)` when global). Then `S1[s] += einsum('nbt,nbtd->btd', reward, a)`, `S0[s] += a.view(n,b,t,-1).sum(0)` (fp32), `R += reward.sum(0)`, `N += n`.
  - At the end: `error = -(S1 - (R/N)[..., None] * S0) / sigma * scale`.
- **Split halves.** Keep S1, S0, R and N separately per half (chunk parity, as now), each centred on its own half's mean. A shared baseline would correlate the halves and bias the cosine and variance readouts.
- **What doesn't change.** Antithetic pairs make S0 = 0, so nothing changes there. `multiplexed_errors` is already zero-sum per sequence.
- **CLI.** `--baseline {chunk,global}`, recorded in the fingerprint.
- **Tests** (`new_implementation/test_suffix.py` or a new `test_baseline.py`):
  1. With one chunk, global equals chunk exactly.
  2. With many chunks, the result matches a naive Σ(rᵢ − r̄)aᵢ reference in fp64 on the toy model.
  3. Monte Carlo on the toy model: E[global] ≈ E[chunk] (same expected step), and the variance is lower.
  4. Split halves still sum to the full estimate.
- **Gate.** Experiment E1 (§5).

### F2. Site-level resume: finer-grained cached suffix ("A+")

- **What.** Resume a draw at the first *perturbed site* inside block *l*, not at the block input. The data is already cached by the capture hooks:
  - `self.inputs[f'transformer.h.{l}.attn.c_proj']` holds the attention output before `c_proj`, in fp32.
  - `self.outputs[f'transformer.h.{l}.attn.c_proj']` holds `c_proj`'s output.
  - `streams[l]` and `streams[0]` give the block input after the mix.
- **Code** (`model.py`): add a resume function.
  ```python
  def forward_from_site(self, layer, entry, x_in, x0, idx, y_attn=None, attn_out=None,
                        targets=None, loss_reduction='mean'):
      """Resume inside block `layer`. entry='proj': run attn.c_proj on the cached attention output
      (its pre-hook adds hub jitter, its output hook writer jitter), then the MLP. entry='mlp': add the
      cached attention output and run only the MLP (c_fc's hook adds hidden jitter)."""
      block = self.transformer.h[layer]
      x = mix(x_in, x0, self.resid_lambdas[layer], self.x0_lambdas[layer])   # _run(_mix,...) under FAST
      x = x + (block.attn.c_proj(y_attn) if entry == 'proj' else attn_out)
      x = x + block.mlp(norm_for_matmul(x))
      return self.forward_from(layer + 1, x, x0, idx, targets, loss_reduction)
  ```
  `forward_from(n_layer, ...)` already runs just the head, so the last block works.
- **Code** (`dust.py`):
  - In `direct_errors` and `multiplexed_errors`, pick `entry` from the sites:
    - `{attn.c_proj, mlp.c_proj, o@l}` → `'proj'`
    - `{mlp.c_fc}` → `'mlp'`
    - anything else → the block input, as today.
  - Repeat the cached tensors `n` times once per call, the same way `streams` is repeated today.
  - Route `losses(x, y, resume)` to `forward_from_site` when an entry is set.
- **Savings.** Every direct and hub draw skips its start block's norm, Q/K/V matmuls, rotary embedding and attention.
  - Estimated 5–8% of direct and hubs time; 20–40% for deep groups, whose replay is only 1–2 blocks plus the head.
  - It is exact: no change to the statistics.
- **Tests.** For every layer and entry, `forward_from_site == forward_from(layer)` with the same jitter, in fp32 on CPU at tolerance 1e-6, and in bf16 on GPU with a tolerance. Also check that `--fast` keeps equal outputs.
- **Bonus.** B′'s measured costs pick this up automatically, and allocation shifts toward groups that are now cheaper.

### F3. Measure the fast path and use it as the baseline

`--fast` is already merged. It fuses norms, rotary, relu², the residual mix and the capped cross-entropy, and uses flash attention plus FlexAttention with tile skipping. That covers the 82% of GPU time outside matrix multiplies (L3 p57: "dominant elementwise kernels get faster when fused"; L4 p17, p91).

No step-time result is on GitHub. Run E0 (§5) first: every later cost changes after fusion.

---

## 3. C′: multiplexing that pays on the GPU

### C1. Pass sharing that deletes fixed phases (Amdahl), extending `c-hubs`

- **What.** Put everything that starts at block 0 on block 0's coded passes:
  - writers₀, hidden₀ and hub₀ (as `c-hubs` does today);
  - the **embedding** (`transformer.wte`);
  - the **16 residual-mix scalars** (`resid_lambdas`, `x0_lambdas`).
- **Phases removed.** embedding (0.30 s) and scalars (0.46 s), on top of hubs (0.58 s, already removed by `c-hubs`). F falls from about 2.2 s to about 0.9 s per step.
- **Code.** H8 at block 0, 5 groups:
  - writers → column 1, hidden → 2, hub → 4, embedding → 7. These four are sum-free: all their cross-curvature terms cancel.
  - scalars → column 3, the alias sink for writers × hidden, mirroring how `c-hubs` placed the hub.
  - Make the column map a parameter and choose it with E1.
- **Pass counts.** Block-0 passes must be a multiple of lcm(8, nrep, world): writers[0] goes from 38 to 40. The embedding gets 40/8 = 5 directions per step (today: 10 draws, 5 directions at nrep 2). The scalars get 5 directions (today: 8 two-sided pairs).
- **Code changes** (`dust.py`):
  1. `multiplexed_errors` validation: allow the site `'transformer.wte'` when `start == 0`. In that case run with `resume=None`, a full forward from the tokens, so the embedding hook fires.
  2. A `'scalars'` pseudo-group. Add `lambda_jitter=(dr, dx)` (shape `[rows, n_layer]`) through `DUST.losses`, `GPT.forward` and `GPT.forward_from`. The mix becomes `(λr[i] + dr[:, i, None, None]) * x + (λ0[i] + dx[:, i, None, None]) * x0`. Under `FAST`, `_mix` accepts the `[rows,1,1]` tensors and compiles one more shape.
  3. Scalar decode: each row's reward is summed over valid tokens, Rₘ = Σ_t valid r[m,b,t]. Per sequence, compute Σₘ c̃[m,g] Rₘ · a_scalar / σ_s with σ_s = 0.03, scaled to match `scalar_gradients`' units.
  4. `estimate()`: under the new flag `--multiplex-shared0`, skip the `embedding` and `scalars` phases. Update `dust_update_cost` so those phases cost nothing, as `--multiplex-hubs` does for hubs.
- **Tests:**
  - The code-table properties: orthogonality, and the expected alias pattern from `triple_products`.
  - On the toy model, coded embedding and scalar estimates are unbiased against the separate estimators: mean over many seeds, within MC error.
  - Checkpoint and resume fingerprints.
- **Slides.** L2 p37–39 (Amdahl), L3 p113 (two numbers), L1 p41 (operation count ≠ wall clock).

### C2. Code where the number format is the noise floor

- **Hypothesis.** Deep-layer rewards (σ = 0.4 is already used there "for a readable reward") and trained-checkpoint rewards are limited by bf16 rounding. Bf16 has about a 0.008 relative step (L9 p7), and rounding small differences away leaves the "staircase" loss of L9 p61. In those places multiplexing gains, by Fellgett's argument.
- **Diagnostic.** New script `new_implementation/noise_floor.py`. For each layer and group, at the init and 1M checkpoints, with the same noise:
  - compute Δ_bf16 = clean − perturbed with autocast on, and Δ_fp32 with autocast off;
  - floor = std(Δ_bf16 − Δ_fp32) / std(Δ_fp32), per layer.
  Run it on one L40S in under 10 minutes.
- **Decision.**
  - Where the floor is large (expected in deep layers), either code those layers (C at the highest rate that passes E1), or run those short replays in fp32/TF32. A replay there is only 1–2 blocks plus the head, so precision is cheap where it matters (Amdahl).
  - Where the floor is small, use plain global-baseline draws (F1).
- **Code.** A per-group precision override in `DUST.losses` (`autocast` on or off per call). Placement is a per-layer list in the recipe.

### C3. Fused stateless coding kernels (Triton, counter-based RNG)

Optional. Build only once C1 and C2 have earned it.

- **What.** Two Triton kernels; noise is never stored.
  1. `perturb_add(out, signs[row], seq_of_row[row], seed, sigma)` adds sign·σ·`tl.randn(seed, elem)` in place inside the hook, so the output is read once and written once.
  2. `decode(rcomb[q, bt], seeds[q])` runs once per group per step, after all its forwards. Per code sequence q, it regenerates z_q and accumulates Σ_q rcomb[q,bt]·z_q (and Σ_q z_q for F1) into the fp32 error.
- **Rewards.** Store per-row rewards (tiny: rows × b × T fp32, about 2.5 MB for 38 draws). Combine them per sequence on the host side of the kernel: rcomb[q] = Σₘ c̃[m,g] r[q,m].
- **Seeds.** One Philox seed per (step, rank, site, sequence), computed on the host from a counter: no generator state and no sync. Offsets stay below 2³¹ per sequence (elements per sequence ≤ 33.5 M).
- **Why.**
  - Recompute instead of store, the trade FlashAttention makes for dropout masks (L6 p159; custom kernel "when you need to fuse operations no library call covers", L6 p98; fusion 7 reads + 7 writes → 1 + 1, L3 p39).
  - The decode becomes compute-bound RNG instead of memory-bound accumulation.
  - Memory no longer grows with the code length M, so H8/H16 sequences cost no more memory.
- **Code.** New `new_implementation/kernels.py` (Triton plus a torch reference path). `DUST.output_hook` and `input_hook` call `perturb_add` when `self.kernel_noise` is set. `direct_errors` and `multiplexed_errors` switch to storing rewards plus a single `decode`.
- **Tests.** On GPU, the kernel matches the torch reference fed the same z (materialised by a `generate` kernel). Bitwise reproducibility for a fixed seed. CPU CI uses the reference path.
- **Benchmark.** `triton.testing.do_bench` per kernel (L6 p131); achieved GB/s against 864 GB/s.
- **Expected.** Small for plain draws (2–3% of direct). Larger for C at H8/H16. The main value is unlocking longer codes and the deferred global baseline at no memory cost.

### C4. Time-division multiplexing: token windows on a KV-prefix cache

Bold; it has a cheap gate first.

- **Idea.** Causality means tokens before *p* never see a perturbation at tokens ≥ *p*.
  - Give each draw a token window [p, p+w) and replay *only those w tokens* at blocks ≥ l.
  - They attend to the clean pass's cached K/V for [0, p), exactly as in prefill with a KV cache.
  - The cached suffix (A) is caching along depth; this is caching along time.
- **Cost.** About w/T of a full draw. Same FLOPs per token-sample.
- **Expected gain.** Statistical: a token's reward only picks up leakage from the window's earlier tokens, not all earlier tokens, so the reward is cleaner. Each draw's first-order target (own-token credit) is unchanged.
- **Gate first, no kernel work.** In the frozen harness, zero the noise outside [p, p+w), keep the full replay, and use rewards only inside the window. Compare per-group cosine per token-sample with full-sequence draws for w ∈ {256, 512, 1024}. Only build the cache if this wins clearly (say ≥ 1.3× effective draws).
- **Build, if it passes:**
  - Capture processed K (after rotary and norm) and V (after the value-embedding gate) per layer in the clean pass: 2 × [b,T,h,dh] bf16, about 270 MB total.
  - New function `GPT.forward_window(start, p, w, ...)`: rotary at positions p..p+w; FlexAttention with q_len = w, kv_len = p+w and `mask_mod = (q_idx + p >= kv_idx) & (q_idx + p - kv_idx <= window)`; the head and cross-entropy on window tokens only.
  - Pack T/w windows' draws per forward so the matrix-multiply row count stays at 32k.
  - Use a few fixed w buckets to keep shapes static (L4 p69).

---

## 4. B′: allocate seconds and updates, not FLOPs

### B1. Measured cost table

- **Code** (`dust.py`): when `self.cost_probe` is on, record a `torch.cuda.Event(enable_timing=True)` pair around each forward plus decode, keyed by `(kind, start_layer)`.
  - Kinds: writers, hidden, hub, coded.
  - Recording does not sync (L6 p146, L5s p38).
  - Also record events at phase boundaries for F, plus `apply` and the optimizer.
- **Readout.** Every K steps (default 4, matching `--allocation-interval`): one `torch.cuda.synchronize()`, then `elapsed_time`, then seconds per draw, then an EMA.
- **Storage.** `allocator.costs[unit] = seconds per draw` (the Allocator already accepts float costs).
- **Test.** On CPU the events are mocked: verify keys, the EMA and the units.

### B2. Overhead-aware budget per step (closed form)

- **Model.** For each unit g, use the split-half per-draw variance vᵍ and signal sᵍ (already returned by `split_statistics()`) and the measured cost cᵍ.
  - Neyman allocation with direct-time budget T gives noise-to-signal τ/T, where τ = (Σᵍ √(vᵍ cᵍ))² / Σᵍ sᵍ, in seconds.
  - Progress per step is ∝ 1/(1 + τ/T) (McCandlish et al. 2018); the step costs F + T seconds.
  - Maximising progress per second gives **T\* = √(τ · F)**: the optimal draw time per step is the geometric mean of the noise time-scale and the fixed per-step overhead.
- **Why it matters.**
  - The GPU's fixed cost F enters the optimal population size directly.
  - Every C1 or F3 cut to F shrinks T\* and raises progress per second, which is ∝ 1/(√F + √τ)².
  - It replaces `b-norm`, which was clipped to ≥ 0.25× relative to step 1 and never moved.
- **Code** (`new_implementation/allocation.py`): new class `TimeBudget` wrapping the existing `Allocator`.
  - Make `Allocator.budget` mutable.
  - `update(step)`: compute τ with EMA and floors (as `schedule.py` does for NSR), then T\* = clip(√(τF), T_lo, T_hi), then set `allocator.costs` to the measured costs and `allocator.budget` to T\*, then `counts = allocator._round(neyman(sigmas, T*, minimum, costs))`.
  - Log τ, F, T\* and the counts every step.
  - CLI: `--allocation-budget time`. State goes through the existing `state_dict` and checkpoint path.
- **Optional learning-rate coupling.** lr_t = lr_ref · (1 + τ/T_ref)/(1 + τ/T_t), McCandlish's ε_opt. Flag `--budget-lr-couple`; off by default; test both.
- **Pairing.** With a fixed 1M-token budget, the update count is fixed by the batch, so pair B′ with `--batch-size 4` (Srabon's knob) and judge it by time-to-target.
- **Tests.** The closed form against a brute-force grid on synthetic (v, s, c, F). Quantisation to chunks never exceeds the budget. Resume equivalence.

### B3. Static shapes by construction

- **Rule.** B′ changes only *how many* fixed-size forwards each unit runs, never `nrep`, rows or sequence length.
- **Why.** Compiled graphs under `--fast` are reused, with no recompiles (L4 p65–69: guards, recompiles, bucketing).
- **Acceptance.** `TORCH_LOGS=recompiles` shows zero recompiles after warm-up in a 20-step B′ run.

### B4. Lagged readout with no stalls

- **Split statistics.** Reduce them on the device, copy them `non_blocking` into a pinned host buffer at the end of `estimate`, and consume them at the *next* step. Allocation then lags one step (L4 p60 "run it every N steps", L6 p145).
- **`apply()`.** Replace the per-parameter `if not torch.isfinite(gradient).all()` (one host sync per parameter tensor, L3 p40) with a device-side combined flag that is checked at the readout interval.
- **All-reduce.** Bucket the per-parameter `average_ranks` all-reduces into one flat buffer (L7 bucketing).
- **Why now.** These are invisible at 8 s per step but show once B′ and F3 shorten steps.

---

## 5. Experiments and gates (the course loop: L1 p20, L3 p47, p90, p113)

Every row reports:
- a **benchmark record** (L2 p22): workload; L40S; torch/CUDA/driver; bf16; batch × context; CUDA-event timing; 3 warm-ups discarded; ≥ 20 timed steps; median and p10–p90;
- a **profile** of 3–5 steps (Kineto with `record_function` phases, kernel categories, `with_flops=True`);
- **two numbers** (L3 p113): steps/s, and time-to-target with the target fixed in advance;
- **quality:** test loss ± SD over seeds 42–44.

| ID | Question | Setup | Decision |
|---|---|---|---|
| E0 | What does fusion buy, and what is the new bottleneck? | Fixed recipe, eager vs `--fast`, frozen estimate and 20 training steps; `fast_check.py` cosine ≥ 0.9 gate | New baseline and new kernel-category table; recompute F and per-unit costs |
| E1 | Directions per forward for each estimator | Frozen; init and 1M checkpoints; 3 perturbation seeds; **equal forward rows**: chunk n=2, global (F1), antithetic, C H4-2 (sum-free), C H4-3 (`c-hubs`), C H8 (5 and 7 groups), masked windows w∈{256,512,1024}. Per-group cosine vs backprop (`gradient_check.compare`); effective draws from `fit_cosine_law` | Keep C in the direct phase only where it ≥ global plain within seed noise; C4 build only if windows give ≥ 1.3× effective draws |
| E2 | Where is bf16 the noise floor? | `noise_floor.py` per layer and group, init and 1M | Choose C2 placement (code or fp32 replay) per layer |
| E3 | Systems wins, no math change | F2, C1, C3, B4, one at a time (L3 p90 "change one thing"); per-phase CUDA-event times | Keep each change that is faster at equal outputs |
| E4 | Does it train better? | 1M, `--fast`, seeds 42–44, batch 8 and 4: fixed; uniform-0.5; F1; F1+F2+C1 (C′); B′; B′+C′ (D′) | Time-to-target and test loss ± SD against the strongest baseline (L9 p92: fair baseline), including Srabon's batch 4 |

Budget: one 1M run is 61 steps at 4–8 s. E4 is 3 seeds × 6 configs × 2 batches = 36 runs, about 4–5 GPU-hours. E0–E3 take about 1 GPU-hour.

**Explain step (L1 p20, step 8).** Show for each kept change:
- the phase and kernel-category breakdown, before and after;
- the Amdahl ceiling, before and after;
- directions per forward, before and after;
- where it sits on the L40S roofline.

---

## 6. Build order

| Order | Item | Effort | Why this position |
|---|---|---|---|
| 1 | F1 global baseline + E1 | ½ day code, ½ GPU-hour | Cheapest; settles whether C's direct-phase gain is real |
| 2 | E0 fast-path benchmark | 1 GPU-hour, no code | Every cost below changes after fusion |
| 3 | F2 site resume | ½–1 day | Exact, helps every method, feeds B′'s cost table |
| 4 | C1 block-0 pass sharing | 1–2 days | Biggest F cut, built on the code that already works (`c-hubs`) |
| 5 | B1–B4 time budget | 1–2 days | Turns lower F into more progress per second |
| 6 | E2 + C2 | ½ day + build | Only if E1 shows C ahead on trained weights |
| 7 | E4 training matrix | 4–5 GPU-hours | The result for the report |
| 8 | C3 Triton kernels | 1–2 days | Optional speed and memory |
| 9 | C4 windows | ½ day gate; 2–3 days build | Only if the masked gate wins |

If there are only 2–3 days before the report, build 1 → 2 → 4 → 5 and run E4 on seeds 42–44 at batch 8 only.
