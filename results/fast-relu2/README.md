# relu² without the fp32 round trip: before and after on one L40S (2026-12-14)

The fast-path profile (`results/fast-profile`) charged 0.48 s of a 3.58 s estimate to casting the
MLP's widest activation to fp32 and back. Commit `22d85b7` squares it as a bf16 product instead. This
is the re-measurement: the update is **16.6% faster** (4.038 s → 3.369 s median), with the same
estimate-quality gate result as before the change and, over three seeds of full-length training, no
change in loss (−0.0001 ± 0.0003).

## Protocol

- `scripts/fast_ab.sbatch` at `34f1e18`; "before" is the source at `4319071` (the commit before the
  change), "after" the source at `34f1e18`. The two trees differ in `model.py` (one function) and its
  test.
- One NVIDIA L40S, one job, torch 2.10.0+cu128, bf16 autocast. Step times differ between GPUs of the
  same model, so both sides ran on the same GPU.
- Benchmark: the training control (`--fast --reward-baseline running`, 1M tokens, population 256,
  seed 42), 16 updates, in the order before, after, after, before. Medians drop the first 3 updates.
- Profile: one estimate per side after three warm-ups (`profile_step.py`), reduced with
  `kernel_breakdown.py`.
- Validation: `fast_check.py` from the new source (fast vs eager estimate at a matched seed).

## Benchmark

| Run (in order) | Median step | p10–p90 | direct | hubs | embedding | scalars | head | local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before-1 | 4.024 s | 3.996–4.047 | 2.743 | 0.265 | 0.141 | 0.211 | 0.285 | 0.362 |
| after-1 | 3.364 s | 3.350–3.380 | 2.212 | 0.212 | 0.111 | 0.160 | 0.286 | 0.360 |
| after-2 | 3.374 s | 3.345–3.384 | 2.214 | 0.213 | 0.112 | 0.162 | 0.284 | 0.360 |
| before-2 | 4.052 s | 4.042–4.061 | 2.765 | 0.267 | 0.142 | 0.211 | 0.283 | 0.361 |

- The two "before" runs bracket the two "after" runs and differ from each other by 0.7%, so drift over
  the job is far smaller than the effect.
- Every phase that runs the transformer is 19–24% faster. Head and local do not run the MLP and did
  not move, which is the control inside the experiment.
- Peak memory (6.62 GiB) and the FLOP counts are unchanged: the saving is bytes moved, not arithmetic.
- Against the eager path the estimate is now 2.38× faster (`fast_check.json`; it was 1.97× in
  `results/fast-chubs-followup`).

## Profile: the predicted kernels are the ones that changed

GPU seconds per estimate:

| | GPU busy | Kernels | Copy | Fused | Matmul | Elementwise | Attention |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 4.023 | 52,260 | 0.778 | 1.127 | 1.223 | 0.676 | 0.126 |
| after | 3.288 | 51,304 | 0.230 | 0.954 | 1.208 | 0.679 | 0.125 |
| change | −0.735 | −956 | −0.548 | −0.173 | −0.015 | +0.003 | −0.001 |

- The 956 kernels that disappeared are the activation casts in front of `mlp.c_proj`. What is left
  there is the cast of its weight, 12 µs a call.
- The compiled relu² kernel went from `triton_poi_fused__to_copy_pow_relu_0` at 574 µs a call to
  `triton_poi_fused_mul_relu_0` at 382 µs: it now writes 2 bytes per element instead of 4.
- Matmuls, attention and the eager elementwise kernels are unchanged, as they should be.
- The profile predicted 0.5–0.6 s; the profiled estimate lost 0.735 s and the unprofiled update 0.67 s.
- Matmuls are now 37% of GPU time. The next targets are unchanged from `results/fast-profile`: the
  launch-bound head loop, the eager residual adds, and the local phase.

## Validation

- **The forward pass is bit-identical.** The product of two bf16 values is exact in fp32, so rounding
  it once gives the bits the old path produced by squaring in fp32 and casting
  (`test_relu2_stays_bf16_with_the_bits_of_the_fp32_round_trip`). The first update's training loss is
  the same to the last digit on both sides (8.318382).
- **The training trajectory is not bit-identical.** DUST caches each Linear's input for the weight
  update. `mlp.c_proj`'s cached input used to be the fp32 squares; it is now the bf16 values the matmul
  actually saw. Training loss differs from the second update on (by 1e-5 there), and validation loss
  by at most 0.0019 over the 10 evaluations of the 16 updates.
- **Estimate quality gate:** `fast_check` passes with the same per-group cosines as before the change
  (lowest: keys 0.943 and queries 0.967, every other group ≥ 0.994; clean loss 8.318519 vs 8.318515
  eager).

## Loss check: three seeds, full length

`scripts/fast_ab.sbatch REPO ROOT SEED 61` at `c3cb182` (same two sources), one L40S per seed, 61
updates, runs ordered before, after, after, before. Each side's value is the mean of its two runs.

| Seed | Best validation, before | after | after − before | Gap between the two before runs | between the two after runs | Median step, before → after |
|---|---:|---:|---:|---:|---:|---|
| 42 | 6.00967 | 6.00950 | −0.00017 | 0.00003 | 0.00107 | 3.690 → 3.132 s (−15.1%) |
| 43 | 6.03338 | 6.03304 | −0.00035 | 0 | 0 | 4.070 → 3.403 s (−16.4%) |
| 44 | 6.02814 | 6.02841 | +0.00028 | 0.00260 | 0.00058 | 4.058 → 3.380 s (−16.7%) |

- **Loss does not move:** after − before is −0.00008 ± 0.00032 in best validation and −0.00018 ±
  0.00049 in test loss (mean ± SD over seeds). Two runs of the same source differ by up to 0.0026, so
  the change is smaller than the run-to-run drift of either side.
- **The time saving holds on every seed:** −16.1% ± 0.9 points. Seed 42's GPU was about 9% faster
  than the other two for both sides, which is why the comparison is within a job.
- On seed 43 both pairs of identical runs agree to the last digit over 61 updates; on seeds 42 and 44
  they do not. The fast path is not run-to-run deterministic over a full run, before or after.
- The 12 runs are in W&B, groups `fast-relu2-seed42` to `fast-relu2-seed44`.

## Limits

- The two "after" runs agree bit for bit through update 11 and then differ by up to 4e-4 in validation
  loss; the two "before" runs agree through all 16. The cause was not found. Arms that are identical
  for 16 updates also drift apart by about 0.001 over 61 updates in `results/bc-gpu` (site resume
  against its control), so run-to-run differences of this size exist on the old path too.
- One GPU model and one recipe (population 256).

## Files

`before-1`, `after-1`, `after-2`, `before-2` (`config.json`, `metrics.jsonl`, `result.json`) and their
logs, `comparison.txt` (from `compare_runs.py`), `profile-before`, `profile-after` (operator tables and
summaries), `breakdown.txt`, `breakdown.json`, `fast_check.json`, `fast-check.log`, `commit.txt`,
`commit-before.txt`, `nvidia-smi.txt`, `trace-sha256.txt`, and `seed42`, `seed43`, `seed44` (the loss
check, source in `seeds-commit.txt`). The two traces are not in the repo: they are the
W&B artifact `fast-relu2-traces-34f1e18` in `dyf2101-columbia-university/dust-hpml` (run
`fast-relu2/34f1e18`), as `before/trace.json.gz` and `after/trace.json.gz`.
