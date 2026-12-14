# Where the fast path spends its time (one L40S, 2026-12-14)

Every earlier profile in `results/` is of the eager path at about 8 s per update. `--fast` halved the
update, so the old bottleneck table no longer applies. This archive profiles the fast path again and
ranks what is left. Source `b8cfcb2`, job script `scripts/fast_profile.sbatch`.

## Protocol

- One NVIDIA L40S, torch 2.10.0+cu128, bf16 autocast, 1M-token recipe, population 256, batch 8 × 2,048,
  initialised weights, seed 42.
- Each case: three estimates discarded (the fast path compiles in the first), then one estimate
  profiled with Kineto (`new_implementation/profile_step.py`).
- Reduction: `new_implementation/kernel_breakdown.py` charges each kernel to the phase that launched
  it and to a category by its name. `breakdown.txt` and `breakdown.json` hold every table.
- The profiler slows the host, so the shares below are from the profile and the step times are from
  the unprofiled 16-update runs of the same configurations (`results/bc-gpu`, systems stage).
- The traces (11–22 MB each) are not in the repo. They are the W&B artifact
  `fast-profile-traces-b8cfcb2` in `dyf2101-columbia-university/dust-hpml` (run `fast-profile/b8cfcb2`),
  one `<case>/trace.json.gz` per case; `trace-sha256.txt` holds their checksums.

## Result 1: the GPU's time moved from elementwise kernels and attention to matmuls and casts

GPU seconds per estimate, by kind of kernel:

| Case | GPU busy | busy ÷ host | Kernels | Matmul | Fused | Copy | Elementwise | Attention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eager, stock DUST | 7.135 | 0.96 | 81,093 | 1.150 | 0 | 1.341 | 2.595 | 1.419 |
| fast, stock DUST | 3.576 | 0.92 | 52,029 | 1.146 | 0.999 | 0.656 | 0.577 | 0.119 |
| fast, running baseline (control) | 3.575 | 0.92 | 52,260 | 1.143 | 0.999 | 0.658 | 0.579 | 0.119 |
| fast, + site resume | 3.465 | 0.92 | 50,705 | 1.101 | 0.945 | 0.657 | 0.573 | 0.113 |
| fast, c-hubs | 2.334 | 0.89 | 42,365 | 0.675 | 0.556 | 0.463 | 0.507 | 0.073 |
| fast, c-hubs + pass sharing + site resume | 2.066 | 0.88 | 37,782 | 0.548 | 0.473 | 0.404 | 0.523 | 0.059 |

- **Matmuls did not change** (1.15 s, the same 8,326 kernels) and are now the largest category at 32%.
  They are the compute the estimator asks for; the other 68% is memory traffic around them.
- **Attention fell from 1.42 s to 0.12 s** (flash and FlexAttention instead of the dense masked
  kernel). It is 3% of GPU time, while the FLOP model still prices it as dense.
- **Copies and unfused elementwise kernels are still 1.24 s, 35% of the estimate.** They are what a
  systems change can remove without touching the estimator.
- Model FLOP utilisation rose from 12% to 24% of the L40S's bf16 peak (3.56e14 executed FLOPs per
  update over a 4.03 s update, against 362 TFLOP/s).

## Result 2: why site resume saves 2.6% of the step for 6.8% of the FLOPs

Site resume skips the start block's norm, Q/K/V matmuls, rotary embedding and attention. In the
profile it removes 478 matmul kernels (0.042 s), 355 fused kernels (0.054 s) and 14 attention kernels
(0.006 s): 0.11 s of 3.575 s, 3.1% of GPU time, which matches the 2.6% lower median step. Most of the
FLOPs it removes are attention FLOPs, and under `--fast` attention costs a tenth of what it did. The
change is exact and worth keeping, but its ceiling on the fast path is the 3% attention share plus the
start block's matmuls. Lecture 2's point in one line: a FLOP count predicts time only for
compute-bound work.

## Result 3: where the control's update goes, phase by phase

Unprofiled median seconds per update (16 updates, first 3 dropped), with the profile's reading:

| Phase | Seconds | Share | busy ÷ host | Kernels | Median kernel | Reading |
|---|---:|---:|---:|---:|---:|---|
| direct | 2.749 | 68% | 1.04 | 21,481 | 59 µs | GPU-bound. 0.42 s of copies, 0.30 s of unfused elementwise |
| local | 0.361 | 9% | 1.25 | 5,298 | 41 µs | GPU-bound. 53% copies and unfused elementwise, fp32 matmuls |
| head | 0.284 | 7% | 0.40 | 18,446 | 2.1 µs | **Launch-bound.** A 512-iteration loop, 36 tiny kernels each |
| hubs | 0.265 | 7% | 0.98 | 2,177 | 56 µs | GPU-bound, the same mix as direct |
| scalars | 0.213 | 5% | 0.63 | 3,453 | 28 µs | Partly host-bound: 16 short full forwards |
| embedding | 0.142 | 4% | 0.95 | 1,145 | 57 µs | GPU-bound |
| clean | 0.016 | 0% | 0.77 | 247 | 20 µs | |

A ratio near 1 means the GPU never waits, so removing GPU work removes time. The head phase is the
opposite: the GPU is idle for 60% of it under the profiler, the phase is identical in the eager and
fast profiles (the same 18,446 kernels), and it is the one phase `--fast` did not speed up.

## Result 4: the largest single removable cost is one dtype round trip

`kernel_breakdown.py --kernel bfloat16_copy` on the control's trace:

| GPU ms | Kernels | Mean | Launched by | Outer input shapes |
|---:|---:|---:|---|---|
| 441.7 | 1,656 | 267 µs | `linear > to > _to_copy > copy_` | `[16, 2048, 2048]`, weight `[512, 2048]` |
| 37.1 | 272 | 137 µs | `linear > to > _to_copy > copy_` | `[8, 2048, 2048]`, weight `[512, 2048]` |
| 19.1 | 164 | 117 µs | `to > _to_copy > copy_` | `[16, 2048, 8, 64]` |
| 15.7 | 316 | 50 µs | `to > _to_copy > copy_` | `[8, 2048, 8, 64]` |

The first two rows are `mlp.c_proj`. Its input is relu², and CUDA autocast runs `pow` in fp32, so the
compiled relu² kernel writes the MLP's `[rows, T, 2048]` activation in fp32 and the Linear casts all
of it back to bf16: **0.48 s of the 3.575 s estimate (13%) is spent converting one tensor to fp32 and
back.** The compiled relu² kernel itself (`triton_poi_fused__to_copy_pow_relu_0`, 0.49 ms a call) also
writes 4 bytes per element where 2 would do. Squaring as a product keeps the tensor in bf16 with the
same bits; that change and its before/after measurement are in `results/fast-relu2`.

## What to change next, in order of expected saving

Expected savings are GPU seconds per control update read from this profile, so they are upper bounds
until each is measured the same way (`scripts/fast_ab.sbatch`).

| # | Change | Evidence here | Expected | Exact? |
|---|---|---|---:|---|
| 1 | relu² as a bf16 product | 0.48 s of casts, plus a narrower write in the fused kernel | 0.5–0.6 s (13–15%) | yes, same bits into the matmul |
| 2 | Compile or batch the head loop | 18,446 kernels of 2 µs, busy ÷ host 0.40, 84% copies and elementwise | about 0.2 s (5%) | yes |
| 3 | Fold the residual adds into the next compiled kernel | 2,056 eager bf16 adds of `[rows, T, 512]`, 0.14 s | about 0.14 s (3%) | yes |
| 4 | Fuse the local phase's elementwise work | 0.17 s of copies and unfused elementwise in a 0.32 s phase | about 0.1 s (3%) | yes |
| 5 | Value-gate path: keep `v` in bf16 | 0.035 s of casts and 0.039 s of adds on `[rows, T, 8, 64]` | about 0.05 s (1%) | yes |
| 6 | Scalars phase | 16 forwards for 16 numbers, busy ÷ host 0.63 | 0.21 s, coded arms only (pass sharing already removes it) | no, changes the estimator |

Not worth more work: attention (3% of GPU time), and anything priced by FLOPs alone.

## Compilation is paid once

`compile-summary.txt`: over 8 updates of the control with site resume there are 17 recompiles and no
graph breaks. All 17 fall inside the first update (one graph per batch shape and per autocast state);
updates 2–8 take 3.48–3.52 s each. Nothing recompiles in steady state, so no shape bucketing is needed
(Lecture 4).

## Limits

- One estimate per case on initialised weights. Shares can shift on trained weights only through the
  recipe, which does not change during a run.
- Step times differ between GPUs of the same model: this job's GPU ran the same update in 3.50 s that
  the systems job's GPU ran in 3.93 s. Compare times only within one job.
- Hardware counters were not read, so the split between compute, memory traffic and launch is inferred
  from kernel identity, kernel length and GPU idle time.

## Files

`<case>/table_cuda.txt`, `<case>/table_cpu.txt`, `<case>/summary.json` (from `profile_step.py`),
`<case>.log`, `breakdown.txt`, `breakdown.json`, `compile-summary.txt`, `trace-sha256.txt`,
`nvidia-smi.txt`, `commit.txt`.

Rebuild the tables from a trace:

```sh
python new_implementation/kernel_breakdown.py TRACE.json.gz
python new_implementation/kernel_breakdown.py TRACE.json.gz --kernel bfloat16_copy
```
