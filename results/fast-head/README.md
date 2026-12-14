# The head phase compiled: before and after on one L40S (2026-12-14)

The fast-path profile (`results/fast-profile`) found the head phase launch-bound: 18,446 kernels a
step, most of them 2 µs long, with the GPU idle for most of the phase, and no gain from `--fast`.
Commit `f2fc5c7` compiles the per-chunk arithmetic. The head phase is **74.5% faster** (0.288 s →
0.074 s) and the update **6.1% faster** (3.358 s → 3.154 s median).

## Protocol

`scripts/fast_ab.sbatch` at `f2fc5c7`; "before" is the source at `c3cb182`. The trees differ in
`dust.py` (`_head_chunk` and its call in `DUST.head_error`) and the tests. Otherwise as in
`results/fast-relu2`: one NVIDIA L40S, one job, the training control for 16 updates in the order
before, after, after, before, one profiled estimate per side, then `fast_check` from the new source.
Both sides include the relu² change.

## Benchmark

| Run (in order) | Median step | p10–p90 | head | direct | local | hubs | scalars | embedding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before-1 | 3.353 s | 3.329–3.373 | 0.290 | 2.204 | 0.360 | 0.212 | 0.161 | 0.111 |
| after-1 | 3.152 s | 3.143–3.161 | 0.074 | 2.212 | 0.361 | 0.212 | 0.163 | 0.112 |
| after-2 | 3.156 s | 3.146–3.161 | 0.074 | 2.214 | 0.361 | 0.213 | 0.162 | 0.112 |
| before-2 | 3.363 s | 3.357–3.381 | 0.286 | 2.211 | 0.360 | 0.212 | 0.162 | 0.112 |

Only the head phase moved; every other phase is within 1.5% on both sides. The saving, 0.21 s, is what
the profile predicted (about 0.2 s). Against the eager path the estimate is now 2.52× faster
(`fast_check.json`).

## Profile

| Head phase | Host span | GPU busy | Kernels | Median kernel | Copy | Elementwise | Fused |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 0.509 s | 0.281 s | 18,446 | 2.1 µs | 0.077 s | 0.163 s | 0 |
| after | 0.227 s | 0.071 s | 4,240 | 8.0 µs | 0.003 s | 0.024 s | 0.018 s |

- Each chunk went from 36 kernels to 8. The jittered slab, its soft cap, the partition sum, the
  target's logit and the reward's mask are one compiled reduction kernel at 27 µs a call; before, they
  were a dozen passes over a `[16, 2048, 256]` fp32 tensor.
- The estimate's GPU busy time fell from 3.339 s to 3.098 s and its kernel count from 51,304 to
  37,098.
- What is left in the head phase is the noise generation (0.010 s), the bf16 matrix-vector product
  that forms the error (0.015 s) and the slice update.

## Validation

- On identical logits the compiled form's arithmetic equals the loop bit for bit on CPU
  (`test_head_chunk_is_the_loop_bit_for_bit_on_the_same_logits`). On the GPU the fused kernel may
  contract or reorder floating-point operations, so GPU results are equal to rounding, not to the bit.
- `fast_check` passes with unchanged per-group cosines: the head group is 1.0000, the lowest are keys
  0.943 and queries 0.967 as before.
- Validation loss differs from "before" by at most 0.0011 over the 10 evaluations of 16 updates. The
  two "before" runs differ from each other by 0.0004, so about a third of that is run-to-run drift.

## Limits

This job is 16 updates of one seed on one GPU model and one recipe. The full-length loss check of
this change is in `results/fast-stack` (`head` against `relu2`, five seeds): best validation loss
+0.0005 ± 0.0011, step −6.0% on every seed.

## Files

As in `results/fast-relu2`: the four runs and their logs, `comparison.txt`, `profile-before`,
`profile-after`, `breakdown.txt`, `breakdown.json`, `fast_check.json`, `fast-check.log`, `commit.txt`,
`commit-before.txt`, `nvidia-smi.txt`, `trace-sha256.txt` (the two traces are not in the repo).
