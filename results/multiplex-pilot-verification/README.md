# Frozen multiplexing pilot on L40S

Slurm job `14168436` completed on `ins059` in 25m39s with exit `0:0`. It retained
2,880 estimates across 180 cells and discarded three warm-ups per cell. The pilot used one
NVIDIA L40S, driver 550.54.14, Python 3.11.5, and PyTorch 2.10.0+cu128.

The experiment used the first eight verified FineWeb 1M training rows at context 2,048. It
compared seed-42 initialization with the validation-selected seed-42 1M backprop checkpoint.
[Checkpoint provenance](../gradient-quality-verification/README.md)

The FP32 reference used chunk size one, with autocast and TF32 disabled. Estimates used bf16
autocast and the `high` float32 matmul setting. Each frozen state shared its reference and clean
capture across all cells. The sweep crossed blocks 0, 3, and 6, σ 0.1, 0.2, and 0.4, `nrep` 2
and 8, and all five methods at a pass setting of 16. The method order rotated across perturbation
seeds 100–115 within each configuration.

## Results at σ 0.2

Layer cosine gives each of the three selected matrices the same weight. Entries show the mean
± sample SD over 16 perturbation seeds on the frozen state and batch.

| State | nrep | Block | Separate | Separate/2 | Joint | Hadamard | Rademacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initialized | 2 | 0 | 0.121 ± 0.012 | 0.087 ± 0.010 | 0.086 ± 0.010 | 0.093 ± 0.009 | 0.073 ± 0.008 |
| Initialized | 2 | 3 | 0.291 ± 0.013 | 0.218 ± 0.016 | 0.198 ± 0.024 | 0.225 ± 0.018 | 0.160 ± 0.029 |
| Initialized | 2 | 6 | 0.372 ± 0.010 | 0.282 ± 0.017 | 0.253 ± 0.012 | 0.285 ± 0.015 | 0.206 ± 0.038 |
| Initialized | 8 | 0 | 0.157 ± 0.009 | 0.111 ± 0.012 | 0.115 ± 0.009 | 0.093 ± 0.009 | 0.073 ± 0.008 |
| Initialized | 8 | 3 | 0.364 ± 0.012 | 0.275 ± 0.010 | 0.247 ± 0.017 | 0.225 ± 0.018 | 0.160 ± 0.029 |
| Initialized | 8 | 6 | 0.465 ± 0.006 | 0.358 ± 0.011 | 0.321 ± 0.012 | 0.285 ± 0.015 | 0.206 ± 0.038 |
| 1M backprop | 2 | 0 | 0.264 ± 0.007 | 0.191 ± 0.011 | 0.156 ± 0.009 | 0.201 ± 0.010 | 0.138 ± 0.027 |
| 1M backprop | 2 | 3 | 0.143 ± 0.014 | 0.106 ± 0.017 | 0.123 ± 0.013 | 0.167 ± 0.011 | 0.118 ± 0.016 |
| 1M backprop | 2 | 6 | 0.023 ± 0.017 | 0.014 ± 0.013 | 0.018 ± 0.021 | 0.026 ± 0.014 | 0.020 ± 0.015 |
| 1M backprop | 8 | 0 | 0.338 ± 0.006 | 0.247 ± 0.009 | 0.209 ± 0.008 | 0.201 ± 0.010 | 0.138 ± 0.027 |
| 1M backprop | 8 | 3 | 0.183 ± 0.019 | 0.130 ± 0.017 | 0.162 ± 0.014 | 0.167 ± 0.011 | 0.118 ± 0.016 |
| 1M backprop | 8 | 6 | 0.027 ± 0.013 | 0.015 ± 0.017 | 0.023 ± 0.019 | 0.026 ± 0.014 | 0.020 ± 0.015 |

At matched suffix work, the paired Hadamard cosine difference versus Separate/2 was
−0.051 ± 0.019 at initialized block 3, nrep 8, and +0.038 ± 0.024 at the same block and nrep
on the trained checkpoint. The reported SD is computed after subtracting the scores within each
seed. The seeds vary perturbations on the same inputs and weights. The matrices and blocks share
those inputs and weights.

The table below shows CUDA event medians and observed ranges in milliseconds, again over 16
retained seeds per method. Host clock distributions and seed-paired differences for both clocks
are in the saved summary.

| State | nrep | Block | Separate | Separate/2 | Joint | Hadamard | Rademacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initialized | 2 | 0 | 995.2 [994.2, 998.2] | 498.8 [498.2, 500.1] | 516.1 [515.7, 517.7] | 519.9 [519.3, 521.1] | 519.6 [519.1, 521.2] |
| Initialized | 2 | 3 | 687.5 [687.2, 687.9] | 344.8 [344.5, 345.0] | 361.6 [361.4, 361.9] | 364.6 [364.3, 365.0] | 364.6 [364.2, 364.9] |
| Initialized | 2 | 6 | 376.0 [375.8, 376.5] | 189.1 [188.8, 189.3] | 205.4 [205.2, 205.5] | 208.3 [208.1, 208.4] | 208.3 [208.1, 208.5] |
| Initialized | 8 | 0 | 1098.4 [1097.8, 1099.4] | 550.6 [550.2, 551.0] | 561.0 [560.7, 561.4] | 562.8 [562.2, 563.2] | 562.8 [562.3, 563.2] |
| Initialized | 8 | 3 | 749.5 [749.1, 750.3] | 376.0 [375.6, 376.6] | 386.6 [386.2, 386.8] | 388.3 [387.9, 388.8] | 388.4 [388.1, 388.7] |
| Initialized | 8 | 6 | 395.2 [394.7, 395.4] | 198.9 [198.5, 199.2] | 209.2 [208.7, 209.4] | 211.1 [210.8, 211.3] | 211.1 [210.9, 211.4] |
| 1M backprop | 2 | 0 | 1006.1 [1005.5, 1006.6] | 504.1 [503.7, 504.3] | 519.5 [519.4, 519.8] | 521.6 [521.2, 522.1] | 521.7 [521.4, 522.0] |
| 1M backprop | 2 | 3 | 693.7 [693.4, 694.2] | 347.9 [347.7, 348.2] | 363.7 [363.4, 364.1] | 366.2 [366.0, 366.4] | 366.2 [366.1, 366.5] |
| 1M backprop | 2 | 6 | 378.1 [377.9, 378.4] | 190.1 [189.9, 190.2] | 206.2 [206.1, 206.4] | 208.7 [208.5, 208.9] | 208.7 [208.4, 208.9] |
| 1M backprop | 8 | 0 | 1103.0 [1101.7, 1103.5] | 552.7 [552.2, 553.1] | 563.1 [562.4, 563.7] | 565.1 [564.6, 565.4] | 565.0 [564.6, 565.2] |
| 1M backprop | 8 | 3 | 749.8 [749.3, 750.2] | 376.0 [375.9, 376.5] | 386.6 [386.4, 387.0] | 388.4 [388.1, 388.7] | 388.4 [388.1, 388.6] |
| 1M backprop | 8 | 6 | 395.3 [395.0, 395.8] | 198.9 [198.8, 199.2] | 209.2 [208.8, 209.5] | 211.2 [210.9, 211.6] | 211.2 [210.8, 211.4] |

## Work and measurement scope

| Method | Logical suffix rows per estimate | Applied rows per group | Independent Gaussian directions per group |
|---|---:|---:|---:|
| Separate | 32 | 16 | 16 |
| Separate/2 | 16 | 8 | 8 |
| Joint | 16 | 16 | 16 |
| Hadamard | 16 | 16 | 4 |
| Rademacher | 16 | 16 | 4 |

Each logical suffix row covers the eight-sequence batch. The analytic counts cover suffix block
and head matmuls, with separate totals for causal/windowed work and dense execution. At block 0,
the 16-row methods each account for 17.87 trillion needed and 23.09 trillion dense-executed
matmul FLOPs. Separate uses twice that suffix work. The ledger excludes RNG, decoding,
reassembly, shared reference and clean capture, and other non-matmul operations.

Timing includes reseeding, suffix estimation, reassembly, and normalization. The host clock
stops before the final CUDA event synchronization. The CUDA event interval can include gaps.
The pilot supplies descriptive timings from one job with rotated methods and repeated seeds.
The limiting phase and sustained GPU utilization remain unmeasured. End-to-end training time,
convergence, learning-rate selection, and held-out validation performance remain open.

## Verify the archive

Run from the repository root, or copy `verify_pilot.py` and its sibling `archive/` to another
directory. The verifier uses the standard library in Python 3.11 or newer and writes its
report to stdout. Python 3.10 can round sample standard deviations differently, which breaks
the byte comparison with `summary.json`.

```bash
proof=$(mktemp)
python3 -IB results/multiplex-pilot-verification/verify_pilot.py > "$proof" &&
  cmp "$proof" results/multiplex-pilot-verification/summary.json
```

The verifier checks the pinned publisher inventory, decompressed byte identities against the
native SHA-256 and size receipts, Git archive commit and 22 diagnostic source hashes, tokenizer
hash, scheduler completion, frozen identities, and the full run roster. It recomputes suffix
matmul work, draw and direction counts, ratios, cosine aggregates, seed means and sample SDs, and
timing percentiles. The scalar variance trace gives the standard-error norm and, with sample
norms and reference dot products, an identity for the squared empirical bias norm. The bias
identity uses relative tolerance `1e-8` and absolute tolerance `1e-14` for rounding. Recomputing
the norms and empirical bias vectors from scratch would require the original gradient vectors.
The archive identifies the original training and checkpoint tensors by digest.

The summary contains all 180 cells with 16 per-seed observations each and all 360 method-pair
contrasts. Each contrast uses `method − baseline` at the same state, nrep, block, σ, pass setting,
and seed before computing the mean and SD. The native result retains per-matrix norms, cosines,
and empirical bias, variance, and standard-error fields.
[Verified summary](summary.json) · [Original result](archive/diagnostics/result.json.gz)

## Job provenance

The diagnostic source commit is `7fe199a512d0dfa36e6db272b3702de81992343a`. The source tar
and native result use lossless gzip with an empty filename and zero timestamp.
[Original source tar](archive/source.tar.gz) · [Original result](archive/diagnostics/result.json.gz)

The manifest records the executed argument vector and working directory, the FineWeb manifest,
`train_1M.pt` and tokenizer SHA-256s, and the batch and input/target tensor identities. The launch
record contains the diagnostic and Slurm commands and the checkpoint path and SHA-256. The batch
script stages the data and checks the launch, source and checkpoint digests before executing.
[Native manifest](archive/diagnostics/manifest.json) · [Launch record](archive/launch.json) ·
[Batch script](archive/diagnostics.sbatch) · [Input digests](archive/inputs.sha256)

The native inventory gives the byte lengths and digests of the downloaded originals. The Slurm
feasibility check preceded submission. The remaining receipts record allocation and execution.
[Native inventory](archive/remote-inventory.json) · [Slurm feasibility check](archive/slurm-test-only.txt) ·
[Submission](archive/submission.txt) · [Scheduler accounting](archive/slurm-accounting.txt) ·
[Job log](archive/job-14168436.log) · [Environment](archive/environment.txt) · [GPU inventory](archive/nvidia-smi.txt)
