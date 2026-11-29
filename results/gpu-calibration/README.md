# Frozen-estimate calibration on one NVIDIA L40S

All five cases completed on source commit `77e0ca3140b7f3b4a3b0c3a5a2a975881d237ba6`. The raw traces establish the efficient SDPA backend and show that the `direct` phase occupied the most GPU time in every case. Substituting trace-derived host API durations into the roofline still leaves 1.699 to 2.666 s between the modeled estimate and the observed window. The measurements describe one frozen model and batch. They leave the limiting hardware resource and relative training performance unresolved. [Independent audit](audit.json)

## Run protocol

- **Allocation.** GPU job `14167477` finished `COMPLETED`, exit `0:0`, in 637 s on `ins039`. It had one L40S and 64 GiB on one node. The script requested eight CPUs per task. The job environment reported `SLURM_CPUS_PER_TASK=11`, which the script assigned to `OMP_NUM_THREADS` and `MKL_NUM_THREADS`. Torch reported 11 threads. Slurm accounting listed 12 allocated CPUs. The dependent CPU packaging job `14167981` finished `COMPLETED`, exit `0:0`, in 38 s on `ins075`, with two allocated CPUs and 4 GiB. [GPU script](evidence/capture/calibrate.sbatch) · [Job environment](evidence/capture/environment.txt) · [Slurm accounting](evidence/packaging/slurm-accounting.txt)
- **Runtime.** Python 3.11.5 and PyTorch 2.10.0+cu128 ran on Linux x86-64 with CUDA runtime 12.8 and NVIDIA driver 550.54.14. The single visible device was an L40S with compute capability 8.9 and 47,803,596,800 bytes of reported device memory. The estimates used BF16 autocast and `high` FP32 matmul precision. [GPU inventory](evidence/capture/nvidia-smi.txt) · [Runtime manifest](evidence/capture/stock/manifest.json)
- **Frozen inputs.** Every case initialized the same 8-layer, width-512 model from seed 42 with no checkpoint. The before and after state-dict hash is `65daa6215b6ef81e805a1a7f4acf5240963639f6fcdd6f6c9396ebde6e6ef026` in each case. This hash covers state-dict tensors and omits nonpersistent buffers. The input was the first eight rows of `train_1M.pt`, with 2,049 int64 tokens per row to produce 2,048 next-token pairs. The frozen row tensor hash is `1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951`. Perturbation RNG seed 45 continued across the estimates within each case. [Manifest](evidence/capture/stock/manifest.json) · [Result](evidence/capture/stock/result.json)
- **Work.** All cases used cached suffix replay, world size 1, batch 8, and two perturbations per chunk. Each recipe counted a nominal population of 256 and 1,616 total draws. The `matched` recipe adjusts per-layer allocations for length-four codes. `split` enables split-half measurement on that recipe. The two coded cases share 112 writer and hidden forward rows in 56 chunks and 28 code sequences. Those rows count as 224 group draws and 56 independent group directions, using 84 noise fields. The total direct forward-row count, including hubs and embeddings, is 256 for stock, matched, and split and 144 for each coded case. [Case manifests](evidence/capture/) · [Independent cost checks](audit.json)
- **Timing.** Cases ran sequentially in the order below. Each discarded three ordinary warm-ups, kept five ordinary timings, and then captured one separate estimate with Kineto. Shape and memory recording were disabled. The ordinary host clock stops before the timing synchronization. CUDA events can include idle gaps. The Kineto window starts after a device synchronization and includes a final labeled device drain. All timings cover `DUST.estimate`, including the training loss readout. They exclude optimizer updates, split statistics host readout, and allocator decisions. [Launch arguments](evidence/capture/launch.json) · [Frozen timing and profiler source](evidence/capture/source.tar.gz)

## Ordinary timing

Times are in milliseconds. Ranges use the minimum and maximum of the five retained samples. The audit records all samples and the interpolated p10 and p90 of both clocks. Peak allocated CUDA memory includes warm-up estimates.

| Case | Host median | Host range | CUDA event median | CUDA event range | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Stock | 8042.818 | 8023.252–8065.335 | 8042.773 | 8023.230–8065.291 | 6.379 |
| Matched | 7862.755 | 7838.730–7887.179 | 7862.683 | 7838.696–7887.105 | 6.379 |
| Split | 7909.341 | 7900.370–7940.581 | 7909.266 | 7900.343–7940.503 | 6.474 |
| Hadamard | 5104.542 | 5097.789–5111.114 | 5104.540 | 5097.797–5111.080 | 6.567 |
| Rademacher | 5102.969 | 5096.026–5109.938 | 5102.965 | 5096.037–5109.901 | 6.567 |

The matched and split medians differ by 46.586 ms in this fixed-order allocation. The two coded medians differ by 1.573 ms and their ranges overlap. Both coded recipes processed fewer forward rows and recorded lower estimate times. The protocol used a fixed case order and one allocation. The node reported startup load averages of 3.76, 1.74, and 1.25. The record contains no load time series, training tuning, or held-out loss. The final ordinary estimate in each case passed finite loss and gradient checks. Raw trace work and job completion corroborate the observed execution. The closest end-to-end evidence remains the separate three-seed baseline. [Ordinary samples](audit.json) · [Three-seed baseline](../baseline-three-seed/README.md)

## Kineto device activity

Each row describes one separate capture. Busy time is the union of GPU kernel, copy, and memset intervals in `dust/estimate`. Idle time is the rest of that window. The disjoint phase partition follows the phase of each activity's issuing API.

| Case | Window (s) | GPU busy (s) | GPU idle (s) | Kernels | Copies | Memsets | Linked SDPA calls | Direct phase (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock | 8.140291 | 8.031415 | 0.108876 | 81,038 | 46 | 9 | 1,160 | 5.816496 |
| Matched | 7.948123 | 7.837459 | 0.110664 | 79,599 | 46 | 9 | 1,133 | 5.742850 |
| Split | 8.009193 | 7.902025 | 0.107168 | 80,197 | 46 | 137 | 1,133 | 5.803935 |
| Hadamard | 5.181718 | 5.091850 | 0.089867 | 60,735 | 54 | 9 | 781 | 3.002666 |
| Rademacher | 5.177299 | 5.091975 | 0.085325 | 60,875 | 46 | 9 | 781 | 3.002936 |

Every GPU row linked to a CUDA API and an issuing phase. All five captures have zero kernel/memory overlap in the disjoint partition. Their copy and memset intervals together occupy 0.056 to 0.149 ms per window. Each capture has 1,152 device-to-device bytes and 40 device-to-host bytes recorded by memcpy events. Hadamard has another 256 host-to-device bytes across eight copies. These copy totals cover recorded transfers. They give no estimate of memory traffic inside kernels. [Independent audit](audit.json)

The verifier pairs the public SDPA operator and its efficient implementation through host interval nesting. It collapses nested same-name wrapper rows and links each implementation to a positively timed CUTLASS kernel by the issuing API and trace external ID. The independent workload check matches SDPA calls in each issuing phase, including 196 in `local` in every case. The operator and kernel links establish the observed backend without relying on the roofline fit. [Independent audit](audit.json)

## Roofline comparison

The simple analytic cost counts needed attention pairs and a dense-executed convention. Both are model FLOP counts. The detailed ledger separately includes operations such as local credit and projection contractions, split statistics, and coded noise and decode work. It models logical operand bytes against 864 GB/s of L40S GDDR6 bandwidth and uses precision-specific compute peaks. Its GPU floor is the sum of the per-operation maximum of modeled compute and DRAM time.

| Case | Needed TFLOP | Dense-executed TFLOP | Direct forward rows | Analytic MFU, needed / dense |
|---|---:|---:|---:|---:|
| Stock | 268.673 | 355.761 | 256 | 9.23% / 12.22% |
| Matched | 261.611 | 346.484 | 256 | 9.19% / 12.17% |
| Split | 261.611 | 346.484 | 256 | 9.14% / 12.10% |
| Hadamard | 161.437 | 217.841 | 144 | 8.74% / 11.79% |
| Rademacher | 161.437 | 217.841 | 144 | 8.74% / 11.79% |

Analytic MFU divides modeled FLOPs by the ordinary CUDA-event median and a dense BF16 peak of 362.05 TFLOP/s. The simple FLOP convention gives matched and split identical counts. The detailed ledger charges the split work. [Independent cost checks](audit.json) · [Accounting model](../../new_implementation/accounting.py)

| Case | Modeled GPU floor (s) | Modeled / linked launch count | Linked API mean / median (µs) | Original prediction (s) | Trace-derived prediction (s) | Window minus trace-derived prediction (s) |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 5.228 | 68,186 / 81,038 | 80.287 / 3.847 | 5.228 | 5.474 | 2.666 |
| Matched | 5.130 | 66,907 / 79,599 | 79.441 / 3.860 | 5.130 | 5.315 | 2.633 |
| Split | 5.186 | 67,473 / 80,197 | 79.366 / 3.854 | 5.186 | 5.355 | 2.654 |
| Hadamard | 3.478 | 50,403 / 60,735 | 50.136 / 3.705 | 3.478 | 3.478 | 1.704 |
| Rademacher | 3.478 | 50,479 / 60,875 | 63.797 / 3.689 | 3.478 | 3.478 | 1.699 |

The original issue term uses the modeled launch count times 5 µs. The trace-derived term multiplies the modeled launch count by the mean duration of unique linked host launch calls under Kineto. Both predictions take the maximum of the issue term and modeled GPU floor. Using the observed count with the observed mean still leaves 1.294 to 1.704 s of residual across the five windows. The kernel unions alone are 1.46 to 1.54 times the modeled GPU floors. The residuals are model errors with unknown causes.

Host API duration includes runtime work and profiler effects. Host calls can overlap GPU activity and cannot be added to GPU busy time. The instrumented window is 1.011 to 1.015 times the ordinary host median across cases. The clocks and window boundaries differ, so those ratios combine instrumentation and timing-scope effects. Neither gaps nor logical byte counts establish a host-launch, DRAM, or compute bottleneck. Production NVTX and Nsight Systems timelines and any justified Nsight Compute counter probe remain separate. [Per-phase and total comparisons](audit.json)

## Verify the archive

The verifier uses the Python standard library and Git. It authenticates the original 37-member inventory and seven packaging records, including a separately pinned Slurm accounting file. It verifies each member against its original byte count and SHA-256, then checks the archived source files against the source commit. The five gzip trace members and the gzip source tar were created with `gzip -n -6 -c`. Their decompressed bytes match the original records. The retained original `records.tar.gz` is 65,580,030 bytes with SHA-256 `9ab3bbc44462998d5df3c335bcaa560746da0531513fb9d5e47ae7531b68e649`. Its identity is bound by the pinned inventory and the dependent packaging log. [Original identity](evidence/identity.json) · [Packaging log](evidence/packaging/job-14167981.log)

The verifier reads one trace at a time and independently recomputes all saved trace counters and timing arithmetic. It derives draw, forward-row, and FLOP accounting from the frozen settings. The detailed operation ledger is reproduced from the authenticated source. The activity unions, SDPA evidence, and residual arithmetic are independent of the producer's reduced output. Run these commands at the repository root with the source commit available in Git. Python 3.13.5 reproduced the saved audit byte for byte.

```sh
python3 -S -m unittest discover -s results/gpu-calibration -v
python3 -S results/gpu-calibration/verify.py > /tmp/dust-gpu-calibration-audit.json
cmp /tmp/dust-gpu-calibration-audit.json results/gpu-calibration/audit.json
```

With an inventory reader that trusted a freshly edited inventory, the substitution test failed with `AssertionError: ValueError not raised`. The pinned reader passes that test and rejects altered accounting, a missing case, a mixed manifest, and invalid or truncated gzip payloads. The timing and interval fixtures check known quantiles, overlapping work, and same-thread API ownership. [Verifier](verify.py) · [Tests](test_verify.py)
