# Five L40S Nsight Systems captures

Slurm job `14176898` completed on `ins057` in 16m44s. It ran stock, matched, split, Hadamard, and Rademacher in that order on one L40S. Nsight recorded GPU activity during 98.81% to 99.23% of each estimate window. The `direct` phase accounted for 59.0% to 73.5% of GPU busy time. The large host API totals overlap GPU activity. [Summary](summary.json) · [Slurm accounting](native/job/sacct.txt)

## Estimate timing and captured activity

The ordinary timings cover five retained estimates per case after three warmups. The Kineto and Nsight timelines each cover one additional estimate per case. Within a case the tools captured the same model, batch, recipe, precision, and pre-estimate perturbation RNG state. The Nsight estimate window includes the final device drain. Kernel counts exclude copies and memsets. GPU busy time is the union of all three activity kinds. [Native case records](native/cases)

| Case | Ordinary host median and range (s) | Ordinary CUDA median and range (s) | Nsight window (s) | GPU busy (s) | Idle (ms) | Kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 7.988 [7.975, 8.006] | 7.988 [7.975, 8.006] | 8.067 | 7.971 | 95.794 | 81,038 |
| Matched | 7.824 [7.803, 7.843] | 7.823 [7.803, 7.843] | 7.848 | 7.786 | 61.835 | 79,599 |
| Split | 7.877 [7.873, 7.907] | 7.877 [7.873, 7.907] | 7.911 | 7.850 | 61.183 | 80,197 |
| Hadamard | 5.089 [5.083, 5.096] | 5.089 [5.083, 5.096] | 5.114 | 5.067 | 47.032 | 60,735 |
| Rademacher | 5.086 [5.082, 5.094] | 5.086 [5.082, 5.094] | 5.114 | 5.066 | 48.365 | 60,875 |

The Nsight window is 1.0031× to 1.0098× the ordinary CUDA-event median. Instrumentation and clock boundaries differ. The fixed case order, one captured estimate per tool, and other Slurm GPU allocations overlapping on the same node limit comparisons. The accounting records do not measure contention. The shorter coded-case estimates describe this frozen batch and workload. Training performance and time to target require training runs. [Capture conditions](native/launch/launch.json) · [Slurm accounting](native/job/sacct.txt)

| Case | Peak allocated memory with warmups (GiB) | Analytic needed / dense executed TFLOPs | Kineto efficient SDPA calls linked to kernels |
| --- | ---: | ---: | ---: |
| Stock | 6.379 | 268.7 / 355.8 | 1,160 |
| Matched | 6.379 | 261.6 / 346.5 | 1,133 |
| Split | 6.474 | 261.6 / 346.5 | 1,133 |
| Hadamard | 6.567 | 161.4 / 217.8 | 781 |
| Rademacher | 6.567 | 161.4 / 217.8 | 781 |

Kineto links nested PyTorch operators to efficient attention kernels. Nsight records CUDA kernel names and NVTX issuing phases. The Nsight summary leaves the PyTorch SDPA backend and modeled comparison null. The workload FLOPs are analytic, and the records include no hardware counters for SM utilization or DRAM throughput. [Summary](summary.json)

## Where the time went

The `direct` GPU activity was 5.774 s in stock, 5.707 s in matched, 5.768 s in split, and 2.991 s in each coded case. `vectorized_elementwise_kernel` had the largest aggregate duration in every variant, 1.921 to 3.082 s across all phases. `direct` issued 1.199 to 2.350 s of that kernel group. `fmha_cutlassF_bf16_aligned_64x64_rf_sm80` was the next largest group, at 0.936 to 1.459 s. The summary groups by SQLite `shortName` and retains the issuing-phase breakdown. Names can group several operators and call sites. [Summary](summary.json)

The frozen source labels `DUST.estimate` at `dust.py:571` and `direct` at line 584. Stock, matched, and split use `DUST.direct_errors` at line 239 for per-group perturbations and cached suffix forwards. The coded cases use `DUST.multiplexed_errors` at line 296 to share suffix forwards across two groups. `DUST.losses` at line 220 reaches `GPT.forward_from` at `model.py:188` and the model's SDPA call at `model.py:18`. The Nsight export can assign work to those source-defined phases through CUDA correlations and NVTX ranges. It has no Python stacks to resolve an individual elementwise launch to a source expression. [Frozen source tar](native/launch/source.tar.gz)

The five largest interior gaps in each capture began before the next activity's issuing API started. The longest stock gap lasted 426 µs between two `direct` elementwise kernels. The next `cudaLaunchKernel` began 400 µs into the gap. In the other four captures, the longest interior gap was 111–120 µs between a `scalars` copy and the first `readout` kernel. The next launch began 105–115 µs into the gap. These NVTX ranges map to `DUST.scalar_gradients` at `dust.py:550` and the valid-token and clean-loss readout at line 628. The CUDA traces leave the host's activity before those calls unresolved. [Summary](summary.json) · [Frozen source tar](native/launch/source.tar.gz)

Most interior idle time came when the next operation's issuing API had already returned. That share was 60.0% for stock and 91.3%–94.2% for the other cases. The larger gaps show delayed issuance in discrete parts of the estimate. The aggregate gaps include time between activities after submission, where runnable status and scheduling cause are unknown. Median kernel start minus issuing API return ranged from 64.2 to 134.7 ms. Some kernels start before API return. This signed timestamp difference measures scheduling and queueing together. In-window launch API time totaled 3.137–6.471 s and overlaps GPU work. [Summary](summary.json)

If recorded GPU activity durations stay fixed, removing every observed gap would reduce these profiled windows by at most 47.0–95.8 ms, a 1.0078× to 1.0120× ratio. This is a hypothetical bound on removing idle in these windows. Launch changes could affect other costs, including work duration. The captures do not establish a kernel-level limiter. [Summary](summary.json)

## Nsight Compute availability

The login probe found no `ncu` in its search. A separate job on `ins057` found `ncu` at `/usr/local/cuda-12.3/bin/ncu` and `/opt/nvidia/nsight-compute/2023.3.1/ncu`. It reported `RmProfilingAdminOnly: 1`. That job queried executable availability and driver policy. Counter access requires an actual collection attempt. [Login probe](native/job/ncu-availability-login.txt) · [Compute-node probe](native/job/ncu-availability-14177019.log) · [Probe accounting](native/job/ncu-availability-sacct.txt)

## Verify or reproduce the archive

Use Python 3.11 or newer. The CPU verifier checks the original and stored byte counts and SHA-256 hashes for all 161 native files, the original completion receipts, and the launch and capture identities. It checks ordinary quantiles against the five samples. It replays the accepted SQLite reader and reducer from the pinned source tar and compares all fields with the native reports. It restores the archived input path and argv for that comparison. The source tar, SQLite exports, and Kineto JSON are stored as ordinary gzip. The `.nsys-rep` files are native. The stored native files total 167 MiB. [Inventory](inventory.json)

Run these commands at the repository root.

```sh
archive=results/nsys-verification
python3 -B -S "$archive/verify.py" | cmp "$archive/summary.json" -
python3 -B -S -O "$archive/verify.py" | cmp "$archive/summary.json" -
python3 -B -S -m unittest discover -s "$archive" -p 'test_verify.py' -v
```

Use `--replay-kineto` to parse the original Kineto JSON one case at a time. The archive then repeats the existing independent Kineto audit and compares the saved timeline, SDPA links, and CPU phase durations. The summary bytes are the same. The standard replay verifies all raw Kineto bytes through the manifest and completion hashes. The full replay needs more RAM for the largest 197 MiB JSON trace. Both commands require about 90 MiB of temporary space for the decompressed source and one SQLite export. On the local Apple Silicon host with Python 3.13.5, standard replay took about 10 s and peaked at 206 MiB RSS. Full replay took about 27 s and peaked at 1.88 GiB RSS.

```sh
python3 -B -S -O "$archive/verify.py" --replay-kineto | cmp "$archive/summary.json" -
```

Rebuild the archive from the downloaded job and launch directories.

```sh
native=runs/todo-completion-development
stage=$(mktemp -d)
python3 -B -S "$archive/stage.py" "$native/nsys-evidence" "$native/nsys-launch" "$stage"
python3 -B -S "$archive/verify.py" --archive "$stage" --rebuild > "$stage/summary.json"
cmp "$archive/summary.json" "$stage/summary.json"
```

To inspect the native captures, open `native/cases/<case>/capture.nsys-rep` in Nsight Systems, or decompress `capture.sqlite.gz` to an external directory. To inspect the producer, extract `native/launch/source.tar.gz` into a new `source` directory. The recorded `capture.sbatch` stages the verified `train_1M.pt` and `manifest.json` under a Slurm job-specific scratch directory and runs the frozen diagnostics in case order. The launch receipt records the native Python environment, Slurm arguments, and case commands. Each case's `plan.json` and `commands` show the actual ordinary, profile, export, and reduction invocations. A rerun requires the recorded CUDA/PyTorch environment, verified data, and a fresh L40S allocation. [Native launch files](native/launch) · [Native case records](native/cases)

The subsequent [Nsight Compute permission probe](counter-permission/README.md) failed with
`ERR_NVGPUCTRPERM`. Hardware-counter attribution remains unavailable for this account on the
tested L40S allocation. The saved timelines do not establish a compute or memory-bandwidth bottleneck.
