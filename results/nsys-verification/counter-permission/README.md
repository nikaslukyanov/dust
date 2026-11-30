# Nsight Compute counter permission

The L40S counter probe was denied. Job `14177020` ran on `ins057` for four seconds and
exited `1:0`. Nsight Compute reported `ERR_NVGPUCTRPERM` and captured no kernels.
This establishes the current account's counter-access limitation on this allocation.
It does not identify a GPU hardware bottleneck or measure application performance.

The probe warmed up three BF16 matrix multiplies, then requested the basic counters
for one profiled kernel within a bounded profiler window. The application completed
with finite output. The saved runtime records Python 3.11.5, Torch 2.10.0+cu128,
CUDA 12.8, and NVIDIA L40S. The installed profiler's version and driver output are
in [the job log](job-14177020.log). The job requested one GPU, two CPUs, 16 GiB of
host memory, and a three-minute limit.

The [submission](submission.txt), [batch script](probe.sbatch), [probe](probe.py),
[stdout](ncu.stdout), [exit code](ncu.exitcode), and [Slurm accounting](sacct.txt)
are original records. `inputs.sha256` binds the scripts checked by the native job.
`SHA256SUMS` binds all eleven archived originals. Verify the bytes from this directory.

```bash
shasum -a 256 -c SHA256SUMS
shasum -a 256 -c inputs.sha256
```

The [five production Nsight Systems captures](../README.md) remain valid timeline
evidence. Hardware counter attribution is unavailable under the measured permission
setting. No permission bypass or further counter job was attempted.
