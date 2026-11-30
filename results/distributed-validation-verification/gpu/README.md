# Two-L40S NCCL verification

Slurm job `14175534` completed on `ins057` in 4:29 with exit `0:0`. The native
verifier ran 24 two-rank NCCL launches and recorded ten checks. Of the 48 child
exits, 34 were zero, eight were SIGTERM after a committed step 2, and six were
intentional failures. [Slurm accounting](archive/sacct.txt) · [Native proof](archive/proof/proof.json)

The run used the eight-layer, width-512 model with context 2048 and vocabulary
4096. Both ranks processed the same two sequences per update and split the
perturbation draws. The verifier selected six training rows from a permutation
of the 488 prepared FineWeb rows with seed 43. It used model seed 42 and the
first eight rows from each held-out split. The run used a custom recipe with
initial direct population 456, 656 group draws on the first update, and `nrep=2`. The D
cases used a four-row Hadamard code. There were three updates per completed
case. The protocol supports functional claims about those updates. It supplies
no performance or training-quality measurements. [Protocol and data digests](archive/proof/specification.json)

The ranks used separate L40S devices on one host with Python 3.11.5, PyTorch
2.10.0+cu128, CUDA build 12.8, and NVIDIA driver 550.54.14. The archived runtime
receipts record both GPU UUIDs, one thread per library, deterministic
algorithms, and the CUBLAS workspace setting. [Rank 0 runtime](archive/proof/statistics.rank0.runtime.json) · [Rank 1 runtime](archive/proof/statistics.rank1.runtime.json) · [Driver receipt](archive/nvidia-smi.txt)

## Reproduce the archive audit

Run from the repository root with Python 3.9 or later.

```bash
gpu=results/distributed-validation-verification/gpu
python3 -IB "$gpu/verify_nccl_archive.py" | diff -u "$gpu/verification.json" -
```

The audit checks the published file inventory, the original launch input
hashes, the source tar Git identifier and source-file hashes, and the 48
records against their original manifest inside the compact checkpoint tar.
It checks the child commands, GPU identities, exit codes, logs, and rank
descriptors. The gzip preserves the exact 72 MiB source tar in 64 MiB,
including the calibration traces already present in the archived commit.
[Publisher inventory](archive/inventory.sha256) · [Original input inventory](archive/inputs.sha256) · [Compact checkpoint records](archive/compact-checkpoints.tar.gz)

The audit recomputes the known pooled statistics on two ranks and the
analytic FLOPs, forward equivalents, draw counts, and allocation bounds for
all 12 completed cases. It compares each completed result with its rank-zero
log and metrics, recomputes the best validation step, and checks exact
agreement of untimed histories and held-out losses. It checks that the recorded
step-2 generation survived the staging and publication failures, and checks the
archived files against the recorded completed-reopen footprint.
[Audit output](verification.json)

The native verifier reloaded both ranks' payloads and checked exact model,
optimizer, allocator, and per-rank RNG recovery. It also checked distinct
perturbation streams, the rejection of a damaged rank hash, and identical
file fingerprints before and after each completed reopen. The local audit
checks the receipts and the compact files. The original FineWeb data and
17 GB of checkpoint tensors are needed to repeat the native comparisons.
The checkpoint generations remain at

```text
/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/distributed-nccl-560fa73-20261129/checkpoints
```

## Repeat the native verification

Use an allocated node with two visible L40S devices, the archived Python
environment, and the prepared FineWeb files named in the protocol. Set
`DUST_NATIVE_DATA` and `DUST_CUDA_PYTHON` to their absolute paths. Set
`DUST_NATIVE_SCRATCH` to a fresh directory for the full checkpoint payloads.
The batch script records the exact Slurm submission. [Launch arguments](archive/launch.json) · [Batch script](archive/verify.sbatch)

```bash
gpu=results/distributed-validation-verification/gpu
mkdir -p "$DUST_NATIVE_SCRATCH/source"
gzip -dc "$gpu/archive/source.tar.gz" > "$DUST_NATIVE_SCRATCH/source.tar"
tar -xf "$DUST_NATIVE_SCRATCH/source.tar" -C "$DUST_NATIVE_SCRATCH/source"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
"$DUST_CUDA_PYTHON" -IB "$DUST_NATIVE_SCRATCH/source/results/distributed-validation-verification/verify_distributed.py" \
  --backend nccl --data-dir "$DUST_NATIVE_DATA" \
  --output "$DUST_NATIVE_SCRATCH/proof" --work-dir "$DUST_NATIVE_SCRATCH/checkpoints" \
  --source-archive "$DUST_NATIVE_SCRATCH/source.tar" \
  --source-sha256 4f0d0ccb74a70c6caa73d4204b17a1f9e5b4376c2dd07e6064303a67d8b64d9d
```
