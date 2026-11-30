# Track D single-L40S functional verification

Slurm job `14167997` ran commit `641104c419ed27e42cb03987d17343f3dcb006df` on `ins061`
on November 29, 2026. The job, batch step, and extern step all reported `COMPLETED` with exit
`0:0`. Slurm recorded 249 seconds for the whole job. All seven native checks passed with the
15 expected child exits. The two interruption exits were `-15` after a checkpoint save. The
two rejection exits were `1` with the expected checkpoint exceptions.
[Slurm accounting](archive/slurm-accounting.txt) · [Native proof](archive/proof/proof.json)

- The frozen Hadamard and Rademacher checks matched gradients, loss, RNG state, token counts,
  and forward counts with split measurement on and off. They verified unchanged model
  parameters and buffers, and complete split statistics.
  [Frozen proof](archive/proof/frozen.json)
- Fixed C and interval-zero D matched for each code kind. Variance with a draw budget and
  agreement with a FLOP budget each changed the recipe after step 1. Each resumed at the same
  three-update horizon and matched the uninterrupted run. The native verifier recorded 243
  exact model, momentum, RNG, and best-checkpoint tensor comparisons in each of these four
  checks. [Native proof](archive/proof/proof.json)
- Reopening each completed run preserved the hashes of the saved state, best checkpoint,
  config, and metrics. It could rewrite mtimes and the timing-containing result file.
  Both intentionally corrupted checkpoints failed before changing their files. Their case
  directories contain the partial metrics and config and have no result.
  [Native proof](archive/proof/proof.json) · [Tied-count rejection](archive/proof/bad-tied-count.log) · [Next-step recipe rejection](archive/proof/bad-next-recipe.log)

## Verify the archive

From the repository root, use Python 3.11 or newer with CPU PyTorch. The verifier extracts the
pinned source in a temporary directory and reuses its frozen-proof checks, exact comparison
rules, allocator, and work accounting. The comparison needs no GPU or network access.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
gpu=results/adaptive-multiplexing-verification/gpu
python3 -IB "$gpu/verify_archive.py" > /tmp/dust-d-gpu-archive-verification.json
cmp "$gpu/verification.json" /tmp/dust-d-gpu-archive-verification.json
python3 -B -m pytest -p no:cacheprovider -q "$gpu/test_verify_archive.py"
```

The local audit compares the raw configs, metrics, and results. It checks the seven-check and
15-exit rosters, the exact source and launch, and the data identity that each training child
checked against the specification. It checks the saved EMA and next-step recipe against the resumed metrics and
recomputes analytic work for each update. The checkpoint tensors and FineWeb files stay on
Insomnia. The archive verifies their recorded digests, shapes, and comparisons. To recompute
those comparisons against the bytes, run the native verifier with the original source and data.

The remote inventory was made on Insomnia with Python 3.9 before the compact archive transfer. Its 54 members include the ten cases' compact files, proof, logs, launch inputs,
and the raw source tar. The published inventory binds those members, the remote inventory, and
the two Slurm receipts. The source tar was compressed with `gzip -n -9`. The verifier checks
its uncompressed SHA-256, embedded Git commit, and the hashes of its source files.

| File | SHA-256 |
| --- | --- |
| [Published inventory](archive/inventory.sha256) | `2755854cbe87dd9bcb109186bde2940451311b176b4afdbd9f3c9ba99574a014` |
| [Native inventory](archive/remote-inventory.sha256) | `f24163135d8ff9f6c43d0bb468abb03fdb0b962dde9d2e99c1cb9c0184f6058a` |
| [Source tar](archive/source.tar.gz) after decompression | `3c681e60550665351414abdecb527fce1aba8837503c551f04e0300f4a2b0876` |

## Native run parameters

The exact Slurm and Python argument vectors are archived with the batch script. For a new
native run, unpack the archive's source tar into a fresh scratch directory and point the native
verifier at that source, the original FineWeb data, and fresh proof and case paths. Keep the
environment and device settings in the batch script.
[Launch arguments](archive/launch.json) · [Batch script](archive/verify.sbatch) · [Pinned inputs](archive/inputs.sha256)

```bash
gpu=results/adaptive-multiplexing-verification/gpu
mkdir -p "$scratch/source"
gzip -dc "$gpu/archive/source.tar.gz" > "$scratch/source.tar"
tar -xf "$scratch/source.tar" -C "$scratch/source"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=11 MKL_NUM_THREADS=11
"$python" -IB "$scratch/source/results/adaptive-multiplexing-verification/verify_functional.py" verify \
  --device cuda --data-dir "$data" --output "$scratch/proof" --work-dir "$scratch/cases" \
  --source-archive "$scratch/source.tar" \
  --source-sha256 3c681e60550665351414abdecb527fce1aba8837503c551f04e0300f4a2b0876
```

The model has eight layers, width 512, context 2048, and batch size 8. The verifier permuted all
488 training rows with seed 43 and used three batches for training. It read the first eight rows
from each held-out split. The model and estimator seed was 42. The shared recipe starts at direct
population 256 and 1,616 group draws per update. Writers and hidden counts both start at
`[28, 24, 12, 8, 8, 8, 8, 8]`. Hubs start at `[6, 6, 6, 4, 4, 4, 4, 4]` and the embedding
count starts at 10. The changing-allocation cases use allocation rate 1.0 and EMA 0.7.
[Experiment specification](archive/proof/specification.json)

The job used Python 3.11.5, PyTorch 2.10.0+cu128, CUDA runtime 12.8, and NVIDIA driver 550.54.14.
It used deterministic CUDA algorithms, BF16 autocast, high float32 matmul precision, and enabled
TF32. The script requested 8 CPUs. Slurm accounting recorded 12 allocated CPUs, while
`SLURM_CPUS_PER_TASK`, OMP, and MKL each reported 11. Torch reported intra-op 11 and inter-op 80.
[Runtime log](archive/proof/frozen.log) · [Slurm environment](archive/environment.txt)

Exact comparisons exclude declared timers and peak memory. The reported FLOPs are analytic
work counts. This three-update, single-rank run supplies functional evidence. Training quality,
speed, and live distributed recovery remain open.
