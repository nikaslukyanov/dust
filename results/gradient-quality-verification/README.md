# Frozen gradient quality on L40S

The initialized and trained population ladders completed at source
`423db76f6d3d7ec4af9cd012ae340e819fb528e3`. Each tested the shipped populations 256, 1,024,
4,096 and 16,384 with perturbation seeds 0, 1 and 2. All eight population rows completed.
This verifies the bounded fixed-allocation diagnostic. It does not establish an adaptive
allocation or multiplexing benefit.

## Protocol and results

Both jobs used one NVIDIA L40S, PyTorch 2.10.0+cu128, Python 3.11.5, the current eight-layer,
512-wide model, context 2,048 and batch eight. The first eight FineWeb training sequences were
identical in both jobs. Model seed was 42. The trained model was the validation-selected
backprop checkpoint after 61 updates on 999,424 tokens, with file SHA-256
`cb38f3c9d6a05e572968cf263447d382e8206f2b9c82b76b955ca46de3416e1d`.
Its source run, configuration and result identities are in [checkpoint provenance](checkpoint-provenance.json).
The two ladder jobs overlapped on separate GPUs of node `ins039`; the saved PCI bus IDs differ.

The reference used ordinary backpropagation in FP32 with autocast and TF32 disabled and one
sequence per chunk. DUST used BF16 estimates within inference mode, with matmul precision
`high`. The reference has 16,384 valid targets. Frozen model hashes matched before and after
both ladders. The default CUDA estimator mode was nondeterministic; the separate equivalence
audit below used deterministic settings.

Each recipe discarded one warm-up and retained three estimates, reseeding before each estimate.
The MLP statistic averages the cosines of the input and output matrices with equal matrix weight,
then summarizes the three perturbation seeds. Sample SD describes those seeds on one model and
batch. Matrices and profiler steps are not independent experimental repetitions.

| State | K | MLP cosine mean ± sample SD | Estimate host median (s) | CUDA event median (s) | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| initialized | 256 | 0.16209 ± 0.00196 | 8.036 | 8.036 | 6.528 |
| initialized | 1,024 | 0.38117 ± 0.00089 | 33.665 | 33.665 | 12.357 |
| initialized | 4,096 | 0.59446 ± 0.00131 | 132.968 | 132.966 | 12.375 |
| initialized | 16,384 | 0.77354 ± 0.00056 | 528.373 | 528.367 | 20.378 |
| trained | 256 | 0.13365 ± 0.00641 | 7.957 | 7.957 | 6.528 |
| trained | 1,024 | 0.27818 ± 0.00245 | 33.362 | 33.361 | 12.357 |
| trained | 4,096 | 0.39765 ± 0.00098 | 131.754 | 131.753 | 12.375 |
| trained | 16,384 | 0.51473 ± 0.00220 | 523.260 | 523.255 | 20.378 |

Estimate timings include reseeding, normalization and gradient clones. They exclude the reference,
quality comparisons, statistics and optimizer. Host timing ends before the final timing
synchronization. CUDA event elapsed time includes gaps. Peak allocated memory includes resident
model/data/reference gradients and the estimator cache; it is not whole-device memory use.
Three retained estimates give a limited timing distribution. This diagnostic uses one warm-up;
the training campaign's step summaries use their separate three-step warm-up convention.

Both MLP series increased over these four tested budgets. Fitting `c_max / sqrt(1 + c/K)` to the
four seed means gave initialized `(c_max=0.88909, c=5130.92, RMSE=0.01844)` and trained
`(c_max=0.56570, c=3726.71, RMSE=0.01108)`. These are descriptive fits. For Q, K, V, gate and
value embedding, the largest tested budget was below the fitted scale `c`, so the artifacts flag
weak ceiling coverage. Per-matrix and all layer-type samples, finite-seed empirical bias, sample
variance, standard error, recipes and separate needed/dense-executed FLOPs remain in the raw results.

The paper's Figure 5 uses other training checkpoints and a broader population range. The current
1M checkpoint, four budgets and one batch do not reproduce its exact curves or establish agreement
within experimental noise. The planned 10M checkpoint comparison and reproducible plots remain
open. Empirical bias from three seeds also includes sampling error.

## CUDA reference and inference audit

Job `14165448` checked strict reference precision and no-grad/inference estimate equivalence
for the initialized K=256 recipe. It checked the strict reference before hooks, inside an
ambient BF16/no-grad context, and after inference estimates. It compared ordinary no-grad
estimates, reseeded estimates, and inference-mode estimates. All six checks passed, with exact
tensor bytes and zero maximum differences. The audit masked five target positions, giving
16,379 valid targets. It verified restoration of the precision flags, parameter storage, and
parameter dtypes. See [the complete audit](cuda-audit/audit.json), [its script](cuda-audit/audit.py),
and [input identities](cuda-audit/launch.json).

## Evidence and reproduction

[Slurm accounting](slurm.txt) records audit job `14165448` (35 seconds), initialized ladder
`14165454` (46m58s) and trained ladder `14165455` (46m32s), all `COMPLETED` with exit `0:0`.
Job elapsed time includes setup and untimed statistics. It is distinct from the estimate timings.
The manifests record 11 Torch threads; Slurm records 12 allocated CPUs per job.

- Initialized [manifest](initialized/manifest.json), [raw result](initialized/result.json.gz),
  [launch](initialized/launch.json) and [independent audit](initialized/independent-audit.json).
- Trained [manifest](trained/manifest.json), [raw result](trained/result.json.gz),
  [launch](trained/launch.json) and [independent audit](trained/independent-audit.json).
- [Artifact checksums](artifact-sha256.json), environment and NVIDIA driver records in each directory.

The saved scalar audit requires the exact manifest, compressed result, and launch bytes for
one of the two archived ladders. It rehashes all 20 source files from the recorded Git revision
and checks the recorded model, checkpoint, and data identities. The original checkpoint and
data tensors are unavailable for local rehashing. The audit passed 3,359 scalar checks per
ladder, including matrix and layer-type summaries, sample SDs, percentiles, memory bounds,
standard-error/variance identities, and fit residuals. Recomputing empirical bias vectors or
reference gradients requires raw gradient vectors or input tensors absent from the archive.
See the [audit script](audit_saved_results.py) and [input checksums](artifact-sha256.json).

Preview fresh launches from a checkout of the recorded source on Insomnia. Submission requires
the CUDA environment at `.venv/baseline-cu128` in that checkout. Prepare the data in `data` in
the invoking directory or pass `--data-dir`. Set `checkpoint` to the recorded baseline
checkpoint for the trained launch. The launcher seals the source and verifies prepared data
when you submit.

```bash
py=/insomnia001/home/pts2125/hpml/dust/.venv/baseline-cu128/bin/python
campaign_root=/insomnia001/depts/edu/users/pts2125/dust-todo-20261129
checkpoint=/insomnia001/home/pts2125/hpml/dust/runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt
"$py" scripts/launch_diagnostics.py quality --populations 256 1024 4096 16384 \
  --seeds 0 1 2 --seed 42 --warmup 1 --reference-chunk 1 \
  --output "$campaign_root/quality-initialized-reproduction" --dry-run
"$py" scripts/launch_diagnostics.py quality --populations 256 1024 4096 16384 \
  --seeds 0 1 2 --seed 42 --warmup 1 --reference-chunk 1 --checkpoint "$checkpoint" \
  --output "$campaign_root/quality-trained-reproduction" --dry-run
```

These previews use the launcher defaults. The batch script requests eight CPUs and four hours.
The historical launch JSON files record the dependency on audit job `14165448` and a
90-minute time limit. Slurm recorded 12 allocated CPUs for the historical jobs. Use fresh
output paths and remove `--dry-run` to submit. Rerun interrupted jobs in fresh directories.

Inspect the compressed results without Torch.

```bash
python3 - <<'PYCODE'
import gzip, json
from pathlib import Path
root = Path('results/gradient-quality-verification')
for state in ('initialized', 'trained'):
    with gzip.open(root / state / 'result.json.gz', 'rt') as stream:
        result = json.load(stream)
    print(state, result['status'])
    for row in result['quality']['populations']:
        print(row['population'], row['summary']['per_layer_type']['mlp']['cosine'])
PYCODE
```

Rerun the saved scalar audits from a repository checkout with the recorded source commit in
its history. Use a temporary directory for the regenerated reports and compare them with the
archived reports.

```bash
(
  set -e
  evidence=results/gradient-quality-verification
  scratch=$(mktemp -d "${TMPDIR:-/tmp}/dust-quality-audit.XXXXXX")
  for state in initialized trained; do
    mkdir "$scratch/$state"
    cp "$evidence/$state/"{manifest.json,result.json.gz,launch.json} "$scratch/$state/"
    python3 "$evidence/audit_saved_results.py" "$scratch/$state"
    cmp "$evidence/$state/independent-audit.json" "$scratch/$state/independent-audit.json"
  done
)
```
