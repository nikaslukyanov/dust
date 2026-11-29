# Original fused update on an L40S

On one NVIDIA L40S, the original fused `DUST.step` at `b20f7c0` matched
`DUST.estimate` followed by `DUST.apply` with full replay at `db6a248`.
The [result](check/result.json) is `PASS` with no differing field. Slurm job
`14164375` completed on `ins039` with exit `0:0`. [Slurm accounting](slurm.txt)
and the [job log](job-14164375.log) record the run.

Both workers used the stock 1M-token recipe, population 256, seed 42, and two
different FineWeb batches of 8 sequences by 2,048 tokens. The initial parameter
and rotary buffer hashes, optimizer settings, recipe order, and random number
generator (RNG) states matched. Each update matched in loss and in the dtype,
shape, and SHA-256 of every normalized gradient, parameter, and momentum buffer.
The perturbation, CPU, and CUDA RNG states matched after both updates. Losses
were `8.318514823913574` and `8.142861366271973`.

Both workers recorded Python 3.11.5, PyTorch `2.10.0+cu128`, native bfloat16,
strict deterministic algorithms, `high` float32 matmul precision, and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. The checker verifies native bfloat16 support
before running and applies no numerical tolerance. [GPU and driver record](nvidia-smi.txt).

The result covers these two consecutive updates in this setting. Training
quality, performance, other recipes, and distributed updates require separate
checks. The [CUDA preflight](../../new_implementation/gpu_preflight.py) compares
the current implementation's cached-suffix and full-replay modes.

## Audit the saved result

The [launch record](launch.json) names the exact source commits. The
[archive checksums](inputs.sha256) cover both source archives and the
[submitted script](upstream.sbatch). The checker records the `dust.py` and
`model.py` hashes for each commit in [result.json](check/result.json).
[Slurm's submission record](submission.txt) shows the command and working directory.

The [data record](data-verification.json) contains the serialized `train_1M.pt`
SHA-256, along with the data manifest and tokenizer hashes. In `result.json`,
`data_sha256` hashes the contents of the two consumed batches' input and label
tensors. `batch_sha256` records one hash for each batch.

The [original](check/upstream.json.gz) and [split](check/split.json.gz)
workers' complete JSON records are gzip-compressed. From the repository root,
compare their runtime and trajectory with Python's standard library.

```bash
python3 - <<'PY'
import gzip
import json
from pathlib import Path

check = Path("results/upstream-equivalence-verification/check")
report = json.loads((check / "result.json").read_text())
with gzip.open(check / "upstream.json.gz", "rt") as stream:
    original = json.load(stream)
with gzip.open(check / "split.json.gz", "rt") as stream:
    split = json.load(stream)

assert original["implementation"] == "DUST.step"
assert split["implementation"] == "DUST.estimate + DUST.apply"
assert original["runtime"] == split["runtime"]
assert original["trajectory"] == split["trajectory"]
assert len(original["trajectory"]["steps"]) == 2
assert len(report["batch_sha256"]) == len(set(report["batch_sha256"])) == 2
assert report["status"] == "PASS" and report["first_difference"] is None
print("Both updates and runtimes match exactly.")
PY
```

## Reproduce the Slurm run

Use a full Git checkout on Insomnia with this evidence directory, the
`.venv/baseline-cu128` environment, and the verified FineWeb data under `data/`.
The commands below rebuild the tested source archives and verify their hashes
before submitting a new job. The script checks the copied training file and
tokenizer again on the allocated L40S.

```bash
(
    set -euo pipefail
    repo=$(pwd -P)
    evidence="$repo/results/upstream-equivalence-verification"
    candidate=db6a248947be40ffbeddffec43601796acc14965
    upstream=b20f7c03eac630b6441ba6f254128c1761dc45ad

    (
        cd "$repo/data"
        sha256sum --check <<'SHA256'
f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d  train_1M.pt
72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215  manifest.json
SHA256
    )
    mkdir -p "$repo/runs"
    batch=$(mktemp -d "$repo/runs/upstream-equivalence.XXXXXX")
    git archive --format=tar --output="$batch/source.tar" "$candidate"
    git archive --format=tar --output="$batch/upstream.tar" "$upstream" -- dust.py model.py
    cp "$evidence"/{inputs.sha256,upstream.sbatch} "$batch/"
    cd "$batch"
    sha256sum --check inputs.sha256
    mkdir source upstream
    tar -xf source.tar -C source
    tar -xf upstream.tar -C upstream
    sbatch --parsable --output="$batch/job-%j.log" upstream.sbatch "$batch" "$repo"
)
```

Confirm Slurm exit `0:0` and `PASS` in the new batch's `check/result.json`.
