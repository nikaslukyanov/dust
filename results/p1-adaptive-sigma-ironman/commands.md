# Reproduce the P1 checks on Ironman

Run these commands after `ssh ironman`. The archived commands use the
checkout at `/home/hy2774/hpml/dust` and its PyTorch 2.10.0 CUDA 12.8
environment. Use the GPU UUID in the receipt to reproduce the recorded
device. Use a fresh output directory for each smoke.

```bash
p1_repo=/home/hy2774/hpml/dust
p1_run="$p1_repo/runs/p0-p1-ironman"
p1_python="$p1_repo/.venv/baseline-cu128/bin/python"
p1_bundle="$p1_repo/results/p1-adaptive-sigma-ironman"
p1_gpu=GPU-be4af521-9ead-98f3-b71c-82ce2ea6bf14
p1_data="$p1_repo/data"
p1_calibration="$p1_run/checkpoints/backprop-seed42-1m-best.pt"
p1_evaluation="$p1_run/checkpoints/backprop-seed43-10m-best.pt"
```

## Check the transferred inputs

Use the remote paths and expected SHA-256 digests from the verification
receipt.

```bash
"$p1_python" -c '
import json
import sys

with open(sys.argv[1]) as receipt:
    for record in json.load(receipt)["files"].values():
        print(record["sha256"], record["path"])
' "$p1_bundle/transfer/transfer-verification.json" | sha256sum -c -
```

## Recompute gradient attribution on CPU

The native probe predates the portability commits. Its CPU verifier
checks the source files against Git objects at the original commit, the
training batch against the pinned training file, and the saved tensor
files against the probe's recorded digests. It requires the original
native tensor files on Ironman.

```bash
p1_probe_commit=583ad6a1ae8392e17fa55c55e903759a42894098
p1_probe_replay=$(mktemp -d)
git -C "$p1_repo" worktree add --detach "$p1_probe_replay/source" "$p1_probe_commit"
ln -s "$p1_data" "$p1_probe_replay/source/data"
CUDA_VISIBLE_DEVICES='' "$p1_python" "$p1_bundle/attribution/verify.py" \
    "$p1_run/attribution-default" "$p1_run/attribution-deterministic" \
    --source "$p1_probe_replay/source" --probe "$p1_bundle/attribution/probe.py"
```

The verifier prints two JSON records. The default record reports five
changed embedding gradients in each pair and in the identical-input
replay. The deterministic record reports no gradient or replay
differences. The [independent verifier outputs](attribution/) retain
both records and the failing corruption controls.

To generate new raw tensors, use the same worktree. Each run needs about
1.25 GiB of disk space.

```bash
env -u CUBLAS_WORKSPACE_CONFIG CUDA_VISIBLE_DEVICES="$p1_gpu" \
    "$p1_python" "$p1_bundle/attribution/probe.py" --source "$p1_probe_replay/source" \
    --data "$p1_data/train_1M.pt" --output "$p1_probe_replay/default" --mode default
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$p1_gpu" \
    "$p1_python" "$p1_bundle/attribution/probe.py" --source "$p1_probe_replay/source" \
    --data "$p1_data/train_1M.pt" --output "$p1_probe_replay/deterministic" --mode deterministic
```

## Reproduce the deterministic smoke

Use the source snapshot at `0fbdb2694367eb5e3341922e46157183173435f0`.
If the snapshot is missing, recreate it from the archived launch
record with the repository's snapshot helper.

```bash
PYTHONPATH="$p1_repo/scripts" "$p1_python" - \
    "$p1_run/release-0fbdb26" "$p1_bundle/smoke/launch.json" <<'PYTHON'
import json
from pathlib import Path
import sys

from launch_ab import snapshot

destination, launch = (Path(arg) for arg in sys.argv[1:])
snapshot(destination, json.loads(launch.read_text()))
PYTHON
```

The smoke compares the initial gradients and then reopens the
uninterrupted and resumed checkpoints after two updates. The cuBLAS
setting applies to this Python process.

```bash
p1_source="$p1_run/release-0fbdb26/source"
p1_smoke_replay=$(mktemp -d)
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$p1_gpu" \
    OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 WANDB_MODE=disabled \
    "$p1_python" "$p1_bundle/smoke/ironman_sigma_smoke.py" \
    --source "$p1_source" --output "$p1_smoke_replay/smoke" --data-dir "$p1_data" --deterministic
```

## Verify the archived native smoke on CPU

Run the independent comparison against the original artifacts in the
Ironman checkout. The verifier reopens both training checkpoints and
both selected weight files, checks their contents and deterministic
histories, and prints their SHA-256 digests.

```bash
CUDA_VISIBLE_DEVICES='' "$p1_python" "$p1_bundle/smoke/independent/verify_smoke.py" "$p1_repo"
```

To recheck the recorded snapshot against the pinned Git objects, run this
command from any checkout that contains the commit.

```bash
p1_inventory=$(mktemp)
gzip -dc "$p1_bundle/smoke/independent/staged-source.sha256.gz" > "$p1_inventory"
"$p1_python" "$p1_bundle/smoke/independent/verify_staged_source.py" "$p1_repo" "$p1_inventory"
```

## Run or resume the frozen experiment

Keep the engineering smoke and frozen experiment in separate processes.
Use default CUDA settings for every case in the frozen experiment.
For a new reproduction, choose a new path for `p1_frozen`. To resume an
existing run, use its exact source, flags, and output path after the
previous process exits.

```bash
p1_source="$p1_run/release-0fbdb26/source"
p1_draft="$p1_source/tasks/p1-protocol-ironman.json"
p1_frozen="$p1_run/frozen-0fbdb26"
p1_sigma_args=(
    all --draft "$p1_draft"
    --draft-sha256 09f6f93b182aa02cd2e469201e9101daac26cdddf9f92a0df5a655b086df740c
    --data-dir "$p1_data"
    --calibration-checkpoint "$p1_calibration" --evaluation-checkpoint "$p1_evaluation"
    --output "$p1_frozen"
)
env -u CUBLAS_WORKSPACE_CONFIG CUDA_VISIBLE_DEVICES="$p1_gpu" \
    OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 WANDB_MODE=disabled \
    "$p1_python" -u "$p1_source/scripts/sigma_experiment.py" "${p1_sigma_args[@]}" --dry-run
```

Remove `--dry-run` to start the frozen experiment. The recorded launch
used a three-hour timeout and captured the exit code. Reissue the same
command after an interruption. [Recorded launch script](frozen/run-frozen.sh)

To verify a completed run and regenerate its summary, use its source
snapshot.

```bash
CUDA_VISIBLE_DEVICES='' "$p1_python" "$p1_source/scripts/sigma_experiment.py" \
    summarize --output "$p1_frozen"
```

Start the paired training campaign only if the frozen decision is
`pass`. The setup verifies the frozen receipts again before creating the
training manifest. [Conditional training, resume, selection, and test commands](../../README.md#run-p1-directly-on-ironman)

## Regenerate the archived frozen summary on CPU

Run from a checkout that contains `0fbdb2694367eb5e3341922e46157183173435f0`.
Set `P1_PYTHON` to a Python environment with PyTorch 2.10.0. The source
comes from the experiment commit, even when this archive is checked out
at a later documentation commit. No checkpoint tensors or GPU are needed.

```bash
(
	set -eu
	p1_bundle="$PWD/results/p1-adaptive-sigma-ironman"
	p1_python="${P1_PYTHON:-python3}"
	p1_commit=0fbdb2694367eb5e3341922e46157183173435f0
	p1_replay=$(mktemp -d "${TMPDIR:-/tmp}/dust-p1-native-replay.XXXXXX")

	(cd "$p1_bundle" && shasum -a 256 -c SHA256SUMS)
	mkdir "$p1_replay/source"
	git archive "$p1_commit" | tar -xf - -C "$p1_replay/source"
	tar -xzf "$p1_bundle/frozen/records.tar.gz" -C "$p1_replay"
	mv "$p1_replay/frozen/summary.json" "$p1_replay/expected-summary.json"
	export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
	"$p1_python" "$p1_replay/source/scripts/sigma_experiment.py" \
		summarize --output "$p1_replay/frozen"
	cmp "$p1_replay/expected-summary.json" "$p1_replay/frozen/summary.json"
)
```

The public summary command verifies calibration receipts, the stock
reproduction, sealed history, matched samples, warm-ups, and execution
order. `cmp` must exit zero. The compressed records retain the original
absolute paths and identities. They omit tensors. This replay checks
the recorded evidence and aggregation. It does not rerun CUDA estimates.

## Recheck the independent verifier

Use a worktree at `0fbdb2694367eb5e3341922e46157183173435f0`. Keep its Git
objects available. The verifier compares recorded files to those objects.
Set `p1_bundle` to this archive's absolute path. Set `p1_python` to a
PyTorch 2.10.0 environment. Do not use Python `-O`.

Copy the archived verifier into the layout expected by its fixture tests.
The tests include the earlier CPU archive and the deliberately rehashed
raw-error corruption that the original public reader accepted.

```bash
	mkdir -p runs/native-frozen-review/cpu-proof
	cp "$p1_bundle"/frozen/independent/*.py runs/native-frozen-review/
	tar -xzf results/p1-adaptive-sigma-verification/runs.tar.gz \
		-C runs/native-frozen-review/cpu-proof runs/frozen-public
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
		"$p1_python" -B -m unittest discover -s runs/native-frozen-review -p 'test*.py' -v
```

The expected result is 13 passing tests at the original source. The validation-only
follow-up `6058ca1` rejects the rehashed corruption in the public reader itself.
Its [209-test suite and two-archive replay](frozen/validation/README.txt) preserve
both original summaries. The archived author replay records its local input
paths and requires those paths or an adjusted `NATIVE` path with the same bytes.

To repeat the full native check on
Ironman, use the variables at the top of this guide and the pinned worktree
as `--source`. This command needs the original training and checkpoint tensors.
The archived report records the same verification performed on transferred files.

```bash
	CUDA_VISIBLE_DEVICES='' "$p1_python" -B "$p1_bundle/frozen/independent/verify_frozen.py" \
		--source "$PWD" --run "$p1_frozen" \
		--launch "$p1_bundle/frozen/launch.json" \
		--release-launch "$p1_bundle/smoke/launch.json" \
		--runner "$p1_bundle/frozen/run-frozen.sh" \
		--data-manifest "$p1_bundle/transfer/data-manifest.json" \
		--train-data "$p1_data/train_1M.pt" \
		--calibration-checkpoint "$p1_calibration" \
		--evaluation-checkpoint "$p1_evaluation" \
		--polls "$p1_bundle/frozen/polls.jsonl" \
		--output "$p1_run/native-independent-replay.json"
```

The expected output reports verified CUDA evidence and a failed scientific
gate. Verification success does not require a passing scientific result.
[Native report](frozen/independent/native-report.json.gz) ·
[Public replay and corruption rejection](frozen/independent/native-public-replay.log)

## Recheck the runtime metadata fix on CPU

Use a checkout at `0fbdb2694367eb5e3341922e46157183173435f0`. Set
`p1_bundle` to the archive's absolute path and use a PyTorch 2.10.0
environment with pytest. Run from the pinned checkout's root.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
mkdir -p runs/independent-ironman
"$p1_python" "$p1_bundle/portability/independent/check_bound_runtime.py"
"$p1_python" -m pytest -q -p no:cacheprovider \
    new_implementation/test_quality_protocol.py scripts/test_sigma_experiment.py \
    scripts/test_sigma_campaign.py
```

The targeted verifier rejects a boolean or float GPU count and an
integer BF16 flag. Running it at `e5e802d` reproduces the acceptance of
those malformed metadata values.
