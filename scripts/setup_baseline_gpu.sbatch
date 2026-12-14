#!/bin/bash
#SBATCH --job-name=dust-gpu-env
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# Submitted by scripts/launch_baseline.sh. Arguments: REPO BATCH (the launcher's batch folder).

set -euo pipefail
repo=$1
experiment=$2
track=${3:-}
cd "$repo"
# Batch shells no longer inherit Lmod; initialize it before loading modules.
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1
env_dir="$repo/.venv/baseline-cu128"
if [[ "$track" == ab-b-pilot || "$track" == ab-b-optimizer || "$track" == ab-b-selected ||
      "$track" == ab-c-retune || "$track" == ab-d-training ||
      "$track" == ab-p1-sigma || "$track" == ab-controls-10m-smoke || "$track" == ab-controls-10m ]]; then
    test -x "$env_dir/bin/python"
    "$env_dir/bin/python" - <<'PYTHON'
from importlib.metadata import version
import torch

assert torch.__version__.split("+")[0] == "2.10.0" and torch.version.cuda == "12.8"
assert version("tokenizers") == "0.23.1" and version("datasets") == "4.8.4"
PYTHON
else
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    unset PIP_NO_CACHE_DIR
    export PIP_CACHE_DIR="$repo/.venv/pip-cache"
    wheelhouse="$repo/.venv/wheelhouse-cu128"
    test -f "$wheelhouse/wheels.ready"
    python --version
    python -m venv "$env_dir"
    # Large CUDA wheels are staged and checksum-verified before submission.
    "$env_dir/bin/python" -m pip install --index-url https://pypi.org/simple "$wheelhouse"/*.whl
    "$env_dir/bin/python" -m pip install -r "$experiment/source/requirements.txt" pytest
fi
"$env_dir/bin/python" -m pip check
"$env_dir/bin/python" -m pip freeze > "$experiment/environment.txt"
"$env_dir/bin/python" -c 'import torch, tokenizers, datasets; assert torch.__version__.startswith("2.10.0"); assert torch.version.cuda == "12.8"; print("CUDA wheel ready:", torch.__version__, torch.version.cuda)'

# Exercise the core CPU equivalence and training/checkpoint/probe paths before requesting GPU work.
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "$experiment/source"
"$env_dir/bin/python" -m pytest -q -p no:cacheprovider \
    new_implementation/test_suffix.py new_implementation/test_gradient_check.py \
    new_implementation/test_checkpoint.py new_implementation/test_training.py \
    --basetemp="$experiment/cpu-tests"
case "$track" in
    ab|ab-b-pilot|ab-b-optimizer|ab-b-selected|ab-c-retune|ab-d-training|ab-p1-sigma|ab-controls-10m-smoke|ab-controls-10m)
        "$env_dir/bin/python" scripts/ab_experiment.py prepare --output "$experiment" --data-dir "$repo/data"
        ;;
esac
date --iso-8601=seconds > "$experiment/environment.ready"
