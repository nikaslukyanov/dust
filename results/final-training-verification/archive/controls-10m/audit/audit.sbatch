#!/bin/bash
#SBATCH --job-name=dust-10m-final-audit
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
audit_dir=$1
batch=$2
runtime_repo=$3
data_dir=$4
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$audit_dir"
sha256sum -c inputs.sha256
hostname
"$runtime_repo/.venv/baseline-cu128/bin/python" -B results/final-controls-verification/audit.py \
    "$batch" "$data_dir" "$audit_dir/receipt.json"
sha256sum receipt.json
"$runtime_repo/.venv/baseline-cu128/bin/python" -B "$batch/source/scripts/ab_experiment.py" \
    summary --output "$batch"
"$runtime_repo/.venv/baseline-cu128/bin/python" -B - "$batch/summary.json" "$audit_dir/receipt.json" <<'PY'
import json
from pathlib import Path
import sys
summary = json.loads(Path(sys.argv[1]).read_bytes())
receipt = json.loads(Path(sys.argv[2]).read_bytes())
if summary != receipt['summary']:
    raise ValueError('Official summary differs from the audited summary')
print('Official six-case summary matches the audited summary')
PY
sha256sum "$batch/summary.json"
