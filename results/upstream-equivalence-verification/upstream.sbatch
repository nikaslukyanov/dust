#!/bin/bash
#SBATCH --job-name=dust-upstream-check
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
batch=$1
repo=$2
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$batch"
sha256sum --check inputs.sha256
nvidia-smi > nvidia-smi.txt
hostname > hostname.txt
{
    for tool in /usr/local/cuda-*/bin/nsys /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight*/bin/nsys /opt/nvidia/nsight*/ncu; do
        if [ -x "$tool" ]; then
            printf '%s\n' "$tool"
            if ! "$tool" --version; then printf "Version probe failed\n"; fi
        fi
    done
} > nsight-tools.txt 2>&1
scratch=$(mktemp -d "/tmp/dust-upstream-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,manifest.json} "$scratch/"
"$repo/.venv/baseline-cu128/bin/python" - "$scratch" "$batch/source" "$batch/data-verification.json" <<'PYDATA'
from pathlib import Path
import json,sys
root=Path(sys.argv[2])
sys.path.insert(0,str(root/'scripts'))
from verify_data import verify_data
record=verify_data(Path(sys.argv[1]),root/'tokenizer/tokenizer.json',['train_1M.pt'])
Path(sys.argv[3]).write_text(json.dumps(record,indent=2)+'\n')
PYDATA
"$repo/.venv/baseline-cu128/bin/python" "$batch/source/new_implementation/upstream_check.py" \
  --upstream-source "$batch/upstream" --output "$batch/check" --data-dir "$scratch" \
  --candidate-commit db6a248947be40ffbeddffec43601796acc14965
