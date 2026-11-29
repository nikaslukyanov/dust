#!/bin/bash
#SBATCH --job-name=dust-recovery-check
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
set -euo pipefail
recovery=$1
batch=$2
repo=$3
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$recovery"
sha256sum --check preflight-inputs.sha256
"$repo/.venv/baseline-cu128/bin/python" preflight.py "$batch" "$repo/data" "$recovery/preflight-result.json"
