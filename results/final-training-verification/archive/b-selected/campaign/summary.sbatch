#!/bin/bash
#SBATCH --job-name=dust-b-selected-summary
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
batch=$1
repo=$2
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$batch/source"
"$repo/.venv/baseline-cu128/bin/python" -B scripts/ab_experiment.py prepare --output "$batch" --data-dir "$repo/data"
"$repo/.venv/baseline-cu128/bin/python" -B scripts/ab_experiment.py summary --output "$batch"
cd "$batch"
sha256sum manifest.json summary.json
