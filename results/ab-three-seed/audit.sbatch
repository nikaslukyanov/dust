#!/bin/bash
#SBATCH --job-name=dust-ab-summary
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
audit=$1
batch=$2
repo=$3
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$audit"
sha256sum --check inputs.sha256
"$repo/.venv/baseline-cu128/bin/python" "$batch/source/scripts/ab_experiment.py" summary --output "$batch"
"$repo/.venv/baseline-cu128/bin/python" audit.py "$batch" "$repo/data" "$audit/checkpoints.json"
