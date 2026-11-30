#!/bin/bash
#SBATCH --job-name=dust-10m-checkpoint
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:10:00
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
"$runtime_repo/.venv/baseline-cu128/bin/python" -B seed43_backprop.py \
    results/final-controls-verification/audit.py "$batch" "$data_dir" "$audit_dir/receipt.json"
sha256sum receipt.json
