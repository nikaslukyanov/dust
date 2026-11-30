#!/bin/bash
#SBATCH --job-name=dust-tuning-audit
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
audit_dir=$1
batch=$2
repo=$3
receipt_name=$4
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$audit_dir"
sha256sum -c inputs.sha256
hostname
"$repo/.venv/baseline-cu128/bin/python" -B audit.py "$batch" "$repo/data" "$audit_dir/$receipt_name"
sha256sum "$receipt_name"
