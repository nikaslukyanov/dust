#!/bin/bash
#SBATCH --job-name=dust-quality-check
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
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
scratch=$(mktemp -d "/tmp/dust-quality-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,manifest.json} "$scratch/"
"$repo/.venv/baseline-cu128/bin/python" "$batch/audit.py" --source "$batch/source" \
  --data-dir "$scratch" --output "$batch/audit.json"
