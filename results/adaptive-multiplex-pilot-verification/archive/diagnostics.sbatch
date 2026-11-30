#!/bin/bash
#SBATCH --job-name=dust-d-frozen
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
batch=$1
repo=$2
checkpoint=$3
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$batch"
sha256sum --check inputs.sha256
printf '%s  %s\n' cb38f3c9d6a05e572968cf263447d382e8206f2b9c82b76b955ca46de3416e1d "$checkpoint" | sha256sum --check
nvidia-smi > nvidia-smi.txt
{
    printf 'Slurm job %s\n' "$SLURM_JOB_ID"
    printf 'Allocated CPU threads %s\n' "$SLURM_CPUS_PER_TASK"
    hostname
    uptime
} > environment.txt
scratch=$(mktemp -d "/tmp/dust-d-frozen-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,manifest.json} "$scratch/"
cd "$batch/source"
"$repo/.venv/baseline-cu128/bin/python" -IB scripts/adaptive_multiplex_diagnostics.py \
    --data-dir "$scratch" --include-initialized --checkpoint "$checkpoint" --seed 42 \
    --calibration-seeds 300 301 302 303 304 305 306 307 \
    --evaluation-seeds 400 401 402 403 404 405 406 407 \
    --warmup-seeds 490 491 492 --output "$batch/diagnostics"
