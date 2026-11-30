#!/bin/bash
#SBATCH --job-name=dust-c-diagnostics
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
scratch=$(mktemp -d "/tmp/dust-c-diagnostics-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,manifest.json} "$scratch/"
cd "$batch/source"
"$repo/.venv/baseline-cu128/bin/python" -IB scripts/multiplex_diagnostics.py \
    --data-dir "$scratch" --include-initialized --checkpoint "$checkpoint" --seed 42 \
    --layers 0 3 6 --sigmas 0.1 0.2 0.4 --nrep 2 8 --passes 16 \
    --seeds 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 \
    --reference-chunk 1 --warmup 3 --output "$batch/diagnostics"
