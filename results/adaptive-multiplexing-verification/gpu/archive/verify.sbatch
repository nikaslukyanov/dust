#!/bin/bash
#SBATCH --job-name=dust-d-functional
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
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$batch"
sha256sum --check inputs.sha256
nvidia-smi > nvidia-smi.txt
{
    printf 'Slurm job %s\n' "$SLURM_JOB_ID"
    printf 'Allocated CPU threads %s\n' "$SLURM_CPUS_PER_TASK"
    hostname
    uptime
} > environment.txt
"$repo/.venv/baseline-cu128/bin/python" -IB \
    "$batch/source/results/adaptive-multiplexing-verification/verify_functional.py" verify \
    --device cuda --data-dir "$repo/data" --output "$batch/proof" --work-dir "$batch/cases" \
    --source-archive "$batch/source.tar" \
    --source-sha256 3c681e60550665351414abdecb527fce1aba8837503c551f04e0300f4a2b0876
