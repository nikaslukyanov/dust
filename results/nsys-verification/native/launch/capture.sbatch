#!/bin/bash
#SBATCH --job-name=dust-nsys
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
batch=$1
repo=$2
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$batch"
sha256sum --check inputs.sha256
nvidia-smi > nvidia-smi.txt
{
    printf 'Slurm job %s\n' "$SLURM_JOB_ID"
    printf 'Allocated CPU threads %s\n' "$SLURM_CPUS_PER_TASK"
    hostname
    uptime
} > environment.txt
scratch=$(mktemp -d "/tmp/dust-nsys-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,manifest.json} "$scratch/"
cd "$batch/source"
for case in stock matched split hadamard rademacher; do
    "$repo/.venv/baseline-cu128/bin/python" scripts/nsys_calibration.py \
        --nsys /usr/local/cuda-12.3/bin/nsys --case "$case" --seed 42 --warmup 3 --repeats 5 \
        --output "$batch/$case" --data-dir "$scratch"
done
