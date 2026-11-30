#!/bin/bash
#SBATCH --job-name=dust-nccl-proof
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --constraint=l40s
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
batch=$1
repo=$2
source_sha=$3
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$batch"
sha256sum --check inputs.sha256
nvidia-smi > nvidia-smi.txt
{
    printf 'Slurm job %s\n' "$SLURM_JOB_ID"
    printf 'Allocated CPU threads %s\n' "$SLURM_CPUS_PER_TASK"
    hostname
    uptime
} > environment.txt
scratch=$(mktemp -d "/tmp/dust-nccl-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$repo/data/"{train_1M.pt,val.pt,test.pt,manifest.json} "$scratch/"
cd "$batch/source"
"$repo/.venv/baseline-cu128/bin/python" -IB     results/distributed-validation-verification/verify_distributed.py     --backend nccl --data-dir "$scratch"     --output "$batch/proof" --work-dir "$batch/checkpoints"     --source-archive "$batch/source.tar" --source-sha256 "$source_sha"
