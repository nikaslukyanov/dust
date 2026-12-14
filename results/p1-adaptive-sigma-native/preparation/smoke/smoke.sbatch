#!/bin/bash
#SBATCH --job-name=dust-p1-smoke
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
runtime=$1
batch=$2
data=$3
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
scratch=$(mktemp -d "/tmp/dust-p1-smoke-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
nvidia-smi > "$batch/nvidia-smi.txt"
hostname > "$batch/hostname.txt"
uptime > "$batch/uptime.txt"
nproc > "$batch/nproc.txt"
scontrol show job "$SLURM_JOB_ID" > "$batch/job-start.txt"
cp "$data/"{train_1M.pt,manifest.json} "$scratch/"
cd "$batch"
sha256sum -c inputs.sha256
"$runtime" native_sigma_smoke.py --source "$batch/source" --output "$batch/output" --data-dir "$scratch"
