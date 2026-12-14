#!/bin/bash
#SBATCH --job-name=dust-p5-marginal
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:45:00
#SBATCH --no-requeue
# Priority 5: the marginal value of a draw per group, from paired trial updates
# (new_implementation/marginal_allocation.py). One job per training state so each fits a short slot.
# L40S only: the probe's value per second uses measured estimate time.
# Usage: sbatch scripts/p5_marginal.sbatch REPO STATE [SEEDS] [FIRST_SEED] [TRIAL_STEPS]
#   STATE = stock updates before probing; TRIAL_STEPS > 1 keeps each arm's allocation for that many
#   updates (multi-step probe). Split the seeds over jobs with FIRST_SEED and merge afterwards with
#   marginal_allocation.py --merge.
# Runs also log to W&B when ~/.dust_wandb_key exists (scripts/wandb_env.sh).
set -eo pipefail
repo=$1; state=${2:?state}; seeds=${3:-32}; first=${4:-0}; steps=${5:-1}
cd "$repo"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
source scripts/wandb_env.sh
out="$repo/runs/p5-marginal/state$state"
if [ "$steps" != 1 ] || [ "$first" != 0 ]; then out="$out-k$steps-seeds$first-$((first + seeds - 1))"; fi
if [ -e "$out/result.json" ]; then echo "$out already has a result"; exit 0; fi
rm -rf "$out"; mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -c 'import torch; name = torch.cuda.get_device_name(0); assert "L40S" in name, name; print(name, torch.__version__)'
tracking=()
if [ ${#wandb_args[@]} -gt 0 ]; then tracking=("${wandb_args[@]}" --wandb-group p5-marginal); fi
"$py" -u new_implementation/marginal_allocation.py --tokens 1M --population 256 --seed 42 --fast --reference \
    --states "$state" --seeds "$seeds" --first-seed "$first" --trial-steps "$steps" ${tracking[@]+"${tracking[@]}"} --output "$out/probe" 2>&1 | tee "$out/probe.log"
wandb_sync_offline "$out"
