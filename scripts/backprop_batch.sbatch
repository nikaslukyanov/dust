#!/bin/bash
#SBATCH --job-name=dust-bp-batch
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40
#SBATCH --time=01:30:00
#SBATCH --no-requeue
# Backprop control for approach 1: does backprop also gain from smaller batches at the same 1M tokens?
# Batch 8 / 4 / 2 (baselines/backprop.py --batch-size), seeds 42-44, the recipe's learning rate.
# Usage: sbatch scripts/backprop_batch.sbatch REPO   (SEEDS="42", BATCHES="8 4" run a subset)
# Runs also log to W&B when ~/.dust_wandb_key exists (scripts/wandb_env.sh).
set -eo pipefail
repo=$1
cd "$repo"
# Batch shells no longer inherit Lmod; initialize it before loading modules.
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
source scripts/wandb_env.sh
out="$repo/runs/bp-batch"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
runs=()
for seed in ${SEEDS:-42 43 44}; do
    for batch in ${BATCHES:-8 4 2}; do
        name="seed$seed-b$batch"
        runs+=("$out/$name")
        [ -f "$out/$name/result.json" ] && continue
        rm -rf "$out/$name"
        tracking=()
        if [ ${#wandb_args[@]} -gt 0 ]; then
            tracking=("${wandb_args[@]}" --wandb-group bp-batch --wandb-name "bp-batch/$name"
                      --wandb-tags bp-batch backprop "seed$seed" "batch$batch")
        fi
        "$py" -u baselines/backprop.py --device cuda --tokens 1M --seed "$seed" --batch-size "$batch" \
            ${tracking[@]+"${tracking[@]}"} --output "$out/$name" 2>&1 | tee "$out/$name.log"
    done
done
"$py" new_implementation/compare_runs.py "${runs[@]}" | tee "$out/comparison.txt"
wandb_sync_offline "$out"
