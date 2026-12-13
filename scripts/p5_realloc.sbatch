#!/bin/bash
#SBATCH --job-name=dust-p5-realloc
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
# Priority 5 decision step: move draws from block 0's MLP hidden layer to the token embedding. One
# embedding draw and one block-0 draw cost the same (both rerun the whole stack), so modeled FLOPs
# are unchanged. shift10 = embedding 20, hidden.0 28; shift20 = embedding 30, hidden.0 18.
# Usage: sbatch scripts/p5_realloc.sbatch REPO check FIRST_SEED SEEDS
#          10-update paired trials after 30 stock updates, scored on the RESERVED validation rows 32..63
#        sbatch scripts/p5_realloc.sbatch REPO train SEED
#          full 1M training runs (--fast): base, shift10, shift20. Counted only if the check wins.
# Runs also log to W&B when ~/.dust_wandb_key exists (scripts/wandb_env.sh).
set -eo pipefail
repo=$1; mode=${2:?mode}
cd "$repo"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
source scripts/wandb_env.sh
case $mode in
    check) first=${3:-0}; seeds=${4:-32}; out="$repo/runs/p5-realloc/check-seeds$first-$((first + seeds - 1))" ;;
    train) seed=${3:-42}; out="$repo/runs/p5-realloc/train-seed$seed" ;;
    *) echo "mode must be check or train"; exit 2 ;;
esac
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -c 'import torch; name = torch.cuda.get_device_name(0); assert "L40S" in name, name; print(name, torch.__version__)'
if [ "$mode" = check ]; then
    if [ -e "$out/probe/result.json" ]; then echo "$out already has a result"; exit 0; fi
    rm -rf "$out/probe"
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then tracking=("${wandb_args[@]}" --wandb-group p5-realloc); fi
    "$py" -u new_implementation/marginal_allocation.py --tokens 1M --population 256 --seed 42 --fast \
        --states 30 --trial-steps 10 --reserved --shifts 10 20 --seeds "$seeds" --first-seed "$first" \
        ${tracking[@]+"${tracking[@]}"} --output "$out/probe" 2>&1 | tee "$out/probe.log"
else
    run() {
        local name=$1; shift
        if [ -e "$out/$name/result.json" ]; then echo "$name done"; return 0; fi
        local resume=() tracking=()
        if ls "$out/$name"/state*.pt >/dev/null 2>&1; then resume=(--resume); fi
        if [ ${#wandb_args[@]} -gt 0 ]; then
            tracking=("${wandb_args[@]}" --wandb-group p5-realloc --wandb-name "p5-realloc/seed$seed/$name"
                      --wandb-tags p5 realloc "seed$seed")
        fi
        "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --fast \
            --probe-interval 10 --checkpoint-interval 10 "$@" ${resume[@]+"${resume[@]}"} \
            ${tracking[@]+"${tracking[@]}"} --output "$out/$name" 2>&1 | tee -a "$out/$name.log"
    }
    run base
    run shift10 --draws embedding=20 hidden.0=28
    run shift20 --draws embedding=30 hidden.0=18
    "$py" new_implementation/compare_runs.py "$out/base" "$out/shift10" "$out/shift20" | tee "$out/comparison.txt"
fi
wandb_sync_offline "$out"
