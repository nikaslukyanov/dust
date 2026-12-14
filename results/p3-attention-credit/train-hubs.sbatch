#!/bin/bash
#SBATCH --job-name=dust-p3-hubs-train
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=runs/p3-gpu/train-%x-%j.log
# Priority 3 follow-up arm: exact credit + 2x hub draws, one seed per job (SEED). Same recipe, data and
# settings as train.sbatch; its stock-gamma and exact runs for the same seed are the controls.
set -euo pipefail
cd "$HOME/HPML/dust"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
py=.venv/baseline-cu128/bin/python
source scripts/wandb_env.sh
seed=${SEED:?set SEED}
out=runs/p3-gpu/train
name="seed$seed-exact-hubs2"
{ git rev-parse HEAD; git status --porcelain; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; } \
    > "$out/$name-env.txt"
$py scripts/verify_data.py data
if [ ! -f "$out/$name/result.json" ]; then
    rm -rf "$out/$name"
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group p3-attention-credit --wandb-name "p3/train/$name"
                  --wandb-tags p3 attention-credit train credit-exact hubs2 "seed$seed")
    fi
    $py dust.py --tokens 1M --population 256 --seed "$seed" --data-dir data --local-credit exact --hub-scale 2 \
        ${tracking[@]+"${tracking[@]}"} --output "$out/$name" 2>&1 | tee "$out/$name.log"
fi
$py new_implementation/compare_runs.py "$out/seed$seed-gamma" "$out/seed$seed-exact" "$out/$name" \
    | tee "$out/seed$seed-hubs2-comparison.txt"
wandb_sync_offline "$out"
