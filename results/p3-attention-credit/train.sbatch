#!/bin/bash
#SBATCH --job-name=dust-p3-train
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=runs/p3-gpu/train-%x-%j.log
# Priority 3 paired training: stock gamma vs exact attention-internal credit, one seed per job (SEED),
# 1M tokens, population 256 (61 updates), cached suffix, bf16. The order alternates with the seed.
set -euo pipefail
cd "$HOME/HPML/dust"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
py=.venv/baseline-cu128/bin/python
source scripts/wandb_env.sh
seed=${SEED:?set SEED}
out=runs/p3-gpu/train
mkdir -p "$out"
{ git rev-parse HEAD; git status --porcelain; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; } \
    > "$out/seed$seed-env.txt"
$py scripts/verify_data.py data
if (( seed % 2 )); then order="exact gamma"; else order="gamma exact"; fi
for credit in $order; do
    name="seed$seed-$credit"
    [ -f "$out/$name/result.json" ] && continue
    rm -rf "$out/$name"
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group p3-attention-credit --wandb-name "p3/train/$name"
                  --wandb-tags p3 attention-credit train "credit-$credit" "seed$seed")
    fi
    $py dust.py --tokens 1M --population 256 --seed "$seed" --data-dir data --local-credit "$credit" \
        ${tracking[@]+"${tracking[@]}"} --output "$out/$name" 2>&1 | tee "$out/$name.log"
done
$py new_implementation/compare_runs.py "$out/seed$seed-gamma" "$out/seed$seed-exact" | tee "$out/seed$seed-comparison.txt"
wandb_sync_offline "$out"
