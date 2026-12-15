#!/bin/bash
#SBATCH --job-name=dust-p3-10m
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
# Priority 3 at 10M tokens (610 updates), K = 256, one arm and seed per job (ARM, SEED):
#   gamma  = stock DUST (paper credit)       exact = --local-credit exact
#   local0 = --local-scale 0 (attention internals frozen at init, backprop-free)
# After each job, compare every finished arm of that seed (gamma first).
set -euo pipefail
cd "$HOME/HPML/dust"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
py=.venv/baseline-cu128/bin/python
source scripts/wandb_env.sh
seed=${SEED:?set SEED}
arm=${ARM:?set ARM}
case "$arm" in
    gamma)  extra=() ;;
    exact)  extra=(--local-credit exact) ;;
    local0) extra=(--local-scale 0) ;;
    *) echo "unknown ARM $arm"; exit 2 ;;
esac
out=runs/p3-gpu/train10m
mkdir -p "$out"
name="seed$seed-$arm"
{ git rev-parse HEAD; git status --porcelain; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; } \
    > "$out/$name-env.txt"
$py scripts/verify_data.py data
if [ ! -f "$out/$name/result.json" ]; then
    rm -rf "$out/$name"
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group p3-attention-credit --wandb-name "p3/train10m/$name"
                  --wandb-tags p3 attention-credit train 10M "arm-$arm" "seed$seed")
    fi
    $py dust.py --tokens 10M --population 256 --seed "$seed" --data-dir data ${extra[@]+"${extra[@]}"} \
        ${tracking[@]+"${tracking[@]}"} --output "$out/$name" 2>&1 | tee "$out/$name.log"
fi
done_runs=()
for a in gamma exact local0; do
    [ -f "$out/seed$seed-$a/result.json" ] && done_runs+=("$out/seed$seed-$a")
done
if [ ${#done_runs[@]} -gt 1 ]; then
    $py new_implementation/compare_runs.py "${done_runs[@]}" | tee "$out/seed$seed-comparison.txt"
fi
wandb_sync_offline "$out"
