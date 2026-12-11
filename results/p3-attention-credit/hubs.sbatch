#!/bin/bash
#SBATCH --job-name=dust-p3-hubs
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=runs/p3-gpu/hubs-%j.log
# Priority 3 follow-up: frozen credit rules (gamma, exact) with 2x and 4x hub draws (a better target),
# at initial weights and the 1M backprop checkpoint. Same batch, seeds and recipe as frozen.sbatch.
set -euo pipefail
cd "$HOME/HPML/dust"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
py=.venv/baseline-cu128/bin/python
source scripts/wandb_env.sh
out=runs/p3-gpu
git log --oneline -1; git status --porcelain; hostname
for hs in 2 4; do
    for state in init bp1M; do
        ckpt=(); [ $state = bp1M ] && ckpt=(--checkpoint $out/bp-1M/best.pt)
        tracking=(); [ ${#wandb_args[@]} -gt 0 ] && tracking=("${wandb_args[@]}" --wandb-name "p3/frozen-$state-hubs$hs"
                  --wandb-tags p3 attention-credit frozen "hubs$hs")
        $py new_implementation/attention_credit_diagnostic.py --tokens 1M --population 256 --data-dir data \
            --seeds 3 --hub-scale $hs --credits gamma exact "${ckpt[@]}" ${tracking[@]+"${tracking[@]}"} \
            --output $out/frozen-$state-hubs$hs
    done
done
wandb_sync_offline "$out"
