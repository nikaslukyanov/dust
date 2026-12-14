#!/bin/bash
#SBATCH --job-name=bc-train
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:45:00
#SBATCH --no-requeue
# Stage 2 of results/bc-gpu/PROTOCOL.md: one seed, all five arms on one L40S, 1M tokens, population 256,
# --fast. Arm order rotates by seed. Each arm runs in node-local scratch and only its config, metrics and
# result are copied to ROOT (a run's weights are about 600 MB and the shared disk is nearly full), so an
# interrupted arm starts again. Resubmitting the same command skips finished arms.
#
#   mean           stock DUST
#   running        --reward-baseline running: the control (P2)
#   running-site   + --site-resume (F2)
#   chubs          c-hubs as run at the midpoint (the C reference)
#   cprime         c-hubs + --multiplex-shared0 (C1) + --site-resume
#
# Usage: sbatch scripts/bc_training.sbatch REPO ROOT SEED
# Runs also log to W&B (CoreWeave Forge) when ~/.dust_wandb_key exists (scripts/wandb_env.sh).
set -eo pipefail
repo=$1; root=$2; seed=$3
case "$seed" in
    42) arms="mean running running-site chubs cprime" ;;
    43) arms="running-site chubs cprime mean running" ;;
    44) arms="cprime mean running running-site chubs" ;;
    *) echo "Unplanned seed $seed" >&2; exit 2 ;;
esac
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/seed$seed"
mkdir -p "$out"
nvidia-smi > "$out/nvidia-smi-$SLURM_JOB_ID.txt"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
cd "$root/source"
source scripts/wandb_env.sh
scratch="${TMPDIR:-/tmp}/bc-$SLURM_JOB_ID"; mkdir -p "$scratch"; trap 'rm -rf -- "$scratch"' EXIT
coded=(--multiplex hadamard --multiplex-hubs --multiplex-match-lr --direct-multiple 4)
for arm in $arms; do
    [ -f "$out/$arm/result.json" ] && continue
    case "$arm" in
        mean) flags=() ;;
        running) flags=(--reward-baseline running) ;;
        running-site) flags=(--reward-baseline running --site-resume) ;;
        chubs) flags=("${coded[@]}") ;;
        cprime) flags=("${coded[@]}" --multiplex-shared0 --site-resume) ;;
    esac
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group "bc-gpu-seed$seed" --wandb-name "bc-gpu-seed$seed/$arm"
                  --wandb-tags bc-gpu "seed$seed" "$arm")
    fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" --fast \
        --probe-interval 10 ${flags[@]+"${flags[@]}"} ${tracking[@]+"${tracking[@]}"} \
        --output "$scratch/$arm" 2>&1 | tee "$out/$arm.log"
    wandb_sync_offline "$scratch/$arm"
    mkdir -p "$out/$arm"
    for file in config.json metrics.jsonl wandb_id.txt; do
        if [ -f "$scratch/$arm/$file" ]; then cp "$scratch/$arm/$file" "$out/$arm/"; fi
    done
    cp "$scratch/$arm/result.json" "$out/$arm/"  # last: its presence marks the arm as finished
    rm -rf -- "$scratch/$arm"
done
"$py" new_implementation/compare_runs.py "$out/running" "$out/mean" "$out/running-site" "$out/chubs" "$out/cprime" \
    | tee "$out/comparison.txt"
echo TRAIN_OK
