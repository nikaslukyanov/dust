#!/bin/bash
#SBATCH --job-name=p4-train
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
# Stage 3 of results/p4-learned-baseline/PROTOCOL.md: one seed, the arms of ROOT/arms.txt (running, clean
# and the treatments that passed the frozen gate) on one L40S, 1M tokens, population 256, --fast. The arm
# order rotates by seed. Each arm runs in node-local scratch and only its config, metrics and result are
# copied to ROOT (a run's weights are about 600 MB and the shared disk is nearly full), so an interrupted
# arm starts again. Resubmitting the same command skips finished arms.
# Usage: sbatch scripts/p4_training.sbatch REPO ROOT SEED
# Runs also log to W&B (CoreWeave Forge) when ~/.dust_wandb_key exists (scripts/wandb_env.sh).
set -eo pipefail
repo=$1; root=$2; seed=$3
[[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
read -r -a arms < "$root/arms.txt"
shift_by=$(( (seed - 42) % ${#arms[@]} ))
arms=("${arms[@]:shift_by}" "${arms[@]:0:shift_by}")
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
scratch="${TMPDIR:-/tmp}/p4-$SLURM_JOB_ID"; mkdir -p "$scratch"; trap 'rm -rf -- "$scratch"' EXIT
echo "seed $seed, arm order: ${arms[*]}"
for arm in "${arms[@]}"; do
    [ -f "$out/$arm/result.json" ] && continue
    case "$arm" in
        running|clean) flags=(--reward-baseline "$arm") ;;
        const|token) flags=(--reward-baseline prior --baseline-model "$root/prior-$arm.json") ;;
        *) echo "Unknown arm $arm" >&2; exit 2 ;;
    esac
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group "p4-seed$seed" --wandb-name "p4-seed$seed/$arm"
                  --wandb-tags p4 "seed$seed" "$arm")
    fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" --fast \
        --probe-interval 10 "${flags[@]}" ${tracking[@]+"${tracking[@]}"} --output "$scratch/$arm" 2>&1 \
        | tee "$out/$arm.log"
    wandb_sync_offline "$scratch/$arm"
    mkdir -p "$out/$arm"
    for file in config.json metrics.jsonl wandb_id.txt; do
        if [ -f "$scratch/$arm/$file" ]; then cp "$scratch/$arm/$file" "$out/$arm/"; fi
    done
    cp "$scratch/$arm/result.json" "$out/$arm/"  # last: its presence marks the arm as finished
    rm -rf -- "$scratch/$arm"
done
folders=("$out/running"); for arm in "${arms[@]}"; do [ "$arm" = running ] || folders+=("$out/$arm"); done
"$py" new_implementation/compare_runs.py "${folders[@]}" | tee "$out/comparison.txt"
echo TRAIN_OK
