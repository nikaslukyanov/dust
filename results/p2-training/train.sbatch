#!/bin/bash
#SBATCH --job-name=p2-train
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:30:00
#SBATCH --no-requeue
# One seed, all arms on one L40S. Resubmitting the same command skips finished arms and resumes the rest.
set -eo pipefail
repo=$1; root=$2; seed=$3
case "$seed" in
    42) arms="mean running clean" ;;
    43) arms="running clean mean" ;;
    44) arms="clean mean running" ;;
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
for arm in $arms; do
    [ -f "$out/$arm/result.json" ] && continue
    resume=()
    if [ -f "$out/$arm/state.pt" ]; then resume=(--resume); fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" \
        --reward-baseline "$arm" --probe-interval 10 --checkpoint-interval 10 "${resume[@]}" \
        --output "$out/$arm" 2>&1 | tee -a "$out/$arm.log"
done
"$py" new_implementation/compare_runs.py "$out/mean" "$out/running" "$out/clean" | tee "$out/comparison.txt"
echo TRAIN_OK
