#!/bin/bash
#SBATCH --job-name=dust-batchgrid
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40
#SBATCH --time=01:45:00
#SBATCH --no-requeue
# Approach 1: more updates with fewer sequences each, at the same 1M training tokens (--batch-size).
# Every arm uses --fast and runs on one GPU so time and loss are matched. Probes and checkpoints keep
# the same count per run (interval x 8 / batch size).
# Usage: sbatch scripts/batchgrid.sbatch REPO [SEED]
set -eo pipefail
repo=$1; seed=${2:-42}
cd "$repo"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$repo/runs/batchgrid-seed$seed"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -c 'import torch; name = torch.cuda.get_device_name(0); assert any(g in name for g in ("A6000", "L40S", "L40")), name; print(name, torch.__version__)'
run() {
    local name=$1 batch=$2; shift 2
    local every=$((10 * 8 / batch)) resume=()
    if ls "$out/$name"/state*.pt >/dev/null 2>&1; then resume=(--resume); fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --fast --batch-size "$batch" \
        --probe-interval "$every" --checkpoint-interval "$every" "$@" ${resume[@]+"${resume[@]}"} \
        --output "$out/$name" 2>&1 | tee -a "$out/$name.log"
}
run b8 8                                  # control: the paper's batch, 61 updates
run b8-half 8 --direct-scale 0.5          # the fewer-draws bar at ~50% FLOPs
run b4 4                                  # same FLOPs, 122 updates
run b4-lr07 4 --lr-scale 0.7              # same, learning rate x 0.7 (sqrt batch scaling)
run b2 2                                  # same FLOPs, 244 updates
run b4-half 4 --direct-scale 0.5          # ~50% FLOPs, 122 updates: compare with b8-half
"$py" new_implementation/compare_runs.py "$out/b8" "$out/b8-half" "$out/b4" "$out/b4-lr07" "$out/b2" \
    "$out/b4-half" | tee "$out/comparison.txt"
