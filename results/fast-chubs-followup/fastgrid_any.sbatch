#!/bin/bash
#SBATCH --job-name=dust-fastgrid-any
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40
#SBATCH --time=02:15:00
#SBATCH --no-requeue
# The fastgrid task of scripts/gpu_experiments.sbatch (same flags), on whichever of A6000/L40S/L40 frees
# first, plus a plain-DUST full run in the same job so fast vs plain time and loss are matched on one GPU.
# Usage: sbatch runs/fastgrid_any.sbatch REPO [SEED]
set -eo pipefail
repo=$1; seed=${2:-42}
cd "$repo"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$repo/runs/fastgrid-any-seed$seed"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -c 'import torch; name = torch.cuda.get_device_name(0); assert any(g in name for g in ("A6000", "L40S", "L40")), name; print(name, torch.__version__)'
"$py" -u new_implementation/fast_check.py --tokens 1M --population 256 --output "$out/fast-check" \
    2>&1 | tee "$out/fast-check.log"
run() {
    local name=$1; shift
    local resume=()
    if ls "$out/$name"/state*.pt >/dev/null 2>&1; then resume=(--resume); fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" \
        --probe-interval 10 --checkpoint-interval 10 "$@" ${resume[@]+"${resume[@]}"} \
        --output "$out/$name" 2>&1 | tee -a "$out/$name.log"
}
run plain-full
run full --fast
run full-anti --fast --antithetic
run half --fast --direct-scale 0.5
run half-anti --fast --direct-scale 0.5 --antithetic
run quarter --fast --direct-scale 0.25
run quarter-anti --fast --direct-scale 0.25 --antithetic
run three-quarter --fast --direct-scale 0.75
"$py" new_implementation/compare_runs.py "$out/plain-full" "$out/full" "$out/full-anti" "$out/three-quarter" \
    "$out/half" "$out/half-anti" "$out/quarter" "$out/quarter-anti" | tee "$out/comparison.txt"
