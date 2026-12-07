#!/bin/bash
#SBATCH --job-name=dust-chubs-any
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
# c-hubs vs the plain-DUST draw-count curve on one more seed, with the exact flags of the round-2
# (bc2) seed-42 runs in scripts/gpu_experiments.sbatch. Usage: sbatch runs/chubs_seed.sbatch REPO SEED
set -eo pipefail
repo=$1; seed=$2
cd "$repo"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$repo/runs/chubs-any-seed$seed"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -c 'import torch; name = torch.cuda.get_device_name(0); assert any(g in name for g in ("A6000", "L40S", "L40")), name; print(name, torch.__version__)'
run() {
    local name=$1; shift
    local resume=()
    if ls "$out/$name"/state*.pt >/dev/null 2>&1; then resume=(--resume); fi
    "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" \
        --probe-interval 10 --checkpoint-interval 10 "$@" ${resume[@]+"${resume[@]}"} \
        --output "$out/$name" 2>&1 | tee -a "$out/$name.log"
}
run fixed
run uniform-0.75 --direct-scale 0.75
run uniform-0.5 --direct-scale 0.5
run uniform-0.25 --direct-scale 0.25
run c-hubs --direct-multiple 4 --multiplex hadamard --multiplex-match-lr --multiplex-hubs
"$py" new_implementation/compare_runs.py "$out/fixed" "$out/uniform-0.75" "$out/uniform-0.5" \
    "$out/uniform-0.25" "$out/c-hubs" | tee "$out/comparison.txt"
