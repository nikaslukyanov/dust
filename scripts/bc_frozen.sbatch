#!/bin/bash
#SBATCH --job-name=dust-bc-frozen
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:00:00
#SBATCH --no-requeue
# Optional follow-up to results/bc-gpu/PROTOCOL.md (not part of that run): E1 + E2 of BC_GPU_PLAN.md, on frozen weights (no training): the seed-42 initialization and a trained
# 1M checkpoint (e.g. the validation-selected backprop best.pt used by results/multiplex-code-rates-verification).
#
# E1: usable directions per forward pass. Every method gets the same 24 forward rows at nrep 2 per cell and
#     is scored by per-target cosine against a strict FP32 backprop reference, over 8 paired perturbation
#     seeds. separate/3 is the upstream chunk baseline; running/3 and clean/3 (P2) and antithetic/3 are the
#     better plain controls; hadamard-4 is c-hubs' code (rate 3/4), hadamard-8 the sum-free one. Decision:
#     keep coding in the direct phase only where it beats running/3 by more than the seed spread.
# E2: where bf16 rounding is the reward's noise floor, per block and group (noise_floor.py).
#
# The rate diagnostic checks that its source matches HEAD: run from a clean checkout of the branch.
# Usage: sbatch scripts/bc_frozen.sbatch REPO CHECKPOINT
set -eo pipefail
repo=$1; checkpoint=$2
cd "$repo"
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$repo/runs/bc-frozen-$(git rev-parse --short HEAD)"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
sha256sum "$checkpoint" > "$out/checkpoint.sha256"
nvidia-smi > "$out/nvidia-smi.txt"; nvidia-smi --query-gpu=name --format=csv,noheader > "$out/gpu.txt"
"$py" -IB scripts/multiplex_rate_diagnostics.py \
    --data-dir "$repo/data" --include-initialized --checkpoint "$checkpoint" --seed 42 \
    --layers 0 3 6 --sigmas 0.2 --nrep 2 --passes 24 \
    --groupings writer-hidden-hub three-matrices \
    --methods separate/3 running/3 clean/3 antithetic/3 hadamard-4 hadamard-8 separate running \
    --seeds 200 201 202 203 204 205 206 207 --reference-chunk 1 --warmup 3 \
    --output "$out/e1" 2>&1 | tee "$out/e1.log"
"$py" -u new_implementation/noise_floor.py --data-dir "$repo/data" --checkpoint "$checkpoint" \
    --draws 8 --output "$out/e2-noise-floor.json" 2>&1 | tee "$out/e2.log"
