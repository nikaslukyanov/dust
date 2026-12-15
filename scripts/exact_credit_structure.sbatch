#!/bin/bash
#SBATCH --job-name=exact-credit-structure
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:00:00
#SBATCH --no-requeue
# Job 3 of results/exact-credit/PROTOCOL.md: train `base` once to get trained weights, then run the
# stream-structure diagnostic on the initial and the trained weights. Results in ROOT/structure-seedS.
# Usage: sbatch scripts/exact_credit_structure.sbatch REPO ROOT SEED
set -eo pipefail
repo=$1; root=$2; seed=$3
[[ "$seed" == 42 ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
source "$root/source/scripts/exact_credit_arms.sh"
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/structure-seed$seed"
mkdir -p "$out"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
nvidia-smi > "$out/nvidia-smi.txt"
cat "$root/commit.txt" > "$out/commit.txt"
source "$root/source/scripts/wandb_env.sh"
scratch="${TMPDIR:-/tmp}/exact-credit-structure-$SLURM_JOB_ID"; mkdir -p "$scratch"
trap 'rm -rf -- "$scratch"' EXIT
cd "$root/source"
"$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" \
    "${shared[@]}" --output "$scratch/base" > "$out/base.log" 2>&1
cp "$scratch/base/result.json" "$out/base-result.json"
tracking=()
if [ ${#wandb_args[@]} -gt 0 ]; then
    tracking=("${wandb_args[@]}" --wandb-group "exact-credit-structure-seed$seed"
              --wandb-name "exact-credit-structure-seed$seed/stream-structure")
fi
"$py" -u new_implementation/stream_structure.py --checkpoint "$scratch/base/best.pt" --data-dir "$repo/data" \
    --seed "$seed" --output "$out" ${tracking[@]+"${tracking[@]}"} 2>&1 | tee "$out/structure.log"
rm -rf -- "$out/wandb"
echo STRUCTURE_OK
