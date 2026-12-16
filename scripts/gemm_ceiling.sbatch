#!/bin/bash
#SBATCH --job-name=gemm-ceiling
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:15:00
#SBATCH --no-requeue
# Measured bf16 GEMM throughput on one L40S for the model's matmul shapes (new_implementation/gemm_ceiling.py).
# Results in ROOT/gemm-ceiling. Usage: sbatch scripts/gemm_ceiling.sbatch REPO ROOT
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/gemm-ceiling"; mkdir -p "$out"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
nvidia-smi > "$out/nvidia-smi.txt"
cat "$root/commit.txt" > "$out/commit.txt"
source "$root/source/scripts/wandb_env.sh"
tracking=()
if [ ${#wandb_args[@]} -gt 0 ]; then
    tracking=("${wandb_args[@]}" --wandb-group gemm-ceiling --wandb-name "gemm-ceiling/$(cut -c1-7 "$root/commit.txt")")
fi
cd "$root/source"
"$py" -u new_implementation/gemm_ceiling.py --output "$out" ${tracking[@]+"${tracking[@]}"} 2>&1 | tee "$out/gemm_ceiling.log"
rm -rf -- "$out/wandb"
echo GEMM_OK
