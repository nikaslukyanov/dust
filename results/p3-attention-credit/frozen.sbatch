#!/bin/bash
#SBATCH --job-name=dust-p3-frozen
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=runs/p3-gpu/frozen-%j.log
# Priority 3 frozen diagnostic on the real 8x512 model and FineWeb, K=256, 3 perturbation seeds:
# (1) a 1M-token backprop checkpoint, (2) credit rules at initial weights, (3) at that checkpoint.
set -euo pipefail
cd "$HOME/HPML/dust"
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
py=.venv/baseline-cu128/bin/python
out=runs/p3-gpu
git log --oneline -1; git status --porcelain; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
$py scripts/verify_data.py data
[[ -f $out/bp-1M/best.pt ]] || $py baselines/backprop.py --tokens 1M --seed 43 --data-dir data --output $out/bp-1M
diag() { $py new_implementation/attention_credit_diagnostic.py --tokens 1M --population 256 --data-dir data --seeds 3 "$@"; }
diag --output $out/frozen-init
diag --checkpoint $out/bp-1M/best.pt --output $out/frozen-bp1M
