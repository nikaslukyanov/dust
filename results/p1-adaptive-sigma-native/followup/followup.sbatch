#!/bin/bash
#SBATCH --job-name=dust-p1-verify
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --dependency=afterany:14308757
#SBATCH --no-requeue

set -euo pipefail
base=$1
bundle_sha256=$2
driver_sha256=$3
module load anaconda/2023.09
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
driver="$base/followup/promote.py"
printf '%s  %s\n' "$driver_sha256" "$driver" | sha256sum --check --strict
exec "$base/checkout/.venv/baseline-cu128/bin/python" -I -B -u "$driver" "$bundle_sha256"
