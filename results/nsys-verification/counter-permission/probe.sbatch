#!/bin/bash
#SBATCH --job-name=dust-ncu-permission
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=00:03:00
#SBATCH --no-requeue
set -euo pipefail
probe_dir=$1
runtime_repo=$2
module load anaconda/2023.09 cuda/12.3
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$probe_dir"
sha256sum -c inputs.sha256
hostname
nvidia-smi
ncu --version
set +e
ncu --profile-from-start off --set basic --launch-count 1 --export "$probe_dir/counter-probe" \
    "$runtime_repo/.venv/baseline-cu128/bin/python" -B probe.py > ncu.stdout 2> ncu.stderr
result=$?
set -e
printf '%s\n' "$result" > ncu.exitcode
cat ncu.stdout ncu.stderr
exit "$result"
