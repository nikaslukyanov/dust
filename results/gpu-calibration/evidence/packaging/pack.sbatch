#!/bin/bash
#SBATCH --job-name=dust-cal-archive
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
directory=$1
cd "$directory"
sha256sum --check inputs.sha256
python3 pack.py "$2" "$directory/records"
