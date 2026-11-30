#!/bin/bash
#SBATCH --job-name=dust-ncu-availability
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodelist=ins057
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --no-requeue
set -euo pipefail
hostname
date -u +%FT%TZ
module load cuda/12.3
printf 'PATH lookup\n'
command -v ncu || true
printf 'Installation lookup\n'
find /usr/local /opt -maxdepth 5 -type f -name ncu 2>/dev/null || true
printf 'Driver profiling policy\n'
if [ -r /proc/driver/nvidia/params ]; then
    grep -i profiling /proc/driver/nvidia/params || true
fi
