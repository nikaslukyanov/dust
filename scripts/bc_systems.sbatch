#!/bin/bash
#SBATCH --job-name=bc-systems
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=01:15:00
#SBATCH --no-requeue
# Stage 1 of results/bc-gpu/PROTOCOL.md: systems changes one at a time (Lecture 3: change one thing), all
# with --fast on one L40S so the times compare. Each arm trains 16 updates (the first 3 are dropped from
# the medians); compare_runs prints median step time, per-phase seconds and the largest validation-loss
# gap to the arm's reference. Then one profiled estimate for four arms (kernel table, trace, phase rows).
#
#   mean           stock DUST                         site           + --site-resume (F2, exact)
#   running        P2's running baseline (control)    running-site   + --site-resume
#   chubs          c-hubs as run at the midpoint      chubs-site     + --site-resume
#   shared0        c-hubs + --multiplex-shared0 (C1)  cprime         + --site-resume
#
# Usage: sbatch scripts/bc_systems.sbatch REPO ROOT [SEED]   (ARMS="mean site" runs a subset)
set -eo pipefail
repo=$1; root=$2; seed=${3:-42}
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/systems-seed$seed"
mkdir -p "$out/profile"
nvidia-smi > "$out/nvidia-smi-$SLURM_JOB_ID.txt"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
cd "$root/source"
arms=" ${ARMS:-mean site running running-site chubs chubs-site shared0 cprime} "
want() { [[ $arms == *" $1 "* ]]; }
coded=(--multiplex hadamard --multiplex-hubs --multiplex-match-lr --direct-multiple 4)
run() {
    local name=$1; shift
    want "$name" || return 0
    [ -f "$out/$name/result.json" ] && return 0
    rm -rf "$out/$name"
    # An arm that fails is reported and the rest still run, so one job shows every failure.
    if ! "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" \
            --fast --steps 16 "$@" --output "$out/$name" 2>&1 | tee "$out/$name.log"; then
        failed+=("$name"); echo "ARM_FAILED $name"
    fi
}
failed=()
run mean
run site --site-resume
run running --reward-baseline running
run running-site --reward-baseline running --site-resume
run chubs "${coded[@]}"
run chubs-site "${coded[@]}" --site-resume
run shared0 "${coded[@]}" --multiplex-shared0
run cprime "${coded[@]}" --multiplex-shared0 --site-resume
compare() {  # each pair: reference first
    local folders=()
    for a in "$@"; do if [ -f "$out/$a/result.json" ]; then folders+=("$out/$a"); fi; done
    if [ ${#folders[@]} -gt 1 ]; then "$py" new_implementation/compare_runs.py "${folders[@]}"; echo; fi
}
{
    compare mean site
    compare running running-site
    compare chubs chubs-site shared0 cprime
    compare mean running chubs cprime
} | tee "$out/comparison.txt"

profile() {
    local name=$1; shift
    want "$name" || return 0
    "$py" -u new_implementation/profile_step.py --device cuda --tokens 1M --population 256 --data-dir "$repo/data" \
        --fast --warmup 3 --active 1 "$@" --output "$out/profile/$name" 2>&1 | tee "$out/profile/$name.log" \
        || echo "profile $name failed (the timings above do not depend on it)"
}
profile running --reward-baseline running
profile running-site --reward-baseline running --site-resume
profile chubs --variant multiplex --multiplex-hubs
profile cprime --variant multiplex --multiplex-hubs --multiplex-shared0 --site-resume
if [ ${#failed[@]} -gt 0 ]; then echo "SYSTEMS_FAILED ${failed[*]}"; exit 1; fi
echo SYSTEMS_OK
