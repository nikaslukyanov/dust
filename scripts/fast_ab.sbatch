#!/bin/bash
#SBATCH --job-name=fast-ab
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
# Re-measure a kernel-level change to the fast path (Lecture 1's loop: optimise, re-measure, validate).
# ROOT/source-before and ROOT/source are git archives of the commit before the change and the commit
# with it. Both run on one L40S in one job, because step times differ between GPUs of the same model.
#
# 1. Benchmark: the training control (--fast --reward-baseline running), 16 updates, in the order
#    before, after, after, before, so drift over the job cancels. compare_runs reports median step and
#    per-phase seconds (first 3 updates dropped) and the largest validation-loss gap.
# 2. Profile: one estimate from each source, for the kernel breakdown before and after.
# 3. Validate: fast_check from the new source (fast vs eager estimate, per-group cosine >= 0.9).
#
# Usage: sbatch scripts/fast_ab.sbatch REPO ROOT   (FLAGS="--reward-baseline running" by default)
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
nvidia-smi > "$root/nvidia-smi-$SLURM_JOB_ID.txt"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
scratch="${TMPDIR:-/tmp}/fast-ab-$SLURM_JOB_ID"; mkdir -p "$scratch"; trap 'rm -rf -- "$scratch"' EXIT
read -r -a flags <<< "${FLAGS:---reward-baseline running}"
tree() { if [ "$1" = before ]; then echo "$root/source-before"; else echo "$root/source"; fi; }

train() {  # train SIDE NAME: 16 updates from that side's source; only config, metrics and result are kept
    local side=$1 name=$2
    [ -f "$root/$name/result.json" ] && return 0
    rm -rf "$root/$name" "$scratch/$name"
    (cd "$(tree "$side")" && "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed 42 \
        --data-dir "$repo/data" --fast --steps 16 "${flags[@]}" --output "$scratch/$name") 2>&1 | tee "$root/$name.log"
    mkdir -p "$root/$name"
    cp "$scratch/$name"/{config.json,metrics.jsonl,result.json} "$root/$name/"
    rm -rf -- "$scratch/$name"
}
train before before-1
train after after-1
train after after-2
train before before-2
(cd "$root/source" && "$py" new_implementation/compare_runs.py "$root/before-1" "$root/after-1" "$root/after-2" \
    "$root/before-2") | tee "$root/comparison.txt"

for side in before after; do
    [ -f "$root/profile-$side/profile.json" ] && continue
    rm -rf "$root/profile-$side"
    (cd "$(tree "$side")" && "$py" -u new_implementation/profile_step.py --device cuda --tokens 1M --population 256 \
        --data-dir "$repo/data" --warmup 3 --active 1 --row-limit 60 --fast "${flags[@]}" \
        --output "$root/profile-$side") 2>&1 | tee "$root/profile-$side.log"
    gzip -n "$root/profile-$side/cached-suffix/trace.json"
done
(cd "$root/source" && "$py" new_implementation/kernel_breakdown.py "$root/profile-before/cached-suffix/trace.json.gz" \
    "$root/profile-after/cached-suffix/trace.json.gz" --json "$root/breakdown.json") | tee "$root/breakdown.txt"

[ -f "$root/fast-check/fast_check.json" ] || (cd "$root/source" && "$py" -u new_implementation/fast_check.py \
    --tokens 1M --population 256 --data-dir "$repo/data" --output "$root/fast-check") 2>&1 | tee "$root/fast-check.log"
echo AB_OK
