#!/bin/bash
#SBATCH --job-name=exact-credit
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=02:30:00
#SBATCH --no-requeue
# results/exact-credit/PROTOCOL.md: one seed on one L40S, population 256, 1M tokens unless the job says 10M.
#
#   train   SEED   job 1: the ten training arms (seeds 42-46), arm order rotated by seed
#   oracle  SEED   job 2: base, oracle-all, and oracle-G / freeze-G for six groups (seeds 42-44)
#   pool    SEED   addendum 1: pooling across depth, six arms (seeds 42-46); stopped, replaced by train2
#   train2  SEED   addendum 2: nine arms with the exact head at the stock estimate's size (seeds 42-46)
#   train3  SEED   addendum 3: the best arm at smaller batches, more draws and a higher learning rate (seeds 42-46)
#   oracle2 SEED   addendum 2: base, oracle-all and oracle-G with scaled backprop gradients (seeds 42-44)
#   train10m SEED  addendum 4: base, b4, all-pool and all-pool-b4 at 10M tokens (seeds 42-44); about
#                  1 h 50 min, so submit it with --time=03:30:00
#
# Before a training arm is timed its configuration runs 2 discarded updates, so every timed arm starts
# with its kernels compiled. The GPU is sampled once a second into gpu-samples.csv; arm-times.csv gives
# each arm's start and end. Each arm runs in node-local scratch; config, metrics, result and the W&B id
# are copied to ROOT/KIND-seedS. Resubmitting the same command skips finished arms. An arm whose run
# fails (a non-finite estimate when training diverges) leaves ARM/FAILED and its log, and the job goes on
# to the next arm.
#
# Usage: sbatch scripts/exact_credit.sbatch REPO ROOT train|oracle|pool|train2|oracle2|train3|train10m SEED
set -eo pipefail
repo=$1; root=$2; kind=$3; seed=$4
source "$root/source/scripts/exact_credit_arms.sh"
tokens=1M; probe_every=10
case "$kind" in
    train10m) [[ "$seed" =~ ^4[2-4]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
              all=("${train10m_arms[@]}"); tokens=10M; probe_every=100 ;;
    train) [[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
           all=("${training_arms[@]}") ;;
    train2) [[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
            all=("${train2_arms[@]}") ;;
    train3) [[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
            all=("${train3_arms[@]}") ;;
    oracle2) [[ "$seed" =~ ^4[2-4]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
             all=(base oracle-all)
             for group in "${oracle_groups[@]}"; do all+=("oracle-$group"); done ;;
    pool) [[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
          all=("${pool_arms[@]}") ;;
    oracle) [[ "$seed" =~ ^4[2-4]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
            all=(base oracle-all)
            for group in "${oracle_groups[@]}"; do all+=("oracle-$group" "freeze-$group"); done ;;
    *) echo "Unknown job $kind" >&2; exit 2 ;;
esac
shift_by=$(( (seed - 42) % ${#all[@]} ))
arms=("${all[@]:shift_by}" "${all[@]:0:shift_by}")
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/$kind-seed$seed"
mkdir -p "$out"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'

# Environment record
nvidia-smi > "$out/nvidia-smi.txt"
(lscpu 2>/dev/null || cat /proc/cpuinfo) | grep -E -m 12 'Model name|model name|^CPU\(s\)|Thread|Core|Socket|MHz|L2|L3' > "$out/cpu.txt" || true
"$py" -m pip freeze > "$out/environment.txt"
"$py" -c 'import torch, platform; print("python", platform.python_version()); print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version()); print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)' > "$out/runtime.txt"
cat "$root/commit.txt" > "$out/commit.txt"

source "$root/source/scripts/wandb_env.sh"
scratch="${TMPDIR:-/tmp}/exact-credit-$SLURM_JOB_ID"; mkdir -p "$scratch"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
    --format=csv,nounits -l 1 >> "$out/gpu-samples.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; rm -rf -- "$scratch"' EXIT

train() {  # train ARM OUTPUT [extra flags]: one run of the arm from the frozen source
    local arm=$1 output=$2; shift 2
    read -r -a flags <<< "$(flags_of "$arm")"
    (cd "$root/source" && "$py" -u dust.py --device cuda --tokens "$tokens" --population 256 --seed "$seed" \
        --data-dir "$repo/data" "${shared[@]}" "${flags[@]}" "$@" --output "$output")
}

if [[ "$kind" != oracle* ]]; then  # warm-up, discarded: compiles each configuration's kernels, evaluation and probe
    for arm in "${all[@]}"; do
        [ -f "$out/$arm/result.json" ] && continue
        train "$arm" "$scratch/warm-$arm" --steps 2 --probe-interval 2 > "$out/warmup-$arm.log" 2>&1
        rm -rf -- "$scratch/warm-$arm"
    done
fi

echo "$kind seed $seed, arm order: ${arms[*]}"
[ -f "$out/arm-times.csv" ] || echo "arm,start,end" > "$out/arm-times.csv"
for arm in "${arms[@]}"; do
    if [ -f "$out/$arm/result.json" ] || [ -f "$out/$arm/FAILED" ]; then continue; fi
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group "exact-credit-$kind-seed$seed"
                  --wandb-name "exact-credit-$kind-seed$seed/$arm" --wandb-tags exact-credit "$kind" "seed$seed" "$arm")
    fi
    rm -rf -- "$scratch/$arm"
    started=$(date '+%Y/%m/%d %H:%M:%S')  # the clock and format of nvidia-smi's timestamps
    status=0
    train "$arm" "$scratch/$arm" --probe-interval $(( probe_every * $(steps_scale "$arm") )) \
        ${tracking[@]+"${tracking[@]}"} 2>&1 | tee "$out/$arm.log" || status=$?
    echo "$arm,$started,$(date '+%Y/%m/%d %H:%M:%S')" >> "$out/arm-times.csv"
    wandb_sync_offline "$scratch/$arm"
    mkdir -p "$out/$arm"
    if [ "$status" -ne 0 ]; then  # keep what the run wrote, mark it, and go on with the other arms
        for file in config.json metrics.jsonl wandb_id.txt; do
            if [ -f "$scratch/$arm/$file" ]; then cp "$scratch/$arm/$file" "$out/$arm/"; fi
        done
        { echo "exit status $status"; tail -n 1 "$out/$arm.log"; } > "$out/$arm/FAILED"
        rm -rf -- "$scratch/$arm"
        echo "$arm: FAILED (exit status $status), continuing"
        continue
    fi
    for file in config.json metrics.jsonl wandb_id.txt; do
        if [ -f "$scratch/$arm/$file" ]; then cp "$scratch/$arm/$file" "$out/$arm/"; fi
    done
    cp "$scratch/$arm/result.json" "$out/$arm/"  # last: its presence marks the arm as finished
    rm -rf -- "$scratch/$arm"
done
(cd "$root/source" && "$py" scripts/exact_credit_compare.py "$root" --kind "$kind" --seeds "$seed") | tee "$out/comparison.txt"
echo TRAIN_OK
