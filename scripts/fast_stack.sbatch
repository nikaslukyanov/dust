#!/bin/bash
#SBATCH --job-name=fast-stack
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
# results/fast-stack/PROTOCOL.md: one seed, five arms on one L40S, 1M tokens, population 256, 61 updates.
# ROOT holds three git archives: source (this commit), source-relu2 (c3cb182), source-base (4319071).
#
#   upstream   source        --full-replay, eager: the public code's update (reference only)
#   base       source-base   --fast --reward-baseline running: the team's fast path before the changes
#   relu2      source-relu2  the same flags: + relu^2 in bf16
#   head       source        the same flags: + compiled head phase
#   stack      source        + --site-resume: all three
#
# Arm order rotates by seed. Before the timed arms each fast configuration runs 2 updates that are
# thrown away, so every timed arm starts with its kernels compiled. The GPU is sampled once a second
# into gpu-samples.csv and arm-times.csv gives each arm's start and end, to cut the samples per arm.
# Each arm runs in node-local scratch; config, metrics, result and the W&B id are copied to ROOT/seedS.
# Resubmitting the same command skips finished arms.
#
# Usage: sbatch scripts/fast_stack.sbatch REPO ROOT SEED
set -eo pipefail
repo=$1; root=$2; seed=$3
[[ "$seed" =~ ^4[2-6]$ ]] || { echo "Unplanned seed $seed" >&2; exit 2; }
all=(upstream base relu2 head stack)
shift_by=$(( (seed - 42) % ${#all[@]} ))
arms=("${all[@]:shift_by}" "${all[@]:0:shift_by}")
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
out="$root/seed$seed"
mkdir -p "$out"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'

# Environment record
nvidia-smi > "$out/nvidia-smi.txt"
(lscpu 2>/dev/null || cat /proc/cpuinfo) | grep -E -m 12 'Model name|model name|^CPU\(s\)|Thread|Core|Socket|MHz|L2|L3' > "$out/cpu.txt" || true
"$py" -m pip freeze > "$out/environment.txt"
"$py" -c 'import torch, platform; print("python", platform.python_version()); print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version()); print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)' > "$out/runtime.txt"
for tree in source source-relu2 source-base; do echo "$tree $(sha256sum "$root/$tree/model.py" "$root/$tree/dust.py" | cut -c1-16 | tr '\n' ' ')"; done > "$out/sources.txt"
cat "$root/commit.txt" > "$out/commit.txt"

source "$root/source/scripts/wandb_env.sh"
scratch="${TMPDIR:-/tmp}/fast-stack-$SLURM_JOB_ID"; mkdir -p "$scratch"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
    --format=csv,nounits -l 1 >> "$out/gpu-samples.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; rm -rf -- "$scratch"' EXIT

fast=(--fast --reward-baseline running)
tree_of() { case "$1" in base) echo source-base ;; relu2) echo source-relu2 ;; *) echo source ;; esac; }
flags_of() {
    case "$1" in
        upstream) echo "--full-replay" ;;
        stack) echo "${fast[*]} --site-resume" ;;
        *) echo "${fast[*]}" ;;
    esac
}
train() {  # train ARM OUTPUT STEPS [extra flags]: one run from the arm's source tree
    local arm=$1 output=$2 steps=$3; shift 3
    read -r -a flags <<< "$(flags_of "$arm")"
    (cd "$root/$(tree_of "$arm")" && "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" \
        --data-dir "$repo/data" --steps "$steps" "${flags[@]}" "$@" --output "$output")
}

# Warm-up, discarded: compiles and caches every fast configuration's kernels, evaluation and probe included.
for arm in base relu2 head stack; do
    [ -f "$out/$arm/result.json" ] && continue
    train "$arm" "$scratch/warm-$arm" 2 --probe-interval 2 > "$out/warmup-$arm.log" 2>&1
    rm -rf -- "$scratch/warm-$arm"
done

echo "seed $seed, arm order: ${arms[*]}"
[ -f "$out/arm-times.csv" ] || echo "arm,start,end" > "$out/arm-times.csv"
for arm in "${arms[@]}"; do
    [ -f "$out/$arm/result.json" ] && continue
    tracking=()
    if [ ${#wandb_args[@]} -gt 0 ]; then
        tracking=("${wandb_args[@]}" --wandb-group "fast-stack-seed$seed" --wandb-name "fast-stack-seed$seed/$arm"
                  --wandb-tags fast-stack "seed$seed" "$arm")
    fi
    rm -rf -- "$scratch/$arm"
    started=$(date '+%Y/%m/%d %H:%M:%S')  # the clock and format of nvidia-smi's timestamps
    train "$arm" "$scratch/$arm" 61 --probe-interval 10 ${tracking[@]+"${tracking[@]}"} 2>&1 | tee "$out/$arm.log"
    echo "$arm,$started,$(date '+%Y/%m/%d %H:%M:%S')" >> "$out/arm-times.csv"
    wandb_sync_offline "$scratch/$arm"
    mkdir -p "$out/$arm"
    for file in config.json metrics.jsonl wandb_id.txt; do
        if [ -f "$scratch/$arm/$file" ]; then cp "$scratch/$arm/$file" "$out/$arm/"; fi
    done
    cp "$scratch/$arm/result.json" "$out/$arm/"  # last: its presence marks the arm as finished
    rm -rf -- "$scratch/$arm"
done
(cd "$root/source" && "$py" new_implementation/compare_runs.py "$out/base" "$out/relu2" "$out/head" "$out/stack" \
    "$out/upstream") | tee "$out/comparison.txt"
echo TRAIN_OK
