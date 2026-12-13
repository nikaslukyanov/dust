#!/bin/bash
#SBATCH --job-name=p4-frozen
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=03:30:00
#SBATCH --no-requeue
# Stages 0-2 of results/p4-learned-baseline/PROTOCOL.md on one L40S: make the checkpoints, tape the
# development split, fit the two priors, apply the headroom gate, then score every arm on the held-out
# split and write the training arms to ROOT/arms.txt. Exits 3 when a gate says stop, which cancels the
# training jobs chained behind it. The checkpoints are kept in node-local scratch as weights only (the
# shared disk is nearly full), so a resubmitted job remakes them; the tape, the priors and the scores are
# kept in ROOT and are not redone.
# Usage: sbatch scripts/p4_frozen.sbatch REPO ROOT
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
ck="${TMPDIR:-/tmp}/p4-frozen-$SLURM_JOB_ID"; mkdir -p "$ck"; trap 'rm -rf -- "$ck"' EXIT
nvidia-smi > "$root/nvidia-smi-frozen-$SLURM_JOB_ID.txt"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
cd "$root/source"
source scripts/wandb_env.sh
finish() {  # log what exists to W&B, then leave with the given status
    "$py" scripts/p4_log_frozen.py "$root" ${wandb_args[@]+"${wandb_args[@]}"} || echo "W&B: frozen summary not logged"
    exit "$1"
}
gate() {  # run a p4_compare rule: 0 continues, 3 is the rule saying stop, anything else is a failure
    local name=$1 status; shift
    set +e
    "$py" scripts/p4_compare.py "$@" | tee "$root/$name.txt"
    status=${PIPESTATUS[0]}
    set -e
    if [ "$status" -eq 3 ]; then echo "P4_STOP_${name^^}"; finish 3; fi
    if [ "$status" -ne 0 ]; then echo "p4_compare $name failed with status $status" >&2; exit "$status"; fi
}

# Checkpoints: 'running' DUST for each seed, saved after the listed updates.
checkpoint() {
    local seed=$1; shift
    local resume=()
    for updates in "$@"; do  # --checkpoint-interval 61: state.pt is written at the run's last update only
        "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" --data-dir "$repo/data" \
            --fast --reward-baseline running --checkpoint-interval 61 --steps "$updates" \
            ${resume[@]+"${resume[@]}"} --output "$ck/seed$seed" >> "$root/checkpoints-seed$seed.log" 2>&1
        "$py" -c 'import sys, torch; s = torch.load(sys.argv[1], map_location="cpu", weights_only=False); assert s["step"] == int(sys.argv[3]), s["step"]; torch.save(s["model"], sys.argv[2])' \
            "$ck/seed$seed/state.pt" "$ck/s$seed-u$updates.pt" "$updates"
        resume=(--resume)
        echo "checkpoint s$seed-u$updates ready"
    done
    rm -rf -- "$ck/seed$seed"
}
needed=0; for file in tape-dev.pt stage0-score.json heldout-score.json; do [ -f "$root/$file" ] || needed=1; done
if [ "$needed" = 0 ]; then checkpoint() { :; }; fi  # every step that reads a checkpoint is already done
checkpoint 42 20 40 61
checkpoint 43 10 30 61
checkpoint 44 10 30 61

tool=(new_implementation/reward_tape.py)
common=(--fast --data-dir "$repo/data" --tokens 1M --population 256)
dev=(init "s42-u20=$ck/s42-u20.pt" "s42-u40=$ck/s42-u40.pt" "s42-u61=$ck/s42-u61.pt")
held=()
for seed in 43 44; do for updates in 10 30 61; do held+=("s$seed-u$updates=$ck/s$seed-u$updates.pt"); done; done

# Stage 0 and 1: tape the development split, fit both priors.
[ -f "$root/tape-dev.pt" ] || "$py" -u "${tool[@]}" tape "${common[@]}" --seed 42 --checkpoints "${dev[@]}" \
    --rows 0 8 16 --draws 64 --output "$root/tape-dev.pt" 2>&1 | tee "$root/tape-dev.log"
for features in constant token; do
    name=${features/constant/const}
    [ -f "$root/prior-$name.json" ] || "$py" "${tool[@]}" fit --tape "$root/tape-dev.pt" --features "$features" \
        --output "$root/prior-$name.json" --report "$root/fit-$name.json" | tee "$root/fit-$name.log"
done
sha256sum "$root"/prior-*.json > "$root/prior-sha256.txt"

# Stage 0 gate: the ceiling, at seed 42's last checkpoint, against the two existing rules.
[ -f "$root/stage0-score.json" ] || "$py" -u "${tool[@]}" score "${common[@]}" --seed 42 \
    --checkpoints "s42-u61=$ck/s42-u61.pt" --rows 0 8 16 --seeds 0 1 2 3 4 --arms clean running oracle \
    --tape "$root/tape-dev.pt" --output "$root/stage0-score.json" 2>&1 | tee "$root/stage0-score.log"
gate stage0 headroom "$root/stage0-score.json" --json "$root/stage0.json"

# Stage 2: every arm on the held-out checkpoints, batches and seeds.
[ -f "$root/heldout-score.json" ] || "$py" -u "${tool[@]}" score "${common[@]}" --seed 43 \
    --checkpoints "${held[@]}" --rows 80 88 96 --seeds 1000 1001 1002 1003 1004 \
    --arms clean running "const=$root/prior-const.json" "token=$root/prior-token.json" \
    --output "$root/heldout-score.json" 2>&1 | tee "$root/heldout-score.log"
gate heldout heldout "$root/heldout-score.json" --arms-file "$root/arms.txt" --json "$root/heldout.json"
echo "FROZEN_OK: training arms $(cat "$root/arms.txt")"
finish 0
