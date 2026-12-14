#!/bin/bash
#SBATCH --job-name=fast-profile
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
# Profile one DUST estimate per configuration on one L40S (Lecture 3: benchmark to report, profile to
# find where the time goes). Every saved kernel table and trace in results/ is of the eager path; since
# --fast halved the step, the bottleneck has to be found again. Each case runs profile_step.py: three
# estimates discarded (the fast path compiles in the first), one profiled with Kineto.
#
#   eager          stock DUST, eager kernels: ties this job to the archived eager profiles
#   mean           stock DUST, --fast: the fast baseline
#   running        + --reward-baseline running (the training control)
#   running-site   + --site-resume (F2)
#   chubs          c-hubs, --fast
#   cprime         c-hubs + --multiplex-shared0 (C1) + --site-resume
#
# Per case, in ROOT/<case>/cached-suffix: table_cuda.txt, table_cpu.txt, summary.json, trace.json.gz.
# Then a short --fast training run with TORCH_LOGS=recompiles,graph_breaks (Lecture 4: guards and
# recompiles) writes ROOT/compile.log; a compiled graph should be built once per shape and then reused.
#
# Usage: sbatch scripts/fast_profile.sbatch REPO ROOT   (CASES="mean running" runs a subset)
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$repo/.venv/baseline-cu128/bin/python"
mkdir -p "$root"
nvidia-smi > "$root/nvidia-smi-$SLURM_JOB_ID.txt"
"$py" -c 'import torch; n = torch.cuda.get_device_name(0); assert "L40S" in n, n; print(n, torch.__version__)'
cd "$root/source"
cases=" ${CASES:-eager mean running running-site chubs cprime} "
coded=(--variant multiplex --multiplex-hubs)
profile() {
    local name=$1; shift
    [[ $cases == *" $name "* ]] || return 0
    [ -f "$root/$name/profile.json" ] && return 0
    rm -rf "$root/$name"
    "$py" -u new_implementation/profile_step.py --device cuda --tokens 1M --population 256 \
        --data-dir "$repo/data" --warmup 3 --active 1 --row-limit 60 "$@" --output "$root/$name" 2>&1 \
        | tee "$root/$name.log"
    gzip -n "$root/$name/cached-suffix/trace.json"
}
profile eager
profile mean --fast
profile running --fast --reward-baseline running
profile running-site --fast --reward-baseline running --site-resume
profile chubs --fast "${coded[@]}"
profile cprime --fast "${coded[@]}" --multiplex-shared0 --site-resume

if [ ! -f "$root/compile.log" ]; then
    scratch="${TMPDIR:-/tmp}/fast-profile-$SLURM_JOB_ID"; trap 'rm -rf -- "$scratch"' EXIT
    TORCH_LOGS=recompiles,graph_breaks "$py" -u dust.py --device cuda --tokens 1M --population 256 --seed 42 \
        --data-dir "$repo/data" --fast --reward-baseline running --site-resume --steps 8 \
        --output "$scratch/run" > "$root/compile.stdout" 2> "$root/compile.partial"
    mv "$root/compile.partial" "$root/compile.log"
fi
echo "compile.log: $(grep -c -i recompil "$root/compile.log" || true) recompile lines," \
     "$(grep -c -i 'graph break' "$root/compile.log" || true) graph-break lines"
echo PROFILE_OK
