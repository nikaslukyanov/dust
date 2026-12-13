#!/bin/bash
# Submit results/bc-gpu/PROTOCOL.md from an Insomnia login node: freeze the source, then the CPU gate,
# the systems job (16 updates per arm, the first time the new paths run on a GPU) and the three training
# seeds. Each job waits on the one before it (afterok) and is cancelled if that one fails.
#
#   bash scripts/bc_launch.sh [ROOT]        (run from a clean checkout of the branch; REPO is its root)
#
# The frozen source leaves out results/ (700 MB of archives that no job reads).
#
# ROOT defaults to REPO/runs/bc-gpu-<short commit>. REPO must hold .venv/baseline-cu128 and data/.
# STAGES="preflight systems" submits a subset; a stage waits only on stages submitted in the same call.
set -eo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo 'Commit or stash changes first' >&2; exit 1; fi
commit=$(git rev-parse HEAD)
root=${1:-$repo/runs/bc-gpu-$(git rev-parse --short HEAD)}
for needed in "$repo/.venv/baseline-cu128/bin/python" "$repo/data/train_1M.pt"; do
    [ -e "$needed" ] || { echo "Missing $needed" >&2; exit 1; }
done
mkdir -p "$root/source" "$root/logs"
if [ ! -f "$root/commit.txt" ]; then
    git archive "$commit" -- . ':(exclude)results' | tar -x -C "$root/source"
    echo "$commit" > "$root/commit.txt"
elif [ "$(cat "$root/commit.txt")" != "$commit" ]; then
    echo "$root was frozen at another commit" >&2; exit 1
fi
git show "$commit:results/bc-gpu/PROTOCOL.md" > "$root/PROTOCOL.md"
stages=" ${STAGES:-preflight systems training} "
submit() { sbatch --parsable --kill-on-invalid-dep=yes --chdir "$root" --output "$root/logs/%x-%j.log" "$@"; }
after=()
if [[ $stages == *" preflight "* ]]; then
    gate=$(submit "$root/source/scripts/bc_preflight.sbatch" "$repo" "$root")
    echo "preflight $gate" | tee -a "$root/jobs.txt"
    after=(--dependency "afterok:$gate")
fi
if [[ $stages == *" systems "* ]]; then
    job=$(submit "${after[@]}" "$root/source/scripts/bc_systems.sbatch" "$repo" "$root" 42)
    echo "systems $job" | tee -a "$root/jobs.txt"
    after=(--dependency "afterok:$job")
fi
if [[ $stages == *" training "* ]]; then
    for seed in 42 43 44; do
        job=$(submit "${after[@]}" "$root/source/scripts/bc_training.sbatch" "$repo" "$root" "$seed")
        echo "seed$seed $job" | tee -a "$root/jobs.txt"
    done
fi
echo "Results: $root   (summary: python scripts/bc_compare.py $root)"
