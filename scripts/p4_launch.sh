#!/bin/bash
# Submit results/p4-learned-baseline/PROTOCOL.md from an Insomnia login node: freeze the source, then
# the CPU gate, the frozen job (checkpoints, tape, fit, headroom gate, held-out gate) and the five
# training seeds. Each job waits on the one before it (afterok) and is cancelled if that one fails or a
# gate says stop.
#
#   bash scripts/p4_launch.sh [ROOT]        (run inside a clone; P4_REF names the commit, default HEAD)
#
# P4_ENV is the checkout that holds .venv/baseline-cu128 and data/ (default: this one). ROOT defaults to
# P4_ENV/runs/p4-<short commit>. STAGES="preflight frozen" submits a subset. The frozen source leaves
# out results/ (700 MB of archives that no job reads).
set -eo pipefail
source_repo=$(git rev-parse --show-toplevel)
cd "$source_repo"
repo=${P4_ENV:-$source_repo}
if [ -z "${P4_REF:-}" ] && [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo 'Commit or stash changes first' >&2; exit 1
fi
commit=$(git rev-parse "${P4_REF:-HEAD}^{commit}")
root=${1:-$repo/runs/p4-$(git rev-parse --short "$commit")}
for needed in "$repo/.venv/baseline-cu128/bin/python" "$repo/data/train_1M.pt" "$repo/data/val.pt"; do
    [ -e "$needed" ] || { echo "Missing $needed" >&2; exit 1; }
done
mkdir -p "$root/source" "$root/logs"
if [ ! -f "$root/commit.txt" ]; then
    git archive "$commit" -- . ':(exclude)results' | tar -x -C "$root/source"
    echo "$commit" > "$root/commit.txt"
elif [ "$(cat "$root/commit.txt")" != "$commit" ]; then
    echo "$root was frozen at another commit" >&2; exit 1
fi
git show "$commit:results/p4-learned-baseline/PROTOCOL.md" > "$root/PROTOCOL.md"
stages=" ${STAGES:-preflight frozen training} "
submit() { sbatch --parsable --kill-on-invalid-dep=yes --chdir "$root" --output "$root/logs/%x-%j.log" "$@"; }
after=()
if [[ $stages == *" preflight "* ]]; then
    job=$(submit "$root/source/scripts/p4_preflight.sbatch" "$repo" "$root")
    echo "preflight $job" | tee -a "$root/jobs.txt"
    after=(--dependency "afterok:$job")
fi
if [[ $stages == *" frozen "* ]]; then
    job=$(submit "${after[@]}" "$root/source/scripts/p4_frozen.sbatch" "$repo" "$root")
    echo "frozen $job" | tee -a "$root/jobs.txt"
    after=(--dependency "afterok:$job")
fi
if [[ $stages == *" training "* ]]; then
    for seed in 42 43 44 45 46; do
        job=$(submit "${after[@]}" "$root/source/scripts/p4_training.sbatch" "$repo" "$root" "$seed")
        echo "seed$seed $job" | tee -a "$root/jobs.txt"
    done
fi
echo "Results: $root   (summary: python scripts/p4_compare.py training $root --arms \$(cat $root/arms.txt))"
