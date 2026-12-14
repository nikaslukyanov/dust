#!/bin/bash
#SBATCH --job-name=fast-stack-preflight
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
# CPU gate of results/fast-stack/PROTOCOL.md. The GPU jobs are submitted with afterok on this job.
# 1. The fast-path, site-resume, training and checkpoint tests from the newest source.
# 2. The three source trees differ only where the protocol says: model.py between base and relu2,
#    dust.py between relu2 and this commit, and no other file that a training run imports.
# 3. Every arm's command line runs on the toy model from its own tree.
# Usage: sbatch scripts/fast_stack_preflight.sbatch REPO ROOT
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py="$repo/.venv/baseline-cu128/bin/python"
t=$(mktemp -d); trap 'rm -rf -- "$t"' EXIT
cd "$root/source"
"$py" -m pytest -q -p no:cacheprovider --basetemp "$t/pytest" new_implementation/test_fast.py \
    new_implementation/test_gpu_aware.py new_implementation/test_training.py new_implementation/test_checkpoint.py \
    new_implementation/test_kernel_breakdown.py scripts/test_fast_stack_compare.py

imported() { (cd "$1" && sha256sum dust.py model.py new_implementation/*.py | grep -v '/test_' | sort -k2); }
changed() { diff <(imported "$root/$1") <(imported "$root/$2") | grep '^>' | awk '{print $3}' | sort | tr '\n' ' '; }
echo "base -> relu2 changes: $(changed source-base source-relu2)"
echo "relu2 -> this commit changes: $(changed source-relu2 source)"
[ "$(changed source-base source-relu2)" = "model.py " ]
[ "$(changed source-relu2 source)" = "dust.py " ]

for arm in "source --full-replay" "source-base --fast --reward-baseline running" \
           "source-relu2 --fast --reward-baseline running" "source --fast --reward-baseline running" \
           "source --fast --reward-baseline running --site-resume"; do
    read -r tree flags <<< "$arm"
    # shellcheck disable=SC2086
    (cd "$root/$tree" && "$py" dust.py --toy --device cpu --steps 3 --probe-interval 2 $flags --output "$t/run") > /dev/null
    rm -rf -- "$t/run"
    echo "toy run ok: $arm"
done
echo PREFLIGHT_OK
