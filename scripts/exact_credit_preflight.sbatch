#!/bin/bash
#SBATCH --job-name=exact-credit-preflight
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
# CPU gate of results/exact-credit/PROTOCOL.md. The GPU jobs run only after this one succeeds.
# 1. The exact-credit, stream-structure, attention-credit, fast-path, training and checkpoint tests.
# 2. Every arm's command line runs on the toy model (without --direct-scale, which the toy lacks).
# 3. The stream-structure diagnostic runs on the toy model.
# Usage: sbatch scripts/exact_credit_preflight.sbatch REPO ROOT
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py="$repo/.venv/baseline-cu128/bin/python"
t=$(mktemp -d); trap 'rm -rf -- "$t"' EXIT
cd "$root/source"
source scripts/exact_credit_arms.sh
"$py" -m pytest -q -p no:cacheprovider --basetemp "$t/pytest" new_implementation/test_exact_credit.py \
    new_implementation/test_stream_structure.py new_implementation/test_attention_credit.py \
    new_implementation/test_fast.py new_implementation/test_gpu_aware.py new_implementation/test_training.py \
    new_implementation/test_checkpoint.py new_implementation/test_batch_size.py scripts/test_exact_credit_compare.py

arms=("${training_arms[@]}" pool all-pool all-pool-b4 all-pool-b2 all-pool-b1 all-pool-b4-lr15 head-b4 frozen-b4 oracle-all)
for group in "${oracle_groups[@]}"; do arms+=("oracle-$group" "freeze-$group"); done
for arm in "${arms[@]}"; do
    read -r -a flags <<< "$(flags_of "$arm" | sed 's/--direct-scale 2//; s/--lr-scale 1.5//')"
    "$py" dust.py --toy --device cpu --steps 3 --probe-interval 2 "${shared[@]}" "${flags[@]}" --output "$t/run" > /dev/null
    rm -rf -- "$t/run"
    echo "toy run ok: $arm (${flags[*]})"
done
"$py" new_implementation/stream_structure.py --toy --device cpu --output "$t/structure" > /dev/null
echo "toy structure diagnostic ok"
echo PREFLIGHT_OK
