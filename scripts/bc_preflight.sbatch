#!/bin/bash
#SBATCH --job-name=bc-preflight
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
# Stage 0 of results/bc-gpu/PROTOCOL.md, the CPU gate: the tests of site resume (F2), block-0 pass sharing
# (C1), reward baselines, training and checkpoints, then toy checkpoint/resume equality for the two new
# training configurations. The GPU jobs are submitted with --dependency=afterok on this job.
# Usage: sbatch scripts/bc_preflight.sbatch REPO ROOT   (ROOT/source is the frozen git archive)
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py="$repo/.venv/baseline-cu128/bin/python"
cd "$root/source"
t=$(mktemp -d); trap 'rm -rf -- "$t"' EXIT
"$py" -m pytest -q -p no:cacheprovider --basetemp "$t/pytest" new_implementation/test_gpu_aware.py \
    new_implementation/test_reward_baseline.py new_implementation/test_training.py \
    new_implementation/test_checkpoint.py scripts/test_bc_compare.py
coded=(--multiplex hadamard --multiplex-hubs --multiplex-match-lr --direct-multiple 8)
declare -A arms=(
    [running-site]="--reward-baseline running --site-resume"
    [cprime]="${coded[*]} --multiplex-shared0 --site-resume"
)
for arm in running-site cprime; do
    # shellcheck disable=SC2206
    flags=(${arms[$arm]})
    common=(--toy --toy-scale 4 --device cpu --checkpoint-interval 5 "${flags[@]}")
    "$py" dust.py "${common[@]}" --steps 20 --output "$t/$arm-straight" > /dev/null
    "$py" dust.py "${common[@]}" --steps 10 --output "$t/$arm-resumed" > /dev/null
    "$py" dust.py "${common[@]}" --steps 20 --resume --output "$t/$arm-resumed" > /dev/null
done
"$py" - "$t" <<'PY'
import sys
from pathlib import Path
import torch
for arm in ('running-site', 'cprime'):
    a, b = [torch.load(Path(sys.argv[1]) / f'{arm}-{k}' / 'state.pt', map_location='cpu', weights_only=False)
            for k in ('straight', 'resumed')]
    assert a['step'] == b['step'] == 20
    assert a['model'].keys() == b['model'].keys()
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
    assert torch.equal(a['generator'], b['generator'])
    print(arm, 'resume matches uninterrupted run bit for bit')
PY
echo PREFLIGHT_OK
