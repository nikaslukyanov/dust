#!/bin/bash
#SBATCH --job-name=p2-preflight
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# CPU gate: reward-baseline and training tests, leave-one-out identity, toy checkpoint/resume equality.
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py="$repo/.venv/baseline-cu128/bin/python"
cd "$root/source"
"$py" -m pytest -q -p no:cacheprovider new_implementation/test_reward_baseline.py \
    new_implementation/test_training.py new_implementation/test_checkpoint.py
t=$(mktemp -d); trap 'rm -rf -- "$t"' EXIT
for arm in running clean; do
    common=(--toy --toy-scale 2 --device cpu --checkpoint-interval 5 --reward-baseline "$arm")
    "$py" dust.py "${common[@]}" --steps 20 --output "$t/$arm-straight" > /dev/null
    "$py" dust.py "${common[@]}" --steps 10 --output "$t/$arm-resumed" > /dev/null
    "$py" dust.py "${common[@]}" --steps 20 --resume --output "$t/$arm-resumed" > /dev/null
done
"$py" - "$t" <<'PY'
import sys
from pathlib import Path
import torch
for arm in ('running', 'clean'):
    a, b = [torch.load(Path(sys.argv[1]) / f'{arm}-{k}' / 'state.pt', map_location='cpu', weights_only=False)
            for k in ('straight', 'resumed')]
    assert a['step'] == b['step'] == 20
    assert a['model'].keys() == b['model'].keys()
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
    assert torch.equal(a['generator'], b['generator'])
    print(arm, 'resume matches uninterrupted run bit for bit')
r = torch.randn(8, 4, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
for n in (2, 8):
    x = r[:n]
    loo = x - (x.sum(0) - x) / (n - 1)
    assert torch.allclose(loo, n / (n - 1) * (x - x.mean(0)))
print('leave-one-out equals n/(n-1) times chunk centering')
PY
echo PREFLIGHT_OK
