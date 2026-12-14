#!/bin/bash
#SBATCH --job-name=p4-preflight
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
# CPU gate of results/p4-learned-baseline/PROTOCOL.md: the tests of the learned baseline prior, P2's
# baselines, training and checkpoints, then the tape -> fit -> train pipeline on the toy model with a
# bit-for-bit resume check. The GPU jobs are submitted with --dependency=afterok on this job.
# Usage: sbatch scripts/p4_preflight.sbatch REPO ROOT   (ROOT/source is the frozen git archive)
set -eo pipefail
repo=$1; root=$2
[[ $(type -t module) == function ]] || source /etc/profile.d/modules.sh
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py="$repo/.venv/baseline-cu128/bin/python"
cd "$root/source"
t=$(mktemp -d); trap 'rm -rf -- "$t"' EXIT
"$py" -m pytest -q -p no:cacheprovider --basetemp "$t/pytest" new_implementation/test_learned_baseline.py \
    new_implementation/test_reward_baseline.py new_implementation/test_training.py \
    new_implementation/test_checkpoint.py scripts/test_p4_compare.py
"$py" new_implementation/reward_tape.py tape --toy --device cpu --checkpoints init --rows 0 8 --draws 16 \
    --output "$t/tape.pt"
for features in constant token; do
    "$py" new_implementation/reward_tape.py fit --tape "$t/tape.pt" --features "$features" \
        --output "$t/$features.json" > /dev/null
    common=(--toy --toy-scale 2 --device cpu --checkpoint-interval 5 --reward-baseline prior
            --baseline-model "$t/$features.json")
    "$py" dust.py "${common[@]}" --steps 20 --output "$t/$features-straight" > /dev/null
    "$py" dust.py "${common[@]}" --steps 10 --output "$t/$features-resumed" > /dev/null
    "$py" dust.py "${common[@]}" --steps 20 --resume --output "$t/$features-resumed" > /dev/null
done
"$py" - "$t" <<'PY'
import sys
from pathlib import Path
import torch
for arm in ('constant', 'token'):
    a, b = [torch.load(Path(sys.argv[1]) / f'{arm}-{k}' / 'state.pt', map_location='cpu', weights_only=False)
            for k in ('straight', 'resumed')]
    assert a['step'] == b['step'] == 20
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
    assert torch.equal(a['generator'], b['generator'])
    print(arm, 'prior: resume matches uninterrupted run bit for bit')
PY
echo PREFLIGHT_OK
