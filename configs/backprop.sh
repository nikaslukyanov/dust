#!/usr/bin/env bash
# Backpropagation SGD baseline: same model, data, batch and tokens.
# Usage: SEED=42 TOKENS=1M bash configs/backprop.sh   (run from the repository root)
set -euo pipefail
python baselines/backprop.py --tokens "${TOKENS:-1M}" --seed "${SEED:-42}" \
    --output "runs/backprop-${TOKENS:-1M}-seed${SEED:-42}" "$@"
