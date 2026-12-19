#!/usr/bin/env bash
# Public DUST code: every draw reruns the whole network (full replay). Baseline for the speedups.
# Usage: SEED=42 TOKENS=1M bash configs/upstream.sh   (run from the repository root)
set -euo pipefail
python dust.py --tokens "${TOKENS:-1M}" --population 256 --seed "${SEED:-42}" \
    --full-replay --output "runs/upstream-${TOKENS:-1M}-seed${SEED:-42}" "$@"
