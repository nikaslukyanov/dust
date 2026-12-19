#!/usr/bin/env bash
# Variant A, the paper's method: cached suffix (a draw reruns only the blocks after it). The default.
# Usage: SEED=42 TOKENS=1M bash configs/cached_suffix_A.sh   (run from the repository root)
set -euo pipefail
python dust.py --tokens "${TOKENS:-1M}" --population 256 --seed "${SEED:-42}" \
    --output "runs/A-${TOKENS:-1M}-seed${SEED:-42}" "$@"
