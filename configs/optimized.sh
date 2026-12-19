#!/usr/bin/env bash
# Optimized: fast path (fused kernels, bf16 squared ReLU, compiled head loop), running reward
# baseline (P2) and site resume. The `stack` arm of results/fast-stack.
# Usage: SEED=42 TOKENS=1M bash configs/optimized.sh   (run from the repository root)
set -euo pipefail
python dust.py --tokens "${TOKENS:-1M}" --population 256 --seed "${SEED:-42}" \
    --fast --reward-baseline running --site-resume \
    --output "runs/optimized-${TOKENS:-1M}-seed${SEED:-42}" "$@"
