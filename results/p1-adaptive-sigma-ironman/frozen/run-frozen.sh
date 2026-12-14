#!/usr/bin/env bash
set -u
P1_ROOT=/home/hy2774/hpml/dust
P1_RUN="$P1_ROOT/runs/p0-p1-ironman"
P1_SOURCE="$P1_RUN/release-0fbdb26/source"
date -u +%Y-%m-%dT%H:%M:%SZ > "$P1_RUN/setup/frozen-started.txt"
env -u CUBLAS_WORKSPACE_CONFIG \
  CUDA_VISIBLE_DEVICES=GPU-be4af521-9ead-98f3-b71c-82ce2ea6bf14 \
  OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 WANDB_MODE=disabled \
  timeout 10800 "$P1_ROOT/.venv/baseline-cu128/bin/python" -u \
  "$P1_SOURCE/scripts/sigma_experiment.py" all \
  --draft "$P1_SOURCE/tasks/p1-protocol-ironman.json" \
  --draft-sha256 09f6f93b182aa02cd2e469201e9101daac26cdddf9f92a0df5a655b086df740c \
  --data-dir "$P1_ROOT/data" \
  --calibration-checkpoint "$P1_RUN/checkpoints/backprop-seed42-1m-best.pt" \
  --evaluation-checkpoint "$P1_RUN/checkpoints/backprop-seed43-10m-best.pt" \
  --output "$P1_RUN/frozen-0fbdb26"
P1_EXIT=$?
printf '%s\n' "$P1_EXIT" > "$P1_RUN/setup/frozen.exit"
date -u +%Y-%m-%dT%H:%M:%SZ > "$P1_RUN/setup/frozen-finished.txt"
exit "$P1_EXIT"
