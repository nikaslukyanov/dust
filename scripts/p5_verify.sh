#!/usr/bin/env bash
# P5 verification: does moving draws from block 0's MLP hidden layer to the token embedding (equal
# FLOPs) lower test loss over full 1M-token training? Instructions: P5_VERIFY.md.
#
#   scripts/p5_verify.sh                 # seeds 42 43 44 45 46 on GPU 0
#   GPUS="0 1 2 3" scripts/p5_verify.sh  # seeds spread over 4 GPUs (a seed's 3 arms share one GPU)
#   scripts/p5_verify.sh 43 44           # only these seeds
#
# Env: PY (python with torch 2.10 + CUDA, default python3), GPUS (default "0"), OUT (default
# runs/p5-verify), P5_TRAIN_ONLY=1 (skip tests, summary and copy; scripts/modal_p5_verify.py uses it),
# P5_COMMIT (recorded when there is no git checkout). Safe to rerun: finished arms are skipped and
# interrupted ones resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OUT=${OUT:-runs/p5-verify}
read -ra gpus <<< "${GPUS:-0}"
seeds=("$@")
[ ${#seeds[@]} -gt 0 ] || seeds=(42 43 44 45 46)
mkdir -p "$OUT"

echo "== 1/4 data: must match the team's FineWeb files (prepare_data.py --tokens 1M)"
"$PY" - <<'EOF'
import hashlib, pathlib, sys
want = {'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d',
        'val.pt': '8d123afe426b7789a47e7959a17f912ee58436941fa02e32bf4662373cf1e52c',
        'test.pt': 'cf7185682b3cae85d35024890f94fe6dd8192cad9122815a43fcccb6e61b9483'}
bad = [n for n, h in want.items()
       if not (pathlib.Path('data') / n).is_file()
       or hashlib.sha256((pathlib.Path('data') / n).read_bytes()).hexdigest() != h]
if bad:
    sys.exit(f'data mismatch or missing: {bad}. Run: python prepare_data.py --tokens 1M')
print('data OK')
EOF

echo "== 2/4 environment"
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || echo "${P5_COMMIT:-unknown}" > "$OUT/commit.txt"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true
"$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])' | tee "$OUT/env.txt"

echo "== 3/4 CPU tests (P5 recipe arithmetic, --draws, summary)"
if [ "${P5_TRAIN_ONLY:-0}" = 1 ]; then
    echo "skipped (P5_TRAIN_ONLY)"
elif "$PY" -c 'import pytest' 2>/dev/null; then
    "$PY" -m pytest -q new_implementation/test_marginal_allocation.py new_implementation/test_p5_summary.py \
        2>&1 | tee "$OUT/tests.txt" | tail -2
else
    echo "pytest not installed: skipping (pip install pytest to run them)"
fi

echo "== 4/4 training: ${#seeds[@]} seeds x 3 arms on GPUs ${gpus[*]}"
arm() {  # arm SEED GPU NAME [dust.py args...]
    local seed=$1 gpu=$2 name=$3; shift 3
    local dir="$OUT/seed$seed"
    if [ -e "$dir/$name/result.json" ]; then echo "seed $seed $name: done"; return 0; fi
    local resume=()
    if ls "$dir/$name"/state*.pt >/dev/null 2>&1; then resume=(--resume); fi
    mkdir -p "$dir"
    echo "seed $seed $name: start on GPU $gpu ($(date +%H:%M))"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -u dust.py --device cuda --tokens 1M --population 256 --seed "$seed" \
        --fast --probe-interval 10 --checkpoint-interval 10 "$@" ${resume[@]+"${resume[@]}"} \
        --output "$dir/$name" >> "$dir/$name.log" 2>&1
    echo "seed $seed $name: finished ($(date +%H:%M))"
}
worker() {  # worker GPU SEED...
    local gpu=$1; shift
    for seed in "$@"; do
        arm "$seed" "$gpu" base
        arm "$seed" "$gpu" shift10 --draws embedding=20 hidden.0=28
        arm "$seed" "$gpu" shift20 --draws embedding=30 hidden.0=18
    done
}
pids=()
for k in "${!gpus[@]}"; do
    mine=()
    for i in "${!seeds[@]}"; do
        if [ $((i % ${#gpus[@]})) -eq "$k" ]; then mine+=("${seeds[$i]}"); fi
    done
    if [ ${#mine[@]} -gt 0 ]; then worker "${gpus[$k]}" "${mine[@]}" & pids+=($!); fi
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ $failed -eq 0 ] || echo "WARNING: a run failed; see $OUT/seed*/*.log (rerun this script to resume)"
if [ "${P5_TRAIN_ONLY:-0}" = 1 ]; then exit $failed; fi

echo "== summary"
"$PY" new_implementation/p5_summary.py "$OUT" | tee "$OUT/summary.txt"

# Copy the small files (no checkpoints, no W&B folders) into the repo so they can be pushed.
dest=results/p5-verify
(cd "$OUT" && find . -type f ! -name '*.pt' ! -path '*/wandb/*') | while read -r f; do
    mkdir -p "$dest/$(dirname "$f")"
    cp "$OUT/$f" "$dest/$f"
done
echo "results copied to $dest: commit and push them (see P5_VERIFY.md)"
exit $failed
