#!/usr/bin/env bash
# P2 frozen check on any machine with an NVIDIA GPU. Instructions: P2_FROZEN_VERIFY.md.
# Protocol (written before any result): results/p2-frozen-extra/PROTOCOL.md.
#
#   PY=python scripts/p2_frozen_verify.sh                   # all four jobs, one after another, GPU 0
#   GPUS="0 1 2 3" PY=python scripts/p2_frozen_verify.sh    # the four jobs in parallel on 4 GPUs
#
# Safe to rerun: finished arms are skipped. Nothing is uploaded anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OUT=${OUT:-runs/p2-frozen-extra}
read -ra gpus <<< "${GPUS:-0}"
mkdir -p "$OUT/checkpoints"
RELEASES=https://github.com/nikaslukyanov/dust/releases/download

echo "== 1/4 data: must match the team's FineWeb files (python prepare_data.py --tokens 1M)"
"$PY" - <<'EOF'
import hashlib, pathlib, sys
want = {'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d',
        'val.pt': '8d123afe426b7789a47e7959a17f912ee58436941fa02e32bf4662373cf1e52c'}
bad = [n for n, h in want.items() if not (pathlib.Path('data') / n).is_file()
       or hashlib.sha256((pathlib.Path('data') / n).read_bytes()).hexdigest() != h]
if bad:
    sys.exit(f'data mismatch or missing: {bad}. Run: python prepare_data.py --tokens 1M')
print('data OK')
EOF

echo "== 2/4 checkpoints (downloaded once, checked against the protocol's SHA-256)"
fetch() {  # fetch URL FILE SHA256
    if [ ! -f "$2" ]; then curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; fi
    "$PY" -c 'import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); sys.exit(0 if h==sys.argv[2] else f"{sys.argv[1]}: sha256 {h}, expected {sys.argv[2]}")' "$2" "$3"
    echo "$(basename "$2") OK"
}
fetch "$RELEASES/checkpoint-backprop-10m-seed43/backprop-seed43-10m-best.pt" "$OUT/checkpoints/10m.pt" \
    feef79e687079a00a8c78694523bc0ef8c0b136b3fe49c332fc8f449f12a5f63
fetch "$RELEASES/checkpoint-dust-1m-seed42/dust-1m-seed42-fixed-best.pt" "$OUT/checkpoints/fixed.pt" \
    18fe7bb4d998cc352c44cd510c77d1dc9f41b2f23e0536ec7f9e87121dd3e6e6

echo "== 3/4 held-out batches and environment"
"$PY" - "$OUT/data" <<'EOF'
# Data directories whose train_1M.pt starts at val.pt rows 0, 8 and 16 (as on the cluster).
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '.')
import torch
from dust import load_sequences
source, output = Path('data'), Path(sys.argv[1])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
expected = {'val0': '707a691aa62bd861948f00bfad99d0839afd525ec716938d2235a18110ab01f8',
            'val8': '809c39524d8ef22e5611016584a59b20fddc7c947ae566ffb97a0cbb246e5aec',
            'val16': 'd15f8f07fef5c9795a67437d532255694d9c861fd67c1538ddebeaf8c3887622'}
manifest = json.loads((source / 'manifest.json').read_text())
rows = load_sequences(source / 'val.pt', 544)
count = manifest['files']['train_1M.pt']['sequences']
for first in (0, 8, 16):
    folder = output / f'val{first}'
    if not (folder / 'train_1M.pt').is_file():
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(rows[first:first + count].clone(), folder / 'train_1M.pt')
        derived = dict(manifest, files={'train_1M.pt': dict(manifest['files']['train_1M.pt'],
                                                           sha256=sha(folder / 'train_1M.pt'))},
                       derived_from=dict(file='val.pt', first_row=first, sha256=manifest['files']['val.pt']['sha256']))
        (folder / 'manifest.json').write_text(json.dumps(derived, indent=2) + '\n')
    got = sha(folder / 'train_1M.pt')
    print(folder.name, 'OK' if got == expected[folder.name] else f'differs from the cluster copy ({got})')
EOF
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || echo unknown > "$OUT/commit.txt"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true
"$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])' | tee "$OUT/env.txt"

echo "== 4/4 diagnostics on GPUs ${gpus[*]}"
job() {  # job GPU CHECKPOINT(init|fixed|10m) BATCH(train|val) POPULATION...
    local gpu=$1 name=$2 kind=$3; shift 3
    local model batches
    case "$name" in
        init) model=(--seed 42) ;;
        fixed) model=(--seed 42 --checkpoint "$OUT/checkpoints/fixed.pt") ;;
        10m) model=(--seed 43 --recipe-tokens 10M --checkpoint "$OUT/checkpoints/10m.pt") ;;
    esac
    if [ "$kind" = train ]; then batches=(train); else batches=(val0 val8 val16); fi
    for batch in "${batches[@]}"; do
        local data=data
        [ "$batch" = train ] || data="$OUT/data/$batch"
        for arm in mean running clean; do
            local out="$OUT/${name}_$batch-$arm/diagnostics"
            if [ -f "$out/result.json" ] && ! grep -q '"status": "failed"' "$out/result.json"; then
                echo "${name}_$batch-$arm: done"; continue
            fi
            rm -rf "$out"; mkdir -p "$(dirname "$out")"
            echo "${name}_$batch-$arm: start on GPU $gpu ($(date +%H:%M))"
            CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/gpu_diagnostics.py quality --output "$out" "${model[@]}" \
                --data-dir "$data" --populations "$@" --seeds 0 1 2 3 4 --reference-chunk 1 --warmup 1 \
                --reward-baseline "$arm" >> "$OUT/job-$name-$kind.log" 2>&1
            echo "${name}_$batch-$arm: finished ($(date +%H:%M))"
        done
    done
}
jobs_list=("10m val 256 1024" "10m train 256 1024 4096" "fixed val 256 1024" "init val 256 1024")
worker() {  # worker GPU INDEX...
    local gpu=$1; shift
    for i in "$@"; do read -ra spec <<< "${jobs_list[$i]}"; job "$gpu" "${spec[@]}"; done
}
pids=()
for k in "${!gpus[@]}"; do
    mine=()
    for i in "${!jobs_list[@]}"; do
        if [ $((i % ${#gpus[@]})) -eq "$k" ]; then mine+=("$i"); fi
    done
    if [ ${#mine[@]} -gt 0 ]; then worker "${gpus[$k]}" "${mine[@]}" & pids+=($!); fi
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done

# Copy the small files (no checkpoints or data) into the repo so they can be pushed.
dest=results/p2-frozen-extra
(cd "$OUT" && find . -type f ! -name '*.pt' ! -path './data/*' ! -path './checkpoints/*') | while read -r f; do
    mkdir -p "$dest/$(dirname "$f")"
    cp "$OUT/$f" "$dest/$f"
done
grep -l '"status": "failed"' "$dest"/*/diagnostics/result.json 2>/dev/null && failed=1
[ $failed -eq 0 ] && echo "ALL DONE. Results copied to $dest: commit and push them (see P2_FROZEN_VERIFY.md)" \
    || echo "WARNING: something failed; see $dest/job-*.log. Rerun this script to retry, or push the logs."
exit $failed
