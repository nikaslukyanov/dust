#!/bin/bash
set -euo pipefail
shared=$1
checkout=$2
commit=$3
git -C "$shared" fetch origin patrick-ten-million-quality
git -C "$shared" worktree add --detach "$checkout" "$commit"
mkdir "$checkout/data" "$checkout/.venv"
for name in train_1M.pt val.pt test.pt manifest.json; do
    ln -s "$shared/data/$name" "$checkout/data/$name"
done
ln -s "$shared/.venv/baseline-cu128" "$checkout/.venv/baseline-cu128"
git -C "$checkout" status --porcelain
git -C "$checkout" rev-parse HEAD
git -C "$checkout" archive HEAD | sha256sum
