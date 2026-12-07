#!/bin/bash
# Delete checkpoints only in finished runs (a result.json beside them); unfinished runs keep theirs for --resume.
cd "$1"
for d in runs/fastgrid-any-seed*/* runs/chubs-*/*; do
    [ -f "$d/result.json" ] || continue
    rm -f "$d"/state*.pt "$d"/best.pt && echo "cleaned $d"
done
du -sh runs
