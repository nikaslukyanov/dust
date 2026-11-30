# B optimizer and C retune checkpoint audit

The native CPU audits passed all 34 cases. The archive contains both receipts and a portable
verifier that recomputes the selections from the saved metrics.
[Verified native tuning results](native/README.md)

Run the audit after both seeds finish and the campaign has written `summary.json` and
`selection.json`. It accepts 16 B optimizer cases from `d67a1a2` and 18 C retune cases
from `3f451c3`. Each case ran 16 updates on one L40S.

Run these commands from the repository root on a CPU compute node.
Set `campaigns` to the directory that contains both campaign directories and their
source checkouts. Set `receipts` to a writable directory outside those campaigns.

```bash
campaigns=/path/to/campaigns
receipts=/path/to/audit-receipts
audit="$PWD/results/tuning-verification/audit.py"
b_repo="$campaigns/b-optimizer-source-d67a1a2"
c_repo="$campaigns/c-retune-source-3f451c3"

module load anaconda/2023.09
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

"$b_repo/.venv/baseline-cu128/bin/python" -B "$audit" \
    "$campaigns/b-optimizer-d67a1a2-20261129" "$b_repo/data" "$receipts/b-optimizer.json"
"$c_repo/.venv/baseline-cu128/bin/python" -B "$audit" \
    "$campaigns/c-retune-3f451c3-20261130" "$c_repo/data" "$receipts/c-retune.json"
```

Each process loads one frozen trainer from the campaign's `source` directory.
The trainers share Python module names. PyTorch maps the saved tensors to CPU,
where the audit checks their native BF16 layout, optimizer state, and saved RNG bytes.

The audit checks the source, training and validation data, seed order, metrics,
checkpoint state, and completion hashes. It rebuilds the official summary and
selection in memory and compares them with the saved files. A successful audit
writes a separate receipt with the checked hashes and per-case details. The
audit leaves campaign files unchanged.

The CPU audit uses recorded validation losses. It does not restore CUDA
generators, replay GPU gradients, or rerun loss evaluations.
