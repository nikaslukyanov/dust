# P2 frozen check (for a friend's GPU)

**The question.** P2's running and clean reward baselines gave better gradients than stock DUST at
population 256. Does that hold on a model trained for 10M tokens, and on batches the model never
trained on? The full protocol, written before any result: `results/p2-frozen-extra/PROTOCOL.md`.

This is a frozen test: no training. It loads three models (untrained, a 1M-token DUST model and a
10M-token backprop model), estimates gradients with each reward baseline, and compares them with the
exact backprop gradient. This branch is the code at commit `eaa7954`, the version the protocol fixes,
plus this script.

## What you need

- Linux with an NVIDIA GPU that supports bf16 (an L40S is ideal, as on our cluster; an A100, H100,
  RTX 3090/4090 or A6000 also works). It needs at least 16 GB of GPU memory: earlier runs peaked at 13.4 GB.
- Python 3.11, about 2 GB of disk, and internet access for the downloads.
- Time: about 1 to 1.5 hours per job, 4 jobs. One GPU: about 4 to 6 hours. Four GPUs: about 1.5 hours.

## Steps

```bash
git clone https://github.com/nikaslukyanov/dust.git && cd dust
git checkout p2-frozen-verify
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python prepare_data.py --tokens 1M                  # streams FineWeb; the script checks the file hashes
PY=python scripts/p2_frozen_verify.sh               # one GPU
# or, with 4 GPUs: GPUS="0 1 2 3" PY=python scripts/p2_frozen_verify.sh
```

The script does 4 things in order:
1. Checks the data hashes.
2. Downloads the two model checkpoints from this repo's GitHub releases and checks their hashes.
3. Builds the three held-out batches and records the GPU and torch version.
4. Runs the 4 diagnostic jobs (12 configurations, 3 reward baselines each).

Run it inside `tmux` or `screen` so it survives a dropped connection. It is safe to rerun: finished
parts are skipped. W&B is off and nothing is uploaded anywhere.

## Send back

At the end it prints `ALL DONE` and copies the small result files (no models or data) to
`results/p2-frozen-extra/`. Push them to this branch:

```bash
git add results/p2-frozen-extra && git commit -m "P2 frozen check: results" && git push
```

That needs write access to the repo. Without it, zip `results/p2-frozen-extra` and send it back.
If something fails, push or send the folder anyway: the `job-*.log` files explain what happened.
