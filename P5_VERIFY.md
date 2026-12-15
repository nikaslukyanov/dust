# P5 verification run (for a teammate's GPUs)

**The question.** Over a full 1M-token training run, does moving draws from block 0's MLP hidden
layer to the token embedding lower test loss? FLOPs stay identical: an embedding draw and a block-0
draw both rerun the whole network, so they cost the same.

| Arm | Token embedding draws | Block-0 MLP hidden draws | Everything else |
| --- | ---: | ---: | --- |
| base (paper recipe, 1M tokens, population 256) | 10 | 38 | unchanged |
| shift10 | 20 | 28 | unchanged |
| shift20 | 30 | 18 | unchanged |

**Evidence so far.**
- 10-update paired check on reserved validation rows: both shifts were better on 32/32 noise seeds
  ([results/p5-realloc](results/p5-realloc/README.md)).
- One full training seed (seed 42, L40S): test loss base 6.0600, shift10 6.0572, shift20 **6.0139**.

The seed-to-seed SD at this scale is about 0.014, so this run needs more seeds to count.

## What this runs

The script runs 5 seeds (42–46) × 3 arms = 15 training runs, each 61 updates with the same settings
as the seed-42 run (`--fast`, probe every 10 updates). A seed's three arms run on the same GPU, so
the step-time comparison is paired.

On one L40S, a seed takes about 20 minutes, so all 5 seeds take about 1 h 40 min. On 5 GPUs, it
takes about 20 minutes. Each run needs about 7 GiB of GPU memory.

Seed 42 is rerun on purpose: it checks that the new hardware reproduces the L40S numbers above. The
absolute loss can drift slightly across GPU types. The comparison is always within a seed, on the
same GPU.

**Pass rule** (fixed before the runs, in `new_implementation/p5_summary.py`). An arm is confirmed
only if all of these hold:
- At least 3 seeds finished.
- The mean paired test-loss change vs base is negative.
- Paired t ≤ −t95(n−1). That is −2.776 for 5 seeds.
- At most one seed is worse than base.

The summary refuses to run if any shifted run's FLOPs per update or update count differ from base.

## On Modal

No local GPU or environment is needed. The app builds the container itself: torch 2.10 cu128, the
1M FineWeb data downloaded once onto a Modal Volume, and the CPU tests. It then runs one L40S
container per seed in parallel (the same GPU type as our seed-42 run). This takes about 30 minutes
of wall time, plus the first image build and data download, and uses about 1.7 L40S-hours in total
(5 seeds × about 20 min).

```bash
git clone https://github.com/nikaslukyanov/dust.git && cd dust
git checkout srabon-p5-verify
pip install modal && modal setup                    # once
modal run scripts/modal_p5_verify.py                # seeds 42-46
```

It prints the summary and copies the small result files to `results/p5-verify/`. Then follow
"Send back" below. Rerunning the same command resumes from the Volume (`dust-p5-verify`). When
you're done, the Volume can be deleted with `modal volume delete dust-p5-verify`.

## Steps on your own machine (Linux, NVIDIA GPU with bf16)

```bash
git clone https://github.com/nikaslukyanov/dust.git && cd dust
git checkout srabon-p5-verify
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt pytest
python prepare_data.py --tokens 1M          # streams FineWeb; the script checks the file hashes
GPUS="0 1 2 3 4" PY=python scripts/p5_verify.sh   # or just: PY=python scripts/p5_verify.sh
```

The script does 4 things in order:
1. Checks the data hashes.
2. Records the commit, GPU, and torch version.
3. Runs the CPU tests.
4. Trains, then prints the summary.

It is safe to rerun: finished arms are skipped and interrupted ones resume. W&B is off; nothing is
uploaded anywhere.

## Send back

When it finishes, the script copies the small files (logs, configs, metrics, results; no
checkpoints) to `results/p5-verify/`. Push them to this branch:

```bash
git add results/p5-verify && git commit -m "P5 verify: results" && git push
```

If a run fails, push `results/p5-verify/` anyway (the logs explain it), or send the `runs/p5-verify/seed*/*.log` files.
