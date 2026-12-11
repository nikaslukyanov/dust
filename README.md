# DUST

This is a minimal implementation of our research: <https://qlabs.sh/research/dust>

Train a transformer using forward evaluations and SGD, without backpropagation.
This minimal implementation preserves the paper's estimator and tuned defaults
while omitting execution optimizations used in the full experiments.

[`model.py`](model.py) contains the model, and [`dust.py`](dust.py) the algorithm and training loop. A simple
[backpropagation SGD baseline](baselines/backprop.py) uses the same model and data.

See the [Team 27 project report](tasks/REPORT.md) for experimental results and a CPU demo.

## Installation

Requires Linux, Python 3.10+, and an NVIDIA GPU with bfloat16 support.
The following installs PyTorch with CUDA 12.8; use a compatible NVIDIA driver.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## CPU tests

The [CPU workflow](.github/workflows/cpu-tests.yml) is configured for pushes and pull requests.
The workflow runs on Ubuntu. To run the same suite locally on Linux, use a Python 3.11 virtual
environment and a checkout with full Git history for the upstream equivalence tests. The W&B
integration test runs offline.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch
python -m pip install -c requirements.txt -r requirements-plots.txt numpy pytest wandb
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -ra new_implementation/ scripts/
```

Workflow syntax and dependency resolution are checked. Hosted verification is pending: GitHub has
not started runs for the published feature or isolated failure-probe branch. The user deferred
repository Actions configuration; this is not a verified hosted pass.

## Data

Prepare the 1M and 10M training sets:

```bash
python prepare_data.py
```

This streams FineWeb from Hugging Face and saves `data/train_1M.pt`,
`data/train_10M.pt`, and shared `data/val.pt` and `data/test.pt` files.
Use `--tokens 1M` or `--tokens 10M` to prepare only one training budget.
Each held-out split contains 544 sequences of 2,048 prediction tokens.

The fixed BPE-4096 tokenizer is included; retraining is optional.
Its training recipe and script are in [`tokenizer/`](tokenizer/README.md).

## DUST

Train with the default population of **16,384** on eight GPUs:

```bash
torchrun --standalone --nproc_per_node=8 dust.py --tokens 1M --output runs/1m
torchrun --standalone --nproc_per_node=8 dust.py --tokens 10M --output runs/10m
```

For a smaller, single-GPU run:

```bash
python dust.py --tokens 1M --population 256 --output runs/1m-p256
```

Supported populations are **256, 1024, 4096, and 16384**, using respectively
**1, 1, 4, and 8 GPUs** in the paper configurations. Each selects its tuned
per-layer draw allocation, credit decay and optimizer settings. Population counts direct-loss
draws across all GPUs; head and local attention draws are additional. Every GPU
processes the same batch and contributes different perturbations.

Both token budgets use an 8-layer, 512-wide transformer, sequence length 2,048,
and batch size 8. Add `--steps 2` for a short check using the selected dataset.

With `--checkpoint-interval`, a multi-GPU run commits its rank files together in
`state.pt.distributed.json`. Repeat the command with `--resume` to continue from
that generation. Keep the descriptor and its listed rank files in the run
directory. See the [distributed recovery and verification guide](results/distributed-validation-verification/README.md).

## Adaptive multiplexing on CPU

Method C shares four-row code sequences between each block's writers and hidden layer. Method D adds
`--adaptive` and allocates one count to each pair. Use `--toy-scale 4` for a matched starting
population of 136 direct-loss draws. Use empty output paths for the first three commands.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard --steps 3 --output runs/toy-c
python dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard --adaptive \
  --allocation-interval 0 --steps 3 --output runs/toy-d-measure
python dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard --adaptive \
  --allocation-policy variance --allocation-objective gradient --allocation-interval 1 \
  --steps 2 --checkpoint-interval 2 --output runs/toy-d
python dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard --adaptive \
  --allocation-policy variance --allocation-objective gradient --allocation-interval 1 \
  --steps 3 --checkpoint-interval 2 --resume --output runs/toy-d
```

`--allocation-interval 0` measures the split halves and freezes the starting recipe. Both
`hadamard` and `rademacher` support this control. The default draw budget charges both groups in
each pair and keeps their total with the other reallocated draws exact. `--allocation-budget flops`
caps the analytic `flops` metric and charges one suffix per coded row. Rounding can leave less than
the cost of the cheapest legal increment.
A choice made after one update takes effect on the next update. See the
[single-L40S functional verification](results/adaptive-multiplexing-verification/gpu/README.md)
and the [Track D checklist](tasks/TODO.md#track-d-adaptive-multiplexing) for its training results.

## Backpropagation baseline

Run SGD backpropagation on one GPU:

```bash
python baselines/backprop.py --tokens 1M --output runs/bp-1m
python baselines/backprop.py --tokens 10M --output runs/bp-10m
```

## Fixed versus adaptive allocation

Run a CPU toy campaign with the standard Python installation of PyTorch.

```bash
OMP_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --steps 5 --seeds 42 --output runs/ab-toy
python3 scripts/ab_experiment.py summary --output runs/ab-toy
```

On Insomnia, stage the CUDA wheelhouse and prepare the FineWeb data from the repository root.

```bash
python3 scripts/stage_baseline_wheels.py .venv/wheelhouse-cu128
python3 prepare_data.py --tokens 1M
```

The Slurm setup job installs the staged wheels. The dry run requires PyTorch and prints the
matrix and Slurm commands. Use the existing CUDA environment on Insomnia or a local Python
environment with PyTorch.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --seeds 42 43 44 --output runs/ab-gpu
```

Submit the campaign from an Insomnia login node.

```bash
python3 scripts/launch_ab.py --seeds 42 43 44 --output runs/ab-gpu
```

The launch snapshots a clean commit, verifies the token files and tokenizer, and schedules one L40S
job per seed. Each seed runs the seven cases sequentially at 1M tokens, population 256, and 61 steps.
The case order rotates by seed. The three-seed campaign at `f145cd2` completed all 21 cases on
Insomnia. Both adaptive policies had higher held-out loss than stock fixed allocation. Adaptive
agreement used less analytic compute and less recorded training time. The archive, seed-paired
results, and checkpoint audit are in the [campaign report](results/ab-three-seed/README.md).
The earlier [runner checks](results/ab-runner-verification/README.md) document deterministic
interrupted recovery and the optimizer differences observed under default CUDA settings.

Repeat the same run or launch command to resume. The runner skips verified cases and uses
`state.pt` to resume an interrupted case. It retains attempts that stop before their first
checkpoint and restarts those cases from their original seed. Keep the same source, data, seeds,
settings, and runtime when resuming. Run the summary after every GPU job completes.

```bash
.venv/baseline-cu128/bin/python runs/ab-gpu/source/scripts/ab_experiment.py summary --output runs/ab-gpu
```

The manifest records each requested and effective starting recipe. The stock fixed baseline,
adaptive variance, and adaptive agreement share a requested recipe. Each policy also gets a
measurement-only run at interval zero and a fixed control that uses the same adjusted starting
recipe. The draw count stays fixed. The FLOP estimates charge each step's live allocation.

`summary.json` reports validation loss, test loss at the validation-selected checkpoint,
allocation history, training time, and step-time percentiles after three warm-up steps.
It reports cumulative draws and analytic needed and dense executed FLOPs. The measurement-only
comparison reports step and training times at the same effective recipe with split measurement
enabled and disabled.
`allocation_seconds` includes allocation statistics aggregation and the allocation update inside
training time. The summary computes each difference per seed, then reports the mean and sample
standard deviation across seeds. Use toy results to verify the pipeline.

### Budget and allocation-interval pilot

The validation-only B pilot runs 15 cases per seed on seeds 81 and 82. GPU cases compare
128 and 256 direct draws and try allocation intervals 1, 4, and 8, plus two measurement-only
controls. Each GPU case runs 16 updates. The CPU toy uses 68 and 136 direct draws and runs five
updates per case. Both modes permute the full training split before taking the first batch.

Run, resume, and summarize the CPU pilot with PyTorch installed.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix b-pilot --output runs/b-pilot-toy
python3 scripts/ab_experiment.py summary --output runs/b-pilot-toy
```

Repeat the run command to resume an interruption. The runner verifies completed cases before
skipping them. The paired summary reports validation loss, draw and FLOP counts, and timings.

The two L40S jobs completed 30 cases in total, and CPU audit job `14175311` verified the full states
and validation-selected weights. The archive reproduces all 13 paired comparisons. Optimizer
tuning and the reserved-seed comparison used separate runs.
[Pilot results](results/b-pilot/README.md) · [Reserved-seed comparison](#reserved-seed-b128-comparison)

To reproduce the launch plan, run the dry run with PyTorch installed locally or on an
allocated Insomnia CPU node.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix b-pilot --output runs/b-pilot-gpu
```

Submit with system Python from an Insomnia login node. Use prepared 1M data and the existing
`.venv/baseline-cu128` environment. The CPU setup job verifies PyTorch 2.10.0 with CUDA 12.8 and
tests the CPU path. It builds the full plan and checks the prepared data and tokenizer before the
seed jobs start.

```bash
python3 scripts/launch_ab.py --matrix b-pilot --output runs/b-pilot-gpu
```

After both GPU jobs complete, run the summary on an allocated Insomnia CPU node.

```bash
.venv/baseline-cu128/bin/python runs/b-pilot-gpu/source/scripts/ab_experiment.py summary --output runs/b-pilot-gpu
```

### Validation-only optimizer search

The `b-optimizer` matrix compares fixed B128 tilted allocation and adaptive variance allocation
at interval 4. Each method gets the same four learning-rate/momentum pairs: learning rates
0.175 and 0.25 crossed with momentum 0.90 and 0.95. Seeds 91 and 92 are tuning seeds.
Each GPU case runs 16 updates at 1,488 draws per update; the toy runs five updates. The model,
data, special parameter-group rates, and training settings follow the B pilot. Both methods selected
learning rate 0.25 and momentum 0.90 on validation loss.
[Verified native tuning results](results/tuning-verification/native/README.md#b-equal-draw-and-executed-flop-comparisons)

Run the 16-case CPU campaign, verify its summary, and save its selection receipt:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix b-optimizer --output runs/b-optimizer-toy
python3 scripts/ab_experiment.py summary --output runs/b-optimizer-toy
python3 scripts/ab_experiment.py select --output runs/b-optimizer-toy
```

Repeating the run resumes compatible checkpoints and skips verified completed cases. Selection
requires a complete verified campaign and its matching saved summary. Repeating `select` checks
the existing receipt; conflicting receipts or altered inputs are rejected.

Prepare and submit two L40S seed jobs using the existing environment and prepared 1M data:

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix b-optimizer --output runs/b-optimizer-gpu
python3 scripts/launch_ab.py --matrix b-optimizer --output runs/b-optimizer-gpu
```

After both jobs complete, run these commands on an allocated CPU node:

```bash
.venv/baseline-cu128/bin/python runs/b-optimizer-gpu/source/scripts/ab_experiment.py summary --output runs/b-optimizer-gpu
.venv/baseline-cu128/bin/python runs/b-optimizer-gpu/source/scripts/ab_experiment.py select --output runs/b-optimizer-gpu
```

`selection.json` selects optimizer settings independently for each method by mean validation loss
across tuning seeds, using each run's first minimum checkpoint. Exact ties follow the declared
learning-rate then momentum order. It includes all candidates and comparisons computed within
each seed. A secondary table uses the selected settings and each run's best observed checkpoint
within the fixed method's modeled dense-executed FLOP cap. It records actual work and unused
budget. The selected settings were then evaluated on reserved seeds 42, 43, and 44.
[Reserved-seed comparison](#reserved-seed-b128-comparison)

### Reserved-seed B128 comparison

`b-selected` uses the audited `b-optimizer` selections. Fixed B128 tilted and adaptive variance
at interval 4 both start with learning rate 0.25, momentum 0.90, 128 direct draws, and 1,488 total
draws per update. The plan records the selected case names and the pilot commit and artifact
hashes. On each of seeds 42, 43, and 44, both cases run 61 updates on the existing 1M-token data
with the 8-layer, width-512 model. Each case evaluates the 544 test rows at its first minimum
validation checkpoint.

Run all six cases on the five-update CPU toy and verify the paired summary.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix b-selected --output runs/b-selected-toy
python3 scripts/ab_experiment.py summary --output runs/b-selected-toy
```

On an Insomnia login node with the prepared 1M data and CUDA environment, preview and submit
the three seed jobs. After completion, verify the summary on an allocated CPU node.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix b-selected --output runs/b-selected-gpu
python3 scripts/launch_ab.py --matrix b-selected --output runs/b-selected-gpu
.venv/baseline-cu128/bin/python runs/b-selected-gpu/source/scripts/ab_experiment.py summary --output runs/b-selected-gpu
```

The summary pairs validation loss, test loss, timing, and work within each seed. Training totals
use all updates. Step-time quantiles discard the first three updates. Both methods have the
same draw budget. Needed and executed modeled FLOPs track each method's actual allocations.
The three reserved seeds completed. Adaptive variance had higher best validation loss and used
more training time and modeled work on each seed. It also lost within the fixed work cap.
[Verified reserved-seed results](results/final-training-verification/README.md)

### Bounded A/B/C/D training comparison

`d-training` runs fixed A, separate B agreement, fixed C Hadamard, and adaptive D Hadamard
agreement on each of seeds 95, 96, and 97. The frozen pilot's custom population-256 recipe
defines matched A and the shared starting counts for all four cases. The stock A and selected
B128 comparisons use their own recipes. Each case starts with 1,616 total draws, learning rate
0.25, momentum 0.95, and credit decay 0.98. B and D reallocate every four updates under the same
physical draw budget. D keeps each writer-hidden pair tied in multiples of four with a minimum
of eight draws per group.

Hadamard agreement had higher equal-matrix MLP cosine and lower modeled work and event time
than Hadamard variance in both frozen states. Variance had higher mean-group cosine, and both
adaptive policies had lower MLP cosine than fixed C Hadamard. The plan records the source commit
and artifact hashes behind this choice.
[Native frozen pilot](https://github.com/nikaslukyanov/dust/blob/2a7e45c2c6e2495e54d5f5afb4768f9735e5e415/results/adaptive-multiplex-pilot-verification/README.md)

Run the 12 five-update CPU toy cases and summarize the verified results.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix d-training --output runs/d-training-toy
python3 scripts/ab_experiment.py summary --output runs/d-training-toy
```

The native campaign runs 16 updates, or 262,144 tokens, per case on the existing 1M data and
the 8-layer, width-512 model. It evaluates 544 validation sequences and evaluates 544 test
sequences once at the first minimum validation checkpoint. All 12 native cases completed.
Fixed C beat D on validation at 16 updates and within C's modeled work cap on every seed.
[Verified bounded training results](results/final-training-verification/README.md)

On Insomnia with the prepared data and CUDA environment, preview and submit the three seed
jobs. After completion, verify the summary on an allocated CPU node.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix d-training --output runs/d-training-gpu
python3 scripts/launch_ab.py --matrix d-training --output runs/d-training-gpu
.venv/baseline-cu128/bin/python runs/d-training-gpu/source/scripts/ab_experiment.py summary --output runs/d-training-gpu
```

The summary pairs B versus A, C versus A, D versus C, and D versus B within each seed. D
versus B combines coded replay with tied counts and different allocation floors. The work
ledger charges the applied recipes and counts shared replays once. The summary records each
observed validation checkpoint and its cumulative modeled executed FLOPs. Use validation loss
at the same 16-update horizon, validation under matched executed-FLOP caps, and training time
to decide whether to extend D. Report test loss only at the validation-selected checkpoint.

### Method C learning-rate pilot

`c-retune` runs nine validation-only cases on each of tuning seeds 93 and 94. Stock fixed A
uses learning rate 0.25. The other eight cases cross fixed-full, fixed-half, Hadamard, and
Rademacher with matrix learning rates 0.125 and 0.25. All cases use momentum 0.95 and train for
16 updates on one L40S per seed, or five updates on CPU with `--toy`. All four methods selected
learning rate 0.25 on validation loss.
[Verified native tuning results](results/tuning-verification/native/README.md#c-same-rate-controls)

Fixed-full and the coded cases use the calibrated population-256 recipe and the same draw
counts. Fixed-half halves only the writer and hidden draws. Its natural suffix replay uses the
same number of writer and hidden passes as the coded cases. The receipt records draws, needed
FLOPs, and modeled dense-executed FLOPs separately. Both codes use the existing order-four
sequences and normalization.

The half rate tests whether the reward centering scale at `nrep=2` contributes to the original
C result. It also halves the rate on other ordinary matrix groups, so the test cannot isolate
the effect of centering. The token embedding, value embedding, and scalar rates are 1000, 0.3,
and 0.03 at both matrix rates.

Run the toy campaign and seal its selection receipt.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix c-retune --output runs/c-retune-toy
python3 scripts/ab_experiment.py summary --output runs/c-retune-toy
python3 scripts/ab_experiment.py select --output runs/c-retune-toy
```

On Insomnia, use the existing CUDA environment and prepared 1M data. Preview the setup and seed
jobs, then submit them with system Python.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix c-retune --output runs/c-retune-gpu
python3 scripts/launch_ab.py --matrix c-retune --output runs/c-retune-gpu
```

After both seed jobs finish, verify the results and seal the receipt on an allocated CPU node.

```bash
.venv/baseline-cu128/bin/python runs/c-retune-gpu/source/scripts/ab_experiment.py summary --output runs/c-retune-gpu
.venv/baseline-cu128/bin/python runs/c-retune-gpu/source/scripts/ab_experiment.py select --output runs/c-retune-gpu
```

`selection.json` selects a learning rate for each method by averaging each seed's first minimum
validation loss. Exact ties favor 0.125. At each rate, `summary.json` pairs fixed-half with
fixed-full and each code with fixed-half. The receipt also pairs each code with fixed-full
and lists stock A as a reference. The full and coded cases match on draw count. The half and
coded cases match on suffix replay rows and modeled needed and dense-executed matmul FLOPs.
The FLOP model excludes coded estimator overhead. The reports measure training and elapsed
time for each case.

Both files aggregate within-seed differences across the two tuning seeds and report the count,
mean, sample standard deviation, minimum, and maximum. Loss deltas use each run's first
minimum checkpoint. Work and timing deltas cover the entire run.

## Bounded 10M controls

`controls-10m-smoke` runs eight validation-only updates on seed 83. `controls-10m` runs 610
updates on each of seeds 42, 43, and 44. Both use the existing 8-layer, width-512 model and
shuffle all 4,880 rows in `data/train_10M.pt` before taking the update prefix. Each full run
predicts `610 × 8 × 2,048 = 9,994,240` tokens.

Stock cached-suffix DUST uses K=256, learning rate 0.175, and momentum 0.95. Backprop uses
learning rate 0.2 and momentum 0.95. Both start from the same seed and use the same batch order.
The full run evaluates the 544 test rows once per attempt, at the first minimum validation
checkpoint. Learning rates are fixed before either run. The smoke checks the test file's
checksum and uses only the training and validation tensors.

Run a five-update CPU check of either matrix.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/ab_experiment.py run --toy --matrix controls-10m-smoke --output runs/controls-10m-toy
python3 scripts/ab_experiment.py summary --output runs/controls-10m-toy
```

On Insomnia, preview the native smoke with the prepared CUDA environment. Submit with system
Python and verify results from the snapshot after the seed job completes.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --dry-run --matrix controls-10m-smoke --output runs/controls-10m-smoke
python3 scripts/launch_ab.py --matrix controls-10m-smoke --output runs/controls-10m-smoke
.venv/baseline-cu128/bin/python runs/controls-10m-smoke/source/scripts/ab_experiment.py summary --output runs/controls-10m-smoke
```

Use the native smoke's measured elapsed time and storage to plan the full run. For the full
campaign, use `--matrix controls-10m` and a fresh output directory. Reusing a compatible launch
skips verified cases. DUST resumes its saved checkpoint. Backprop restarts at step zero and
keeps its interrupted files in a sibling directory ending in `.interrupted`.

The summary pairs DUST and backprop within each seed. Step-time quantiles discard the first
three updates. Training totals count every update. The comparison reports each method's
draws, modeled FLOPs, and peak allocated GPU memory. Backprop has zero draws and charges
three modeled forward passes per update. All six native 610-update cases completed. Backprop
had lower validation and test loss and used less training time on every seed.
[Verified 10M controls](results/final-training-verification/README.md)

## Upstream update check

The optional checker compares the original fused `DUST.step` at `b20f7c0` with the current
full-replay `estimate` and `apply` methods. It runs two different batches in isolated deterministic
processes and requires exact equality of losses, normalized gradients, weights, momentum, and RNG
state. It also checks initial parameters, rotary buffers, optimizer settings, and recipe order.

Extract the pinned original files once from a checkout with full Git history:

```bash
mkdir -p runs/upstream-source
git show b20f7c03eac630b6441ba6f254128c1761dc45ad:dust.py > runs/upstream-source/dust.py
git show b20f7c03eac630b6441ba6f254128c1761dc45ad:model.py > runs/upstream-source/model.py
OMP_NUM_THREADS=1 python new_implementation/upstream_check.py --toy --upstream-source runs/upstream-source --output runs/upstream-cpu
```

On an allocated L40S, with prepared FineWeb data and the pinned CUDA environment:

```bash
.venv/baseline-cu128/bin/python scripts/verify_data.py data
.venv/baseline-cu128/bin/python new_implementation/upstream_check.py --upstream-source runs/upstream-source --data-dir data --candidate-commit "$(git rev-parse HEAD)" --output runs/upstream-l40s
```

For an exported source tree, pass its archived commit explicitly. The checker verifies the original
file hashes before execution and records candidate file and consumed-batch hashes. Keep the source
archive and full data-manifest identity with the job. Each output directory must be new. A mismatch
exits nonzero and identifies the first differing field; child logs and tensor digests remain available.
Some setup failures can exit before a result JSON is written, so require both a zero process exit
and a `PASS` result. CPU verification passed. The two-update FineWeb check matched exactly on one
L40S at `db6a248` with the 1M-token recipe and population 256. See the
[run evidence and pinned Slurm commands](results/upstream-equivalence-verification/README.md).

## Frozen-model diagnostics

Profile cached-suffix DUST or compare its gradients across populations without updating the model.
Start with the CPU toy commands.

```bash
OMP_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py profile --toy --warmup 1 --repeats 2 --active 1 --output runs/profile-toy
OMP_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py quality --toy --scales 1 2 4 --seeds 0 1 2 --warmup 1 --output runs/quality-toy
```

On Insomnia, use the prepared FineWeb data and existing `.venv/baseline-cu128` environment.
Preview the snapshot and launch commands before submitting a bounded check.

```bash
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py profile --dry-run --output runs/profile-gpu
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py profile --output runs/profile-gpu
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality --populations 256 --seeds 0 1 --output runs/quality-gpu
```

For a matched initialized/trained population ladder, use the same diagnostic settings and add the
chosen checkpoint only to the second command. These commands print the planned launches:

```bash
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality --populations 256 1024 4096 16384 --seeds 0 1 2 --warmup 1 --output runs/quality-initialized --dry-run
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality --populations 256 1024 4096 16384 --seeds 0 1 2 --warmup 1 --checkpoint runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt --output runs/quality-trained --dry-run
```

Remove `--dry-run` to submit. Keep the checkpoint's training config, result, selected step, token
count, and source identity alongside its recorded hash. The diagnostic batch is from training
data; this measures gradient fidelity on that fixed batch, not held-out quality.

After validating the 10M backprop control, set `checkpoint` to its validation-selected `best.pt`.
Preview the quality ladder on one L40S with the shipped 10M recipes and the frozen checkpoint.

```bash
checkpoint=/path/to/validated/10M/backprop/best.pt
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality \
	--recipe-tokens 10M --checkpoint "$checkpoint" --populations 256 1024 4096 16384 \
	--seeds 0 1 2 --warmup 1 --reference-chunk 1 --output runs/quality-trained-10m --dry-run
```

Quality defaults to the 1M recipes. Both recipe budgets default to the first eight verified rows
of `train_1M.pt`. The completed 10M ladder uses the audited seed 43 backprop checkpoint.
Its archive compares local layer-type means with the published Figure 5 fits at four shared
populations. Exact agreement within noise remains an external dependency.
[Verified 10M ladder and Figure 5 comparison](results/quality-10m-verification/README.md)

Each launch snapshots a clean commit and requests one L40S. The profile uses the stock 1M recipe
at population 256, batch 8, and context 2,048. Quality accepts the shipped populations
`256 1024 4096 16384`. Larger recipes can exceed one L40S's memory. A population that exhausts CUDA
memory is recorded as unavailable; the runner does not shrink its recipe or batch.

The default model is initialized with seed 42. Add `--checkpoint /path/to/best.pt` to use saved
model weights. Every population uses the same frozen model and batch. The default batch is the
first eight training sequences. Use `--batch-offset N` to start from verified row `N`. The reference uses chunked FP32 backprop; DUST uses the existing bf16 CUDA path.
Toy scales change the toy recipe's direct draws and are labelled separately from real populations.

The direct command writes `manifest.json` and `result.json` under `--output`. Slurm launches put
them in `OUTPUT/diagnostics/`. The manifest records recipes, source, data, model, seeds, and runtime.
Profile outputs also include an operator table and Chrome trace. Ordinary estimate timing,
synchronized phase timing, and profiler timing are separate measurements. Schema 2 reports
`cpu_total_us` and `device_span_us` for each profiler phase. GPU spans include idle gaps and
instrumentation; they are not kernel busy time. The raw PyTorch 2.10 table can duplicate device
charges on host overhead records, so its inclusive device totals are not used for these spans.
FLOPs are analytic needed and dense-executed estimates. MFU uses the unprofiled estimate time
and the L40S's dense bf16 peak; it is not hardware-counter utilization.

Quality computes squared error directly from the normalized estimate and FP32 reference. MSE
divides squared error by the number of coordinates. Relative squared error divides by the
reference squared norm. Cosine is null when either norm is zero. Ratios to the reference are null
when its norm is zero.

Each draw group pools its gradient coordinates across tensors. The per-block metrics pool only
tensors associated with that block. Layer-type cosines still average defined matrix cosines with
equal matrix weight. Layer-type error fields pool coordinates. The separate attention-output,
MLP-input, MLP-output, and combined MLP series remain available.

Empirical bias compares the observed seed mean with the reference and includes finite-seed
sampling error. Variance uses the sample denominator. Each successful population records
the draw count and loss-forward calls per estimate. A batched call can process multiple draws.
Analytic FLOPs also count head slabs and attention-internal work.

Each recipe discards one warm-up estimate by default; `--warmup 0` preserves the earlier timing
protocol. Every measured estimate reseeds its perturbation generator. Timing includes reseeding,
normalization, and gradient copies; it excludes the reference, comparison, and CPU statistics.
Only the estimate runs in inference mode. Separate CUDA memory windows include live model and
batch allocations; the estimate also retains the reference gradients and any resident estimator
cache. These are allocated bytes, not whole-device memory use. CPU CUDA fields are null.

Layer-type fits use signed cosine means and nominal population K in
`c_max / sqrt(1 + c / K)`, with `0 <= c_max <= 1` and `c >= 0`. The numerical search reports its
points, RMSE, boundary solutions, and weak ceiling coverage. It is descriptive and has no general
global-optimality guarantee, particularly near cancellation. Only complete populations enter fits.
Needed and dense-executed forward-equivalent axes use their respective clean-forward costs.
Perturbation seeds must be distinct unsigned 32-bit integers.

The FP32 reference now disables ambient autocast and scopes the highest FP32 matmul precision for
all callers. The frozen CLI already requested this setting. Future training and multiplex probe
values or costs can differ from historical probes that inherited another precision; the helper
restores the surrounding settings before training continues. The CPU toy and regression checks
pass. The CUDA audit verified strict reference precision and no-grad/inference estimate equivalence.
The initialized and 1M-trained ladders reached population 16,384. Timing, memory, raw seed
samples, and source identities are in the [L40S verification](results/gradient-quality-verification/README.md).

Use a new output directory for each diagnostic. Existing outputs are never overwritten.
An interrupted or partial diagnostic remains available for inspection and must be rerun into
a new directory.

### Paired quality decisions

Run the stock CPU check in a fresh directory.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py quality \
	--toy --scales 1 --seeds 0 1 2 --output runs/p0-toy
```

Preview a stock held-out cell. Set its offset and perturbation seeds in the protocol before running
the comparison. Set `--recipe-tokens 10M --checkpoint "$checkpoint"` for the audited 10M weights
and recipe. Remove `--dry-run` to create the source snapshot and submit on Insomnia.

```bash
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality \
	--populations 256 --batch-offset 80 --seeds 0 1 2 3 4 --warmup 1 \
	--output runs/p0-stock-initialized-80 --dry-run
```

Lock the source files, runtime, execution settings, model and checkpoint hashes, recipes, and batch
hashes before measuring the held-out estimates. `quality_identity(manifest)` extracts the
`common`, `checkpoint`, `batch`, and `treatment` records used by the protocol. Obtain the held-out
batch hashes from verified row selection. Keep calibration and controller-history ranges disjoint
from the held-out rows. Retain historical results with their original provenance.

This Python example shows the protocol structure. The four variables `init_a`, `init_b`,
`trained_a`, and `trained_b` hold identities for the two checkpoints and two batches.
The case configs and history receipts come from the treatment implementation.

```python
protocol = {
    "schema_version": 1,
    "common": init_a["common"],
    "cases": {"stock": {"kind": "stock"}, "fixed": fixed_config, "adaptive": adaptive_config},
    "treatment": "adaptive",
    "controls": ["stock", "fixed"],
    "seeds": [0, 1, 2, 3, 4],
    "primary": {
        "scope": "per_matrix",
        "metric": "relative_squared_error",
        "groups": [f"transformer.h.{block}.mlp.c_fc.weight" for block in range(8)],
        "minimum_improvement": 0.0,
    },
    "ci": "student-t-95",
    "max_cuda_cost_ratio": 1.05,
    "training": {"gpu_time_cap_seconds": training_time_cap, "validation_margin": validation_margin},
    "reserved_batches": {"calibration": calibration_ranges, "controller_history": history_ranges},
    "checkpoints": {
        "init": {
            "identity": init_a["checkpoint"],
            "batches": {"a": init_a["batch"], "b": init_b["batch"]},
            "histories": {"adaptive": {"a": init_history_a, "b": init_history_b}},
        },
        "trained": {
            "identity": trained_a["checkpoint"],
            "batches": {"a": trained_a["batch"], "b": trained_b["batch"]},
            "histories": {"adaptive": {"a": trained_history_a, "b": trained_history_b}},
        },
    },
}
```

Each reserved range has `first_row` and `row_count`. A history receipt has `identity` and
`state_sha256`. The history identity contains the ordered `batches` and `seeds` used in the
prefix. Each batch records its range and `tensor_sha256`. The quality result stores the
history receipt under `quality.history`. Each measured sample records the restored
`history_state_sha256`. Use an empty `histories` object for a checkpoint with no history.

Write the protocol to `protocol.json` and record its SHA-256 before held-out execution. Create
`roster.json` as a JSON array with one record for each case, checkpoint, and batch. Paths are
relative to the roster.

```json
[
  {
    "case": "stock",
    "checkpoint": "init",
    "batch": "a",
    "directory": "p0-stock-initialized-80/diagnostics"
  }
]
```

The comparison verifies each run's `manifest.json`, `result.json`, and successful
`receipt.json`. It checks the locked source, runtime, weights, recipe, batch, treatment, and
seeds. A partial run has no receipt. Use the checksum from the lock record.

```bash
python3 scripts/compare_quality.py --protocol runs/protocol.json \
	--protocol-sha256 "$protocol_sha256" --roster runs/roster.json --output runs/quality-decision.json
```

The command exits zero for a published decision and nonzero for invalid inputs. The report's
`decision` field is `pass`, `fail`, or `inconclusive`. Reported improvement is positive when
the treatment is better. The comparison averages the named entries in `primary.groups` with
equal weights, then averages paired batch deltas within each perturbation seed. It sums
each case's time across the batches before taking the per-seed cost ratio.
`per_matrix` accepts parameter names and gives each selected matrix equal weight.
`per_group` and `per_layer_type` accept their respective metric keys.

A pass requires at least three complete paired seeds and both comparisons at every checkpoint
to pass. The quality interval's lower bound must exceed the minimum improvement. The CUDA cost
ratio interval's upper bound must fit within the tolerance. A quality upper bound at or below
the minimum improvement or a cost lower bound above tolerance fails its comparison.
Intervals that cross a threshold are inconclusive. The intervals use sample standard
deviations of seed means and a two-sided Student t interval. The table supports up to 31 seeds.
The intervals describe perturbation noise at the frozen checkpoints on the selected batches.
CPU comparisons lack CUDA times and return an inconclusive gate.
[NIST Student t critical values](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm)

`select_validation_checkpoint` accepts observed validation rows with `step`, `val_loss`, and
`cumulative_gpu_seconds`. It selects the earliest minimum validation loss within the inclusive
time cap. It returns null when no validation row qualifies.
The diagnostic verification record includes the CPU and L40S checks and the timing fixes.
[Verification record](results/gpu-diagnostics-verification/README.md)

## Rebuild the archived experiment figures

From a checkout with the recorded Git history, install the separate plotting dependency and
run the command with a new output path. Figure generation needs neither PyTorch nor a GPU.

```bash
python -m pip install -r requirements-plots.txt
python scripts/plot_experiments.py --output runs/experiment-plots
```

The command reruns the archived A/B and gradient-quality audits. It exports PDF and PNG figures
for the stock and adaptive validation trajectories, paired seed differences, applied allocations,
and frozen-model MLP gradient quality. `plot-data.json` contains the plotted values.
`manifest.json` records input identities, audit results, units, rendering versions, and output hashes.
The command writes the manifest after all outputs succeed. The optional `--ab-directory` and
`--quality-directory` flags accept copies of the audited archives.

Pass `--target-loss` with a finite nonnegative loss to add a table and figure for each seed's
first recorded evaluation at or below that loss. Unmet seeds have null costs. The elapsed axis
uses the logged clock before validation began. The archive has no step-zero elapsed timestamp
and no clock for validation completion. Training seconds and GPU-hours exclude validation,
gradient probes, and checkpoint writes. The frozen gradient-quality plots summarize three
perturbation seeds on one model and batch per ladder.

### Hidden activation sigma experiment

DUST starts each estimate with a fixed sigma per `mlp.c_fc` block. The EMA policy counts
exact zero clean-minus-perturbed loss differences over valid targets before centering.
The next estimate uses the resulting decision after a successful optimizer step. Frozen
history commits the same decision at fixed weights. The candidate scales are 0.1, 0.2,
and 0.4. Enabled sigma policies require fixed draws, a single process, and an
uncoded estimator without local horizon.

The P1 implementation and CPU verification are complete. The frozen gate was
inconclusive on CPU, and the interrupted toy campaign recovered all nine cases
with exact training state equality. The broad CPU proof uses `87f9a8b`. The
staged setup regression uses `a5071a2`.
[CPU evidence and report regeneration](results/p1-adaptive-sigma-verification/README.md)

The Insomnia L40S smoke failed the exact stock-equivalence check. Its follow-up
stopped before submitting a frozen comparison. The Ironman port
binds the declared RTX 3090 to the existing frozen and training gates. The strict
deterministic smoke verified stock equivalence and exact two-update checkpoint
resume on Ironman at `0fbdb26`. The native frozen experiment completed with
90 held-out estimates and 18 warm-ups. The locked gate failed in three of four comparisons. The conditional
three-seed 1M training campaign was skipped. These perturbation-seed intervals
measure frozen estimator uncertainty, not training quality.
[Insomnia job records](results/p1-adaptive-sigma-native/README.md) ·
[Ironman verification and experiment status](results/p1-adaptive-sigma-ironman/README.md)

Use the saved [development design](tasks/p1-protocol-draft.json) for calibration,
sealed history, and the paired frozen decision. The sweep writes the chosen fixed
vector and EMA rule to `selection.json`, then seals each checkpoint's history and
locks `protocol.json` before any held-out estimate. The separately stored stock
reproduction uses rows 0–7 at each evaluation checkpoint. The held-out runs warm up once
per case, checkpoint, and batch, then rotate all three cases within each measured seed and
batch. A retry reruns the whole matched batch if its receipt is incomplete.
Successful receipts bind every case and the actual execution order. The toy sweep
generates its two loaded checkpoints with one synthetic DUST update each.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 scripts/sigma_experiment.py all --toy --draft tasks/p1-protocol-draft.json \
	--output runs/p1-frozen-toy
# Reissue the same command and output directory to resume or verify the completed sweep.
python3 scripts/sigma_experiment.py summarize --output runs/p1-frozen-toy
python3 scripts/ab_experiment.py run --toy --matrix p1-sigma \
	--sigma-evidence runs/p1-frozen-toy --output runs/p1-campaign-toy
# Reissue run with the same arguments to resume or check each completed case.
python3 scripts/ab_experiment.py summary --output runs/p1-campaign-toy
python3 scripts/ab_experiment.py select --output runs/p1-campaign-toy
python3 scripts/ab_experiment.py test --output runs/p1-campaign-toy
```

Use `--sigma-json '{"kind":"fixed","scales":[0.2,0.2,0.2,0.2]}'` with `dust.py --toy` or
`gpu_diagnostics.py quality --toy` for one explicit fixed treatment. Use
`{"kind":"ema","decay":0.5,"low":0.35,"high":0.65,"update_interval":1,"minimum_valid_observations":1}`
for a controller configuration. Omit the flag or pass `{"kind":"stock"}` to use stock sigma.
The sweep reads its candidate rules from the design file.

On Insomnia, set `P1_CALIBRATION_CHECKPOINT` to the seed-42 1M backprop best weights
and `P1_EVALUATION_CHECKPOINT` to the seed-43 10M backprop best weights. The sweep verifies
both checksums and `train_1M.pt` against the design. Preview the one-L40S launch first.

```bash
.venv/baseline-cu128/bin/python scripts/sigma_experiment.py all --slurm --dry-run \
	--draft tasks/p1-protocol-draft.json --data-dir data \
	--calibration-checkpoint "$P1_CALIBRATION_CHECKPOINT" \
	--evaluation-checkpoint "$P1_EVALUATION_CHECKPOINT" --output runs/p1-frozen-native
```

Remove `--dry-run` to submit. To resume an interrupted allocation, rerun the
`sbatch_argv` from that launch's `launch.json` after the previous job exits. Change
the Slurm log name to retain the earlier attempt. The staged source and
`runs/p1-frozen-native/sigma` output stay the same. Run the summary command on
that inner directory with the same source snapshot.

```bash
.venv/baseline-cu128/bin/python scripts/launch_ab.py --matrix p1-sigma --dry-run \
	--sigma-evidence runs/p1-frozen-native/sigma --output runs/p1-campaign-native
```

A live training launch requires a passing frozen gate. Run the same command without
`--dry-run` to launch or resume the three training seeds. Keep the frozen output directory
available to Slurm setup, which verifies the receipts again before it writes the campaign
manifest. The summary reports
matched validation checkpoints by update, draw count, and executed FLOPs. It also
reports the best observed validation checkpoint within the common cumulative CUDA
cap. Every completed update contributes to the cap, including warm-up. Checkpoint,
evaluation, and discarded retry work have separate records. The trainer saves
eligible weights to `best-cap.pt` and checks their hash in the completion receipt.
CPU summaries report CUDA time and the cutoff decision as unavailable.

Use `ab_experiment.py summary` and then `select` on the native campaign directory
to freeze the treatment and selected checkpoint hashes. The adaptive treatment
must meet the declared paired validation noninferiority margin against both
controls. Run `ab_experiment.py test --output runs/p1-campaign-native --data-dir data`
in a later L40S allocation against the matching staged source.

#### Run P1 directly on Ironman

The [Ironman design](tasks/p1-protocol-ironman.json) declares a single NVIDIA
GeForce RTX 3090 with PyTorch 2.10.0 and CUDA 12.8. Use the pinned source,
verified input paths, and GPU UUID in the [Ironman command guide](results/p1-adaptive-sigma-ironman/commands.md).
The engineering smoke runs in a separate strict deterministic process.
Use default CUDA settings for the frozen comparison and any training it
qualifies. The guide includes the dry run, resume command, and frozen
summary regeneration.

If the frozen decision is `pass`, run the following commands from the
repository root. Set `p1_campaign` to the campaign directory. Setup
snapshots the frozen experiment's commit and verifies the receipts
before creating the training manifest.

```bash
(
set -e
export CUDA_VISIBLE_DEVICES="$p1_gpu"
unset CUBLAS_WORKSPACE_CONFIG
p1_campaign="$p1_run/campaign-0fbdb26"

PYTHONPATH=scripts "$p1_python" - "$p1_frozen" "$p1_campaign" <<'PY'
from pathlib import Path
import sys

from ab_experiment import read_sigma_evidence
from launch_ab import snapshot

frozen, campaign = (Path(arg).resolve() for arg in sys.argv[1:])
evidence = read_sigma_evidence(frozen)
if evidence['decision'] != 'pass':
    raise SystemExit('Native P1 training requires a passing frozen gate')
snapshot(campaign, dict(commit=evidence['source']['commit'], matrix='p1-sigma',
                        seeds=evidence['training']['seeds'], sigma_evidence=evidence,
                        sigma_evidence_directory=str(frozen)))
PY
p1_trainer="$p1_campaign/source/scripts/ab_experiment.py"
"$p1_python" "$p1_trainer" prepare --output "$p1_campaign" --data-dir "$p1_data"
for seed in 42 43 44; do
	"$p1_python" "$p1_trainer" run --seed "$seed" --output "$p1_campaign" --data-dir "$p1_data"
done
"$p1_python" "$p1_trainer" summary --output "$p1_campaign"
"$p1_python" "$p1_trainer" select --output "$p1_campaign"
"$p1_python" "$p1_trainer" test --output "$p1_campaign" --data-dir "$p1_data"
)
```

Reissue `run --seed` with the same campaign directory to resume that seed.
The `select` and `test` commands enforce the paired validation margin and
the frozen selection.

### Rebuild the B and C pilot figures

With Python 3.11 or newer and the plotting dependency installed, run the pilot figure command
with a new output directory.

```bash
python scripts/plot_pilots.py --output runs/pilot-plots
```

The command verifies both archives and writes seven figures in PNG and PDF. The B budget
pilot shows validation loss and cost differences within two training seeds for all 13
comparisons. The C multiplexing pilot shows layer cosine, CUDA event time, and analytic
suffix work across all 180 cells. Its paired figures show the cosine difference from
Separate/2 within each perturbation seed at matched suffix work. The bars show sample
standard deviations. All 360 C contrasts and the seed observations are in `plot-data.json`.
The command writes `manifest.json` last, with input identities and output hashes.

Use `--b-directory` for a copy of [results/b-pilot](results/b-pilot/README.md) and
`--c-directory` for a copy of [results/multiplex-pilot-verification](results/multiplex-pilot-verification/README.md)
that contains its `archive/` subdirectory. If rendering stops partway, use a new
`--output` path for the retry or remove the incomplete directory before reusing that path.

### Rebuild the final training and 10M quality figures

Use the same plotting dependencies and an unused output path.

```bash
python scripts/plot_final_experiments.py --output runs/final-experiment-plots
```

The command verifies the [final training archives](results/final-training-verification/)
and the [10M quality archive](results/quality-10m-verification/) before creating
four figures in PDF and PNG. The [report figure archive](results/report-figures/README.md)
contains the exports and their checksums. Use `--training-directory` and
`--quality-directory` to point to copies of the archives. `plot-data.json` holds the per-seed observations,
paired summaries, applied recipes, and published fit values. `manifest.json` records
the archive identities, rendering environment, and file hashes.

For each seed, the compute cap is the control's final dense-executed FLOP count.
The target is its minimum saved validation loss. The figures report the first
saved crossing and show the number of runs that reached the target. Test loss
comes from each run's original validation-selected checkpoint. The frozen quality
figure compares the local seed means with fitted values digitized from Dust Figure 5.

## Matched Kineto calibration

Run all five cases on CPU with the scale-2 toy recipe. Use a new output directory for each case.

```bash
for case in stock matched split hadamard rademacher; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py calibrate \
        --toy --case "$case" --warmup 1 --repeats 1 --output "runs/calibration-toy-$case"
done
```

On Insomnia, preview a launch or run the case in an existing L40S allocation.

```bash
.venv/baseline-cu128/bin/python scripts/launch_diagnostics.py calibrate \
    --case split --output runs/calibration-split-job --dry-run
.venv/baseline-cu128/bin/python scripts/gpu_diagnostics.py calibrate \
    --case split --data-dir data --output runs/calibration-split
```

Remove `--dry-run` from the launch command to submit the Slurm job. Keep the model seed,
checkpoint, data, and timing options fixed across cases. Each L40S case uses population 256,
batch 8, context 2,048, and 1,616 accounted draws. Use `stock` to reproduce the saved recipe
and `matched` as the baseline for `split`, `hadamard`, and `rademacher`. The matched recipe
aligns writer and hidden draws for a length-four code. Coded cases share their writer and hidden
forward rows. The plan reports those rows, independent directions, and draws separately.

The command discards three warm-ups and retains five ordinary timing samples by default. It
uses one further estimate for the Kineto capture. The perturbation generator continues across
all estimates. The capture ends after a labeled CUDA drain inside `dust/estimate`. The readout
phase includes the train-loss scalar. Optimizer updates, split statistics readout, and allocator
decisions are outside the estimate.

Read the unprofiled host and CUDA event distributions in `result.json`. The raw export and
`trace-summary.json` provide GPU activity unions, idle time, copies, launch counts, and
attribution coverage. `comparison.json` ties them to the input hashes and records analytic
floors for a supported SDPA backend when linked operator evidence establishes one. The
calibrated launch term uses the mean of the canonical linked host API durations under Kineto.
Kernel unions and idle gaps leave the compute, device DRAM, and causal idle breakdown unknown.
The trace-to-ordinary elapsed ratios compare different clocks and boundaries.

CPU tests cover all cases and the comparison arithmetic. CPU runs report CUDA evidence as
unavailable. A GPU run with missing or degraded evidence exits nonzero and preserves its
artifacts. All five L40S cases completed with ordinary timings and one independently audited Kineto
capture per case. See the [L40S calibration record](results/gpu-calibration/README.md).

## Matched Nsight Systems capture

The Nsight runner pairs ordinary Kineto calibration with a separate Nsight Systems process.
Both use the same frozen model, batch, recipe, precision, and perturbation RNG state before
capture. The Nsight child replays the warm-up and retained estimates to reach that state;
those replay timings are not ordinary benchmark samples. NVTX labels cover the estimate,
its phases, and a final CUDA drain. Labels are disabled during normal training.

Preview a source-snapshot L40S launch on Insomnia:

```bash
.venv/baseline-cu128/bin/python scripts/launch_nsys.py --case stock --output runs/nsys-stock --dry-run
```

Remove `--dry-run` to submit. Repeat with a new directory for each of `matched`, `split`,
`hadamard`, and `rademacher`. The default Nsight executable is
`/usr/local/cuda-12.3/bin/nsys`; override it with `--nsys PATH` if needed. To run inside an
existing single-L40S allocation:

```bash
.venv/baseline-cu128/bin/python scripts/nsys_calibration.py --case stock --data-dir data --output runs/nsys-stock-direct
```

The launcher saves paired artifacts under `runs/nsys-stock/nsys/`; the direct runner uses
its output directory. Both retain the raw `.nsys-rep`, SQLite export, reduced timeline,
ordinary measurements, child manifests, exact commands, tool version, exit codes, and logs.
`completion.json` binds the artifact hashes only after both captures and the timeline pass
validation. Failures preserve partial evidence without a completion marker. Use a new
directory when retrying.

The estimate includes split-statistic accumulation when enabled. The separate host readout
of those statistics is outside this capture. Nsight window ratios include instrumentation
and a final drain; they are not estimator speedups. The report leaves the Nsight attention
backend and modeled bottleneck comparison unknown. A host launch duration or idle gap alone
does not establish its cause. See the
[five production L40S captures and their offline verification](results/nsys-verification/README.md).

## Two-group multiplexing diagnostics

Compare a block's attention and MLP output projections against its MLP input projection on a
frozen model and batch. The comparison uses each selected matrix's gradient from strict FP32
backprop. Start with a CPU check of the command and its output.

```bash
OMP_NUM_THREADS=1 python3 scripts/multiplex_diagnostics.py --toy --layers 0 3 --passes 8 --output runs/multiplex-toy
```

Preview the initialized and trained comparisons on Insomnia. The checkpoint is the validation-selected
1M backprop model used in the [gradient quality ladder](results/gradient-quality-verification/README.md).

```bash
.venv/baseline-cu128/bin/python scripts/multiplex_diagnostics.py \
  --data-dir data --include-initialized \
  --checkpoint runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt \
  --layers 0 3 6 --sigmas 0.1 0.2 0.4 --nrep 2 8 --passes 16 \
  --seeds $(seq 100 115) --reference-chunk 1 --warmup 3 \
  --output runs/multiplex-pilot --dry-run
```

Remove `--dry-run` inside a one-L40S allocation to run the comparison. CUDA mode uses PyTorch
2.10.0 with CUDA 12.8 and bf16 autocast for the estimates. It uses the first eight verified
FineWeb training sequences at context 2,048 and accepts blocks 0 through 7. The seed controls
initialization and the toy batch. Use `--seeds` for perturbations and repeat `--checkpoint` to
include more models. Models and batches remain frozen, so the perturbation seeds are repetitions
on one model and batch per state.

Run from a Git checkout whose diagnostic source files match HEAD. For a Git-free staging
directory named `source`, keep the original `git archive --format=tar` as `source.tar` beside it
with `launch.json` containing the archive's commit and `source_archive_sha256`. The command
checks the loaded project modules and the source snapshot before and after the comparison.
Keep project imports out of Python startup hooks such as `sitecustomize`.

Each new output directory contains `manifest.json` and `result.json`. The manifest records the
source, runtime, data, and planned cells. The result records checkpoint, parameter, buffer, and
batch hashes plus raw observations and summaries. A failure preserves finished cells and marks
the run failed. Use a new directory to retry. The original `new_implementation/multiplex_experiment.py`
command still prints the historical toy table.

The runner computes one FP32 reference and one clean cached forward per model state. It times
each estimate after at least three warm-ups and saves at least five paired seed observations.
Method order rotates across seeds. Timing covers reseeding, error estimation, reassembly, and
normalization. Each timing summary includes p10, median, p90, and range. Compare timing spreads
alongside the separate clean capture cost.

The frozen pilot completed on one L40S with all 180 planned cells and 2,880 retained estimates.
The evidence archive includes the original receipts, per-seed observations, and paired quality
and timing summaries. The separate C learning-rate pilot compared coded and fixed methods
at matched modeled work. The bounded A/B/C/D campaign tested fixed Hadamard during training.
[L40S frozen pilot](results/multiplex-pilot-verification/README.md) ·
[C tuning results](results/tuning-verification/native/README.md#c-same-rate-controls) ·
[Bounded training results](results/final-training-verification/README.md)

Each cell reports signed per-matrix cosines, equal-matrix means within the block and each group,
and the historical concatenated group cosine for comparison. A cosine with a zero-norm operand
is null. Empirical bias compares the finite-seed mean with the reference. The matrix statistics
include sample variance per coordinate and the norm of the standard error.

The work ledger charges shared suffix rows once. Its FLOPs cover the block and head matmuls with
needed and dense-executed attention counts. Decode and reassembly time are included in estimate
timing. The ledger records applied rows, independent Gaussian directions, and code sequences per
group. Rademacher's centering factor is the theoretical expectation under ideal independent signs.

## Three-group multiplexing diagnostics

Run all three groupings and seven methods on a frozen CPU toy model. Use a new output path and
run from the same [verified source layout](#two-group-multiplexing-diagnostics).

```bash
OMP_NUM_THREADS=1 python3 scripts/multiplex_rate_diagnostics.py --toy --output runs/multiplex-rates-toy
```

Use `--dry-run` to print the planned matrix, method order, and run command. Select smaller
comparisons with `--groupings`, `--methods`, or `--layers`. The `adjacent-writers` grouping needs
a next block. For one L40S, omit `--toy` and supply the prepared FineWeb directory with
`--data-dir`. Use `--include-initialized --checkpoint PATH` to compare seeded weights with a
checkpoint. The defaults use 24 passes, two rows per batch of perturbations, three discarded
warm-ups, and perturbation seeds 200 through 207.

Preview the bounded native comparison at block 3:

```bash
.venv/baseline-cu128/bin/python scripts/multiplex_rate_diagnostics.py \
  --data-dir data --include-initialized \
  --checkpoint runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt \
  --layers 3 --output runs/multiplex-rates-gpu --dry-run
```

This plans 42 cells, 336 retained estimates, and 126 warm-ups. Remove `--dry-run` inside a
single-L40S allocation to execute it. Job `14176900` completed the native comparison.
[Higher code-rate pilot results and verifier](results/multiplex-code-rates-verification/README.md).

`hadamard-4` uses columns 1, 2, and 3 at rate 3/4. The XOR of any two columns lands on the third.
`hadamard-8` uses columns 1, 2, and 4 at rate 3/8, which cancels those cross-curvature terms.
Both Rademacher methods redraw signs for each sequence. Their triple-product predictions are
expectations. The work ledger reports independent directions separately from applied rows.
`separate/3` matches the total row count. In `adjacent-writers`, its next-block writer group
replays fewer blocks, so read the actual suffix FLOPs in the ledger.

The `writer-hidden-hub` grouping scores the attention output projection's input derivative as
an activation error. The result reports its cosine separately from the matrix-gradient mean.
Each cell retains per-seed scores and timings, target statistics, and matched deltas when the
`separate/3` baseline is present. The comparisons measure estimates at frozen weights and data.

## Frozen adaptive multiplexing pilot

Run the nine-method pilot on CPU from a [verified source checkout](#two-group-multiplexing-diagnostics).
Choose a new output path.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/adaptive_multiplex_diagnostics.py \
  --toy --output runs/adaptive-multiplex-toy
```

Preview the native comparison with initialized weights and an existing 1M backprop checkpoint.

```bash
.venv/baseline-cu128/bin/python scripts/adaptive_multiplex_diagnostics.py \
  --data-dir data --include-initialized \
  --checkpoint runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt \
  --output runs/adaptive-multiplex-gpu --dry-run
```

Remove `--dry-run` inside a single-L40S allocation to run it. The native plan uses the first eight
verified FineWeb rows, BF16 estimates, and a strict FP32 reference with one sequence per backward
pass. The two-state plan has 96 calibration estimates, 144 retained evaluation estimates, and
90 warm-ups. Job `14176925` completed all 18 cells. See the
[native archive and verified results](results/adaptive-multiplex-pilot-verification/README.md).

All nine methods start from the same recipe. A is the fixed separate control for this pilot. B
calibrates separate draws. C keeps the starting recipe with Hadamard or Rademacher coding. D
calibrates one shared writer and hidden draw count per block for each code. B and D each run the
variance and agreement policies with the training allocator's update weights and fixed draw budget.

Each adaptive method observes seeds 300 through 307, with an allocation update every four
estimates. The calibration receipt records the final recipes before evaluation starts.
All nine methods then evaluate seeds 400 through 407 with split measurement disabled. Both phases
use discarded warm-ups at seeds 490 through 492. Calibration work and time appear separately in
`result.json`. The evaluation retains per-seed gradient metrics, timings, and recipe costs. Paired
differences compare each B with A and each D with its same-code C and same-policy B.
The pilot measures gradient quality and estimator cost on frozen models.

## Offline profile analysis

Run either command from the repository root. Use a new output path in an existing directory.
Both commands use only the Python standard library.

```bash
python3 -B -S scripts/summarize_trace.py --kineto path/to/trace.json.gz --output path/to/kineto-summary.json
python3 -B -S scripts/summarize_trace.py --nsys-sqlite path/to/trace.sqlite --output path/to/nsys-summary.json
```

Export a capture with `nsys export --type sqlite path/to/trace.nsys-rep`. The reader accepts
finalized Nsight Systems schema `3.4.0` exports with kernel, CUDA API, and NVTX tables.
It reports the source SHA-256, product name and version, and schema version. Use the
original standalone export in SQLite rollback mode.

CUDA API rows in Nsight Systems exports require an integer `returnValue`. A final device
drain requires a `cudaDeviceSynchronize` call with result `0` that satisfies the drain
timing checks. The drain evidence includes the selected call's `api_return_value` and
reports `device_sync_failed` if every candidate failed. Failed calls still contribute
to host API counts and durations.

Each device's busy time is the union of observed kernel, copy, and memset intervals, clipped
to the estimate window. The union counts overlapping time once. An elapsed span includes
intervening gaps. Raw counts and duration sums use the full source records. The phase comes
from the canonical issuing CUDA API and its enclosing host annotation. A runtime call owns
the activity when its driver calls are nested within it on the same thread.

Read the capture and window `status` and `reasons` together with each device's `reasons`.
A window is `complete` when no issues are recorded, `degraded` when issues accompany observed
activity, or `unavailable` when no device rows are present. A device needs positive kernel time
for total idle. Total idle is unavailable across a window if overlapping GPU work was issued
outside it or a contained issuer's positive-duration work runs wholly outside it. A legacy trace
without a `dust/estimate` window can show activity unions and gaps inside the observed envelope. Leading, trailing, and total idle are unavailable.
These gaps show when the trace records no GPU work. Their cause requires further evidence.

Use the [detailed roofline Python API](new_implementation/README.md#model-estimate-costs) to
model fixed estimates, split measurement, coded replay, and coded split measurement for Track D.
The offline work has CPU and archival
verification and [matched L40S captures](results/gpu-calibration/README.md). The
[matched Nsight capture runner](#matched-nsight-systems-capture) produced
[five production L40S timelines](results/nsys-verification/README.md). See the
[offline reducer verification record](results/profile-calibration-verification/README.md).

## Outputs

Each run saves its configuration, metrics, a validation-selected `best.pt`, and
`result.json` containing the selected checkpoint's test loss. Use a new output
directory for each run. Data, checkpoints, and logs are stored locally.

DUST costs include one clean local-attention baseline per eligible group and layer on each GPU,
in addition to its perturbation draws. Analytic cost records and resumable DUST checkpoints carry
`accounting_version: local-attention-baselines-v1`. Each rank checks its version before writing logs
or initializing W&B. Resume older runs with their original source snapshot;
use a new output directory for this accounting version. Historical results retain their saved
costs. See the [accounting verification](results/local-attention-accounting-verification/README.md)
for the measured discrepancy, corrected totals, and CPU resume checks.

## Paired end-to-end time campaign

`scripts/hillclimb_campaign.py` compares the faithful cached-suffix baseline P,
batch-four baseline B, exact local-attention credit baseline E, and an editable
candidate C. Exact credit is a local-backprop hybrid supplied with DUST-estimated
hub errors. It is not a forward-only estimator.

The runner binds source, tokenizer, data, seeds, and evaluation cadence. Every arm
evaluates at the same training-row positions. Selection uses the earliest minimum
validation loss among immutable checkpoints completed within the common cap.
The case clock includes preparation, imports, initialization, compilation, training,
evaluation, and durable checkpoint publication. A planned cap expiry can select an
earlier checkpoint. Failures and interruptions cannot produce a primary score.
A capped retry leaves artifacts unchanged. An infrastructure interruption permits
one explicit resume with its prior occupied time charged.

Run this CPU check from the repository root with the project dependencies installed.
Keep the scorer in a pinned worktree and the editable candidate outside it.
Use fresh output paths for a new protocol.

```bash
git worktree add --detach runs/hillclimb-source 3d24f2b0db561a7ff2356ab79f489082105965e0
python -B runs/hillclimb-source/scripts/hillclimb_campaign.py prepare \
	--toy --rows 16 --cap-seconds 60 \
	--protocol runs/hillclimb-toy/protocol.json \
	--candidate runs/hillclimb-candidate/candidate.json
seal=$(python -c 'import json; print(json.load(open("runs/hillclimb-toy/protocol.json"))["sha256"])')
python -B runs/hillclimb-source/scripts/hillclimb_campaign.py run \
	--protocol runs/hillclimb-toy/protocol.json --protocol-sha256 "$seal" \
	--candidate runs/hillclimb-candidate/candidate.json --dry-run
python -B runs/hillclimb-source/scripts/hillclimb_campaign.py run \
	--protocol runs/hillclimb-toy/protocol.json --protocol-sha256 "$seal" \
	--candidate runs/hillclimb-candidate/candidate.json
python -B runs/hillclimb-source/scripts/hillclimb_campaign.py summary \
	--protocol runs/hillclimb-toy/protocol.json --protocol-sha256 "$seal" \
	--candidate runs/hillclimb-candidate/candidate.json \
	--output runs/hillclimb-toy/summary.json
```

Repeat `run` to verify completed-run skipping. Replace `summary` with `score` and
omit `--output` to obtain the scalar metric for the locked autoresearch command.
The metric is the largest mean candidate-minus-control loss difference. Differences
are computed within seeds before aggregation. Missing required pairs refuse a score.
Reported FLOPs, draws, training time, and memory describe completed checkpoint
prefixes. They do not include unfinished work after the last checkpoint.

At `3d24f2b`, independent review passed 67 focused tests. A fresh eight-case CPU
campaign verified 24 checkpoint receipts, paired arithmetic, invalid-score rejection,
and unchanged completed-run skipping. CPU results establish operation only.

Native calibration, the numerical improvement threshold, foreground autoresearch,
and fresh-seed confirmation remain pending. Do not infer a quality or speed advantage
from this runner. `scripts/gpu_budget.py` and `scripts/direct_gpu_allocation.py`
account for allocation time separately from case time. The authorized campaign
ceiling is six GPU-hours across Ironman and Insomnia, with three hours reserved for
confirmation. Queue wait is excluded. Held allocation time, failures, and teardown
are charged. Match hardware and runtime within every comparison.

## License

Released under the [MIT License](LICENSE).
