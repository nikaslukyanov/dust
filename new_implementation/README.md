# new_implementation/ — DUST gradient-check, accounting & profiling

Our team's additions to the DUST codebase for the HPML project. Everything here is **new** or
**additive**. The original training path (`../dust.py`, `../model.py`, `../prepare_data.py`) is
untouched except for one in-place refactor noted below, so the run commands in the top-level
`../README.md` still work exactly as before.

## What DUST is (30 seconds)

DUST trains a transformer **without backpropagation**. Instead of a backward pass, it jiggles the
network's activations with small random noise, runs **forward passes only**, and keeps the noise that
lowered the loss. Averaging the reward-weighted noise over many draws (a "population") gives an
estimate of the gradient, which a normal optimizer then applies. One training step is therefore
thousands of tiny forward passes rather than one forward + one backward.

Two consequences drive everything in this folder:

1. The gradient is an **estimate**, so we need a way to check how good it is.
2. The step is **many tiny kernels**, so we need to measure performance carefully — it is likely
   limited by CPU kernel-launch overhead, not GPU math, which changes what "faster" even means.

## The files

- **`gradient_check.py`** — the **ruler**. Computes the true backprop gradient and scores how close
  DUST's noisy estimate is (direction via cosine, magnitude via relative norm), per module group, plus
  variance/bias over seeds and the paper's "quality improves with more draws" curve. It checks one
  step's gradient fidelity only; comparing training/held-out loss over a run is the experiment
  campaign, not this file. (Renamed from `diagnostics.py` — the old name implied a grab-bag; this does
  one thing.)
- **`accounting.py`** — the **cost ledger**, two halves. *Analytic:* counts the arithmetic of one
  update by formula, from the model's dimensions and the per-group draw counts — nothing runs — and
  reports it in "forward-pass equivalents" (how many clean forward passes' worth of work one update
  costs), so variants A/B/C/D are comparable on paper before any GPU time, and memory can be sized.
  *Measured:* times real steps the right way (CUDA events, warmup discarded, median/p10/p90) and flags
  launch-bound steps.
  Local attention costs include the clean baseline on every rank plus the split perturbation draws.
  Native math SDPA is checked separately from local score, credit, and weight-gradient contractions,
  which remain outside this analytic estimate. Serialized costs name their `accounting_version`.
- **`roofline.py`** — the **roofline**: accounting's FLOPs paired with bytes moved, kernel launches and
  host syncs, per op and per phase, placed on an L40S (default; the GPU every run uses), A100 or H100
  roofline to name each phase's regime
  (compute / bandwidth / launch) and the best-case MFU; plus `mfu()` and `amdahl()` for measured
  numbers. `python roofline.py --population 256 [--attention math] [--full-replay] [--json]`.
  `test_roofline.py` pins its matmul FLOPs to a real `DUST.estimate` under `FlopCounterMode`.
  The stock CLI reports a fixed update. See [the Python API](#model-estimate-costs) for split
  measurement, coded passes, and estimate scope.
- **`trace_summary.py`** reduces exported Kineto activity to per-device GPU interval unions and
  attributes the activity to the issuing CUDA API's phase. See the
  [offline CLI and timing scopes](../EXPERIMENTS.md#offline-profile-analysis).
- **`profiling.py`** — the **torch.profiler harness**: the per-op / per-phase table and a Perfetto
  trace, plus a double-batch test that says whether the step is GPU-bound or launch-bound before we
  trust any savings number.
- **`../scripts/gpu_diagnostics.py`** runs profiling and gradient quality checks on one frozen model
  and batch. It records source and data identities, observed SDPA operators, separate timing scopes,
  analytic costs, and raw perturbation-seed metrics. The optional checkpoint selects saved model
  weights. See the [CPU and L40S commands](../EXPERIMENTS.md#frozen-model-diagnostics).
- **`quality_metrics.py`** supplies per-matrix and equally weighted layer-type cosines, online
  perturbation-seed variance and empirical bias, and a bounded signed population fit. The frozen
  diagnostic keeps its legacy pooled metrics and reports warm-up timing and separate cost axes.
  Completed L40S ladders cover initialization, 1M backprop weights, and 10M backprop weights.
  [Initialized and 1M ladders](../results/gradient-quality-verification/README.md) ·
  [10M ladder and paper comparison](../results/quality-10m-verification/README.md)
- **`checkpoint.py`** — **full-state save/resume**: weights, optimizer momentum, the perturbation RNG,
  the step counter, and the adaptive-allocator state, written atomically, one file per worker. (The
  stock code saves weights only, which cannot resume a run cleanly.)
- **`groups.py`** — the **shared vocabulary**: which parameters belong to which perturbation "group",
  which later layers a perturbation reaches, and how many draws each group gets. One source of truth
  so the three tools above never disagree. No torch dependency.
- **`run_metrics.py`** — the **training-time log**: the per-step record `dust.py` and
  `baselines/backprop.py` write to `metrics.jsonl` — cumulative analytic FLOPs and forward-equivalents
  (from the live Recipe, so a changing allocation is charged what it ran), cumulative draws, training
  seconds / GPU-hours with eval, probes and checkpoint writes **excluded**, honest total wall clock,
  step time and peak memory, and the draw allocation whenever it changes. `gradient_probe` scores the
  estimate against backprop on a held-out batch without disturbing the perturbation RNG.
- **`tracking.py`** — optional **Weights & Biases mirror** of `metrics.jsonl`: every record is also
  logged to W&B (step = training step, probe flattened to `probe/...` keys, result.json's summary at the
  end), and `--resume` continues the same W&B run via `<output>/wandb_id.txt`. Off unless `--wandb
  PROJECT` is given; `wandb` is imported only then. `metrics.jsonl` stays the source of truth.
- **`allocation.py`** — **adaptive allocation (method B)**: re-decides during training how many draws
  each part of the model gets, on a fixed budget (draws or FLOPs), from a measurement that costs no
  extra forward pass (`DUST.direct_errors(split=True)` compares two halves of the draws already run).
  Two policies: `variance` (draws in proportion to per-draw noise) and `agreement` (target a shared
  moment-based proxy for cosine between half-population estimates).
  `python dust.py --adaptive [--allocation-policy ...]`.
  No torch dependency.
- **`multiplexing.py`** — **structured multiplexing (method C)**: the sign codes (Hadamard columns
  chosen so that the baseline, each group's own curvature and every second-order cross term cancel;
  random signs for comparison) and the decoder. `DUST.multiplexed_errors` uses them to estimate a
  block's writers and hidden layer from shared forward passes: `python dust.py --multiplex hadamard`.
- **Method D** combines `--adaptive` with `--multiplex`. The allocator gives
  `writers.L` and `hidden.L` one shared count. The two halves contain the same number of complete
  code sequences. An odd final sequence still contributes to the full estimate. Variance is per
  row, equal to per-sequence variance times the code order. The variance policy sums the weighted
  member variances. The agreement policy divides the summed variance by the summed signal and
  also reallocates uncoded hubs.
  Counts span all ranks. With `world` ranks and chunk size `nrep`, coded counts use a quantum of
  `world * lcm(nrep, code_order)` and need at least two sequences per rank. Embedding and reallocated
  hubs need at least two chunks per rank. The starting recipe must already meet these floors and
  divisibility constraints. `config.json` records them under `adaptive_multiplexing`. Its
  `reward_centering` field records centering across the full code sequence for coded draws and
  across the local chunk for uncoded direct draws.
  [Run the matched CPU example](../EXPERIMENTS.md#adaptive-multiplexing-on-cpu).
- **GPU-aware B and C** ([plan](../tasks/BC_GPU_PLAN.md), all opt-in flags, off by default):
  - `--site-resume` (F2): writer, hidden and hub draws resume inside their start block from the cached
    attention output (`GPT.forward_from_site`), skipping its q/k/v projections and attention. Exact,
    and it combines with every `--reward-baseline`.
  - `--multiplex-shared0` (C1, with `--multiplex hadamard --multiplex-hubs`): the token embedding and
    the residual-mixing scalars ride block 0's coded passes (H8 columns 1, 2, 4, 7 and 3); the
    embedding and scalars phases are skipped.
  - **`noise_floor.py`**: per block and group, how much of a draw's reward is bf16 rounding.
  - GPU experiment: [protocol](../results/bc-gpu/PROTOCOL.md), submitted with `../scripts/bc_launch.sh`
    (CPU gate `bc_preflight.sbatch`, then `bc_systems.sbatch`, then `bc_training.sbatch` for seeds
    42-44) and summarized by `../scripts/bc_compare.py`. `bc_frozen.sbatch` is the optional frozen-weight
    follow-up. Tests: `test_gpu_aware.py`, `../scripts/test_bc_compare.py`.
  - The plan's step-wide reward baseline (F1) was dropped for P2's `--reward-baseline running`, and its
    time budget (B') is parked on the `gpu-aware-bc` branch.
- **`multiplex_experiment.py`** — method C's comparison on one block: separate vs joint vs Hadamard vs
  Rademacher, scored against backprop over seeds. The [frozen-model runner](../EXPERIMENTS.md#two-group-multiplexing-diagnostics)
  adds a strict reference, per-seed results, warmed timing, and a suffix work ledger.
- **Learned baseline prior** (Priority 4, opt-in): `--reward-baseline prior --baseline-model FILE` starts
  P2's `running` baseline from a prediction made from the clean pass,
  (kappa * f + earlier rewards) / (kappa + their count). f and kappa never see the current chunk's noise,
  so the estimate stays unbiased.
  - **`learned_baseline.py`**: the clean-pass token features, the prior file (`BaselineModel`), and the
    ridge fit from sufficient statistics.
  - **`reward_tape.py`**: `tape` (per-token reward moments from extra diagnostic draws), `fit`, and
    `score` (every baseline arm from the same perturbation seeds against FP32 backprop, with an
    `oracle` arm as the ceiling).
  - GPU experiment: [protocol](../results/p4-learned-baseline/PROTOCOL.md), submitted with
    `../scripts/p4_launch.sh` and decided by `../scripts/p4_compare.py`. Tests:
    `test_learned_baseline.py`, `../scripts/test_p4_compare.py`.
- **`toy.py`** — a **toy setup** (4×64 model, tiny recipe, synthetic data with a learnable next-token
  rule) so the full training path runs on a CPU in seconds: `python dust.py --toy`,
  `python baselines/backprop.py --toy`. For checking plumbing, not for results.
- **`gpu_preflight.py`** — run this first on a GPU: a few minutes on the real model that exercise the
  CUDA paths the CPU tests cannot (bf16 suffix-vs-full-replay equivalence, timing per phase and peak
  memory in both modes, the gradient probe, checkpoint/resume with the CUDA generator, optionally the
  launch-bound test). Writes `preflight.json`; exits 1 on a failed check. See "Running the baseline".
- **`compare_runs.py`** — side-by-side table of finished runs (loss, FLOPs, step time, per-phase time,
  peak memory), the first run as the reference. `--target LOSS` adds seconds and FLOPs to that
  validation loss.
- **`test_upstream.py`** — checks the original public code out of git history (commit `b20f7c0`) and
  proves exact CPU losses and final weights for full replay and cached suffix. It also checks the
  public comparison command and rejects a real normalization error with matching RNG.
- **`upstream_check.py`** — compares the original fused update with explicit `estimate` and `apply`
  on two batches, including gradients, momentum, weights, and RNG. Verified original source files
  let it run from a Git-free archive. See the [CPU and L40S commands](../EXPERIMENTS.md#upstream-update-check).
  The [L40S run](../results/upstream-equivalence-verification/README.md) matched the original fused
  step exactly across two updates with the 1M-token recipe and population 256.
- **`test_*.py`** — CPU tests (pytest): `python -m pytest new_implementation/` from the repo root.
  Each checks against an independent truth (an uninterrupted run, finite differences, a known
  curve) on a tiny model, so they need no GPU and run in seconds.

## Model estimate costs

Run this example from the repository root with PyTorch installed. All six reports use the
same toy recipe and batch size.

```bash
PYTHONPATH=new_implementation python3 - <<'PYTHON'
from new_implementation.roofline import format_report, roofline
from new_implementation.toy import TOY_CONFIG, toy_recipe

recipe = toy_recipe(scale=2)
settings = dict(batch=2, scope='estimate')
fixed = roofline(recipe, TOY_CONFIG, **settings)
split = roofline(recipe, TOY_CONFIG, split=True, **settings)
hadamard = roofline(recipe, TOY_CONFIG, multiplex='hadamard', **settings)
rademacher = roofline(recipe, TOY_CONFIG, multiplex='rademacher', **settings)
split_hadamard = roofline(recipe, TOY_CONFIG, split=True, multiplex='hadamard', **settings)
split_rademacher = roofline(recipe, TOY_CONFIG, split=True, multiplex='rademacher', **settings)
for report in (fixed, split, hadamard, rademacher, split_hadamard, split_rademacher):
    print(format_report(report))
PYTHON
```

`split=True` models the paired halves in B, including their extra reassemblies and statistics
arithmetic. Each coded mode charges C's shared suffix forward once per chunk and counts the
noise fields, centering, and reassembly. Combine both options to model D. Its halves contain
whole four-row sequences. The ledger charges an extra contraction when a half uses only part
of a replay chunk. An unpaired final sequence contributes to the full estimate.

The estimate scope ends at the train-loss readout, before optimizer apply. Both scopes exclude
communication, the split statistics host readout, and Python allocator decisions. Bytes are
analytic logical operand traffic and kernel counts are approximate. At `nrep=1` the inherited
ledger counts singleton noise contractions as matmul FLOPs. PyTorch can lower them to
elementwise multiplies. See the [native CPU checks](../results/profile-calibration-verification/README.md#independent-checks).

## What changed in the original code

- **`../dust.py`** — the one in-place change. `DUST.step` was split into `estimate()` (the forward
  passes that produce a gradient, no weight change) + `apply()` (normalize, safety-check, optimizer
  step), with a thin `step()` wrapper that is bit-identical to the old fused step. Each phase of
  `estimate()` is tagged with `record_function('dust/<phase>')` so a profiler trace reads in DUST
  terms (clean / direct / embedding / hubs / head / local / scalars). This split is what lets
  `gradient_check.py` run the estimate without ever touching the weights.
- **Cached-suffix execution (Track 1, baseline A).** `../model.py` gains `GPT.forward_from(start, x,
  x0, idx, ...)` (the full `forward` is `forward_from(0, ...)` and can record the residual stream
  entering each block). `../dust.py` caches those streams in the clean pass, and a direct draw at block
  l reruns only blocks l onward; the token embedding still reruns everything. `--full-replay` restores
  the public code's whole-network replay for the upstream reference. `test_suffix.py` is the CPU
  equivalence gate (`python -m pytest new_implementation/test_suffix.py`).
- **Training loop → `train()`, with logging and checkpoint/resume.** `../dust.py`'s loop moved out of
  `main()` into `train(config, settings, training, validation, testing, output, ...)` — same steps in
  the same order (`test_training.py` checks it ends at the weights of a bare `DUST.step` loop). It now
  writes `run_metrics` records, saves a checkpoint every `--checkpoint-interval` steps, continues with
  `--resume` (refusing a different accounting version/model/recipe/seed/world/data, and rewinding
  `metrics.jsonl` to the checkpoint), and probes gradient cosine every `--probe-interval` steps.
  `--toy` and `--device` allow CPU smoke runs. `elapsed_seconds` used to include evaluation time;
  `train_seconds` now excludes it.
  A single rank saves `state.pt`. In a distributed run, rank zero publishes `state.pt.distributed.json`
  after all ranks stage matching payloads. Each rank validates the committed generation before rank
  zero opens the tracker or rewrites the logs. Legacy `state.pt.rankN` sets require their original
  source snapshot. See the [distributed recovery guide](../results/distributed-validation-verification/README.md).
- **Attention-internal credit (Priority 3, branch `p3-attention-credit`).** `DUST(local_credit=...)` /
  `--local-credit`: `gamma` (the paper, default, unchanged), `uniform` (γ = 1) and `attention` (receiver
  weight A[s,t]) as diagnostic controls in `local_errors`, and `exact`: `DUST.exact_local_errors` maps the
  estimated attention-output error ĝ through the closed-form local vector-Jacobian product of each block's
  attention op (no draws). `accounting.analytic_cost(local_credit='exact')` charges 3× the attention matmuls
  per block per rank (checked against `FlopCounterMode`). `estimate()` also keeps its targets in
  `DUST.targets`. Helpers: `attention_credit.py`; frozen comparison: `attention_credit_diagnostic.py`;
  tests: `test_attention_credit.py` (exact credit + exact target = autograd; each draw rule converges to
  its closed-form expectation; negative controls).
- **`../baselines/backprop.py`** — same refactor into `train()` and the same `run_metrics` records (an
  update charged as 3 forwards), plus `--toy` / `--device`. No checkpoint/resume (not needed yet).
- **`--wandb PROJECT`** (and `--wandb-entity/-group/-name/-tags`) on both trainers → `tracking.py`.

## Running the baseline (upstream vs cached suffix)

Use `--full-replay` for the upstream reference. The [CPU tests](test_upstream.py) compare it
with the original code on a toy model. The [L40S run](../results/upstream-equivalence-verification/README.md)
checks two FineWeb updates. Use the CUDA preflight below to compare full replay and cached suffix.

```bash
python prepare_data.py --tokens 1M
python new_implementation/gpu_preflight.py --population 256 --launch-bound --output runs/preflight
python dust.py --tokens 1M --population 256 --full-replay --probe-interval 10 --checkpoint-interval 10 --output runs/1m-p256-upstream
python dust.py --tokens 1M --population 256               --probe-interval 10 --checkpoint-interval 10 --output runs/1m-p256-suffix
python new_implementation/compare_runs.py runs/1m-p256-upstream runs/1m-p256-suffix
```

Run them one after the other on an otherwise idle GPU. A run that dies continues with the same command
plus `--resume`. With accounting version `local-attention-baselines-v1`, needed forward equivalents
per update on one GPU at batch 8, context 2,048, full replay -> cached suffix are
286.067 -> 240.558 for population 256 (15.91% fewer needed FLOPs), and
1,090.819 -> 908.784 for population 1,024 (16.69%). Dense-executed estimates are
293.190 -> 246.524 and 1,117.190 -> 930.524 respectively. These are analytic estimates;
the [accounting verification](../results/local-attention-accounting-verification/README.md)
explains the correction and the boundary with historical results.

For a multi-seed batch launched with `scripts/launch_baseline.sh`, aggregate the completed jobs with:

```bash
python3 scripts/check_baseline_results.py runs/baseline-gpu-TIMESTAMP --sweep
```

This writes the batch's `summary.json` after checking completion, matching configurations and data,
and identical L40S environments. It includes the backprop reference when enabled in `launch.json`.
Step-time medians discard the first three updates; speedups are paired within each seed before
averaging. Reported standard deviations describe variation across seeds, not confidence intervals.

## How it wires together

`accounting` imports `groups`; `profiling` and `run_metrics` import `accounting`; `gradient_check`
imports `groups` and reaches back to `../dust.py` for one helper (`average_ranks`) through a small
`sys.path` shim. **`../dust.py` now imports from here** (`checkpoint`, `run_metrics`, `tracking`; `toy` only under
`sys.path` shim. `allocation` imports `accounting` and `groups`; `multiplexing` only torch.
**`../dust.py` now imports from here** (`allocation`, `checkpoint`, `groups`, `multiplexing`, `run_metrics`; `toy` only under
`--toy`) by appending this folder to `sys.path`, so this folder can no longer be moved out without
breaking training. `run_metrics` imports `gradient_check` lazily to avoid an import cycle with `dust`.

## Where the rest lives

- `../tasks/PROJECT_PLAN.md` — the full project plan.
- `../tasks/TODO.md` — done vs. remaining, per track, in plain language.
- `../tasks/lessons/` — distilled lecture notes (how to profile and diagnose correctly) and the
  literature math verdicts for the two novel methods.
