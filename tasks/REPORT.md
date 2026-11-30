# Compute-Efficient DUST: Adaptive Population Allocation and Structured Perturbation Multiplexing

Team 27 · Nikas Lukyanov (nl2951), David Fu (dyf2101), Junyang Ma (jm5914), Patrick Shen (pts2125),
Srabon Nath (skn2134). The team has no assigned individual roles and shares responsibility for
implementation, experiments, and reporting.
[Course checklist](TODO.md#mid-point-report--todo-course-template-one-item-per-required-section)

Cached suffix replay cut median training-step time by **13.54% ± 0.13 percentage points** across
three seeds, with similar observed held-out losses. Both stock adaptive policies increased held-out
loss at the same draw budget. Coded replay reduced suffix rows, with mixed gradient alignment
and no established validation gain in the short learning-rate pilot. In frozen estimates, adaptive
multiplexing with the variance policy raised mean-group cosine and lowered MLP cosine relative to
fixed codes. Single-GPU and two-GPU functional checks passed.
The reserved-seed B comparison, bounded D training comparison, and full 10M follow-up remain pending.
[Baseline](../results/baseline-three-seed/README.md) · [Stock adaptive allocation](../results/ab-three-seed/README.md) · [B and C tuning](../results/tuning-verification/native/README.md) · [Frozen D](../results/adaptive-multiplex-pilot-verification/README.md) · [NCCL verification](../results/distributed-validation-verification/gpu/README.md) · [Remaining experiments](REMAINING.md#work-packages)

## Hypothesis and methods

We are testing whether adaptive allocation (B), coded multiplexing (C), or their combination (D) can
match fixed cached-suffix DUST (A) on held-out loss while using fewer perturbation draws or suffix
forwards. We compare loss against analytic work and measured time because a draw near the start of
the model replays more layers. Backpropagation SGD on the same model and data provides a reference.
[Experiment plan](old/PROJECT_PLAN.md) · [Baseline protocol](../results/baseline-three-seed/README.md)

DUST perturbs activations with Gaussian noise, credits each perturbation with centered and
discounted downstream losses, and uses the estimated activation gradient to form each weight update.
Dahal et al. describe cached replay in the original DUST paper. Ren et al.'s local losses and
Malladi et al.'s forward-only MeZO provide related approaches to credit assignment and zeroth-order
estimation.
[DUST paper](../literature/general/dust_qlabs_webpage.html) · [Background bibliography](../literature/general/bibliography.md)

| Method | Change and comparison |
|---|---|
| A | Cache clean states and replay from the first affected block. Compare against full replay with the same perturbation recipe. |
| B | Use two halves of the existing draws to estimate noise. The stock variance policy uses learning-rate-weighted per-draw standard deviation to allocate for update error. With equal weights and draw costs, this reduces to Neyman allocation. The agreement policy uses a noise-to-signal ratio inspired by Bollapragada et al.'s tests for adaptive sample sizes. Smooth the estimates and apply each decision on the next update. Compare both policies to fixed A, with separate measurement-only controls matched to their starting recipes. |
| C | Apply shared sign-coded rows to a block's output projections and MLP input projection. Balanced orthogonal columns recover each group's linear response. The selected Hadamard columns also cancel quadratic cross-terms. Higher-order interactions can remain. Compare against random signs, joint independent draws, and separate perturbations at full and matched suffix work. The literature review draws on Tandon et al. for linear decoding and [Nijim et al.](https://arxiv.org/abs/2510.20195) for how multiplexing depends on the noise source. |
| D | Apply B to C with tied draw counts for each coded pair. Split measurement respects whole code sequences. Fixed C and D with allocation frozen provide matched controls. |

[Method implementations](../new_implementation/README.md) · [Estimator derivations](lessons/literature-findings.md) · [Adaptive allocation references](../literature/adaptive-allocation/bibliography.md) · [Multiplexing references](../literature/multiplexing/bibliography.md)

## Measurement and provenance

The main GPU experiments use the eight-layer, 512-wide GPT, FineWeb, BPE-4096, batch 8 × context
2,048, and one NVIDIA L40S 48 GB per run on Columbia's Insomnia Slurm cluster. The baseline and stock
A/B sweeps use 999,424 prediction tokens and evaluate 544 sequences in each held-out split. The runtime is Python
3.11.5 and PyTorch 2.10.0 with CUDA 12.8. Training uses bf16 autocast. The historical training
attention kernel for scaled dot-product attention (SDPA) is unknown. The prepared 10M-token data
shares the held-out splits.
[Baseline environments and data manifest](../results/baseline-three-seed/README.md) · [A/B runtime and data](../results/ab-three-seed/README.md) · [Data preparation](../README.md#data)

| Evidence | Repetition and timing protocol |
|---|---|
| [Full replay, A, and backprop](../results/baseline-three-seed/README.md) and [stock A/B](../results/ab-three-seed/README.md) | One run per method per seed, three training seeds. Each run has 61 updates. Step summaries keep 58 updates after three warm-ups. Total update time includes all 61 and excludes validation and checkpoint writes. Loss uses the test evaluation of the validation-selected checkpoint. |
| [B budget pilot](../results/b-pilot/README.md) | Same L40S, model, batch, context and bf16 path. SDPA kernel unknown. One run per case per seed, two training seeds, 16 updates and 262,144 training tokens per case. Step summaries keep 13 updates after three warm-ups. Evaluation uses 544 validation sequences and no test sequences. |
| [Frozen gradient ladder](../results/gradient-quality-verification/README.md) | One L40S per state. The DUST estimate uses bf16 and the reference uses strict FP32 backprop. SDPA kernel unknown. One warm-up and three perturbation seeds per population on a fixed batch and model state. |
| [Frozen multiplexing](../results/multiplex-pilot-verification/README.md) | One L40S, bf16 estimates, strict FP32 reference, SDPA kernel unknown. Three warm-ups and 16 paired perturbation seeds per cell on a fixed batch and state. The seed varies the Gaussian draws. |
| [Frozen trace calibration](../results/gpu-calibration/README.md) | One L40S, bf16, efficient SDPA confirmed by linked operators and kernels. Five retained estimates after three warm-ups and one separate Kineto capture per case. All cases ran in one allocation on the same initialized model and batch. |
| [D functional check](../results/adaptive-multiplexing-verification/gpu/README.md) | One L40S, deterministic CUDA algorithms, bf16 autocast, SDPA kernel unknown. Single-seed frozen comparisons and three-update training and recovery cases, using the first eight rows of each held-out split. Timing warm-up is inapplicable to the equality checks. |

`profiling.py` records `dust/<phase>` annotations with `torch.profiler`. `accounting.py` summarizes
host and CUDA-event timings with median, p10, and p90. `gradient_check.py` measures gradient cosine,
empirical bias, and variance against backprop. `compare_runs.py` compares per-step `metrics.jsonl`
records, and `tracking.py` captured offline W&B logs for the baseline. The offline Kineto reducer
counts unique GPU activity intervals and idle gaps. `roofline.py` models B's split work and C's
shared passes, along with the roofline, model FLOP utilization, and Amdahl estimates. The
baseline preflight measured how step time scaled with batch size. The matched Kineto calibration
placed the most GPU time in direct perturbation replay. The native timelines below cover a later
frozen workload. The historical SDPA backend and the contributions of compute, DRAM traffic,
and host launch overhead to the baseline timing remain unresolved.
[Tools](../new_implementation/README.md) · [Preflight and saved baseline records](../results/baseline-three-seed/README.md) · [Kineto calibration](../results/gpu-calibration/README.md)

The analytic ledger counts needed attention FLOPs over allowed keys and dense-executed FLOPs over
all keys. Selected terms were checked against PyTorch's `FlopCounterMode`. The current ledger
includes clean local-attention baselines. Historical numbers retain the ledger at their recorded
source revision.
[Accounting verification](../results/local-attention-accounting-verification/README.md)

## Observed results

### Cached suffix saves update time

Values are means ± sample SD across training seeds. The timing column summarizes each seed's warmed
host median. The mean paired reduction was 13.54% ± 0.13 percentage points. Both DUST modes reached
6.6305 GiB peak training allocation. Needed FLOPs fell by about 16% under the sweep's accounting
convention. The largest paired validation-loss difference was 0.003874. The result establishes a
within-DUST timing improvement and similar observed loss on these runs. Backpropagation was faster
and achieved lower held-out loss.
[Baseline evidence and seed-level measurements](../results/baseline-three-seed/README.md)

| Method | Median step time, s | Test loss at best validation |
|---|---:|---:|
| Full replay | 9.273 ± 0.095 | 6.06783 ± 0.01338 |
| Cached suffix (A) | 8.018 ± 0.077 | 6.06719 ± 0.01364 |
| Backpropagation SGD | 0.0923 ± 0.0005 | 5.94234 ± 0.00325 |

### Stock adaptive allocation trades away quality

Both policies had worse validation and test loss in every seed. Stock fixed A and the adaptive cases
each used 256 direct draws per update. Mean paired changes and sample SDs are below.
Here, pp means percentage points. Measurement-only controls with identical effective allocations used about 0.7% to 0.8% more total
update time than their fixed partners.
[A/B archive and paired audit](../results/ab-three-seed/README.md)

| Policy vs. fixed A | Test loss change | Update time change | Needed FLOP change |
|---|---:|---:|---:|
| Variance | +0.09259 ± 0.01492 | +2.66% ± 0.41 pp | +3.99% ± 0.00 pp |
| Agreement | +0.20977 ± 0.05074 | −17.18% ± 1.57 pp | −20.04% ± 1.42 pp |

CPU checks used a four-layer, width-64 FP32 toy model with batch 8 × context 64. The split-half
estimate gave 1.01 to 1.02 times the observed across-seed variance, pooled within sets of ten
perturbation seeds. Half-to-half cosines of 0.01 to 0.08 at four to eight draws per unit motivate
smoothing. The historical notes omit the CPU hardware model. The CPU diagnostics report quality without
timing warm-up or SDPA kernel identification. On L40S, the validation-only pilot compared smaller
draw budgets and decision intervals of one, four, and eight updates. No adaptive case improved best
validation loss on both seeds under the pilot's shared optimizer settings.
[CPU checks and protocol](TODO.md#track-2--spend-noise-draws-where-they-help-most-b-our-idea) · [Allocation test](../new_implementation/test_allocation.py) · [B pilot archive](../results/b-pilot/README.md)

### B tuning selected the same optimizer settings for both methods

The L40S tuning pilot ran 16 updates per candidate on each of two tuning seeds with validation only.
The tilted fixed recipe and interval-four variance policy each selected matrix learning rate 0.25
and momentum 0.90 by mean best validation loss. At equal draws, the paired adaptive minus fixed
loss change was +0.00303 ± 0.00786. Under the fixed recipe's modeled dense-executed FLOP cap, the
change was +0.02297 ± 0.03605. Both adaptive runs used step 14 under the cap. Both fixed runs used
step 16. The cap compares saved evaluations and leaves unused work when no later checkpoint fits.
The deviations are sample SDs across two training seeds. Reserved seeds will test the selected settings.
[B tuning protocol and results](../results/tuning-verification/native/README.md#b-equal-draw-and-executed-flop-comparisons) · [Reserved-seed comparison](REMAINING.md#work-packages)

### C saves suffix rows, with mixed gradient quality

On the initialized FP32 toy model, with 32 forward passes and chunk size eight, the mean writers/hidden
cosines were 0.313/0.317 for Hadamard, 0.218/0.255 for Rademacher, and 0.365/0.391 for separate
perturbations with half the draws (Separate/2). The comparison used block 0, batch 8 × context 64, and 16 perturbation seeds. It
reports across-seed mean cosine without timing warm-up. The historical CPU hardware model is unrecorded. A code sequence
reuses one noise direction per group across its rows, so sharing forwards can also reduce the number
of independent directions sampled.
[CPU comparison](TODO.md#track-3--perturb-several-groups-at-once-and-untangle-them-c--built-and-cpu-tested-first-result-is-negative) · [CPU diagnostic](../new_implementation/multiplex_experiment.py)

On L40S, a representative matched comparison at block 3, σ 0.2, and chunk size eight illustrates the
dependence on weights. Hadamard and Separate/2 each used 16 suffix rows. Hadamard used four
independent Gaussian directions per group, and Separate/2 used eight. The mean paired change in signed
layer cosine was **−0.051 ± 0.019** at initialization and **+0.038 ± 0.024** on the
validation-selected 1M backprop checkpoint; ± denotes sample SD across perturbation seeds. The separate frozen calibration measured ordinary host
medians of 7.863 s for matched fixed and 5.105 s for Hadamard, with direct forward rows dropping
from 256 to 144. Both experiments used frozen weights. The role of bf16 rounding and the loss at
matched training cost remain open.
[Frozen quality and work ledger](../results/multiplex-pilot-verification/README.md) · [Frozen timing and traces](../results/gpu-calibration/README.md)

The fixed-allocation gradient ladder also shows why population and checkpoint matter. Raising the
population from 256 to 16,384 increased mean MLP cosine from 0.162 to 0.774 at initialization and
from 0.134 to 0.515 at the trained checkpoint. The archive supports rebuilding figures for the full
tested ladder. Paper Figure 5 uses different checkpoints and a wider population range.
Exact agreement with the paper within noise remains unestablished.
[DUST paper](../literature/general/dust_qlabs_webpage.html) · [Ladder statistics and provenance](../results/gradient-quality-verification/README.md)

In the separate C learning-rate pilot, fixed-full, fixed-half, Hadamard, and Rademacher
each selected matrix learning rate 0.25 at momentum 0.95. Each case ran 16 updates on one L40S
per seed, with two tuning seeds and validation only. At the selected rate, Hadamard and Rademacher
increased mean best validation loss relative to fixed-half by 0.10310 and 0.01565, respectively,
across matched 16-update budgets with equal suffix rows and modeled training FLOPs. The paired
differences had sample SDs of
0.17113 and 0.03207 across the two seeds. The short pilot establishes no coded winner.
[C tuning controls and seed-level evidence](../results/tuning-verification/native/README.md#c-same-rate-controls)

The higher-rate frozen pilot compared three groupings, including a hub and adjacent blocks,
on initialized and 1M backprop weights. With 24 suffix rows, H4 used six Gaussian directions
per group and H8 used three. H4 had higher mean cosine than the row-matched separate control in
each matrix-gradient and hub activation-error comparison. H8 fell below the separate control at
initialization and exceeded it after backprop. H4 aliases some quadratic cross-group terms. H8
cancels those terms and also uses fewer directions, so the pilot varies both factors together. In the adjacent-block grouping the separate control starts
some rows one block later, so equal rows represent different modeled work. The comparisons used
eight perturbation seeds per cell on one frozen batch.
[Higher-rate pilot and work ledger](../results/multiplex-code-rates-verification/README.md)

### D passes recovery checks and shows mixed frozen alignment

On a single L40S, fixed C matched D with allocation frozen for both code kinds. Variance and
agreement runs changed allocations and resumed with exact untimed state and history. Native
NCCL verification on two L40S GPUs passed fixed-control comparisons and adaptive recovery checks
with and without coding on a custom legal world-two recipe. The checks cover interrupted runs,
staging and publication failures, a rank payload hash mismatch, and reopening completed runs.
They establish functional behavior on the tested recipe.
[D CUDA archive](../results/adaptive-multiplexing-verification/gpu/README.md) · [Two-L40S NCCL verification](../results/distributed-validation-verification/gpu/README.md) · [CPU Gloo verification](../results/distributed-validation-verification/README.md)

In the L40S frozen pilot, D Hadamard variance increased mean-group cosine over fixed C Hadamard
by 0.0179 ± 0.0173 at initialization and 0.0071 ± 0.0211 after 1M backprop. Mean MLP cosine fell
by 0.0100 ± 0.0048 and 0.0257 ± 0.0041, respectively. These paired differences use sample SD across
eight perturbation seeds per state. Each state used one frozen batch and a strict FP32 reference.
D versus B changes both coded replay and the constraint that ties writer and hidden allocations.
Ordinary estimate timings exclude calibration. Another GPU job shared the host in the last 182
seconds, and the per-sample records lack wall timestamps to exclude the affected samples.
The frozen comparison measures gradient alignment and estimate time under these conditions.
D's held-out loss and total training cost remain open.
[Frozen D protocol and paired comparisons](../results/adaptive-multiplex-pilot-verification/README.md)

### Native timelines show sustained GPU activity

Five fixed-order L40S cases used five ordinary estimates after three warm-ups and one separate
capture per case in each of Kineto and Nsight Systems. Kineto linked efficient SDPA to CUDA
kernels for these workloads. Nsight Systems recorded 98.81% to 99.23% GPU activity across the
captured estimate windows. Direct perturbation replay accounted for 59.0% to 73.5% of GPU busy
time. Host API durations overlap GPU activity. Other GPU jobs ran concurrently on the same host.
The counter collection attempt returned `ERR_NVGPUCTRPERM`. Compute versus memory-bandwidth
attribution remains unresolved on the tested allocation. These later timelines leave the earlier training backend unknown.
[Native timelines and capture conditions](../results/nsys-verification/README.md) · [Counter permission record](../results/nsys-verification/counter-permission/README.md) · [Nsight runner](../README.md#matched-nsight-systems-capture)

## Limits and remaining experiments

- The reserved-seed B comparison will evaluate the selected settings at equal draw budgets,
  compare observed checkpoints under modeled FLOP caps, and record unmet common loss targets.
  [Work packages](REMAINING.md#work-packages)
- The bounded D training comparison will measure held-out loss, applied draws, suffix rows, and
  update time against fixed and adaptive controls.
  [Work packages](REMAINING.md#work-packages)
- The full 10M fixed A and backprop controls and the 10M frozen quality ladder remain pending.
  The ladder will support a descriptive comparison with the paper. Exact agreement within noise
  remains pending until the paper's checkpoints, diagnostic batch, and uncertainty estimates are
  available. Final budget and multiplexing figures depend on audited artifacts.
  [Scope and completion gates](REMAINING.md) · [Paper comparison checklist](TODO.md#validation--todo-needs-gpu-time)
- Local checks caught variance NaNs, complex cosine-fit ceilings, per-block draw count errors, FP32
  cosine values above one, a CUDA probe dtype mismatch, and CUDA generator restore errors.
  Corrections and evidence are recorded in the project checklist. Hosted CI verification is
  explicitly deferred.
  [Project checklist](TODO.md) · [CPU workflow status](../README.md#cpu-tests)

Insomnia L40S runs supersede the proposed GCP A100 setup. Scope excludes smaller research models,
attention-backend changes, compilation, CUDA Graphs, population vectorization, fusion, and a linear
credit scan. The GitHub repo is public. The report uses saved metrics, reproducible plots, and
offline logs. The project excludes online W&B publication.
[Scope decisions](REMAINING.md#scope-decisions) · [GitHub repository](https://github.com/nikaslukyanov/dust)

## Reproduce the CPU demo and archived evidence

From the repository root, use Python 3.11 or newer and a CPU build of PyTorch 2.10.0. These commands
use synthetic data and fresh directories. Compare fixed C against interval-zero D, then resume a
variance run after an allocation decision. The run directories contain the applied recipes, metrics,
and checkpoints.
[CPU verification](../results/adaptive-multiplexing-verification/README.md)

```bash
demo=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard \
    --steps 3 --output "$demo/c"
python -B dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard \
    --adaptive --allocation-interval 0 --steps 3 --output "$demo/d-measure"
python -B dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard \
    --adaptive --allocation-policy variance --allocation-objective gradient \
    --allocation-interval 1 --steps 2 --checkpoint-interval 2 --output "$demo/d"
python -B dust.py --toy --toy-scale 4 --device cpu --multiplex hadamard \
    --adaptive --allocation-policy variance --allocation-objective gradient \
    --allocation-interval 1 --steps 3 --checkpoint-interval 2 --resume --output "$demo/d"
```

With a full Git checkout and Python 3.11 or newer, verify the saved A/B and C evidence with the
standard library. Install the separate plotting dependency to regenerate the A/B and frozen-ladder
plots. The plot command rechecks both of its inputs.
[A/B verification](../results/ab-three-seed/README.md#evidence-and-verification) · [C verification](../results/multiplex-pilot-verification/README.md#verify-the-archive) · [Plot options](../README.md#rebuild-the-archived-experiment-figures)

```bash
proof=$(mktemp -d)
python -B results/ab-three-seed/verify_records.py > "$proof/ab.json" &&
    cmp "$proof/ab.json" results/ab-three-seed/independent-audit.json
python -IB results/multiplex-pilot-verification/verify_pilot.py > "$proof/c.json" &&
    cmp "$proof/c.json" results/multiplex-pilot-verification/summary.json
python -m pip install -r requirements-plots.txt
python -B scripts/plot_experiments.py --output "$proof/plots"
```

The native archives provide separate audit and reproduction commands.
[Tuning](../results/tuning-verification/native/README.md#verify-the-archive) · [Nsight Systems](../results/nsys-verification/README.md#verify-or-reproduce-the-archive) · [Higher code rates](../results/multiplex-code-rates-verification/README.md#verify-or-reproduce) · [Frozen D](../results/adaptive-multiplex-pilot-verification/README.md#calibration-cost-and-verification) · [NCCL](../results/distributed-validation-verification/gpu/README.md#reproduce-the-archive-audit) · [B and C pilot figures](../README.md#rebuild-the-b-and-c-pilot-figures)
