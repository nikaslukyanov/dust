# Compute-Efficient DUST: Adaptive Population Allocation and Structured Perturbation Multiplexing

Team 27 · Nikas Lukyanov (nl2951), David Fu (dyf2101), Junyang Ma (jm5914), Patrick Shen (pts2125),
Srabon Nath (skn2134). The team has no assigned individual roles and shares responsibility for
implementation, experiments, and reporting.
[Course checklist](TODO.md#mid-point-report--todo-course-template-one-item-per-required-section)

Cached suffix replay cut median training-step time by **13.54% ± 0.13 percentage points** across
three seeds, with similar observed held-out losses. At equal draws, the tuned adaptive B run was
slower and had higher validation loss than its fixed control on all three reserved seeds.
Coded replay reduced the work of suffix forwards, with a short-run loss penalty. In bounded
training, fixed C beat adaptive D in validation loss, modeled work, and training time on all
three seeds. The validation and cost results supported keeping stock fixed DUST and backprop
for the 10M comparison. Backprop used about 1/88 of the update time and achieved lower held-out
loss. The local 10M gradient ladder and the published fits increased at every tested population,
with signed differences across layer types.
[Baseline](../results/baseline-three-seed/README.md) · [Final training](../results/final-training-verification/README.md) · [10M gradient quality](../results/quality-10m-verification/README.md) · [Figures](../results/report-figures/README.md)

## Hypothesis and methods

We tested whether adaptive allocation (B), coded multiplexing (C), or their combination (D) can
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
3.11.5 and PyTorch 2.10.0 with CUDA 12.8. Training uses bf16 autocast. The training logs leave the
scaled dot-product attention (SDPA) kernel unidentified. The prepared 10M-token data
shares the held-out splits. The Slurm records show some overlapping jobs, and host exclusivity
is unknown.
[Baseline environments and data manifest](../results/baseline-three-seed/README.md) · [A/B runtime and data](../results/ab-three-seed/README.md) · [Data preparation](../EXPERIMENTS.md#data)

| Evidence | Repetition and timing protocol |
|---|---|
| [Full replay, A, and backprop](../results/baseline-three-seed/README.md) and [stock A/B](../results/ab-three-seed/README.md) | One run per method per seed, three training seeds. Each run has 61 updates. Step summaries keep 58 updates after three warm-ups. Total update time includes all 61 and excludes validation and checkpoint writes. Loss uses the test evaluation of the validation-selected checkpoint. |
| [B budget pilot](../results/b-pilot/README.md) | Same L40S, model, batch, context and bf16 path. SDPA kernel unknown. One run per case per seed, two training seeds, 16 updates and 262,144 training tokens per case. Step summaries keep 13 updates after three warm-ups. Evaluation uses 544 validation sequences and no test sequences. |
| [Final training](../results/final-training-verification/README.md) | Three paired training seeds per campaign. Selected B runs 61 updates, bounded A/B/C/D runs 16, and the 10M controls run 610. The training sets contribute 999,424, 262,144, and 9,994,240 prediction tokens per case, respectively. Host and CUDA-event step summaries discard three warm-ups and keep 58, 13, and 607 updates. Training totals include all updates and exclude evaluation and checkpoint writes. All cases evaluate 544 sequences per held-out split. Test loss uses the first checkpoint with minimum observed validation loss. |
| [Frozen 10M gradient ladder](../results/quality-10m-verification/README.md) | One L40S, bf16 DUST and strict FP32 backprop on the same eight training sequences. One discarded warm-up and three perturbation seeds per population. One fixed checkpoint and batch. SDPA kernel unidentified. |
| [Frozen gradient ladder](../results/gradient-quality-verification/README.md) | One L40S per state. The DUST estimate uses bf16 and the reference uses strict FP32 backprop. SDPA kernel unknown. One warm-up and three perturbation seeds per population on a fixed batch and model state. |
| [Frozen multiplexing](../results/multiplex-pilot-verification/README.md) | One L40S, bf16 estimates, strict FP32 reference, SDPA kernel unknown. Three warm-ups and 16 paired perturbation seeds per cell on a fixed batch and state. The seed varies the Gaussian draws. |
| [Frozen trace calibration](../results/gpu-calibration/README.md) | One L40S, bf16, efficient SDPA confirmed by linked operators and kernels. Five retained estimates after three warm-ups and one separate Kineto capture per case. All cases ran in one allocation on the same initialized model and batch. |
| [D functional check](../results/adaptive-multiplexing-verification/gpu/README.md) | One L40S, deterministic CUDA algorithms, bf16 autocast, SDPA kernel unknown. Single-seed frozen comparisons and three-update training and recovery cases, using the first eight rows of each held-out split. Timing warm-up is inapplicable to the equality checks. |

`profiling.py` records `dust/<phase>` annotations with `torch.profiler`. `accounting.py` summarizes
host and CUDA-event timings with median, p10, and p90. `gradient_check.py` measures gradient cosine,
empirical bias, and variance against backprop. `compare_runs.py` compares per-step `metrics.jsonl`
records, and `tracking.py` captured offline W&B logs for the baseline. The offline Kineto reducer
counts unique GPU activity intervals and idle gaps. `roofline.py` models split measurement, coded
replay, and their combination in D. It also reports model FLOP utilization and Amdahl estimates. The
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
The deviations are sample SDs across two training seeds.
[B tuning protocol and results](../results/tuning-verification/native/README.md#b-equal-draw-and-executed-flop-comparisons)

### Tuned adaptive B loses on all three reserved seeds

Fixed B128 tilted and interval-four variance used 90,768 total draws per seed across 61 updates
on seeds 42, 43, and 44. Both used matrix learning rate 0.25 and momentum 0.90. The table reports
adaptive minus fixed, as the mean ± sample SD of the three paired contrasts. Cost changes are
relative to the fixed case within each seed. The modeled counts use the applied allocations.
[Verified selected B results](../results/final-training-verification/README.md)

| Best validation loss | Selected test loss | Training time | Needed FLOPs | Dense-executed FLOPs |
|---:|---:|---:|---:|---:|
| +0.01849 ± 0.01319 | +0.01968 ± 0.01338 | +0.99% ± 0.08 pp | +0.680% ± 0.000 pp | +0.666% ± 0.000 pp |

The fixed and adaptive mean warmed host medians were 4.208 s and 4.250 s, respectively.
The best adaptive checkpoint within the fixed run's final modeled executed-FLOP cap was step 60
in each seed. Fixed selected step 61. The paired validation gap increased to +0.03433 ± 0.00687
within that cap. All three adaptive runs missed their seed's fixed validation target. These
results did not support carrying adaptive B to 10M.
[Saved B summary](../results/final-training-verification/archive/b-selected/campaign/summary.json)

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
from 256 to 144. Both experiments used frozen weights. The effect of bf16 rounding remains unresolved.
[Frozen quality and work ledger](../results/multiplex-pilot-verification/README.md) · [Frozen timing and traces](../results/gpu-calibration/README.md)

The fixed-allocation gradient ladder also shows why population and checkpoint matter. Raising the
population from 256 to 16,384 increased mean MLP cosine from 0.162 to 0.774 at initialization and
from 0.134 to 0.515 at the trained checkpoint. The archive supports rebuilding figures for the full
tested ladder. The 10M comparison below uses four populations shared with paper Figure 5.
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
[Frozen D protocol and paired comparisons](../results/adaptive-multiplex-pilot-verification/README.md)

### Fixed C beats adaptive D on all three training seeds

The bounded 16-update comparison used a custom fixed A recipe and matched starting counts for
agreement B, fixed Hadamard C, and Hadamard with agreement allocation D. All cases used 1,616
total recipe draws per update. Custom A and B each replayed 256 direct suffix rows per update, C
replayed 152, and D replayed 152 to 184 as its allocations changed. Coded rows can reuse Gaussian directions.
D versus C compares adaptive
allocation within Hadamard replay. D versus B changes both coding and the allocation constraints.
The table reports case minus control as mean ± sample SD across seeds 95, 96, and 97.
[Verified bounded D results](../results/final-training-verification/README.md)

| Case vs. control | Best validation loss | Selected test loss | Training time | Needed FLOPs | Dense-executed FLOPs |
|---|---:|---:|---:|---:|---:|
| B vs. custom A | +0.02709 ± 0.00836 | +0.02633 ± 0.00822 | −5.88% ± 0.62 pp | −7.21% ± 0.62 pp | −7.18% ± 0.62 pp |
| C vs. custom A | +0.08571 ± 0.07537 | +0.08850 ± 0.07671 | −31.63% ± 0.31 pp | −35.01% ± 0.00 pp | −33.84% ± 0.00 pp |
| D vs. C | +0.05882 ± 0.04539 | +0.05946 ± 0.04796 | +2.23% ± 0.58 pp | +1.15% ± 0.66 pp | +0.87% ± 0.63 pp |
| D vs. B | +0.11744 ± 0.08922 | +0.12163 ± 0.09194 | −25.74% ± 0.64 pp | −29.15% ± 0.72 pp | −28.10% ± 0.72 pp |

The mean warmed host medians for A, B, C, and D were 7.275 s, 6.636 s, 4.969 s, and 5.094 s.
Within C's final modeled executed FLOPs, D's best saved validation loss was higher for each
seed by 0.16484, 0.05342, and 0.10667. The mean gap was +0.10831 ± 0.05573. D reached C's
seed-specific validation target on zero of three seeds. C also used less time and fewer
modeled FLOPs over 16 updates in every seed. The validation and cost gate ruled out a longer D run.
The separate equal-work C tuning pilot established no coded winner to advance to 10M.
[Saved A/B/C/D summary](../results/final-training-verification/archive/d-training/campaign/summary.json) · [Matched-work C tuning](../results/tuning-verification/native/README.md#c-same-rate-controls) · [Applied allocation and suffix work](../results/report-figures/allocation-history.png)

### Backprop beats stock fixed DUST at 10M tokens

Stock cached-suffix DUST used K=256, matrix learning rate 0.175, and momentum 0.95. Backprop SGD
used learning rate 0.20 and momentum 0.95. Each pair used the same seed, model, and shuffled
training rows. The table gives means ± sample SD across three seeds. The modeled FLOPs in
petaFLOPs (10¹⁵ FLOPs) are full-run totals and identical across seeds within each method.
[Verified 610-update results](../results/final-training-verification/README.md)

| Method | Best validation loss | Selected test loss | Training time, s | Warmed host median, s | Needed / dense-executed petaFLOPs |
|---|---:|---:|---:|---:|---:|
| Stock fixed DUST | 5.24286 ± 0.00273 | 5.23187 ± 0.00284 | 4,912.23 ± 21.69 | 8.054 ± 0.033 | 163.891 / 217.014 |
| Backprop SGD | 5.00327 ± 0.02397 | 4.98961 ± 0.02316 | 56.08 ± 0.53 | 0.0913 ± 0.0006 | 2.044 / 2.641 |

DUST minus backprop gave paired gaps of +0.23959 ± 0.02164 in validation and +0.24226 ± 0.02082
in selected test loss. DUST used 87.60 ± 0.46 times the training time, 80.19 times the modeled
needed FLOPs, and 82.17 times the modeled dense-executed FLOPs. The final backprop work cap
included only the first saved DUST evaluation in each seed. The corresponding validation gap
was +3.19627 ± 0.02120. No DUST run reached its paired backprop validation target.
[Saved 10M summary](../results/final-training-verification/archive/controls-10m/campaign/summary.json) · [Training trajectories and paired results](../results/report-figures/training-comparisons.png) · [Compute caps and target attainment](../results/report-figures/observed-budgets.png)

### The 10M gradient ladder follows the published direction, with layer-specific offsets

The ladder freezes the independently audited seed 43 backprop checkpoint selected at step 610.
It uses the first eight verified `train_1M.pt` rows. Both the bf16 DUST estimate and the strict FP32
reference use that batch. Each layer type weights its defined matrix cosines equally.
The local mean and the published 10M fitted curve increase between adjacent tested populations
for MLP, Q, K, V, and the language-model head. Local Q, K, and V are below the fitted ordinates
through 4,096 and above them at 16,384. The largest absolute gap is +0.11900 for V at 16,384.
The head stays above the fit by +0.00126 to +0.01748. MLP is above the fit at 1,024 and below
it at the other three populations.
[All 20 comparisons and the extraction command](../results/quality-10m-verification/README.md#figure-5-comparison)

The paper curves are fitted values digitized from the archived SVG. One vertical coordinate step
is about 0.00053 cosine. That scale describes digitization precision. The three local perturbation
seeds measure variability at one fixed checkpoint and batch. The paper's exact checkpoint,
diagnostic batch, and replicate uncertainty are unavailable, so agreement within noise remains
an external dependency.
[Protocol and paper comparability](../results/quality-10m-verification/README.md)

![Local gradient cosines and published Figure 5 fits by layer type, with signed local-minus-paper differences](../results/report-figures/gradient-quality-10m.png)

### A different reward baseline lowers loss at population 256

Stock DUST centers each direct draw on its chunk's mean reward. At population 256 a chunk holds two
draws, so that mean is noisy. Two alternatives that do not depend on the current draw cut estimator
variance by 37–49% in the writer, hidden and embedding groups of two frozen checkpoints. In training
(1M tokens, 61 updates, three paired seeds) both lowered test loss on every seed at identical modeled
FLOPs and training time within 0.1%. Values are means ± sample SD of paired deltas against stock.
The `running` comparison passed a rule fixed before launch. The learning rate was not retuned, and
frozen gains are much smaller at populations 1,024 and 4,096.
[Training evidence](../results/p2-training/README.md) · [Frozen diagnostics](../results/p2-reward-baselines/README.md)

| Reward baseline | Δ best validation | Δ test | Seeds improved |
|---|---:|---:|---:|
| `running`: mean of earlier chunks | −0.0581 ± 0.0127 | −0.0571 ± 0.0125 | 3/3 |
| `clean`: no centering | −0.0645 ± 0.0103 | −0.0643 ± 0.0102 | 3/3 |

### Native timelines show sustained GPU activity

Five fixed-order L40S cases used five ordinary estimates after three warm-ups and one separate
capture per case in each of Kineto and Nsight Systems. Kineto linked efficient SDPA to CUDA
kernels for these workloads. Nsight Systems recorded 98.81% to 99.23% GPU activity across the
captured estimate windows. Direct perturbation replay accounted for 59.0% to 73.5% of GPU busy
time. Host API durations overlap GPU activity. Other GPU jobs ran concurrently on the same host.
The counter collection attempt returned `ERR_NVGPUCTRPERM`. Compute versus memory-bandwidth
attribution remains unresolved on the tested allocation. These later timelines leave the earlier training backend unknown.
[Native timelines and capture conditions](../results/nsys-verification/README.md) · [Counter permission record](../results/nsys-verification/counter-permission/README.md) · [Nsight runner](../EXPERIMENTS.md#matched-nsight-systems-capture)

## Limits and remaining experiments

- The B, C, and D results describe the tested recipes and training horizons. The modeled FLOP
  caps use actual saved checkpoints at or below each control's final work. Some runs leave
  unused budget. Target counts use each control's best saved validation loss and the first
  observed crossing. Training time excludes validation. Test comparisons use each run's
  original validation-selected checkpoint.
  [Final training verification](../results/final-training-verification/README.md)
- The Nsight timeline investigation and the counter-permission probe are complete. The user
  approved deferring hardware-counter attribution until the cluster grants access.
  [Counter-permission record](../results/nsys-verification/counter-permission/README.md)
- Exact paper agreement within noise and hosted CI are also deferred by user decision. Local
  CPU verification and the descriptive 10M curve comparison are complete.
  [Completion status](REMAINING.md#external-dependencies) · [CPU workflow status](../EXPERIMENTS.md#cpu-tests)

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
[A/B verification](../results/ab-three-seed/README.md#evidence-and-verification) · [C verification](../results/multiplex-pilot-verification/README.md#verify-the-archive) · [Plot options](../EXPERIMENTS.md#rebuild-the-archived-experiment-figures)

```bash
proof=$(mktemp -d)
python -B results/ab-three-seed/verify_records.py > "$proof/ab.json" &&
    cmp "$proof/ab.json" results/ab-three-seed/independent-audit.json
python -IB results/multiplex-pilot-verification/verify_pilot.py > "$proof/c.json" &&
    cmp "$proof/c.json" results/multiplex-pilot-verification/summary.json
python -m pip install -r requirements-plots.txt
python -B scripts/plot_experiments.py --output "$proof/plots"
```

Verify the final training and 10M quality archives and rebuild the final figures with Python
3.11 or newer and the same plotting dependency.

```bash
python -B results/final-training-verification/verify_final_training.py > "$proof/final-training.json"
python -B results/quality-10m-verification/verify.py > "$proof/quality-10m.json"
python -B scripts/plot_final_experiments.py --output "$proof/final-plots"
```

The native archives provide separate audit and reproduction commands.
[Report figure archive](../results/report-figures/README.md) · [Tuning](../results/tuning-verification/native/README.md#verify-the-archive) · [Nsight Systems](../results/nsys-verification/README.md#verify-or-reproduce-the-archive) · [Higher code rates](../results/multiplex-code-rates-verification/README.md#verify-or-reproduce) · [Frozen D](../results/adaptive-multiplex-pilot-verification/README.md#calibration-cost-and-verification) · [NCCL](../results/distributed-validation-verification/gpu/README.md#reproduce-the-archive-audit) · [B and C pilot figures](../EXPERIMENTS.md#rebuild-the-b-and-c-pilot-figures)

## End-to-end time investigation status

The later hillclimb investigation is incomplete. Its runner compares the faithful
cached-suffix implementation, batch-four training, exact local-attention credit,
and a candidate under a common end-to-end time cap. It selects a validation checkpoint
only after durable completion. Preparation, cold compilation, evaluation, checkpoint
publication, and prior interrupted attempts count toward the cap.

Commit `3d24f2b` passed independent review with 67 focused tests. The committed CPU
campaign verified eight cases and 24 immutable receipts, paired summary arithmetic,
invalid-score rejection, and completed-run skipping. These checks establish runner
behavior, not native training quality or speed. The exact-credit path is a local-backprop
hybrid that uses DUST hub errors. It must be labeled separately from forward-only DUST.

The first RTX 3090 two-update comparison against the original code passed. The smoke
command exited zero. The final suffix report and allocation receipt remain unavailable
because cluster connections failed. Its 510 GPU-second reservation remains charged
conservatively until reconciliation. Native calibration, development search, and
three-seed confirmation remain pending. No improvement claim follows from this work yet.
[Runner usage](../EXPERIMENTS.md#paired-end-to-end-time-campaign) · [Remaining work](TODO.md#end-to-end-time-hillclimb)
