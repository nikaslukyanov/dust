<a id="dust-project--analysis-of-results-so-far"></a>

# DUST project — analysis of results

Findings from runs. Raw evidence is in `results/`. Early entries retain the conclusions and
open questions at the time of each run. See the [native findings below](#completed-native-experiments)
and the [work package status](REMAINING.md#work-packages) for current conclusions and open items.

---

## Run 1 — GPU baseline (Patrick, 2026-11-13)

Slurm job 13891039. 1 × NVIDIA L40S (48 GB), torch 2.10.0+cu128, bf16 autocast. 1M tokens,
population 256, seed 42, batch 8 × 2,048, 61 steps per run, first 3 steps discarded. Full replay
then cached suffix, same GPU. Merged in PR #8; evidence and full report in `results/baseline-test/`.

| | full replay | cached suffix | change |
|---|---|---|---|
| median step time | 9.319 s | 8.061 s | −13.5% |
| training time | 568.3 s | 491.7 s | −76.6 s |
| analytic FLOPs / step | 3.567e14 | 3.016e14 | −15.5% |
| best val / test at best val | 6.0755 / 6.0605 | 6.0752 / 6.0601 | same within 0.006% |
| peak training memory | 6.63 GiB | 6.63 GiB | none |

### What it told us

- **Cached suffix (A) works on GPU.** −13.5% step time for −15.5% FLOPs.
- **Loss unchanged.** Max validation difference 1.3e-3 over 33 evaluations; not bit-identical under
  bf16 (bit-identical holds on CPU fp32 only).
- **No memory saving.** Peak 6.63 GiB in both modes.
- **Direct draws dominate.** Suffix step 8.06 s = direct 5.82 (72%), hubs 0.59, local 0.57,
  scalars 0.47, embedding 0.30, head 0.28, clean 0.03. Savings came only from direct (−15.3%) and
  hubs (−25.8%).
- **Batch scaling.** Doubling the batch raised step time from 8.04 to 17.58 s, a ratio of 2.19.
  The preflight classified this as `gpu-bound`. The scaling check leaves the limiting resource
  unresolved. [Preflight result](../results/baseline-test/preflight/preflight.json)
- **All six preflight checks passed**, including resume (weights and generator state identical).
- Mean gradient-probe cosine vs backprop: 0.238 at population 256 (both modes).

### Caveats

- One seed, one repetition, full replay always ran first.
- The sbatch constraint allowed `h100|l40s|l40|A6000`; this run happened to land on an L40S.
- This run did not measure the attention (SDPA) backend. Its L40S roofline below provides a
  historical hypothesis. Later captures cover separate workloads.
  [Native timelines](#native-timelines-and-counter-access)
- Not covered: backprop reference, W&B, B / C / D.

### Roofline on the L40S (added 2026-11-18)

`roofline.py` uses the L40S datasheet rates of 362 dense bf16 TFLOP/s and 864 GB/s to model
idealized timing floors. The measured times come from run 1.

| | predicted floor | measured | measured ÷ floor |
|---|---|---|---|
| cached suffix, `efficient` attention kernel | 5.23 s | 8.06 s | 1.54 |
| cached suffix, `math` attention kernel | 14.33 s | 8.06 s | 0.56 |
| full replay, `efficient` kernel | 5.97 s | 9.32 s | 1.56 |
| suffix saving | 12.3% | 13.5% | |

- **The kernel is not established by these timings.** The `math` model overpredicts the measured
  time, suggesting `efficient` as a hypothesis. This analytic roofline is not a calibrated hardware
  bound, so it cannot rule out a backend by itself; confirm with the profiler. The earlier A100
  comparison used different hardware and cannot identify the L40S kernel either.
- **Modeled memory traffic.** The model assigns 91% of the time to memory traffic from rotary
  embeddings, norms, and elementwise operations. Weights account for 0.6% of modeled bytes.
- **MFU ≈ 12%:** 3.54e14 executed FLOPs / 8.06 s = 44 TFLOP/s of 362. The model's best case is 18.6%.

### FLOP counts (added 2026-11-18)

Run 1 logged one mixed attention count (3.016e14 FLOPs/step, suffix). The code now logs two:
- **needed** (`flops`): only the word pairs attention is allowed to use. 2.68e14 per suffix step.
- **executed** (`flops_executed`): the dense-attention count used by the model and checked against
  PyTorch's FlopCounterMode. 3.54e14. This remains an analytic count, not hardware-counter evidence.

The two conventions imply ~24% nominal mask overhead in the dense count. Suffix saving is 16.0% under
both counts. Use *needed* to compare methods, *executed* for MFU and timing.
- Measured is ~1.55× the floor in both modes, so the suffix saving is close to what the model predicts.

---

## Run 2 — three-seed baseline and backprop reference (Patrick, 2026-11-18)

GPU jobs 13991787/13991788/13991789 completed with exit 0 on L40S GPUs. Each seed (42/43/44) ran
full replay, cached suffix, and backprop at 999,424 training tokens; the DUST execution order was
full-first / suffix-first / full-first. Source commit `0723bba`. Full report, raw records, hashes,
and Slurm provenance: [`results/baseline-three-seed/`](../results/baseline-three-seed/README.md).

| Metric, mean ± sample SD across seeds | Full replay | Cached suffix | Backprop SGD |
|---|---:|---:|---:|
| Per-run median step time, seconds | 9.273 ± 0.095 | 8.018 ± 0.077 | 0.0923 ± 0.0005 |
| Best validation loss | 6.08209 ± 0.01450 | 6.08133 ± 0.01468 | 5.95511 ± 0.00163 |
| Test loss at best validation | 6.06783 ± 0.01338 | 6.06719 ± 0.01364 | 5.94234 ± 0.00325 |
| Peak training memory, GiB | 6.6305 | 6.6305 | 4.8762 |

- Paired step-time reduction: **13.54% ± 0.13 percentage points**, range 13.39–13.65%. These are
  seed-level standard deviations, not confidence intervals. Step medians discard the first three
  updates; all nine runs completed 61 updates and selected the final checkpoint by validation loss.
- Largest absolute validation difference between the DUST modes: **0.003874**, over 99 paired
  evaluations. Selected-checkpoint test losses differ by at most **0.001517**. This supports similar
  observed learning behavior; it is not a formal equivalence test or evidence that suffix improves loss.
- Backprop is the quality and compute reference, and performed better on both here. This sweep
  establishes the suffix benefit within DUST; B/C/D still need their own experiments.
- All 18 GPU preflight checks passed. Setup passed 26 CPU tests, and the full audit suite passed
  **144 tests**. Raw histories, checkpoint selection, data/source hashes, cumulative counters, and
  nine distinct offline W&B artifacts were audited. No training rerun was necessary.
- Allocated GPU time: **1.47444 GPU-hours** across the three concurrent jobs; training updates alone:
  **0.88418 GPU-hours**. Each job took 29m16s–29m43s including preflight and evaluation.
- The run saved offline W&B logs under `dust-hpml`. Online publication is outside the current scope.
  This sweep did not measure its SDPA backend or vary the hardware, model, or population.
  [Scope decisions](REMAINING.md#scope-decisions) · [Native timelines](#native-timelines-and-counter-access)

## Frozen-model diagnostics — verified 2026-11-28

Final profile job `14161455` and quality job `14161456` completed on one L40S at source `87ac6d3`.
The [verification record](../results/gpu-diagnostics-verification/README.md) includes source and data
hashes, raw summaries, the profiler table, and the trace location. This run used an initialized
model, seed 42, batch 8 by context 2,048, and the stock population-256 recipe.

The trace identifies memory-efficient SDPA and 1,160 linked CUTLASS bf16 attention kernels for
this run. It does not establish the backend of the earlier baseline jobs. Five unprofiled estimates
after three warm-ups had median CUDA-event time 8.00552 seconds, range 7.97185 to 8.03794 seconds.
Profiler timings are separate. Schema 2 reports CPU phase durations and CUDA annotation spans
because PyTorch 2.10's inclusive device totals can duplicate kernel charges on host overhead.

The quality check passed independent recomputation of 41 summary metrics across perturbation
seeds 0 and 1 against a strict FP32 chunked reference. This diagnostic covered population 256.
The later ladders extend the coverage to four populations at initialized and 1M-trained weights.
The trace also identified local attention baseline recomputes omitted from the analytic cost model.
[Population ladder evidence](../results/gradient-quality-verification/README.md).

## Local attention accounting — corrected 2026-11-28

`DUST.local_errors` computes one clean attention baseline per eligible group and layer on every
rank before processing perturbations. The analytic model counted only perturbation draws. Native
PyTorch 2.10 math SDPA reproduced the missing work; the roofline already included it. Each local
group now costs `(draws + world) × attention FLOPs` per eligible layer. Draw budgets and training
mathematics are unchanged.

For the stock one-GPU 1M-token, population-256 recipe at batch 8 and context 2,048, this adds
911,254,487,040 needed FLOPs and 2,199,023,255,552 dense-executed FLOPs per update. The revised totals
are 268,673,424,031,744 and 355,760,731,062,272, increases of 0.3403% and 0.6220%. The 32 clean
baseline calls plus 164 perturbation calls match the completed L40S trace. These estimates still
exclude local score, credit, and weight-gradient contractions, along with lower-order elementwise
operations. They are not full hardware instruction counts.

New costs and DUST checkpoints identify `local-attention-baselines-v1`. Each rank rejects missing or
different accounting versions before its own log writes or W&B initialization. This does not make
rejection atomic across a manually mixed set of rank checkpoints. Old A/B campaigns remain
bound to their source snapshots. The historical FLOP and MFU values above and in archived reports
remain as recorded; the correction makes no timing or quality claim. See the
[verification record](../results/local-attention-accounting-verification/README.md) for native SDPA,
CPU resume, compatibility checks, and exact commands.

## Stock fixed versus adaptive allocation on L40S

The three-seed campaign at `f145cd2` completed all 21 cases with cached suffix, 61 updates,
999,424 FineWeb training tokens, and 256 direct-loss draws per update. All cases used the same
SGD settings. Stock fixed allocation is the primary control. The two measurement-only cases
each have a fixed control with the same effective recipe and identical analytic cost histories.
[Full results and evidence](../results/ab-three-seed/README.md).

Both adaptive policies increased validation and selected-checkpoint test loss in every seed.
The mean paired test-loss increases were 0.09259 ± 0.01492 for variance and 0.20977 ± 0.05074 for
agreement. Agreement reduced analytic needed FLOPs by 20.04% ± 1.42 percentage points and
recorded training time by 17.18% ± 1.57 percentage points. Variance increased them by
3.99% and 2.66% on average. The deviations are sample standard deviations across three training
seeds. Measurement-only training took 0.74% more time for variance and 0.83% more for agreement
on average. These are descriptive timing differences under the tested configuration. Smaller
budgets, interval changes, and optimizer settings were examined in later pilots. The
[reserved-seed comparison](#selected-b-on-reserved-seeds) and the [10M controls](#full-10m-controls)
use different recipes and training horizons.
[B budget pilot](../results/b-pilot/README.md) · [Optimizer tuning](#validation-only-b-and-c-tuning)
[Seed-level comparisons and allocation history](../results/ab-three-seed/independent-audit.json).

Recovery reused nine finished cases and resumed three at step 10. The retained training update
timers sum to 2.76026 GPU-hours. Slurm allocated 1.58694 GPU-hours to the failed jobs and 1.81222
GPU-hours to the replacements, totaling 3.39917 GPU-hours. The cluster CPU audit opened all 21
full checkpoint sets. The independent local audit verified archived records, receipts, and
arithmetic. A second test evaluation was outside both audits.
[Checkpoint audit](../results/ab-three-seed/checkpoints.json) · [Slurm accounting](../results/ab-three-seed/slurm-accounting.txt).

## Matched L40S estimate calibration, 2026-11-29

One L40S allocation ran stock, matched, split, Hadamard, and Rademacher in fixed order with
seed 42 and one frozen batch. The five ordinary host timing medians were 8.043, 7.863, 7.909,
5.105, and 5.103 s respectively. All five separately profiled estimates linked efficient SDPA
operators to their CUDA kernels. The coded recipes used 144 direct forward rows compared with
256 in the other cases. The trace-derived host issue model undershot the five estimate windows
by 1.699 to 2.666 s. The traces record GPU activity and idle intervals but leave compute, DRAM, and host-launch
causation unresolved. The fixed-batch estimates do not establish relative training performance.
[L40S calibration record](../results/gpu-calibration/README.md)

## Completed native experiments

### Validation-only B and C tuning

The fixed B128 tilted recipe and interval-four variance policy selected matrix learning rate 0.25
and momentum 0.90. At those settings, both used 23,808 total draws per run. The modeled
dense-executed cap compared adaptive step 14 with fixed step 16 and left unused adaptive budget.
For C, the four candidates selected matrix learning rate 0.25 at momentum 0.95. Hadamard and
Rademacher each used 256 direct draws and 144 suffix rows per update. Fixed-half used 144 direct
draws and matched the coded row and modeled FLOP counts. The model excludes code construction,
decoding, and reassembly. Each pilot used two training seeds and 16 updates. The C pilot
established no coded winner. The reserved-seed B campaign used the selected settings unchanged.
[Native tuning records](../results/tuning-verification/native/README.md)

### Higher code rates on frozen weights

Across initialization and the 1M backprop checkpoint, H4 had higher mean cosine than Separate/3
in all six matrix comparisons and both hub activation-error comparisons. H8 had lower mean
cosine than H4 in each. Equal suffix rows coupled H8's cross-term cancellation with fewer
Gaussian directions. Some separate rows start deeper in the adjacent-block comparison,
reducing modeled suffix FLOPs. Each comparison paired eight perturbation seeds on fixed
weights and inputs. The timings describe one allocation, with another GPU job on the same
node throughout.
[Higher-rate protocol and native contrasts](../results/multiplex-code-rates-verification/README.md)

### Frozen D and distributed recovery

D variance increased mean-group cosine and lowered MLP cosine relative to fixed C for both
code kinds and both frozen states. The variance recipes shifted embedding draws from 10 to
74 and increased modeled needed work from 155.766 to 194.084 TFLOPs per estimate. D versus B changes
coded replay and the tied writer-hidden allocation constraints together. The pilot used separate
seed sets for calibration and evaluation. The calibrated recipe stayed fixed during evaluation.
Another job shared the host in the last 182 seconds. The archived clock intervals have no
per-sample wall timestamp that would isolate the overlap. The
[bounded training comparison](#bounded-abcd-training) measures held-out loss and update time.
[Frozen D archive](../results/adaptive-multiplex-pilot-verification/README.md)

The NCCL verifier ran 24 two-rank launches with a custom legal recipe on two L40S GPUs. It checked
exact untimed recovery, separate rank RNG streams, rejection of a rank payload hash mismatch, and
preservation of a committed checkpoint during failed staging and publication. The functional
protocol did not assess scaling or held-out training quality.
[Native two-L40S proof](../results/distributed-validation-verification/gpu/README.md)

### Native timelines and counter access

The later L40S captures attributed the largest share of GPU busy time to direct replay. Most
interior idle time occurred after the next operation's issuing API had already returned.
The timelines leave the limiter unresolved. The later Nsight Compute collection attempt returned
`ERR_NVGPUCTRPERM`. The account lacked access to the hardware counters on the tested allocation.
These results leave the historical training SDPA backend unknown.
[Native Nsight Systems results](../results/nsys-verification/README.md) · [Counter permission record](../results/nsys-verification/counter-permission/README.md)

### Selected B on reserved seeds

The 61-update campaign held total recipe draws fixed at 90,768 total per run. Adaptive variance increased
modeled executed FLOPs by 0.666% on each seed and increased training time by 0.99% ± 0.08 percentage
points across seeds. Best validation loss rose by 0.01849 ± 0.01319. Within the fixed run's final
modeled executed-FLOP budget, fixed selected step 61, and adaptive selected step 60 on all seeds.
The gap widened to 0.03433 ± 0.00687. None of the three adaptive runs reached the corresponding
fixed validation target. The measured quality and cost support keeping fixed allocation at 10M.
[Selected B evidence](../results/final-training-verification/README.md) · [Paired results in the report](REPORT.md#tuned-adaptive-b-loses-on-all-three-reserved-seeds)

### Bounded A/B/C/D training

The 16-update campaign used a custom fixed A with the same 1,616 starting draws as B, C, and D.
C cut modeled executed FLOPs by 33.84% at the same update count and increased best validation loss
by 0.08571 ± 0.07537 against custom A. Relative to C, D increased average training time by 2.23%,
modeled executed FLOPs by 0.87%, and best validation loss by 0.05882 ± 0.04539. All three seeds
moved in those directions. Under C's final work cap, the paired validation gap increased to
0.10831 ± 0.05573. D missed all three C targets. The extension decision used those validation
and cost results. D versus separate B changes coding together with the allocation units and floors.
[Bounded D evidence](../results/final-training-verification/README.md) · [Paired results in the report](REPORT.md#fixed-c-beats-adaptive-d-on-all-three-training-seeds)

### Full 10M controls

The three paired controls each processed 9,994,240 tokens in 610 updates. Stock fixed DUST
was slower and had higher validation and selected test losses on every seed. The paired
test gap was 0.24226 ± 0.02082. DUST used 87.60 ± 0.46 times the training time and 82.17
times the modeled executed FLOPs. The modeled backprop work cap included only DUST's first
saved evaluation. Best validation, warm-up step summaries, and limits of the cap comparison
are in the report.
[Full training evidence](../results/final-training-verification/README.md) · [10M results in the report](REPORT.md#backprop-beats-stock-fixed-dust-at-10m-tokens)

### Frozen 10M quality versus Figure 5

At the independently audited seed 43 backprop checkpoint, all five local layer-type cosines
increased across the four shared populations. The digitized published fits have the same
direction. The local Q, K, and V means start below the fitted values and cross above them
at 16,384 draws. V has the largest signed offset there, +0.11900. The 0.00053 digitization
step describes the precision of the published ordinates. The three perturbation seeds measure
spread at one checkpoint and one batch. Exact agreement within noise remains an external
dependency approved by the user.
[All offsets, sample SDs, and fit extraction](../results/quality-10m-verification/README.md#figure-5-comparison)

---

## Run 3 — midpoint experiments: profiler, Track 3 GPU sweep, Track 2 (2026-11-21)

**Framing.** Cached suffix (A) is the reference, not a result of ours: it restores an optimization the
paper used and the public code left out. Our methods are judged as cache vs cache + B vs cache + C,
and both lost in this run. Every Track 2 run below uses cached suffix, and `separate/2` in the Track 3
table is plain DUST with cached suffix at the same forward passes as the coded methods.

Slurm jobs 14040948 (baseline rerun, `ins056`) and 14040949 (`scripts/gpu_experiments.sbatch`,
`ins038`), 1 × L40S each, torch 2.10.0+cu128, bf16 autocast, 1M tokens, population 256, seed 42,
commit `6444d3c`. One seed, one repetition. Evidence: `results/midpoint-seed42/` and
`results/baseline-seed42-rerun/` (checkpoints and the Perfetto trace stay on the cluster).

### Baseline rerun

Reproduces runs 1–2: cached suffix −13.4% step time (9.296 → 8.053 s), −16.0% FLOPs, best val
6.07518 vs 6.07512, peak memory 6.63 GiB in both, max validation difference 0.000814 over 33 evals.

### Profiler — the SDPA kernel is `efficient`

`profile_step.py`, one estimate after two warm-ups, both modes. Every attention call ran
`aten::_scaled_dot_product_efficient_attention` (CUTLASS `fmha_cutlassF_bf16_aligned_64x64`), not
flash (ruled out by the explicit mask) and not math — confirms the roofline's hypothesis.
Attention ≈ 1.4 s of the suffix estimate's GPU time; the rest is dominated by elementwise traffic
(`copy_`, `mul`, `pow`), as the bandwidth-bound roofline predicts. "Command Buffer Full" stalls
(~3.3 s) mean the CPU is waiting on a full GPU queue: GPU-bound, as the double-batch test said.
Profiler overhead inflates wall time; use the profile for shares and kernel identity only.

### Track 3 on GPU — C does not beat plain DUST at equal forward passes

`multiplex_experiment.py --real`, blocks 0/3/6, σ ∈ {0.05, 0.1, 0.2, 0.4, 0.8}, 16 passes, 16 seeds,
fp32 backprop reference. Cosine to backprop, writers / hidden, compute-matched comparison:

| | cache, separate/2 (same passes) | cache + hadamard | cache + rademacher |
|---|---|---|---|
| nrep 2, block 6, σ 0.2 | 0.294 / 0.161 | 0.288 / 0.166 | 0.222 / 0.146 |
| nrep 8, block 6, σ 0.2 | 0.374 / 0.209 | 0.288 / 0.166 | 0.222 / 0.146 |
| nrep 8, block 3, σ 0.2 | 0.275 / 0.170 | 0.212 / 0.125 | 0.171 / 0.114 |

- nrep 2: a tie, at every block and σ. nrep 8 (the shipped recipes from population 1024 up):
  Hadamard is clearly behind. Raising σ to 0.8 narrows the hidden-layer gap slightly but never
  closes it. Hadamard is also 4–10% slower per estimate than separate/2.
- Matches the CPU result and the direction-count derivation (Track 3). The bf16-readout escape
  hatch does not appear. **Verdict: C is not a speedup; report it as a negative result and a
  gradient-quality diagnostic. D (B + C) is dropped.**

### Track 2 on GPU — B is worse than fixed allocation with the default settings

| | cache (fixed) | cache + B variance | cache + B agreement |
|---|---:|---:|---:|
| best val | **6.07518** | 6.15693 | 6.30006 |
| test at best val | **6.06012** | 6.14268 | 6.28338 |
| FLOPs / step (needed) | 2.678e14 | 2.785e14 (+4.0%) | 2.163e14 (−19.2%) |
| median step | 8.00 s | 8.24 s | 6.56 s |
| mean probe cosine | 0.238 | 0.285 | 0.272 |

- Loss gaps (0.08, 0.22) are 6–15× the three-seed SD of A (~0.014): one seed is enough to call it.
- `variance` (default `--allocation-objective update`) moved almost every spare draw to the token
  embedding (phase time 0.30 → 4.94 s): its learning rate (1000) multiplies its weight, as the
  Track 2 notes warned. Embedding draws rerun the whole network, so FLOPs rose.
- `agreement` moved draws to the hubs (0.58 → 3.29 s) and spent 19% fewer FLOPs, at a worse loss.
- Probe cosine rose while loss worsened: the pooled cosine is dominated by the groups B favoured,
  while loss depends on the groups it starved. Pooled cosine is not a sufficient objective.
- Not tried yet: `--allocation-objective gradient`, a per-unit floor/cap, a longer recompute
  interval, longer runs. Defaults are untuned and the run is 61 steps.

---

## Run 4 — cache + C in training, and B retune round 1 (2026-11-21)

Jobs 14048112 (`track3train`) and 14048126 (`track2b`), 1 × L40S, seed 42, 1M tokens, population 256,
cached suffix in every run. Evidence: `results/midpoint-seed42/track3train/` and `track2b/`.

### cache vs cache + C (training)

`--multiplex` needs writer/hidden draws in multiples of the code length 4, so both runs use
`--direct-multiple 4` (110 → 120 draws per type). That rounding alone moved cache's test loss from
6.060 to 6.092: recipe-level changes of this size shift loss by ~0.03 at one seed.

| | cache (rounded) | cache + hadamard |
|---|---:|---:|
| test at best val | **6.0923** | 6.1251 (+0.033) |
| FLOPs / step | 2.797e14 | 1.721e14 (−38.5%) |
| median step | 8.41 s | 5.47 s (−35.0%) |
| peak memory | 6.63 GiB | 6.82 GiB |
| probe cosine | 0.238 | 0.227 |

- C trades a third of the step time for +0.5% loss. **Not yet a win:** at nrep 2 the gradient sweep
  showed Hadamard ≈ plain DUST with half the writer/hidden draws, so the decisive control is cache with
  those draws halved, at C's FLOPs. If that run matches C's loss, C adds nothing over using fewer draws.

### B retune round 1 (vs cache, test 6.0601)

| run | test at best val | FLOPs / step | step | where the draws went |
|---|---:|---:|---:|---|
| variance, objective gradient | 6.1083 (+0.048) | −8.7% | −5.8% | off the embedding (phase −59%) onto cheaper deep units |
| variance, budget flops | 6.1984 (+0.138) | 0.0% | −0.6% | still to the embedding (phase +1448%) |
| variance, gradient + flops | 6.1226 (+0.062) | 0.0% | +4.6% | off the embedding, onto shallow writers/hidden (direct +9%) |
| agreement, budget flops | 6.2203 (+0.160) | 0.0% | +3.1% | to the hubs (phase +651%) |
| measure-only (interval 0) | **6.0532 (−0.007)** | −2.3% | −0.2% | none after step 0 |

- **No setting beats cache.** The best, objective `gradient`, gives −8.7% FLOPs for +0.8% loss, a
  worse trade than C's.
- The learning-rate weighting was the embedding bug: `gradient` fixes it, the FLOP budget alone does not.
- Every adaptive run raised probe cosine (+2% to +20%) while loss got worse: minimizing pooled gradient
  noise is not aligned with loss here. The paper's hand-tuned recipe front-loads shallow writers
  (38 draws at block 0), which the noise-based policies undo.
- Measure-only: the split-half measurement does not hurt training, and its overhead is within noise
  (−0.2% step time). It is not an exact cache replay: the step-0 floor lifts units below two chunks,
  hence −2.3% FLOPs and a max validation difference of 0.0115.

### The missing control for both B and C

Both methods are judged against one cache point. What they need is cache's **draw-count curve**: cache
with writer/hidden draws scaled 0.5× and 0.75× (loss vs FLOPs). A method helps only if its point lies
below that curve. C at −38.5% FLOPs and B (`gradient`) at −8.7% may be no better than spending fewer
draws uniformly.

### The control (job 14048409): C loses to simply using fewer draws

Cache with the rounded recipe's writer/hidden draws halved (`--direct-multiple 4 --direct-scale 0.5`,
`[20,16,8,6,4,2,2,2]`) runs exactly C's forward passes:

| | cache (rounded) | cache, half draws | cache + hadamard |
|---|---:|---:|---:|
| test at best val | 6.0923 | **6.1056** (+0.013) | 6.1251 (+0.033) |
| FLOPs / step | 2.797e14 | 1.721e14 (−38.5%) | 1.721e14 (−38.5%) |
| median step | 8.41 s | **5.35 s** (−36.4%) | 5.47 s (−35.0%) |
| peak memory | 6.63 GiB | 6.63 GiB | 6.82 GiB |

- **At identical FLOPs, half-draw cache beats C** on loss (by 0.020), step time and memory. C's whole
  saving comes from using fewer forward passes, which plain DUST gets without coding. Consistent with
  the GPU gradient sweep and the direction-count derivation. **C is closed as a negative result.**
- **The draw-count curve is flat here:** halving the writer/hidden draws costs only +0.013 test loss
  for −38.5% FLOPs at 1M tokens / 61 steps. The paper's population-256 recipe has slack in this regime.
- **B is below this bar too:** its best setting (objective `gradient`) spent −8.7% FLOPs for +0.048,
  far worse than a uniform cut. Any future B result must beat the uniform-scaling curve, not one
  cache point.
