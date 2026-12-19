# Active TODO completion

The three native training campaigns and the 10M quality ladder have completed and passed
artifact verification. The validation and work comparisons kept stock fixed DUST and
backprop as the 10M controls. The user approved deferring hardware-counter attribution,
exact paper agreement within noise, and hosted CI.
[Final training archive](../results/final-training-verification/README.md) ·
[10M gradient quality](../results/quality-10m-verification/README.md) ·
[Team 27 report](REPORT.md) ·
[Report figures](../results/report-figures/README.md)

## Scope decisions

- Implement Track D and verify its correctness. The user confirmed this on 2026-11-28; large GPU
  runs depend on measured evidence. Historical recommendations to drop D do not apply to this goal.
- Keep smaller model configurations, attention-backend changes, compilation, CUDA Graphs,
  population vectorization, kernel fusion, and a linear credit scan excluded.
- The proposed cuts to multi-GPU and 10M-token work were not approved scope decisions. Validate the
  existing distributed path and retain a bounded 10M follow-up on the current model.
- Insomnia supersedes the original GCP provisioning and billing plan. Do not provision cloud VMs.
- The team has no assigned individual roles, as confirmed by the user. Report that directly.
- Online W&B publication is excluded by the user on 2026-11-28. Use saved metrics and reproducible
  plots for the report. Preserve the existing offline logs and offline tracking tests.
- Exact agreement with the paper within noise is an external dependency, as approved by the user
  on 2026-11-30. The descriptive comparison at the four shared populations is complete. The
  paper's exact checkpoint, diagnostic batch, and replicate uncertainty are unavailable.
  [Paper comparison](../results/quality-10m-verification/README.md#figure-5-comparison)

The [original plan](old/PROJECT_PLAN.md) and [lecture notes](lessons/lectures.md) preserve the
earlier experiment design.

## Work packages

The archives retain source commits, launch commands, Slurm logs, and verifier instructions.

| Work | Evidence and status |
|---|---|
| CPU CI | The push and pull-request workflow is implemented and its local syntax and dependencies were verified. The user deferred hosted red/green checks. [Workflow status](../EXPERIMENTS.md#cpu-tests). |
| Stock A/B campaign | All 21 cases completed across three seeds. CPU job `14166896` audited every full checkpoint set. The local verifier recomputes the archived paired comparisons. [Campaign evidence](../results/ab-three-seed/README.md). |
| GPU upstream equivalence | L40S job `14164375` matched both full-update trajectories exactly at source `db6a248`. [Equivalence evidence](../results/upstream-equivalence-verification/README.md). |
| Gradient quality and cost | L40S jobs `14165454` and `14165455` covered four populations with three perturbation seeds each. Job `14165448` verified strict reference precision and inference-mode equivalence. Job `14177318` completed the 10M ladder, and its audit binds the backprop checkpoint verified by job `14177317`. The descriptive Figure 5 comparison covers all 20 shared layer-type and population combinations. [Initialized and 1M archive](../results/gradient-quality-verification/README.md) · [10M archive](../results/quality-10m-verification/README.md). |
| Trace and roofline calibration | Native Kineto job `14167477` and Nsight Systems job `14176898` produced five frozen-case capture sets each. The archives preserve phase attribution and unique GPU activity intervals. Nsight Compute job `14177020` returned `ERR_NVGPUCTRPERM`. The user approved deferring hardware-counter attribution until the cluster grants access. [Kineto calibration](../results/gpu-calibration/README.md) · [Nsight timelines](../results/nsys-verification/README.md) · [Permission probe](../results/nsys-verification/counter-permission/README.md). |
| Budget and optimizer sweeps | The budget and interval pilot verified all 30 states. The tuning audits verified 16 B states and 18 C states. Selected B used learning rate 0.25 and momentum 0.90 in both methods. All six 61-update cases completed, and verification job `14177364` checked the saved DUST states. Adaptive B lost at equal draws and within the fixed work cap. [Budget pilot](../results/b-pilot/README.md) · [B/C tuning](../results/tuning-verification/native/README.md) · [Final B](../results/final-training-verification/README.md). |
| Multiplexing experiments | L40S job `14168436` completed 180 frozen cells and 2,880 retained samples. The 16-update C tuning pilot verified the fixed and coded controls at matched work and established no coded winner. [Frozen C archive](../results/multiplex-pilot-verification/README.md) · [C tuning](../results/tuning-verification/native/README.md#c-same-rate-controls). |
| Higher code rates | Native job `14176900` completed all 42 cells. The archive compares H4 and H8 against separate and random controls with matched suffix rows. [Higher-rate evidence](../results/multiplex-code-rates-verification/README.md). |
| Track D | Job `14167997` passed single-L40S functional and recovery checks. Job `14176925` completed the 18-cell frozen pilot. The 12 bounded training cases completed and job `14177467` verified the states after rechecking the ordered data. Fixed C beat D on validation and cost at 16 updates, and on validation within C's final work cap. The gate ruled out a larger D run. [Functional](../results/adaptive-multiplexing-verification/gpu/README.md) · [Frozen](../results/adaptive-multiplex-pilot-verification/README.md) · [Training](../results/final-training-verification/README.md). |
| Detailed D cost model | Accepted at `0b3a1da`. The ledger covers whole-code halves, partial-chunk contractions, half reassembly, and split statistics. The tests checked native CPU operation counts and verified the fixed, split, and coded ledgers. Historical campaign costs retain their source conventions. [Detailed ledger](../new_implementation/README.md#model-estimate-costs). |
| Distributed validation | The Gloo proof verified 24 two-rank launches. Native job `14175534` verified 24 launches and 48 child exits with NCCL on two L40S GPUs. Both adaptive policies recovered exactly with and without coding on the tested custom recipe. [Gloo](../results/distributed-validation-verification/README.md) · [NCCL](../results/distributed-validation-verification/gpu/README.md). |
| Larger-token matrix | The eight-update smoke job `14176990` and CPU audit `14177041` preceded the three 610-update seed jobs `14177063`, `14177064`, and `14177065`. Full audit `14177336` inspected all three DUST states and six sets of best weights. Both controls processed 9,994,240 tokens per seed. [Full controls](../results/final-training-verification/README.md) · [Original audit command](../results/final-controls-verification/README.md). |
| Scientific plots | The stock A/B and frozen-quality plots and the B/C pilot plots rebuild from verified archives. [Figure commands](../EXPERIMENTS.md#rebuild-the-archived-experiment-figures). The independently reviewed final plots cover training, observed compute caps and targets, applied allocations, and the 10M quality comparison. [Final figure archive](../results/report-figures/README.md). |
| Report and provenance | The report records shared team responsibility, measurement protocols, paired seed results, interpretation, and reproduction commands. [Report](REPORT.md). |

The final feature branches record the source and evidence before integration.

| Branch | Verified revision and contents |
|---|---|
| `patrick-final-training-results` | `b0161ed` archives selected B, bounded D, and full 10M controls. |
| `patrick-ten-million-quality-results` | `01e6436` archives the 10M ladder and Figure 5 comparison. |
| `patrick-adaptive-multiplex-roofline` | `0b3a1da` adds the detailed coded split cost model. |
| `patrick-final-experiment-plots` | `a5eb2b5` verifies and renders the four final figures. |
| `patrick-final-project-report` | Contains the report, checklist, and generated figure bundle. |

## External dependencies

- **Hardware counters.** The five Nsight timelines and the counter probe are complete.
  The tested allocation denies access to the hardware counters. The user approved leaving
  attribution pending as an external cluster-permission dependency on 2026-11-30. The
  historical training SDPA backend is undetermined.
  [Counter permission evidence](../results/nsys-verification/counter-permission/README.md)
- **Exact paper agreement.** The user approved leaving this external dependency pending.
  The descriptive comparison and its limits are recorded in the 10M quality archive.
  [Figure 5 comparison](../results/quality-10m-verification/README.md#figure-5-comparison)
- **Hosted CI.** The user deferred GitHub Actions configuration. Local execution evidence is
  available. [CPU verification](../EXPERIMENTS.md#cpu-tests)

No seed or audit jobs remain active for the final training and 10M quality campaigns.

## Existing evidence to reuse

The audited three-seed baseline, stock A/B campaign, final L40S diagnostics, and
local-attention accounting correction retain their original accounting conventions.
[Baseline](../results/baseline-three-seed/README.md) ·
[Stock A/B](../results/ab-three-seed/README.md) ·
[Diagnostics](../results/gpu-diagnostics-verification/README.md) ·
[Accounting](../results/local-attention-accounting-verification/README.md)

`gpu-experiment-scripts` at `e567496` contains additional historical results absent from the current
TODO: a two-group real-model C sigma sweep, single-seed B and retune runs, C training with a half-draw
fixed control, and A/B/C traces. The raw records examined have complete 61-update training histories
and matching FineWeb data. Their controls, precision, timing, source, and seed scope differ from
the new campaign. Audit and cite those records before repeating pilots. Do not merge the branch
wholesale or import the excluded optimizations on `fast-antithetic`.

In particular, the old measurement-only B run changed its starting recipe, the C training recipe
rounded draw counts, and historical profiler summaries predate the CUDA-span correction. Negative
results remain valid evidence for the tested configurations, not a general claim about all variants.

## Completion evidence

The [checklist](TODO.md) records each item and its evidence. The [analysis](ANALYSIS.md) records
the interpretation. The result archives retain source and data hashes, exact commands, scheduler
records, and verifier receipts. The three approved external dependencies are listed above.

Integration revision `ba9186c` passed 324 CPU tests on 2026-11-29. One optional W&B test was skipped
because W&B was not installed in that local environment. Hosted CI remains pending.

The combined capture, B pilot, and D verifier suite at `aa885ec` passed 485 tests and skipped the
same optional W&B test. Eight roofline tests failed because their phase wrapper omitted the new
`timed` keyword. The test-only fix is published on `patrick-roofline-probe-compatibility` at
`9d8bae0`. After integration, all 22 roofline tests passed at `2e6e45d`; their exact FLOP and call
assertions are unchanged. All eight calibration archive tests also passed, and the archive verifier
reproduced its saved audit byte for byte. No hosted CI pass is claimed.

The statistics fixture compatibility fix is published on `patrick-distributed-statistics-fixture`
at `4506a01`. It initializes the NVTX flag in both hand-built statistics fixtures. The two
regressions failed before the fix and passed afterward. The standalone Gloo verifier also
completed all 24 launches at that source. No estimator mathematics changed.

The combined CPU run at `9a13616` passed 730 tests, with five dependency-related skips and four
plot-test failures caused by missing Matplotlib. The dependency fix on `patrick-ci-plot-dependencies`
at `1a43a42` adds the existing pinned plot requirements to CI and the README commands. The same
plot modules failed in a fresh environment with the old install command and passed all 27 tests
with the new command. The integration environment then passed all 35 plot and offline tracking
tests, including the previously skipped checks; `pip check` passed. Hosted CI remains deferred.

The local CPU regression run on Track D roofline revision `0b3a1da` passed 751 tests
with one warning. The integration passed all 34 focused roofline tests. The final plotting
integration passed 11 focused checks, and the independent plot review passed 28 checks
on `a5eb2b5`. The latter also reproduced the figures from the accepted native archives.
