# Active TODO completion

This work starts from `f145cd2` and keeps the completed baseline, A/B runner, diagnostics, and
accounting branches intact. `patrick-todo-integration` collects verified work. Each implementation
has a separate `patrick-*` branch. A code change and its GPU experiment have separate completion
gates. Pending jobs and unverified artifacts do not close either gate.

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
  on 2026-11-30. Finish the descriptive 10M curve comparison at the four shared populations.
  The paper does not publish the checkpoint, diagnostic batch, or replicate uncertainty needed
  for statistical equivalence.

The older plan and lecture files live in `tasks/old/` and `tasks/lessons/`.

## Work packages

Branch names below are planned unless a commit is listed. All packages require source review,
appropriate red/green evidence, relevant regressions, exact commands, documentation, and publication.

| Work | Branch | Dependencies and acceptance | Current state |
|---|---|---|---|
| CPU CI | `patrick-cpu-ci` | Push/PR job runs both CPU test directories, full upstream history, pinned CPU Torch, offline W&B. Hosted failure probe fails for the intended assertion; clean job passes all cases. | `812aef0` published; hosted checks explicitly deferred by user. |
| Stock A/B campaign | `patrick-ab-campaign-results` | Current seven-case matrix, three seeds, one L40S per seed, 61 updates. Validate all 21 cases, source/data/runtime identities, paired summaries, and matched measurement controls. | Completed from `f145cd2`. GPU jobs `14165624/14165626/14165628` exited `0:0` after relocation and recovery. CPU job `14166896` audited all 21 full checkpoint sets. The local audit independently verified arithmetic and the archived receipts. [Results](../results/ab-three-seed/README.md). |
| GPU upstream equivalence | `patrick-gpu-upstream-equivalence` | Compare the actual upstream fused step with the current full-replay split on matched inputs and RNG. Record justified CUDA tolerances or deterministic settings. | Implementation and evidence published at `be69205`. L40S job `14164375` completed with exit `0:0`; both full update trajectories matched at `db6a248`. [Evidence](../results/upstream-equivalence-verification/README.md). |
| Gradient quality and cost | `patrick-gradient-quality-cost` | Strict FP32 reference, scoped DUST inference mode, independent equivalence checks, per-matrix/layer-type statistics for paper comparison, warmed timing and cost axes. Population ladder at initialization and trained weights; explicit unavailable rows. | `423db76` published. L40S audit `14165448` passed all six checks. Initialized/trained jobs `14165454/14165455` completed all four populations and three perturbation seeds with exit `0:0`. Evidence and the corrected archival verifier passed independent review and are published at `6fc0198`. [Evidence](../results/gradient-quality-verification/README.md). The 10M recipe selector is independently reviewed at `a6993a7`; integration `76e2b2d` passed 147 focused tests. The seed-43 610-update backprop checkpoint passed CPU provenance audit `14177317`. Its four-population 10M ladder is running as `14177318`; results remain pending. |
| Trace and roofline calibration | `patrick-profile-calibration`, `patrick-gpu-profile-capture`, `patrick-gpu-calibration-results` | Unique GPU intervals, busy/idle gaps, phase attribution, NVTX/nsys, and separately identified host launch overhead. Add missing B split and C shared-pass costs with independent counters. Use ncu only where justified and available. | Offline reducer and B/C ledger published at `bd2a17b`; matched capture code at `77e0ca3`. GPU job `14167477` completed all five cases, and packaging job `14167981` completed. Independently reviewed raw traces and summaries are published at `946490a`. [L40S evidence](../results/gpu-calibration/README.md). Nsight capability job `14165514` passed CUDA/NVTX capture and SQLite export. The independently reviewed SQLite reader is published on `patrick-nsys-trace-reader` at `2a82cc9`; integration at `3e3afc3` passed 127 focused tests. The independently reviewed paired Nsight capture is published at `280c98c`; integration `6d7be70` passed 155 targeted tests. Production L40S job `14176898` completed with exit `0:0`; all five original capture sets are downloaded. The independently reviewed archive is published at `1863b12`; integration `6048ac4` passed all 14 archive tests. [Native timelines](../results/nsys-verification/README.md). Counter probe `14177020` returned `ERR_NVGPUCTRPERM`. Its independently verified [original records](../results/nsys-verification/counter-permission/README.md) are published at `5a7fa4f`. Hardware-counter attribution is unavailable on the tested allocation. |
| Budget and optimizer sweeps | `patrick-budget-sweeps`, `patrick-budget-pilot-results`, `patrick-optimizer-sweeps` | Feasible smaller recipes, interval sweeps, comparable bounded LR/momentum searches, validation-only selection, uniform fixed-draw controls, and matched budgets. Preserve fair start/resume/summary behavior. | Validation-only pilot, recovery validation, paired summaries, and system-Python launch support are published at `b2b9e7c` after independent review. CPU setup `14168031` completed. L40S seed jobs `14168032` and `14168033` completed with exit `0:0`, with 15 cases and 16 updates each. CPU audit `14175311` completed with exit `0:0` and verified all 30 full states and best-weight receipts without changing case files. The archive reproduces the official summary byte for byte and reports all 13 paired comparisons. [Pilot results](../results/b-pilot/README.md). The independently reviewed optimizer search is published on `patrick-optimizer-sweeps` at `d67a1a2`; integration passed 91 focused tests. CPU setup `14176892` passed 35 checks. Native tuning jobs `14176893/14176894` and summary job `14176937` completed with exit `0:0`. The repaired audit is published at `334bf93`. Native CPU audit `14177024` verified all 16 states. The independently reviewed [B/C tuning archive](../results/tuning-verification/native/README.md) is published at `8278551`; integration `4318f5f` passed all 13 archive tests. Both B methods selected learning rate 0.25 and momentum 0.90. The reserved-seed comparison is independently reviewed and published on `patrick-selected-budget-campaign` at `ff8f988`; integration `df507df` passed 48 tests. Completed-case verification checks the full saved state and seed-ordered data identity. Native setup `14177358` passed 35 checks. Seed `14177359` is running and `14177360/14177361` are queued, with automatic data revalidation and summary job `14177364` after all seeds succeed. GPU results remain pending. |
| Multiplexing experiments | `patrick-multiplex-experiments`, `patrick-multiplex-pilot-results` | Port useful real-model support selectively; strict reference and reproducible timing on frozen/trained checkpoints; preserve sigma/depth/control identities and C LR treatment. | Frozen initialized/trained diagnostics and verified source loading are published at `7fe199a` after independent review. Integration at `b6faa60` passed 142 targeted tests. L40S job `14168436` completed all 180 cells with exit `0:0`. The [pilot archive](../results/multiplex-pilot-verification/README.md) is published at `42b586f` after independent review. It includes 2,880 retained samples, all 360 method-pair contrasts, original receipts, and a Python 3.11+ standalone verifier. Integration `a1d8fb3` reproduced the saved summary and passed all 19 archive tests. The validation-only C learning-rate pilot is published at `3f451c3` after independent review. Integration `0682269` passed 69 tests. Setup `14176921`, seed jobs `14176922/14176923`, summary `14176938`, and full checkpoint audit `14177025` completed with exit `0:0`. The independently reviewed [tuning archive](../results/tuning-verification/native/README.md) is published at `8278551`. All four candidates selected learning rate 0.25 at momentum 0.95; these two-seed results establish no coded improvement. |
| Higher code rates | `patrick-multiplex-code-rates` | Linear recovery and predicted nonlinear leakage for H4 rate3/4, hub and adjacent-block groupings; independent directions and shared compute counted correctly; matched separate/random controls. | Published at `4c0f948` after independent review. Integration `b7deaf9` passed 143 focused tests. The real CPU campaign covered all seven methods and three groupings. Native job `14176900` completed all 42 cells with exit `0:0`. The original-record archive passed independent review at `14f4970`; integration `10cdbfa` passed 40 archive tests. [Results and reproducible verifier](../results/multiplex-code-rates-verification/README.md). |
| Track D | `patrick-adaptive-multiplexing`, `patrick-adaptive-multiplexing-results` | Tied coded allocation units, legal whole-sequence halves, exact budgets, next-step changes, normalization, logging, checkpoint/resume, and fixed-C control. Frozen/short training comparisons before large runs. | CPU implementation is published at `0d91c7e`; the functional verifier at `641104c`. L40S job `14167997` completed with exit `0:0`; all seven checks and 15 expected child exits passed. The independently reviewed [GPU archive](../results/adaptive-multiplexing-verification/gpu/README.md) is published at `eaf1c08`. Integration at `28942d8` reproduced its saved audit exactly and passed all 10 archive tests. The frozen scientific runner is published at `b28ea44` after independent review and two real CPU campaigns. Integration `3b59bd5` passed 84 tests. Native 18-cell job `14176925` completed with exit `0:0` in 35m02s. The independently reviewed [original-record archive](../results/adaptive-multiplex-pilot-verification/README.md) is published on `patrick-adaptive-multiplex-pilot-results` at `2a7e45c`. Integration `1d27a32` passed 26 tests; restaging reproduced every archive file on Python 3.12 and 3.13. The bounded four-method training runner is independently reviewed and published on `patrick-adaptive-multiplex-training` at `1ac39b7`. All 12 CPU cases, selected-checkpoint losses, interruption/resume and completed skips passed; integration passed 11 focused tests. Native setup `14177459` passed 35 checks. Seed jobs `14177460/14177461/14177462` and automatic summary `14177467` are submitted. Training results remain open. Native two-L40S recovery is verified in the distributed archive below. |
| Detailed D cost model | `patrick-adaptive-multiplex-roofline` | Model split measurement with coded replay, including whole-code halves, partial chunk contractions, and half reassembly. Compare with real estimator operation counters while preserving all fixed/B/C ledgers. | Final reconciliation found that `roofline._code_order` still rejects this combination. Implementation and CPU counter verification are in progress. This does not change the completed D runtime or historical campaign accounting. |
| Distributed validation | `patrick-distributed-validation` | Legal two-rank recipe, both allocation policies, shared budgets/allocations, finite reduced updates, coherent interruption/resume and incompatible-set rejection. Actual NCCL evidence is required. | Generation-based checkpoints, local timing validation, and collective restore checks are published at `560fa73` after independent two-rank review. Integration `807788d` passed all 60 targeted checks. The source-sealed Gloo proof passed all 24 launches. Two-L40S NCCL job `14175534` completed with exit `0:0` on ins057 in 4 minutes 29 seconds. Its independently reviewed [archive](../results/distributed-validation-verification/gpu/README.md) is published on `patrick-distributed-nccl-results` at `c48dc7b`. The proof covers all 24 launches and 48 child exits. Integration passed 16 archive and two-rank checks. Stock K256/K1024 are not legal world-two recipes. |
| Larger-token matrix | `patrick-campaign-matrix` | Freeze finite 1M comparisons after method gates; selected 10M cases with A/backprop controls, same model and data splits, three seeds on key comparisons, measured resource estimates. | The bounded stock DUST/backprop runner is independently reviewed on `patrick-ten-million-controls` at `43ad4c7`. Integration `c643c04` passed 60 tests. CPU runs verified both matrices, native checkpoint dtypes, DUST recovery and preserved backprop restarts. Setup `14176989` completed with exit `0:0` and passed 35 checks. Native eight-update smoke `14176990` and full CPU checkpoint audit `14177041` completed with exit `0:0`. Measured DUST updates were about eight seconds with peak allocated memory below seven GiB. Full-campaign setup `14177062` passed. Three 610-update seed jobs have two-hour limits: all three jobs `14177063/14177064/14177065` are running. Seed43 backprop completed and passed its separate checkpoint audit. The independently reviewed full-campaign auditor is published at `32b5166`; integration `6088c5f` passed 33 tests. CPU audit job `14177336` is queued after all three seeds succeed. Full-campaign results remain pending. |
| Scientific plots | `patrick-experiment-plots` | Rebuild quality/compute, loss/time/compute, allocation, multiplexing, and time-to-target figures from validated artifacts; explicit unmet targets and seed-level uncertainty. | Archived A/B and frozen-quality figures are published at `aa491f1` after independent numeric, artifact, and failure-path review. Integration `3779e9d` passed 28 tests and nine subtests. Run `python scripts/plot_experiments.py --output runs/experiment-plots` after installing `requirements-plots.txt`. The B pilot and C multiplexing-limit plots are published at `f7331d4` after independent raw-record and visual review. Integration `ed447b3` passed all 10 new tests. Run `python scripts/plot_pilots.py --output runs/pilot-plots`. Final selected-budget and remaining native-result figures are pending. Excluded model-size curves remain excluded. |
| Report and provenance | `patrick-project-report` | Evidence-backed method/results/limitations sections, literature, hardware/backend/protocol per metric, links, shared team responsibility, and a reproducible demo. | [Report](REPORT.md) updated on `patrick-native-evidence-report` at `00a56a7` after independent factual and link review. It includes native tuning, higher code rates, frozen D, NCCL and Nsight evidence and identifies pending experiments. Update it after the remaining GPU campaigns and final comparisons. Online W&B is excluded. |

Code owners use separate worktrees. Shared training-core changes are integrated sequentially.
Independent audits, documentation, and submitted experiments can proceed while another package
waits for a job or external setting. The whole goal remains active while required work is unfinished.

Cluster access is restored. Native B/C tuning and their full checkpoint audits completed;
their original-record archive passed independent review. The five Nsight captures, counter-permission
record, and higher-code-rate archive are published. D frozen pilot `14176925` completed and its archive is published. All three control seed jobs
`14177063/14177064/14177065` are running; full-campaign audit `14177336` follows automatically.
The seed-43 backprop checkpoint passed CPU audit `14177317`, and quality ladder `14177318` is running.
The first selected B seed is running. The other B seeds and all bounded D seeds are queued with
automatic data revalidation and summary jobs.
Submitted jobs start automatically when scheduled. Scientific acceptance requires audited artifacts.

## Existing evidence to reuse

The audited three-seed baseline, stock A/B campaign, A/B functional checks, final L40S
diagnostics, and local-attention accounting correction are available to the remaining packages.
The reports in `results/` retain each campaign’s original accounting conventions.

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

For each row, retain its base/head commits, test commands and results, review findings, exact launch
commands, job IDs and exit status where applicable, artifact locations, and verified summaries.
`tasks/TODO.md` remains the detailed project checklist. `tasks/ANALYSIS.md` records conclusions.
The working decision trail is `runs/todo-completion-development/decisions.tsv` and is copied into
the final report when the cross-package audit closes. Do not mark the whole goal complete until
every active acceptance criterion is proven or the user explicitly changes its scope.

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
