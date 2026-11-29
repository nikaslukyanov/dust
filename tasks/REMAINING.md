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

The older plan and lecture files live in `tasks/old/` and `tasks/lessons/`.

## Work packages

Branch names below are planned unless a commit is listed. All packages require source review,
appropriate red/green evidence, relevant regressions, exact commands, documentation, and publication.

| Work | Branch | Dependencies and acceptance | Current state |
|---|---|---|---|
| CPU CI | `patrick-cpu-ci` | Push/PR job runs both CPU test directories, full upstream history, pinned CPU Torch, offline W&B. Hosted failure probe fails for the intended assertion; clean job passes all cases. | `812aef0` published; hosted checks explicitly deferred by user. |
| Stock A/B campaign | `patrick-ab-campaign-results` | Current seven-case matrix, three seeds, one L40S per seed, 61 updates. Validate all 21 cases, source/data/runtime identities, paired summaries, and matched measurement controls. | Setup `14163884` passed; seed jobs `14163885/86/87` are running from `f145cd2`. Summaries await all 21 verified cases. |
| GPU upstream equivalence | `patrick-gpu-upstream-equivalence` | Compare the actual upstream fused step with the current full-replay split on matched inputs and RNG. Record justified CUDA tolerances or deterministic settings. | Implementation and evidence published at `be69205`. L40S job `14164375` completed with exit `0:0`; both full update trajectories matched at `db6a248`. [Evidence](../results/upstream-equivalence-verification/README.md). |
| Gradient quality and cost | `patrick-gradient-quality-cost` | Strict FP32 reference, scoped DUST inference mode, independent equivalence checks, per-matrix/layer-type statistics for paper comparison, warmed timing and cost axes. Population ladder at initialization and trained weights; explicit unavailable rows. | `423db76` published after CPU verification and independent review. L40S audit `14165448` passed all six checks. Initialized ladder `14165454` is running; trained ladder `14165455` is queued. |
| Trace and roofline calibration | `patrick-profile-calibration` | Unique GPU intervals, busy/idle gaps, phase attribution, NVTX/nsys, measured launch latency. Add missing B split and C shared-pass costs with independent counters. Use ncu only where justified and available. | Offline reducer and ledger implemented; a completeness fix is under independent re-review. Capture wiring remains open. Nsight capability probe `14165514` is queued. |
| Budget and optimizer sweeps | `patrick-budget-sweeps` | Feasible smaller recipes, interval sweeps, comparable bounded LR/momentum searches, validation-only selection, uniform fixed-draw controls, and matched budgets. Preserve fair start/resume/summary behavior. | Pending. Historical single-seed B retunes inform the matrix. |
| Multiplexing experiments | `patrick-multiplex-experiments` | Port useful real-model support selectively; strict reference and reproducible timing on frozen/trained checkpoints; preserve sigma/depth/control identities and C LR treatment. | Historical two-group pilot exists; current driver and remaining experiments open. |
| Higher code rates | `patrick-multiplex-code-rates` | Linear recovery and predicted nonlinear leakage for H4 rate3/4, hub and adjacent-block groupings; independent directions and shared compute counted correctly; matched separate/random controls. | Pending. |
| Track D | `patrick-adaptive-multiplexing` | Tied coded allocation units, legal whole-sequence halves, exact budgets, next-step changes, normalization, logging, checkpoint/resume, and fixed-C control. Frozen/short training comparisons before large runs. | Explicitly authorized. Whole-sequence measurement is in implementation; tied allocation and training integration follow its correctness review. |
| Distributed validation | `patrick-distributed-validation` | Legal two-rank recipe, both allocation policies, shared budgets/allocations, finite reduced updates, coherent interruption/resume and incompatible-set rejection. Actual NCCL evidence is required. | Pending. Stock K256/K1024 are not legal world-two recipes. |
| Larger-token matrix | `patrick-campaign-matrix` | Freeze finite 1M comparisons after method gates; selected 10M cases with A/backprop controls, same model and data splits, three seeds on key comparisons, measured resource estimates. | 10M data exists; training pending. |
| Scientific plots | `patrick-experiment-plots` | Rebuild quality/compute, loss/time/compute, allocation, multiplexing, and time-to-target figures from validated artifacts; explicit unmet targets and seed-level uncertainty. | Pending. Excluded model-size curves remain excluded. |
| Report and provenance | `patrick-project-report` | Evidence-backed method/results/limitations sections, literature, hardware/backend/protocol per metric, links, shared team responsibility, and a reproducible demo. | Pending; online W&B excluded. |

Code owners use separate worktrees. Shared training-core changes are integrated sequentially.
Independent audits, documentation, and submitted experiments can proceed while another package
waits for a job or external setting. The whole goal remains active while required work is unfinished.

## Existing evidence to reuse

The current branch contains the audited three-seed baseline, A/B functional checks, final L40S
diagnostics, and local-attention accounting correction. Their `results/*/README.md` files remain
the source of truth. Historical numbers keep their original accounting conventions.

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
