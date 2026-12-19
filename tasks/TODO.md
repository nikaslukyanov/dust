# DUST project — refined TODO

The [work package status](REMAINING.md) records the accepted results, scope decisions, and
external dependencies. The [Team 27 report](REPORT.md) summarizes the final training and 10M
gradient quality evidence.

Updated 2026-12-11. See [analysis](ANALYSIS.md), the [original plan](old/PROJECT_PLAN.md),
the [measurement notes](lessons/lectures.md), and the [literature review](lessons/literature-findings.md).

`[x]` marks verified work. `[~]` marks an implemented or measured item with an open requirement.
`[ ]` marks an unverified item. **(GPU)** identifies work that requires native GPU evidence.

## Current status

The original A/B/C/D campaign, artifact audits, plots, and report are complete.
The subsequent batch-size and end-to-end-time investigations remain open as listed below.
The original external dependencies remain deferred by user decision.

### End-to-end time hillclimb

- [x] **Runner and CPU verification.** Commit `3d24f2b` adds sealed paired P/B/E/C
  campaigns, common token cadence, immutable checkpoint selection, cap outcomes,
  interruption/resume accounting, and invalid-score rejection. Independent review
  passed 67 focused tests. The committed eight-case CPU proof verified 24 receipts.
  [Usage](../EXPERIMENTS.md#paired-end-to-end-time-campaign).
- [x] **Budget enforcement.** Direct Linux and Slurm allocation accounting share the
  six GPU-hour ceiling and three-hour confirmation reserve. Direct supervision
  reaps descendant processes before recording a terminal receipt.
- [~] **Native smoke.** The original two-update CUDA comparison passed on an RTX 3090.
  Its command exited zero, but the final suffix report and allocation receipt still
  require retrieval. Retain the 510 GPU-second reservation until reconciliation.
- [ ] **(GPU) Calibration and baseline development.** Restore cluster connectivity,
  verify the exact-credit path, measure cold execution, and freeze the common cap,
  noise estimate, improvement margin, and complete launch budget.
- [ ] **(GPU) Foreground autoresearch.** Initialize the candidate-only experiment
  checkout after baseline measurements. Keep scorer and data immutable. Record all
  retained and rejected trials and their costs.
- [ ] **(GPU) Fresh confirmation.** Freeze the candidate and contender roster, then
  run seeds 2201, 2202, and 2203 on the separately prepared validation partition.
  Preserve failures and report paired uncertainty without retuning.
- [ ] **Delivery.** Archive native results and reconciled allocation costs, update the
  report, complete final independent review, and prepare reviewable PRs. No quality
  or speed improvement has been established by this investigation.

### Done

- [x] **Baseline and fair A/B comparison.** Three-seed L40S runs, matched measurement-only
  controls, constant draw budgets, actual allocation histories, and needed/executed FLOP accounting.
  [Baseline](../results/baseline-three-seed/README.md) · [A/B results](../results/ab-three-seed/README.md)
- [x] **Budget and optimizer studies.** Smaller-budget and interval pilots, B/C tuning, and
  the three-seed selected B comparison. Selected adaptive B lost to its fixed control on
  validation and cost, so it was not advanced to 10M.
  [Tuning](../results/tuning-verification/native/README.md) · [Final training](../results/final-training-verification/README.md)
- [x] **Multiplexing and Track D.** Frozen C/D diagnostics, higher code rates, bounded
  A/B/C/D training, and detailed coded split cost accounting. Fixed C beat D on validation
  and cost in all three training seeds; the gate did not justify a larger D run.
  [Higher code rates](../results/multiplex-code-rates-verification/README.md) · [Final training](../results/final-training-verification/README.md)
- [x] **Recovery and distributed verification.** CPU interruption/resume and completed-run
  handling, single-L40S checks, and two-L40S NCCL recovery.
  [Distributed evidence](../results/distributed-validation-verification/gpu/README.md)
- [x] **10M follow-up.** Three-seed stock fixed DUST/backprop controls and the frozen
  four-population quality ladder with a descriptive paper-curve comparison.
  [Training](../results/final-training-verification/README.md) · [Quality](../results/quality-10m-verification/README.md)
- [x] **Profiling, figures, and reporting.** Five verified Nsight timelines, reproducible
  PNG/PDF figures, saved metrics, provenance checks, and the final report.
  [Timelines](../results/nsys-verification/README.md) · [Figures](../results/report-figures/README.md) · [Report](REPORT.md)
- [x] **Local regression verification.** The CPU suite passed 751 tests at `0b3a1da`.
  The final plotting review passed 28 focused checks. Feature branches and the final
  integration were pushed. [Verification and branch revisions](REMAINING.md)
- [x] **W&B backfill script.** `new_implementation/wandb_backfill.py` replays every saved run
  under `results/` (config, per-step metrics, final result) into W&B, grouped by campaign and
  seed, and attaches the profiler traces as artifacts. Offline by default, stable run ids, no
  GPU time (`new_implementation/test_wandb_backfill.py`).
- [x] **Publish the W&B backfill.** 139 archived runs and 14 profiler-trace artifacts are online at
  `dyf2101-columbia-university/dust-hpml`. Still to do: put the project link in the README and report.

- [x] **`--batch-size B` (approach 1 setup).** The same 1M training sequences in smaller,
  more frequent updates: steps and the eval interval grow by 8 / B, so tokens, data order, total
  FLOPs and validation checks are unchanged (`new_implementation/test_batch_size.py`).
- [x] **(GPU) Approach 1 grid, seed 42** (`scripts/batchgrid.sbatch`, L40S): at equal FLOPs batch 4
  reaches test 5.905 vs 6.060 at batch 8 (-0.155); batch 2 5.940; lr x0.7 hurts (5.946); batch 4 at
  half draws 5.929 at 63% of the FLOPs. One seed.
- [x] **(GPU) Approach 1 seeds 43/44.** Batch 4 beats batch 8 on all three seeds: test 5.884 ± 0.020
  vs 6.057 ± 0.005, paired −0.172 ± 0.020 at equal FLOPs. Batch 2 is worse than 4 on every seed;
  batch 4 at half draws is unstable (seeds 43/44 diverged early).
  [Evidence](../results/batchgrid-three-seed/README.md)
- [x] **Backprop `--batch-size`** (`baselines/backprop.py`, tested in `test_batch_size.py`).
- [x] **(GPU) Backprop batch control** (`scripts/backprop_batch.sbatch`): backprop also gains from
  smaller batches (batch 8/4/2: 5.942 / 5.655 / 5.619), so the paper's batch 8 is too large at 1M
  tokens for both methods. [Evidence](../results/batchgrid-three-seed/README.md)
- [x] **Future GPU runs log to W&B** (`scripts/wandb_env.sh`, sourced by both sbatch scripts):
  team entity/project, online or offline + sync; the key stays in `~/.dust_wandb_key` on the cluster.
- [x] **Local-horizon rewards (negative, CPU).** `--local-horizon K` reruns only K blocks per
  writer/hidden draw and scores the stream change against the deeper estimated error (the paper's
  attention-output trick over K blocks). Correct against autograd with an exact target, but DUST's
  own per-token target is too noisy: block cosine to backprop fell to about 0 on the toy model and
  toy training became unstable. Not run on GPU.
  [Evidence](../results/local-horizon-cpu/README.md)

- [x] **Reward baselines (positive at population 256).** `--reward-baseline running|clean` lowers test
  loss by 0.057 / 0.064 on three paired seeds at equal FLOPs and time.
  [Training](../results/p2-training/README.md) · [Frozen](../results/p2-reward-baselines/README.md)
- [ ] **(GPU) Reward baselines, frozen check** at the 10M backprop checkpoint and on held-out batches.

### Priority 5: draw allocation from the marginal value of a draw (Srabon)

The completed B study allocated by gradient noise (Neyman / agreement). Ranking by marginal
gradient-error gain is the same Neyman rule, so P5 uses the loss after a trial update instead,
which also sees learning rates and curvature.

- [x] **Per-group noise streams** (`DUST.noise_streams`, off by default): a group's noise depends
  only on its own count, and K + n draws start with the same K draws, so a probe can change one
  group and hold every other group's noise fixed (`new_implementation/test_noise_streams.py`).
- [x] **Marginal-value probe** (`new_implementation/marginal_allocation.py`): from one model and
  optimizer state, scale one of six groups (writers/hidden early/late, hubs, embedding) by x0.5
  and x1.5, take one SGD step, and measure the dev-loss change per modeled TFLOP and per measured
  second, paired over noise seeds; optional gradient error vs FP32 backprop for contrast
  (`new_implementation/test_marginal_allocation.py`).
- [x] **(GPU) Run the probe** (jobs 14354921/14354922, L40S, 32 seeds, states 0 and 30).
  **Negative:** more draws cut every group's gradient error sharply (z 190-750), but tripling a
  group's draws moves the next dev loss by at most 3e-5. Only the token embedding reaches z ~ 2.5,
  which is the direction the variance allocator took and lost with. Decision gate not met.
  [Evidence](../results/p5-marginal/README.md)
- [ ] **(GPU) Multi-step probe** (`--trial-steps 10`, state 30, 32 seeds over 4 jobs, then
  `marginal_allocation.py --merge`): does a group's value show up over 10 updates when it does not
  over one?
- [x] **Budget-matched reallocation, built** (`--draws UNIT=N` in `dust.py`; `--shifts`/`--reserved`
  in the probe; `scripts/p5_realloc.sbatch`). The first 8 seeds of the multi-step probe rank the
  embedding ~3x every other group per TFLOP and block-0/early hidden lowest, so draws move from
  `hidden.0` to the embedding. An embedding draw and a block-0 draw cost the same (1.117 TFLOP), so
  FLOPs match exactly: shift10 = embedding 20 / hidden.0 28, shift20 = embedding 30 / hidden.0 18.
- [x] **(GPU) Reserved-row check: passed.** 10-update paired trials at state 30, 32 seeds, reserved
  rows 32..63: shift10 -0.00271 ± 0.00013 (z -20), shift20 -0.00340 ± 0.00017 (z -20), both better
  on 32/32 seeds. [Evidence](../results/p5-realloc/README.md)
- [x] **(GPU) 3-seed training** (42/43/44; base, shift10, shift20, `--fast`): submitted alongside the
  check for time; counted only if the check passes the gate.
  Done: shift20 -0.0467 ± 0.0080 test vs base (3/3 seeds), shift10 -0.0250 ± 0.0203.
  [Evidence](../results/p5-realloc/README.md)
- [x] **(GPU) Verification on a teammate's GPUs** (`scripts/p5_verify.sh`, `P5_VERIFY.md`): seeds 42-46
  x 3 arms; pass rule fixed in `new_implementation/p5_summary.py` (mean paired delta < 0, paired
  t <= -t95, at most one seed worse, FLOPs matched). Done on Modal L40S: shift20 -0.0460 ± 0.0076,
  5/5 seeds, t -13.6 -> **confirmed**; shift10 -0.0229 ± 0.0209, t -2.44 -> not confirmed.
  [Evidence](../results/p5-verify/summary.txt)
- [ ] **W&B: one group for all P5 training runs.** `scripts/p5_wandb_organize.py --apply` (dry run
  passes on all 24 runs); our key has the member role, which cannot edit runs, so a W&B admin runs it.

### Left to do when external access is available

- [ ] **Hardware-counter attribution.** Obtain cluster permission for Nsight Compute,
  rerun counter collection, and use the measurements to assess compute versus memory
  limits. The recorded attempt failed with `ERR_NVGPUCTRPERM`; timeline verification is done.
  [Permission evidence](../results/nsys-verification/counter-permission/README.md)
- [ ] **Exact paper equivalence.** Obtain the paper's checkpoint, diagnostic batch, and
  replicate uncertainty before testing agreement within noise. The descriptive curve
  comparison is done. [Comparability limits](../results/quality-10m-verification/README.md)
- [ ] **Hosted CI verification.** Have the repository owner enable or confirm GitHub Actions,
  then verify an intentional failing check and a clean passing run. The workflow and local
  tests are done. [CPU workflow status](../EXPERIMENTS.md#cpu-tests)

No further GPU campaign is required under the completed scope. Smaller models, attention-backend
changes, compilation, CUDA Graphs, and population vectorization remain excluded. (Online W&B is now on: every run is in
`dyf2101-columbia-university/dust-hpml`.)

**Where the code lives:** our contribution is in `new_implementation/` (gradient_check, accounting,
profiling, checkpoint, groups — see `new_implementation/README.md`). The original DUST repo stays at
the root (`dust.py`, `model.py`, `prepare_data.py`) so the README's training commands keep working.
Only `dust.py` was modified in place (the estimate/apply split); everything else of ours is additive.

---

## Status on 2026-11-18 — what to fix, what to run

First GPU baseline ran (Patrick, job 13891039, 1 × L40S; merged in PR #8). **Results and what they
mean: `tasks/ANALYSIS.md`.** Below are only the work items that came out of it.

### 1. What needs fixing, and why

Done on branch `run-pipeline-fixes` (2026-11-18):
- [x] **One GPU type for every run:** all GPU jobs pinned to `--constraint=l40s`, and the job refuses
      any other GPU. *Why:* runs on different GPUs can't be compared.
- [x] **Seed / W&B / backprop in the GPU job:** `baseline_gpu.sbatch` takes seed + execution order,
      logs to W&B when asked, and runs `baselines/backprop.py` after the DUST pair.
- [x] **Launcher `scripts/launch_baseline.sh`:** snapshots the commit, submits setup + one L40S job
      per seed. *Why:* before this, nobody but Patrick could launch a run.
- [x] **L40S in `roofline.py`** (now the default). Findings in `ANALYSIS.md`.
- [x] **Preflight launch-bound check** now PASSes only for `gpu-bound`, WARN otherwise, and prints the verdict.
- [x] **Failing W&B resume test:** test bug, not a resume bug: the new `phase_seconds` timings were
      compared as if they were deterministic. Resume itself is fine.
- [x] One median convention (conventional median) everywhere; memory fields renamed `*_gib` (old
      `*_gb` still readable); the probe's own peak memory is logged (`probe.peak_memory_gib`, CUDA).

- [x] **FLOP counts:** `flops` (needed: causal + window) and `flops_executed` (dense kernel) in every
      record; executed matches PyTorch's own count exactly on full and sliding windows.

- [x] **(GPU) Track D evaluation.** The frozen-estimator and 16-update training campaigns
      passed verification. [Frozen results](../results/adaptive-multiplex-pilot-verification/README.md) ·
      [Training results](../results/final-training-verification/README.md) ·
      [Final figures](../results/report-figures/README.md)

### 2. Out of scope (decided 2026-11-18)

Not in the DUST paper, not in the proposal, and `old/PROJECT_PLAN.md` excludes "compilation, kernel
fusion, and attention-backend changes". Project stays on cached suffix, allocation, multiplexing.

- Masked-aware / flash attention (`--attention masked|flash`).
- Batched population, CUDA Graphs, and `torch.compile`.

### 3. What needs to run (in report order)

Launch from the repo root on the Insomnia login node (one-time setup in the script's header):
`scripts/launch_baseline.sh --seeds "42 43 44" --order alternate --wandb PROJECT --wandb-entity TEAM`
covers the first two items below in one go.

- [x] **Backprop reference**, 1M tokens, L40S (same GPU type as everything else), `--wandb`. *For:* the quality yardstick.
- [x] **Full replay vs cached suffix, 3 seeds, `--wandb`, alternate order.** *For:* variation across seeds.
      Completed 2026-11-18: seeds 42/43/44, GPU jobs 13991787/13991788/13991789, all exit 0.
      Setup passed 26 CPU tests; the complete audit suite passed 144. Source commit `0723bba`.
      Report and raw evidence: `results/baseline-three-seed/`; paired time reduction 13.54% ± 0.13
      percentage points (sample SD). W&B logs are offline under project `dust-hpml`.
- **Online W&B dashboard excluded by the user, 2026-11-28.** Use saved metrics and reproducible
      plots for the report. Preserve the nine offline artifacts from `runs/baseline-gpu-20261118-172822/`.
- [x] **Profiler pass** (`profiling.py`): the diagnostic CLI now records a per-phase table, trace,
      observed SDPA operators, and analytic MFU from separate unprofiled timing.
      L40S evidence identified memory-efficient SDPA and two phase-reporting defects, now fixed.
      Schema 2 reports CPU durations and GPU annotation spans; the raw PyTorch 2.10 table can
      duplicate device charges on host overhead. Final CLI jobs `14161455/14161456` completed with
      exit `0:0`; source/data identities, quality summaries, and all phase spans passed audit. See the
      [verification record](../results/gpu-diagnostics-verification/README.md).
      *For:* the report's profiling section.
- [x] **Quality vs population** (`gradient_check.py`). Completed the initialized, 1M, and 10M
      ladders on L40S at four populations through 16,384 with three perturbation seeds per
      population. The 10M ladder includes the descriptive comparison against five published
      layer-type fits. [Initialized and 1M evidence](../results/gradient-quality-verification/README.md) ·
      [10M evidence and comparison](../results/quality-10m-verification/README.md)
- [x] **(GPU) Track 2 (B):** fixed, adaptive, and matched measurement cases completed at equal
      draw budgets for seeds 42, 43, and 44. [Results and audit](../results/ab-three-seed/README.md).
      The smaller-budget and interval pilot is also [audited](../results/b-pilot/README.md).
      The equal-budget optimizer search is [audited](../results/tuning-verification/native/README.md).
      Six reserved-seed cases completed. The adaptive method lost on validation in all
      three seeds at equal draws and under the fixed work cap.
      [Final B archive](../results/final-training-verification/README.md)
- [x] **Track 3 (C) on GPU:** the frozen bf16 σ sweep completed on the real model.
      [L40S pilot archive](../results/multiplex-pilot-verification/README.md)
- The [work package status](REMAINING.md) tracks remaining external dependencies.

---

## Mid-point report — todo (course template; one item per required section)

The [Team 27 report](REPORT.md) covers the completed experiments and external dependencies.

The full-replay/suffix/backprop sweep and the stock A/B campaign each have three seeds and
audited evidence. The baseline also has offline W&B logs. The report template requires hardware,
dtype and backend, batch and context size, warm-up, and repetitions for each metric. The training
sweeps used one repetition per seed. Their logs do not identify the SDPA kernel.
[Baseline evidence](../results/baseline-three-seed/README.md) · [A/B evidence](../results/ab-three-seed/README.md).

**Title & Team**
- [x] Title: *Compute-Efficient DUST: Adaptive Population Allocation and Structured Perturbation
      Multiplexing* (Team 27).
- [x] Names + UNIs: Nikas Lukyanov (nl2951), David Fu (dyf2101), Junyang Ma (jm5914), Patrick Shen
      (pts2125), Srabon Nath (skn2134).
- [x] **Team responsibilities.** The user confirmed on 2026-11-28 that the team has no assigned
      individual roles. Report shared team responsibility without inventing assignments.

**Project Summary**
- [x] **Project goal** — test the hypothesis that B, C, and D can match baseline DUST's held-out loss with
      fewer perturbation draws / suffix-forward passes (B, C, D vs A). Source: proposal "Goals".
      State up front that the first C result is negative at equal forward passes (Track 3).
- [x] **Background context** — model: 8-layer, 512-wide GPT (plus the toy 4×64 used on CPU); data:
      FineWeb 1M / 10M tokens, BPE-4096, seq 2,048, batch 8, 544 held-out sequences per split;
      hardware **as actually run**: one NVIDIA L40S 48 GB per run on the university Slurm cluster,
      bf16 autocast, Python 3.11.5, torch 2.10.0 + cu128. The plan's GCP A100 40GB
      (`a2-highgpu-1g`) was not used. **Decided 2026-11-18:** every run on the L40S (sbatch pinned,
      roofline has it); the proposal already names the Insomnia cluster.
- [x] **Optimization methodology** — Track 1 cached-suffix replay (A), Track 2 adaptive allocation
      (`variance` / `agreement`), Track 3 Hadamard multiplexing, D = B + C. Engineering levers
      (masked-aware attention, CUDA Graphs / `torch.compile`) are out of scope.
- [x] **Profiling / benchmarking / evaluation tools** — list what exists: `torch.profiler` harness with
      `dust/<phase>` labels (`profiling.py`), CUDA-event timing with warm-up discarded and
      median/p10/p90 (`accounting.py`), analytic FLOPs / forward-equivalents checked against
      `FlopCounterMode`, roofline + MFU + Amdahl (`roofline.py`), launch-bound test, gradient cosine /
      bias / variance vs backprop (`gradient_check.py`), per-step `metrics.jsonl` + `compare_runs.py`,
      W&B (`tracking.py`). Include the offline Kineto reducer and detailed B/C/D roofline ledgers.
      Five frozen-estimate L40S cases have audited Kineto and roofline comparisons. Production
      NVTX and Nsight Systems captures are also verified. [Calibration record](../results/gpu-calibration/README.md) ·
      [Native timelines](../results/nsys-verification/README.md)
- [x] **Project links** — [GitHub](https://github.com/nikaslukyanov/dust) is public.
      Online W&B publication is excluded by the user's 2026-11-28 decision; link saved metrics and plots.

**Current Progress**
- [x] **(GPU) Baseline & experimental setup.** Full replay, cached suffix, and backprop completed at
      1M tokens on three L40S seeds, with all 18 preflight checks passing and offline W&B logs.
      Evidence: `results/baseline-three-seed/README.md`. The course report includes the literature
      and A/B/C/D experiment design.
- [x] **Metric provenance table** — for every number in the report: GPU model + count, dtype/backend
      (bf16 autocast vs fp32; SDPA kernel), batch × context, warm-up steps discarded, repetitions /
      seeds. For the GPU baseline: 1 × L40S, bf16 autocast, 8 × 2,048, 3 warm-up steps discarded,
      58 steps kept, 3 seeds, 1 repetition per seed, SDPA kernel **unknown**. CPU toy numbers must be labelled
      as such (FP32, 4×64 model, recorded seed counts, and CPU model unknown for historical checks).
- [~] **(GPU) Profiling / baseline analysis.** The baseline records phase times and a peak
      training allocation of 6.63 GiB. The matched frozen estimates link efficient SDPA kernels.
      Five Nsight Systems captures quantify activity and idle gaps. Nsight Compute returned
      `ERR_NVGPUCTRPERM`. The user approved leaving counter-based attribution pending as an
      external cluster-permission dependency. The historical training SDPA kernel is undetermined.
      [Calibration](../results/gpu-calibration/README.md) ·
      [Timelines](../results/nsys-verification/README.md) ·
      [Counter permission](../results/nsys-verification/counter-permission/README.md)
- [x] **First optimization status** — GPU result for Track 1: cached suffix cuts median step time
      13.54% ± 0.13 percentage points across three seeds (mean step medians 9.273 → 8.018 s).
      Mean test loss: 6.06783 vs 6.06719; **no** peak-memory saving. GPU trajectories are not
      bit-identical: maximum validation difference 0.003874 across 99 paired evaluations.
      Detailed provenance and compute conventions are in `results/baseline-three-seed/`. CPU results to report
      alongside: allocation measurement validated against seeds (variance ratio 1.01–1.02);
      multiplexing table (Hadamard > Rademacher, no win over plain DUST at nrep 8).

**Future Work**
- [x] **Remaining work and experiments.** Summarize smaller budgets, optimizer tuning, the
      interval sweep, multiplexing, Track D, distributed validation, the 10M-token follow-up, and plots.
- [x] **Scope adjustments.** Record the confirmed scope in the course report. Keep the current model
      size, validate Track D and the distributed path, and retain a bounded 10M-token follow-up.
      [Scope decisions](REMAINING.md#scope-decisions).

**Blockers & Limitations**
- [x] **Write up, with resolution or plan for each:**
  - The baseline, A/B, bounded A/B/C/D, and 10M campaigns completed on L40S. The report
    uses saved metrics and offline artifacts. Counter permission, exact paper agreement
    within noise, and hosted CI are tracked in the [completion status](REMAINING.md).
  - Bugs found by CPU tests and fixed (NaN variance, complex `c_max`, per-block draw counts, fp32
    cosine > 1, probe dtype crash on CUDA, checkpoint `set_state` on CUDA generators).
  - Multiplexing cannot beat plain DUST where direction count is the limit (Track 3 derivation);
    fp32 CPU cannot test the bf16 readout regime where it might.
  - Half-to-half agreement signal is deep in noise (cosines 0.01–0.08) → needs EMA; allocation
    defaults untuned; the 1M run is only 61 steps.
  - FLOP convention: resolved 2026-11-18, both counts logged (needed = 76% of executed). FLOP savings did show in
    wall-clock for Track 1, but not in full: 15.5% fewer FLOPs gave 13.5% less step time.
  - Upstream omits its execution optimizations; README assumes 8 GPUs for the default population.

---

## Foundation — done

- [x] **`new_implementation/groups.py` — one shared vocabulary for which parts of the network get perturbed together**
      (the output projections, the hidden MLP, the attention "hubs", embeddings, the head, and the
      attention internals). It maps every weight to its group, says which later layers a given
      perturbation can reach, and counts how many noise draws each group gets. Diagnostics, the cost
      model, and the allocator all read from this one file so they can never disagree.
- [x] **`dust.py` — split one training step into "estimate" then "apply".** Estimate does the
      forward passes and produces a gradient without touching the weights; apply normalizes it, runs
      a safety check, and takes the optimizer step. Same numbers as before, but now the estimate half
      can be measured, profiled, and reused on its own.
- [x] **`dust.py` — label each phase of the estimate** (clean pass, direct draws, embedding, hubs,
      head, local, scalars) so the profiler timeline reads in those terms instead of a wall of raw ops.

## Measurement stack — done (grade the gradient, count the cost, time the run)

- [x] **`new_implementation/gradient_check.py` — score DUST's gradient against the truth.** (Renamed
      from `diagnostics.py`: it checks one thing — gradient fidelity — so the name now says so.)
      Computes the exact backprop gradient to compare against, runs the DUST estimate without changing
      weights, and reports how well they agree (direction and magnitude) per group. Repeats over seeds
      to separate bias from noise, and reproduces the paper's "estimate improves with more draws" curve.
      It does **not** track training or held-out loss over time — that is the experiment campaign
      (below), a separate and later measurement.
- [x] **`new_implementation/accounting.py` — count the cost on paper, and measure it on hardware.**
      Two halves. (1) *Analytic:* from the model's dimensions and the per-group draw counts it counts
      the arithmetic **by formula** — no GPU, nothing runs — and reports it as "forward-pass
      equivalents" (how many clean forward passes' worth of work one update costs), aware that a
      perturbation deep in the network re-runs fewer layers than one near the input. This is what makes
      variants A/B/C/D comparable before we spend any GPU time, and it sizes memory. (2) *Measured:*
      times real steps correctly (CUDA events, warmup discarded, median/p10/p90) and flags when a step
      is limited by CPU launch overhead, not GPU math. (The roofline — FLOPs vs bytes moved — lives
      in `roofline.py`; see Performance extensions.)
- [x] **`new_implementation/profiling.py` — the torch.profiler harness.** Produces the per-op and
      per-phase breakdown and a timeline trace, plus a quick "double the batch and see if the time
      doubles" test that says whether we're GPU-bound or launch-bound before trusting any savings number.
- [x] **Gradient quality/cost extension implemented and CPU verified.** Strict FP32 references
      disable ambient autocast and restore precision settings. The frozen CLI scopes inference
      around estimates, discards configurable warm-ups, reports per-matrix/layer-type statistics,
      empirical bias and sample variance, and fits signed cosine means against nominal K.
      Raw seed samples, exact recipes, separate needed/executed axes and unavailable populations
      remain auditable. [Commands and metric definitions](../EXPERIMENTS.md#frozen-model-diagnostics).
      **Initialized and trained L40S ladders verified.** Jobs `14165454/14165455` completed all
      requested rows. All six CUDA checks passed for strict reference precision and
      no-grad/inference estimate equivalence.
      [Protocol, results and limitations](../results/gradient-quality-verification/README.md).
- [x] **P0 paired quality decision protocol.** The frozen diagnostic records row-offset,
      input, result, and source hashes. The comparator uses locked identities and paired
      perturbation-seed means for quality and CUDA time intervals. CPU verification covers
      artifact integrity and time-cap checkpoint selection.
      [Protocol and commands](../EXPERIMENTS.md#paired-quality-decisions).
- [x] **P1 bounded hidden sigma implementation and CPU verification.** The CPU frozen gate
      returned inconclusive. All nine toy cases matched on interrupted recovery. The broad
      CPU checks use `87f9a8b`, and the staged setup checks use `a5071a2`.
      [CPU evidence and report regeneration](../results/p1-adaptive-sigma-verification/README.md) ·
      [Toy, Slurm preview, resume, and summary commands](../EXPERIMENTS.md#hidden-activation-sigma-experiment).
- [x] **P1 Ironman portability.** The declared RTX 3090 is bound to the frozen
      evidence and conditional training runtime. Independent CPU verification passed
      140 tests at `0fbdb26`. The Insomnia jobs `14308757` and `14308857` failed
      and exited without launching frozen evaluation.
      [Portability evidence](../results/p1-adaptive-sigma-ironman/README.md) ·
      [Insomnia job records](../results/p1-adaptive-sigma-native/README.md).
- [x] **P1 native correctness smoke.** Strict deterministic CUDA matched all 60
      initialization gradients on Ironman. The independent CPU verifier reopened
      the two-update checkpoints and matched training state and selected weights
      byte for byte.
      [Attribution and smoke commands](../results/p1-adaptive-sigma-ironman/commands.md).
- [x] **P1 native frozen gate and conditional training.** The RTX 3090 run completed
      with exit 0, 90 held-out estimates, 18 warm-ups, and no discarded attempts.
      Independent verification confirmed the locked FAIL decision. Three comparisons
      failed and initialization versus fixed sigma passed. The conditional three-seed
      1M campaign and its test pass were skipped. The controller chose 0.1 throughout
      held-out evaluation, so the result does not establish useful adaptation.
      [Native result, costs, and limitations](../results/p1-adaptive-sigma-ironman/frozen/report.md) ·
      [CPU archive replay](../results/p1-adaptive-sigma-ironman/commands.md#regenerate-the-archived-frozen-summary-on-cpu).
- [x] **10M recipes for the frozen quality diagnostic.** Use `quality --recipe-tokens 10M`
      with the validated 10M backprop checkpoint. Native L40S job `14177318` completed.
      The audit binds the seed 43 checkpoint, diagnostic batch, population recipes, and saved
      metrics. [Launch command](../EXPERIMENTS.md#frozen-model-diagnostics) ·
      [Verified results](../results/quality-10m-verification/README.md)
- [x] **Frozen-model diagnostics CLI** (`scripts/gpu_diagnostics.py`): `profile` keeps ordinary,
      synchronized-phase, and profiler timings separate. `quality` reuses one model and batch for
      the shipped populations, with FP32 chunked backprop and bf16 DUST on CUDA. Both record source,
      data, runtime, recipes, and frozen-model hashes. Quality saves raw perturbation-seed metrics
      and mean/sample-SD summaries. CPU toy checks, explicit failures, and safe Slurm dry runs are
      implemented. Schema 2 uses `device_span_us` for elapsed CUDA annotation spans and flags
      the raw table's attribution limitation. Use a fresh output directory; these diagnostics do not resume.

      ```bash
      OMP_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py profile --toy --warmup 1 --repeats 2 --output runs/profile-toy
      OMP_NUM_THREADS=1 python3 scripts/gpu_diagnostics.py quality --toy --scales 1 2 --seeds 0 1 2 --output runs/quality-toy
      .venv/baseline-cu128/bin/python scripts/launch_diagnostics.py profile --dry-run --output runs/profile-gpu
      .venv/baseline-cu128/bin/python scripts/launch_diagnostics.py profile --output runs/profile-gpu
      .venv/baseline-cu128/bin/python scripts/launch_diagnostics.py quality --populations 256 --seeds 0 1 --output runs/quality-gpu
      ```

      Add `--checkpoint /path/to/best.pt` for trained weights. The default is seeded initialization.
      See [usage and measurement scopes](../EXPERIMENTS.md#frozen-model-diagnostics).
- [x] **`new_implementation/checkpoint.py` — resume a run exactly where it stopped.** Saves everything
      needed to continue bit-for-bit (weights, optimizer momentum, the noise generator's state, the
      allocator's state, the step count), writes it safely, one file per worker.
- [x] **`new_implementation/tracking.py` — optional Weights & Biases logging.** `--wandb PROJECT`
      on `dust.py` / `baselines/backprop.py` mirrors each metrics.jsonl record to W&B (live curves,
      cross-run comparison); resume continues the same W&B run. Tested with a fake W&B and the real
      package offline (`test_tracking.py`). The project uses saved metrics and offline logs.
- [x] **Audited the whole stack against the profiling lecture** and fixed what was off: the timing
      method, warmup, reporting percentiles, a stability guard in the curve fit, the precision the
      reference gradient is computed at, and a caveat that FLOP savings may not show up in wall-clock.

<a id="tests-for-the-measurement-stack-cpu--done-except-ci-and-the-gpu-checks"></a>

## CPU tests for the measurement stack

The modules above were written without tests. Each test checks against an independent truth, and a
deliberately broken version of the code must fail it. Run: `python -m pytest new_implementation/`.

- [x] **`test_checkpoint.py`** — a run saved after 2 steps, rebuilt from different seeds, loaded and
      continued is bit-for-bit the 4-step run that never stopped (weights, momentum, noise generator);
      resuming without the generator or the momentum must diverge. Also: bf16 embeddings and the
      per-group learning rates round-trip, no `.tmp` is left behind, per-rank files, world mismatch.
- [x] **`test_gradient_check.py`** — `compare` on known answers; the backprop reference against a
      finite difference along each parameter's gradient (must also reject a half-size gradient);
      seeded, weight-preserving estimates; `fit_cosine_law` recovers a known law; on a tiny model the
      estimate's cosine to backprop rises with population (head 0.07 → 0.18 at 8× draws), and its
      scale matches the centering factor (head projection 0.506 vs the predicted 1/2).
      Fixed two bugs it found in `gradient_check.py`: one seed gave a NaN variance (now raises), and a
      fit with no positive ceiling returned a complex `c_max` (now NaN with a note).
- [x] **`test_groups.py`** — every parameter of a real GPT (tiny, base, odd depth) maps to a group; the
      value-embedding blocks match `model.has_ve`; population K = writers + hidden + hubs + embedding for
      every shipped recipe; whole-model attention-internal counts equal the draws `local_errors` samples.
      Fixed a bug it found: `group_draw_count`/`total_draws` returned *one block's* q/k/v/gate/ve count as
      the whole-model total (they are per block); now `count × blocks` (needs `n_layer`), plus a
      `population()` helper. `accounting` was unaffected (it already looped over blocks).
- [x] **`test_accounting.py`** — `analytic_cost`'s forward FLOPs (clean + direct + embedding + scalars)
      equal what PyTorch executed in a real `DUST.estimate` under `FlopCounterMode`, attention included
      (the CPU SDPA is swapped for an identical explicit-matmul attention), in suffix and full-replay
      modes; a wrong-suffix prediction fails. Also: window sizes and parameter bytes vs the model, the
      suffix saving, world split, memory scaling, nearest-rank percentiles, `RunMeters`, `measure`.
      The current tests distinguish needed FLOPs over allowed keys from modeled dense-executed
      FLOPs over all keys. [Accounting evidence](../results/local-attention-accounting-verification/README.md)
- [x] **`test_profiling.py`** — `profile_estimate` labels every `dust/<phase>` in the table and the trace;
      `profile_training` stops after its schedule; `launch_bound_test` gives the right verdict for steps
      of known cost (constant → launch-bound, proportional → GPU-bound).
- [x] `gradient_check._cosine` now computes in float64: fp32 over the embedding group gave cos(g, g) =
      1.00016 and failed `test_compare_on_known_answers` on this machine.
- [~] **CI** — `.github/workflows/cpu-tests.yml` is implemented on `patrick-cpu-ci` for pushes and
      pull requests. It runs both `new_implementation/` and `scripts/` with CPU PyTorch and full
      upstream history. Independent review, syntax checks, and Linux dependency resolution passed.
      Hosted red/green execution remains pending; the user deferred repository Actions configuration.
- Note: the estimate's expected size is (1 − 1/n) of the gradient (centering includes the draw
  itself; n = nrep for direct sites, the batch for the head), and smaller still for σ-smoothed and
  attention-internal groups (measured 0.25–0.44 on the tiny model). Read `rel_norm` with that in mind.
- [x] **Training-time metrics wired in — `run_metrics.py`, `dust.train()`, `backprop.train()`.** Both
      loops write one record per step: cumulative analytic FLOPs / forward-equivalents / draws,
      `train_seconds` and GPU-hours (eval, probes, checkpoint writes excluded), honest `elapsed_seconds`,
      step time, peak memory (CUDA), the allocation when it changes; optional gradient-cosine probe vs
      backprop every N steps (`--probe-interval`, `--probe-seeds` ≥ 2 adds variance/bias). Fixes the old
      `elapsed_seconds`, which counted evaluation time as training time.
- [x] **Checkpoint/resume wired into `dust.py`** (`--checkpoint-interval`, `--resume`). Refuses a
      different model/recipe/seed/world/data; rewinds `metrics.jsonl` to the checkpoint; restores best
      val + best weights. Fixed `checkpoint.load_state` for CUDA generators (`set_state` needs a CPU
      tensor) — verified on GPU by the preflight resume check (L40S: weight difference 0.0, generator
      state identical). Backprop baseline has logging but no resume.
- [x] **Recover a torn metrics tail.** Resume reads the committed prefix and ignores a malformed
      later row. Direct coded recovery verifies the saved next-step allocation and exact continuation
      in `test_coded_adaptive_resume_uses_the_saved_next_step_recipe`; campaign recovery covers
      both ASCII and invalid-UTF-8 tails in `test_b_pilot_recovery.py`. The direct fixed path also
      reproduced uninterrupted state; an invalid committed row was rejected without file changes.
- [x] **`toy.py` + `--toy` / `--device`** — CPU smoke runs of both trainers (DUST: val 8.32 → ~2.1 in
      40 steps, ~15 s). **`test_training.py`**: train() = bare `DUST.step` loop; both methods learn; logged
      cost = steps × analytic cost (draws checked against `groups`); eval excluded from train time; the
      probe leaves training bit-identical; a crash past the checkpoint + resume = the uninterrupted run;
      resume refuses a changed seed/recipe; the CLIs run and resume. Resume and probe tests verified to
      fail when the rewind or the RNG restore is removed.
- [x] **Original fused-update checker implemented.** `new_implementation/upstream_check.py` stages
      hash-verified `b20f7c0` sources and compares two updates against explicit `estimate` + `apply`.
      Exact CPU state comparisons and a denominator-mutation negative control passed, including
      the public command from a Git-free archive. [Usage](../EXPERIMENTS.md#upstream-update-check).
      L40S job `14164375` matched both update trajectories exactly at `db6a248` with the 1M-token
      recipe and population 256. [L40S run evidence](../results/upstream-equivalence-verification/README.md).
- [x] **Baseline = the original code, proven on CPU.** `test_upstream.py` checks upstream `dust.py` + `model.py`
      out of git history (`b20f7c0`) and trains a tiny model with each: `--full-replay` and cached-suffix
      both end at bit-identical weights and losses. So the upstream baseline is `dust.py --full-replay`,
      with our records attached — no second copy of the code to keep in sync.
- [x] **Fixed: the gradient probe crashed on CUDA.** The fp32 backprop reference ran without autocast, and
      on CUDA the embeddings are bf16, so the first Linear raised a dtype mismatch (CPU tests never store
      bf16). `reference_gradients` now widens them for the pass and restores them exactly, and
      backpropagates one sequence at a time (`chunk`) so the probe's memory stays near a training step's.
      Reproduced and tested on CPU by narrowing the embeddings by hand. Ran on the GPU in the
      baseline job (every 10 steps, both modes; mean probe cosine 0.238 at population 256).
- [x] **Per-phase time in every record** (`phase_seconds`: clean / direct / embedding / hubs / head /
      local / scalars), so one training run shows where the suffix saving lands without a profiler rerun.
- [x] **`gpu_preflight.py`** — the (GPU) checks below as one script that runs in minutes and writes
      `preflight.json`; **`compare_runs.py`** — the side-by-side table of finished runs.
- [x] **CUDA paths and probe memory.** The baseline records separate CUDA-event timing, training
      peaks, and probe peaks at batch 8. Each of the six DUST runs has seven `probe.peak_memory_gib`
      values, ranging from 6.64877 to 6.64975 GiB. Native two-L40S NCCL verification covers adaptive
      recovery, rank payload hash mismatches, and rank-specific checkpoint/RNG state.
      [Baseline records](../results/baseline-three-seed/README.md) ·
      [NCCL verification](../results/distributed-validation-verification/gpu/README.md)
- Note: `flops` = needed, `flops_executed` = executed (since 2026-11-18; older runs: one hybrid count).

<a id="validation--todo-needs-gpu-time"></a>

## Validation

- [x] **(GPU)** The split estimate/apply path matched the original fused update for two full-replay
      updates on L40S under the recorded seed and runtime contract.
      [Exact state and RNG verification](../results/upstream-equivalence-verification/README.md).
- [x] **(GPU) Descriptive paper comparison.** The verified 10M ladder compares five layer
      types at four populations with the published fitted ordinates.
      [Signed differences and fit extraction](../results/quality-10m-verification/README.md#figure-5-comparison)
- [ ] **Exact agreement with the paper within noise.** External dependency approved by the
      user on 2026-11-30. The paper checkpoint, diagnostic batch, and replicate uncertainty
      are unavailable. [Comparability limits](../results/quality-10m-verification/README.md#figure-5-comparison)
- [x] **(GPU)** Batch-scaling probe: 2× batch produced 2.19× step time
      (`results/baseline-test/preflight/preflight.json`). This records scaling behavior;
      it does not identify the limiting hardware resource. The later timeline investigation is [verified](../results/nsys-verification/README.md).

## Track 1 — only re-run the part of the network a perturbation affects (baseline A) — done, three-seed GPU comparison passed

A perturbation injected at some layer can only change the layers after it. Re-running the whole network
to score it is wasted work. This track caches everything up to the injection point and re-runs just the
tail.

- [x] **`model.py`** — add a way to run the model starting from a chosen layer using cached inputs, and
      rebuild the normal forward pass on top of it. (`GPT.forward_from`; `forward` is now
      `forward_from(0, ...)`, and can record the stream entering each block.)
- [x] **`dust.py`** — during the clean pass, cache each block's input; then score the direct draws by
      re-running only the layers after the injection point instead of the full network. On by default;
      `--full-replay` (`DUST(..., suffix=False)`) keeps the public code's behaviour as the upstream
      reference, with the same noise stream. Saved in `config.json` as `execution`.
- [x] **Gate, CPU half:** `new_implementation/test_suffix.py` — on a tiny fp32 model, suffix and full
      replay give identical gradient estimates under a matched seed (max relative difference 0.0), and
      block-execution counts prove draws at block l skip blocks before l. A deliberate off-by-one start
      block fails the check. Predicted saving from `accounting.analytic_cost`: 15.5–17.9% of update
      FLOPs across the shipped recipes (16.4% at 1M/16k).
- [x] **(GPU) Gate, GPU half** (job 13891039, one L40S, 1M / population 256 / seed 42; report in
      `results/baseline-test/`). Equivalence under bf16: max relative
      difference 1.5e-7 on one estimate, as expected small and not zero. Runtime vs `--full-replay`:
      median step 9.319 → 8.061 s (−13.5%), training time 568.3 → 491.7 s. Peak training memory:
      6.63 GiB in both — **no saving**. Loss: best val 6.0755 vs 6.0752; the two trajectories are
      not bit-identical (max validation difference 1.3e-3 over 33 evaluations).
- [x] **(GPU)** Repeated over seeds 42/43/44 with alternating execution order. Paired reduction
      13.54% ± 0.13 percentage points; report and evidence in `results/baseline-three-seed/`.
- Note: this is the **only** paper optimization still missing from the public code — the other two
  shortcuts are already in it. It's also the groundwork that multiplexing (Track 3) builds on.

## Track 2 — spend noise draws where they help most (B, our idea)

The stock three-seed GPU comparison is complete. [Results and audit](../results/ab-three-seed/README.md).

The paper hand-tunes how many draws each group gets and freezes it. Our idea is to decide it live, giving
more draws to the groups whose estimate is least reliable.

- [x] **Math verified.** The literature confirms the rule: draws in proportion to each group's noise
      minimizes total gradient error, and a group's importance already enters through its noise, so we
      don't weight it separately. We can measure that noise for free by splitting each step's draws in
      half and comparing. One trap to avoid (don't compare already-averaged numbers). Written up in
      `lessons/literature-findings.md`.
- [x] **`new_implementation/allocation.py`** — both policies the proposal names, on a fixed budget,
      with a floor per unit (two chunks per GPU), counts rounded to `world × nrep` by largest
      remainder, measurements EMA-smoothed, recomputed every N steps, each recompute moving only part
      of the way, and each allocation used from the step after the one that measured it.
  - **`variance`** (Neyman): draws ∝ per-draw noise. Units: each block's `writers`, each block's
    `hidden`, and `embedding`.
  - **`agreement`** (gradient agreement / the norm test): draws ∝ noise² ÷ signal², which targets a
    shared moment-based proxy for cosine between half-population estimates. The ratio is scale-free,
    so the policy also reallocates the `hubs`.
- [x] **Split measurement hook.** `DUST.direct_errors(split=True)` sums the draw chunks it already
      runs into two halves. `split_statistics()` reports per-draw variance, squared gradient norm,
      and half-to-half cosine. The hook adds no forward pass and leaves the gradient estimate
      bit-identical. Reading the statistics adds one host sync after the draw loops. The
      `roofline(..., split=True)` ledger includes the extra reassemblies and statistics arithmetic.
- [x] **Integrated** into `dust.train()` (`allocation=...`; CLI `--adaptive`,
      `--allocation-policy/-interval/-budget/-objective`). Allocator state is in the checkpoint; resume
      refuses changed options. `metrics.jsonl` logs each new `allocation` plus the `allocation_noise`
      and `allocation_agreement` behind it; `result.json` totals the decision's own time as
      `allocation_seconds` (the proposal's "cost of recomputing allocations").
- [x] **`test_allocation.py`** (18 tests, CPU, ~30 s). Hand-solved allocations for both policies and a
      brute-force search (allocating by variance instead of noise must lose); measuring leaves the
      estimate and a whole training run bit-identical; the budget holds at every reallocation; logged
      FLOPs equal the sum of each step's cost under the allocation in force; resume equals an
      uninterrupted run. Against the real estimator, over seeds:
  - split-half variance ÷ variance over seeds = 1.01–1.02 pooled (0.92–1.06 per parameter);
  - split-half signal ÷ squared mean gradient = 0.87 pooled over 40 seeds (0.67–1.23 per parameter);
  - the measured half-to-half cosine matches the literature's ρ/(ρ+1) per parameter (e.g. 0.051 vs
    0.051, 0.028 vs 0.029, 0.080 vs 0.093).
- **What the toy shows about the signal** (4×64 model, 4–8 draws per unit): half-to-half cosines are
  0.01–0.08, i.e. every unit is deep in the noise. The variance signal is still tight per step; the
  agreement signal needs its EMA. Expect the same at population 256 on the real model.
- Toy training, 20 steps, one seed — **plumbing check, not a result**: fixed 1.975; `variance` 1.879;
  `agreement` 1.870 best val, at the same forward-equivalents within 1%. Decision time 1.6 ms over the
  run. Under `variance` with learning-rate weighting the embedding's noise is ~300× any block's (its
  rate is 1000), so it takes every spare draw.
- Decisions made while writing it — **team to confirm**:
  - **`variance` does not reallocate the `hubs`.** A hub's estimate is the target the attention
    internals are scored against, not a weight gradient, so its noise is in different units.
    `agreement` is scale-free and does include them. Head, attention internals and scalars are never
    moved (cheap, outside K).
  - **`variance` weighs noise by learning rate by default** (`--allocation-objective update`; the
    bibliography's weighted objective, K ∝ √w·σ): the token embedding's rate is 1000 against ~0.25 for
    the blocks. `gradient` weighs raw gradient noise instead. Which is better is an experiment.
  - **Budget is a draw count by default**, as the proposal says ("the same total budget; adaptive
    methods change only its distribution"). `--allocation-budget flops` fixes the analytic FLOPs
    instead (draws ∝ noise / √cost).
  - **Recipes with a unit under the floor are adjusted at step 0** (e.g. population 256, where the
    last blocks get 2 draws = one chunk): lifted to the floor, paid for by the rest. So B's starting
    allocation is not exactly A's there.
  - Defaults (interval 4, EMA 0.7, rate 0.5) are untuned guesses; the 1M run is only 61 steps. No
    dead-band beyond the damping.
- [x] **Two-rank CPU verification.** Gloo pooled known-answer split statistics. Both B policies
      reallocated and matched uninterrupted runs after recovery. The fixed and interval-0 runs
      matched at the same starting recipe. [Verification](../results/distributed-validation-verification/README.md).
- [x] **(GPU) Multi-GPU path.** Job `14175534` verified pooled statistics, fixed and interval-0 controls,
      and both B allocation policies on two L40S GPUs. [Native NCCL archive](../results/distributed-validation-verification/gpu/README.md).
- [x] **A/B runner:** compare both policies against the stock fixed case at equal draw budgets.
      Each interval-0 case has a fixed control with the same adjusted starting recipe.
- [x] **GPU functional checks:** seven five-step L40S cases completed; interrupted recovery passed
      with deterministic CUDA. Default CUDA showed small embedding-momentum differences between
      matched controls. [Verification and limitations](../results/ab-runner-verification/README.md).
- [x] **(GPU)** The 1M-token A/B campaign completed all 21 cases. Both adaptive policies
      increased selected-checkpoint test loss. Agreement reduced analytic compute and training time.
      The report includes all seven cases, matched measurement comparisons, recovery, and audit
      evidence. [Campaign report](../results/ab-three-seed/README.md).
- [x] **B pilot runner and CPU verification.** Ran all 30 validation-only toy cases and recovered
      seed 81 after a checkpoint with a changed allocation. Verified the paired summary and Slurm
      dry run. [Verification](../runs/budget-development/b-pilot-lifecycle.md).
- [x] **(GPU) Smaller draw budgets and allocation intervals.** The two L40S jobs completed 30
      validation-only cases in total at 128 or 256 direct draws. CPU job `14175311` verified all full
      states and best-weight receipts. The archive reproduces all 13 paired comparisons.
      [Pilot results](../results/b-pilot/README.md).
- [x] **Validation-only optimizer search implementation.** `b-optimizer` gives fixed B128 tilted
      and adaptive variance interval 4 the same four learning-rate/momentum candidates on tuning
      seeds 91/92. CPU verification covers all 16 cases, interruption/resume, completed-case skips,
      and reproducible selection bound to verified inputs. Selection reports paired seed results
      and an observed-checkpoint FLOP-cap comparison. [Commands](../EXPERIMENTS.md#validation-only-optimizer-search).
- [x] **(GPU) Optimizer tuning.** The 16 native cases selected learning rate 0.25 and momentum
      0.90 for both methods. CPU job `14177024` audited every saved state.
      [Equal-draw and FLOP-cap results](../results/tuning-verification/native/README.md#b-equal-draw-and-executed-flop-comparisons).
- [x] **Reserved-seed campaign implementation.** `b-selected` freezes the audited settings
      and compares both methods on seeds 42/43/44. The CPU toy verifies all six cases, recovery
      after an allocation decision, and test loss at the selected validation checkpoint.
      [Commands](../EXPERIMENTS.md#reserved-seed-b128-comparison).
- [x] **(GPU) Reserved-seed evaluation.** Job `14177364` verified the six `b-selected`
      cases. Adaptive B increased best validation loss, training time, and modeled FLOPs
      on all three seeds at equal draws. It also lost within the fixed compute cap.
      [Training archive](../results/final-training-verification/README.md)

## Track 3 — perturb several groups at once and untangle them (C) — built and CPU-tested; first result is negative

Instead of testing one group per forward pass, perturb several at once using coded patterns, then
separate out each group's individual effect afterward.

- [x] **Math verified.** The decode is exact to first order, but a second-order cross-term (curvature
      between groups) survives and biases the result when groups interact. The fix is a specific
      structured code, small noise, and only multiplexing groups in the same or neighboring layers. The
      catch: the groups cheapest to multiplex together are exactly the ones most prone to this bias.
      Written up in `lessons/literature-findings.md`.
- [x] **Codebook + decoder — `new_implementation/multiplexing.py`.** Sylvester Hadamard codes without
      the all-ones column (rejects the baseline and each group's own curvature), restricted to columns
      with an odd number of set bits — the literature's "sum-free" set — so that no second-order cross
      term reaches any group. G groups need sequences of M passes with M/2 ≥ G (2 groups: 4 passes).
      Random-sign (Rademacher) codes of the same length for the comparison. Decoder = code column
      correlated with the losses, centered over the sequence (DUST's reward centering, with the code
      sequence as the centering group). `test_multiplexing.py` proves it on controlled losses: a linear
      loss is recovered exactly; on a quadratic loss the sum-free code is still exact, while columns
      1, 2, 3 of H4 leak each pair's cross-curvature onto the third group at full strength, as the
      math predicts.
- [x] **Estimator + training — `DUST.multiplexed_errors`, `dust.py --multiplex hadamard|rademacher`.**
      Each block's writers and hidden layer (two groups that restart at the same block) share
      sign-coded passes: the same draws per group, half the forward passes for those groups.
      `accounting.analytic_cost(multiplex=True)` charges the shared passes once and still counts both
      groups' draws (the proposal's rule); it equals the FLOPs PyTorch executes, exactly. Metrics gain
      `direct_forwards`, the suffix-forward count.
- [x] **Constraint** — `multiplexed_errors` refuses groups that are not in the start block or the one
      after it.
- [x] **Experiment, CPU half — `multiplex_experiment.py`** (toy 4×64 model at init, block 0, cosine to
      backprop, mean over 16 seeds; P = 32 draws per group):

      | method | forward passes | cosine, nrep 2 (writers / hidden) | cosine, nrep 8 |
      |---|---|---|---|
      | separate (DUST as is) | 64 | 0.375 / 0.413 | 0.481 / 0.511 |
      | separate, half the draws | 32 | 0.284 / 0.308 | 0.365 / 0.391 |
      | joint, independent noise | 32 | 0.280 / 0.299 | 0.359 / 0.379 |
      | Hadamard | 32 | 0.313 / 0.317 | 0.313 / 0.317 |
      | Rademacher | 32 | 0.218 / 0.255 | 0.218 / 0.255 |

  - Exactly orthogonal codes beat random signs, as the literature says.
  - **At equal forward passes Hadamard does not beat plain DUST**: slightly ahead at nrep 2, behind at
    nrep 8 — and the shipped recipes use nrep 8–16 from population 1024 up.
  - **Why (our derivation, consistent with the table; team to check):** a code sequence holds one
    noise direction per group, so M passes test G directions however long the sequence is — 2
    directions per 4 passes here. Plain DUST tests one fresh direction per pass and loses one per
    chunk to centering: (nrep − 1)/nrep directions per pass, i.e. 1/2 at nrep 2 (a tie) and 7/8 at
    nrep 8. Gradient quality follows directions tested, so coding cannot win where the estimate is
    limited by direction count. This is the bibliography's MeZO caveat ("multiplexing re-allocates
    passes; it does not shrink the per-estimate dimension cost") showing up in numbers.
  - **Where C can still win:** where the reward *readout* is the limit rather than the number of
    directions — bf16 rounding on small loss changes (the paper raises σ to 0.4 in the deeper half for
    this reason). A sequence reads each direction M times and cancels curvature exactly, so it
    tolerates a larger σ. CPU runs are fp32 and cannot show this.
  - Toy training, 20 steps, one seed, untuned — plumbing check: C reaches 2.28 (Hadamard) / 2.14
    (Rademacher) best val against 1.98 for A, at 27% fewer forward-equivalents.
- [x] **(GPU) Experiment, GPU half.** The one-L40S diagnostic compared frozen initialized and
      1M-backprop states at matched suffix work for blocks 0, 3, and 6 across the pilot σ sweep.
      [Job 14168436 archive](../results/multiplex-pilot-verification/README.md)
- [x] **Higher code-rate implementation.** Explicit H4 rate 3/4 and H8 rate 3/8, random-sign
      controls, hub activation-error targets, and adjacent-block groupings are implemented.
      CPU verification covers exact linear recovery, predicted cross-curvature, reference
      derivatives, split sequences, replay counts, and the complete 21-cell toy diagnostic.
      [Commands and work conventions](../EXPERIMENTS.md#three-group-multiplexing-diagnostics).
- [x] **(GPU) Higher code-rate pilot.** Independently verified the 42-cell initialized/trained
      comparison on one L40S. [Job 14176900 archive](../results/multiplex-code-rates-verification/README.md)
- [x] **Detailed coded cost.** `roofline(..., multiplex='hadamard')` and
      `roofline(..., multiplex='rademacher')` charge shared passes once and include coded estimator
      overhead. Native CPU counters verified the ledger. Frozen L40S captures compare both coded
      predictions with measured estimate windows. [Calibration record](../results/gpu-calibration/README.md)
- [x] **C learning-rate pilot implementation.** The finite `c-retune` matrix runs both codes
      and same-rate full/half controls on two tuning seeds. CPU verification covers paired
      summaries, validation-only selection, exact interrupted recovery, and completed-run skips.
      [Commands and normalization caveat](../EXPERIMENTS.md#method-c-learning-rate-pilot).
- [x] **(GPU) C learning-rate retune.** All four methods selected learning rate 0.25 on
      validation loss. CPU job `14177025` audited all 18 saved states. The rate changes
      ordinary matrix groups together, so the pilot cannot isolate reward centering.
      [Same-rate control results](../results/tuning-verification/native/README.md#c-same-rate-controls).

## Track D adaptive multiplexing

- [x] **CPU implementation.** Each block's writers and hidden layer share one allocation count.
  Split measurement uses whole sequences for both code kinds. CPU checks cover exact draw budgets,
  FLOP caps with legal rounding slack, and one-rank resume after reallocation.
  [Run the matched toy commands](../EXPERIMENTS.md#adaptive-multiplexing-on-cpu).
- [x] **Single-L40S functional verification.** Frozen split measurement, fixed C versus
  interval-zero D, interrupted recovery under both policies, and checkpoint rejection passed.
  [Job 14167997 archive](../results/adaptive-multiplexing-verification/gpu/README.md)
- [x] **Detailed coded split cost.** The roofline ledger includes the half accumulations,
  partial-chunk contractions, reassemblies, and statistics for both code kinds. Native CPU
  checks verify matmul FLOPs and operation counts. [Roofline Python API](../new_implementation/README.md#model-estimate-costs)
- [x] **Frozen-estimator pilot implementation.** All nine methods passed the real CPU campaign
  and independent verification. Calibration and evaluation use disjoint perturbation seeds;
  the saved calibration receipt precedes evaluation.
- [x] **(GPU) Frozen-estimator pilot.** Job `14176925` completed the 18-cell L40S comparison
  with the initialized and 1M backprop states. The archive verifies the disjoint calibration
  and evaluation seeds, coded estimator quality against FP32, and measured cost.
  [Native archive and verified results](../results/adaptive-multiplex-pilot-verification/README.md).
- [x] **(GPU) Training comparison.** Job `14177467` verified all 12 `d-training` cases on seeds
  95, 96, and 97. Fixed C had lower validation loss, modeled work, and training time than D on
  every seed. It also had lower best validation loss under C's final work cap. The validation
  and work gate ruled out a longer D run. D versus B changes coding and allocation constraints.
  [Training archive](../results/final-training-verification/README.md)
- [x] **Two-rank CPU recovery.** Real Gloo ranks rejected incompatible checkpoint sets before rank 0
  changed run artifacts. Both D policies recovered after a real interruption and matched uninterrupted
  runs. [Verification](../results/distributed-validation-verification/README.md).
- [x] **(GPU) Distributed recovery.** Job `14175534` verified both D policies and checkpoint fault handling
  with the full model on two NCCL ranks. [Native NCCL archive](../results/distributed-validation-verification/gpu/README.md).

## Model sizes — excluded

- **OUT OF SCOPE:** the two smaller model configurations and their size study remain excluded
      by the user's scope decision. The active 10M-token follow-up keeps the existing model.

<a id="measurement--performance-refinements--todo-from-the-lectures-detail-in-lessonslecturesmd"></a>

## Measurement and performance refinements

All lectures are now read in full. The measurement stack above is built and matches the course method;
these are the refinements the lectures call for, grouped by file.

- [x] **roofline + regimes — `new_implementation/roofline.py`.** Per-op FLOPs, dtype-aware bytes,
      kernel launches and host syncs for every phase of one update (the same phase names as the
      profiler labels), placed on an **L40S** (default, since 2026-11-18), A100 or H100 roofline: compute / bandwidth / launch floors,
      the regime per phase, best-case MFU, plus `mfu()` and `amdahl()` for measured numbers. Models
      both SDPA kernels the explicit mask allows (`efficient`, `math`) and suffix vs full replay.
      `python new_implementation/roofline.py --population 256`. Checked on CPU
      (`test_roofline.py`): its matmul FLOPs match a real `DUST.estimate` under `FlopCounterMode`
      exactly, in both suffix and full-replay modes.
      **Prediction worth testing:** at K=256 the update is *bandwidth*-bound, not launch-bound —
      3.4 s GPU floor vs a 0.34 s launch floor, 67% of GPU time in unfused elementwise ops (rotary,
      relu², the fp32 logit cap every draw, norms, residual ops); weights are <1% of bytes, so they
      are not "re-streamed like decode". With the `math` attention kernel it is 8.2 s, dominated by
      the materialised [T, T] scores.
- [x] **Offline B/C estimate ledgers.** Compare fixed, split, and coded estimates with the
      [roofline Python API](../new_implementation/README.md#model-estimate-costs). Native CPU matmul,
      reassembly, and noise counters checked the detailed costs.
- [x] **Matched Kineto calibration CLI.** Run the [five frozen cases](../EXPERIMENTS.md#matched-kineto-calibration)
      on CPU and verify their recipes, replay counts, trace scope, and measured-versus-modeled arithmetic.
      CPU runs mark GPU evidence unavailable.
- [x] **(GPU) Frozen-estimate roofline comparison.** Stock, matched fixed, split, Hadamard, and
      Rademacher completed on L40S. The audit verifies SDPA links, phase activity, host API
      durations, and disjoint time fractions. [Calibration record](../results/gpu-calibration/README.md)
- [x] **Account for local attention baseline recomputes.** Implemented and verified on CPU.
      Native math SDPA confirmed the missing baseline work in `DUST.local_errors`; the L40S trace
      contains 32 such calls. Each eligible group/layer now charges `draws + world` attention forwards.
      Cost records and DUST checkpoints carry `local-attention-baselines-v1`; direct and A/B resume
      reject incompatible checkpoints before artifact changes on the verified one-rank path.
      Distributed recovery validates one committed generation across ranks before artifact changes.
      Training mathematics, draw counts,
      roofline formulas, and archived results are unchanged. See the
      [verification record](../results/local-attention-accounting-verification/README.md) for commands
      and the remaining limits of the analytic estimate. Native SDPA, real interruption/resume,
      rejected checkpoint preservation, and historical summaries passed. No new GPU campaign is required for this
      arithmetic correction. The population experiments remain separate.
- [x] **Offline GPU trace reduction.** Summarize GPU activity unions, observed idle gaps, and
      issuing phases from Kineto and Nsight Systems SQLite schema `3.4.0`. Per-window status records
      incomplete kernel evidence and invalid ownership. See the [command reference](../EXPERIMENTS.md#offline-profile-analysis)
      and [Kineto verification record](../results/profile-calibration-verification/README.md).
- [x] **Nsight capture implementation.** Opt-in NVTX phase labels and a separate capture process
      preserve ordinary calibration timing. The paired runner verifies frozen identities and RNG,
      retains raw reports, exports SQLite, and records completion only after timeline validation.
      Local CPU, CLI, and failure checks passed independent review.
      [Commands and scope](../EXPERIMENTS.md#matched-nsight-systems-capture).
- [x] **(GPU) Launch-overhead investigation.** Five paired production captures on L40S
      quantify GPU busy intervals, idle gaps, and issuing phases. The bounded Nsight Compute
      probe `14177020` returned `ERR_NVGPUCTRPERM`; hardware-counter attribution is unavailable
      on the tested allocation. The timelines do not establish a bandwidth or compute limiter.
      [Timeline analysis](../results/nsys-verification/README.md) and
      [counter-permission evidence](../results/nsys-verification/counter-permission/README.md).
      Compiled-region counters remain excluded with compilation.
- [x] **gradient_check reference and cost axes.** The strict FP32 reference and inference-mode
      DUST estimator passed the native equivalence audit. Their memory scopes are documented.
      The [archived figures](../EXPERIMENTS.md#rebuild-the-archived-experiment-figures) include quality
      versus needed and executed FLOPs, validation versus training time, and explicit unmet targets.
      The final campaign targets and the 10M ladder are tracked under Experiment campaign.
- **OUT OF SCOPE.** Population vectorization, CUDA Graphs, and `torch.compile` remain
      excluded. [Scope decisions](REMAINING.md#scope-decisions)
- **OUT OF SCOPE.** Masked-aware attention and other attention-backend changes are excluded.
      [Scope decisions](REMAINING.md#scope-decisions)
- [x] **FLOP convention.** The ledger records needed FLOPs over allowed keys and modeled
      dense-executed FLOPs over all keys. The local attention accounting also includes clean
      baseline calls. [Accounting verification](../results/local-attention-accounting-verification/README.md)

## Experiment campaign

- [x] **Fixed versus adaptive runner:** seven cases, reproducible seeds, checkpoint resume,
      and paired seed summaries. The CPU toy campaign verifies execution and artifacts.
- [x] **(GPU) A/B run:** completed all seven cases for each of seeds 42, 43, and 44 at
      `f145cd2`. GPU jobs `14165624/14165626/14165628` and the cluster audit `14166896`
      exited `0:0`. The [campaign report](../results/ab-three-seed/README.md) has raw records,
      exact scheduler submissions, the storage recovery, and the independent arithmetic audit.
      For future launches, use the [A/B instructions](../EXPERIMENTS.md#fixed-versus-adaptive-allocation).
- [x] **Budget sweeps and learning-rate tuning** (plan P4). The finite budget and interval
      [pilot](../results/b-pilot/README.md) and equal-budget B/C
      [optimizer search](../results/tuning-verification/native/README.md) are implemented and audited.
      The selected B configuration has a separate reserved-seed evaluation above.
- [x] **Matrix.** The 1M data supplied the stock A/B, selected B, C tuning, and bounded
      A/B/C/D comparisons. The key training comparisons each used three seeds. The
      validation and cost gates kept stock fixed DUST and backprop as the 10M controls
      on the same model. [Final matrix and audited results](../results/final-training-verification/README.md)
- [x] **Archived A/B and frozen quality plots:** regenerate validation trajectories, paired
      seed differences, applied allocations, and gradient quality from audited records.
      See the [figure commands](../EXPERIMENTS.md#rebuild-the-archived-experiment-figures).
- [x] **Archived B budget pilot and C multiplexing-limit plots:** regenerate the paired
      validation and cost differences, frozen multiplexing sweep, and paired cosine differences.
      See the [pilot figure command](../EXPERIMENTS.md#rebuild-the-b-and-c-pilot-figures).
- [x] **Bounded 10M controls.** The validation-only smoke and its CPU audit completed before the
      three paired 610-update runs. Audit job `14177336` verified the full campaign. Backprop
      improved best validation loss, selected test loss, and update time on all three seeds.
      [Full campaign archive](../results/final-training-verification/README.md)
- [x] **Final figures.** The verified archives reproduce the training comparisons, best saved
      validation under each fixed work cap, first observed target crossings, applied allocations,
      and the 10M quality comparison. The PNG and PDF exports, plotted values, and checksums
      are in the [report figure archive](../results/report-figures/README.md).

## Literature — done (3 subagents)

Full write-up in `lessons/literature-findings.md`; sources per folder in each `bibliography.md`.

- [x] **General (18 PDFs)** — the DUST estimator is mathematically sound: it's a known
      Gaussian-smoothing gradient estimate, unbiased with a small bias that shrinks as the noise shrinks.
      Its error falls as you add draws, scaled by the **width** of the layer, not the parameter count —
      which is why it beats weight-space methods. One correction to the paper's own wording: the
      signal-to-noise grows with the square root of (draws ÷ width), so you need at least about as many
      draws as a layer is wide before interference cancels. The centering baseline is essential.
- [x] **Adaptive allocation (11 PDFs)** — confirms our idea: draws proportional to each group's noise
      minimize total gradient error, and importance already rides inside that noise rather than needing a
      separate weight.
- [x] **Multiplexing (11 PDFs)** — confirms the decode is exact to first order; the surviving
      second-order bias is real, which is exactly why the structured codes, small noise, and
      same/adjacent-layer-only rule are needed.
- [x] Verdicts folded into Track 2 and Track 3 above.
