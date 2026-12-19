# HPML Final Project: Efficient DUST, Profiling and Accelerating Forward-Only Transformer Training

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 27
- **Members:**
  - Patrick Shen (pts2125, GitHub: [@ptshen](https://github.com/ptshen)): baselines, adaptive perturbation magnitude (P1), paired decision gate
  - Nikas Lukyanov (nl2951, GitHub: [@nikaslukyanov](https://github.com/nikaslukyanov)): adaptive allocation (B), Hadamard multiplexing (C), reward baselines (P2)
  - David Fu (dyf2101, GitHub: [@Mathlete224](https://github.com/Mathlete224)): metrics and checkpointing, W&B tracking, exact attention credit (P3)
  - Srabon Nath (skn2134, GitHub: [@SKNat26](https://github.com/SKNat26)): cached suffix (A), loss-driven draw allocation (P5), batch size and local-horizon studies
  - Junyang (Michael) Ma (jm5914, GitHub: [@MichaelMintIcecream](https://github.com/MichaelMintIcecream)): systems optimizations (fast path), learned reward baseline (P4), exact in-block credit and pooling

### Contribution Statements

Workflow steps: 01 Baseline, 02 Measure, 03 Identify the bottleneck, 04 Form a hypothesis, 05 Optimize,
06 Re-measure, 07 Validate correctness and quality, 08 Explain the result.

- **Patrick Shen:** I ran the baselines (`results/baseline-test/`) and built the paired quality
  decision gate (PR #14), which compares a method with its control over seeds before it earns a
  training run. I also built adaptive perturbation magnitude, P1 (PR #15), which picks σ per layer;
  it failed its gate because σ = 0.1 won everywhere. Workflow steps: 02, 03, 05, 06, 07.
- **Nikas Lukyanov:** I built adaptive allocation (B) and Hadamard multiplexing (C) (PR #5,
  `new_implementation/allocation.py`, `multiplexing.py`), which try to get the same gradient from
  fewer draws; both raised loss. I then built the reward baselines, P2 (PR #17), which lowered
  validation loss by 0.057 ± 0.013 at equal compute on all three seeds. Workflow steps: 01, 02, 04,
  06, 07.
- **David Fu:** I built the metrics and checkpointing (PR #4, `new_implementation/run_metrics.py`,
  `checkpoint.py`) and the W&B tracking (PR #6, `new_implementation/tracking.py`) that every
  campaign logs through. I also built exact attention credit, P3 (PR #18, PR #21), which replaces
  DUST's approximate credit for attention internals with an exact local computation; it lowered
  test loss slightly at 1M and 10M tokens and made updates about 6% faster. Workflow steps: 03, 04,
  05, 06, 07.
- **Srabon Nath:** I built cached suffix, variant A (PR #3), which reruns only the blocks after a
  perturbation and cut step time by 13.5% at the same loss, and the roofline model of an update
  (PR #2). I also ran loss-driven draw allocation, P5 (−0.047 ± 0.008 validation loss on 3/3
  seeds), and the batch-size, local-horizon and fast-path studies (PR #13). Workflow steps: 02, 03,
  04, 05, 06, 07.
- **Junyang (Michael) Ma:** I profiled the fast path with Kineto and built the systems fixes it
  pointed to (PR #19): squared ReLU in bf16, a compiled head loop and site resume, which together cut
  step time by 24.1% at the same loss. I also built the learned reward baseline, P4 (PR #20), which
  missed its bar, and exact in-block credit with pooling across depth (PR #22), the largest loss gain
  (−0.105 at 10M tokens in half the time). I worked out the math behind the cost model. Workflow
  steps: 03, 04, 05, 06, 07.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/nikaslukyanov/dust |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/dyf2101-columbia-university/dust-hpml/overview |
| Final report | [`deliverables/Team27_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team27_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

DUST ([Q Labs](https://qlabs.sh/research/dust)) trains a transformer with forward passes only. It
perturbs layer activations with Gaussian noise, scores each perturbation by the change in loss, and
averages the scores into a gradient estimate. That removes the backward pass, but each update runs
about 1,600 perturbed forward passes ("draws"), 256 of them through the network. We target
**training** and ask what limits DUST on one GPU. We find two limits: **cost per draw** (draws are
68% of an update and are bound by memory traffic and kernel launches, not arithmetic) and
**information per draw** (at population 256 the gradient estimate has cosine about 0.16 to the true
gradient).

---

## 2. Model and Setup

- **Model:** 8-layer, 512-wide GPT (38M parameters) with value embeddings, learned residual-mix
  scalars and soft-capped logits; vocabulary 4,096.
- **Framework:** PyTorch 2.10.0, CUDA 12.8, bf16 autocast.
- **Dataset:** [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-By 1.0), 1M and
  10M training tokens, with fixed validation and test splits (544 sequences each), built by
  [`prepare_data.py`](prepare_data.py).
- **Changes from the upstream implementation:** the public DUST code is kept at the root
  ([`dust.py`](dust.py), [`model.py`](model.py)). Our additions are behind flags in those files and in
  [`new_implementation/`](new_implementation/), whose README lists every change.
- **Hardware:** 1× NVIDIA L40S 48 GB on Columbia's Insomnia cluster (Slurm), Python 3.11.5.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** cached suffix (variant A), the paper's method: 8.018 ± 0.077 s per update, test loss
  6.067 at 1M tokens, K = 256, three seeds. The public code (full replay) takes 9.273 s; backprop SGD
  on the same model takes 0.092 s and reaches 5.942.
- **Bottleneck:** cost per draw is set by memory traffic and kernel launches. On the fast path, direct
  draws take 68% of the update (2.75 of 4.03 s), matmuls are only 32% of GPU time, and MFU is 24.6%.
  The largest removable costs were a 0.48 s per update FP32 round trip in the squared ReLU and an
  18,446-kernel head loop at 40% GPU busy (Kineto, [`results/fast-profile`](results/fast-profile)).
  Hardware counters were denied on the cluster (`ERR_NVGPUCTRPERM`).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Cheaper draws: block outputs don't change before the perturbed block | Cached suffix (A) | ~16% fewer FLOPs | −13.5% step time, same loss |
| Cheaper draws: eager kernels waste memory traffic | Fast path (`--fast`: fused kernels, `is_causal` attention) | large step cut | 8.04 → 4.08 s, same loss |
| Cheaper draws: the FP32 cast moves 481 GB per update | Squared ReLU in bf16 | ~0.5–0.6 s | −16.1% step, same loss |
| Cheaper draws: the head loop is launch-bound | Compiled head loop | ~0.2 s | −6.0% step, same loss |
| Cheaper draws: noise can't change a block's own attention | Site resume (`--site-resume`) | ~0.11 s | −3.8% step, same loss |
| Fewer draws: spend draws where variance is high | Adaptive allocation (B) | lower loss at equal draws | +0.09 test loss (worse) |
| Fewer draws: share passes across groups | Hadamard multiplexing (C) | ~35% fewer FLOPs | −32% time, +0.09 test loss |
| More information per draw: better reward baseline | Running reward baseline (P2) | lower loss at equal compute | −0.057 ± 0.013 val, 3/3 seeds |
| More information per draw: reallocate by loss | Loss-driven allocation (P5) | lower loss | −0.047 ± 0.008, 3/3 seeds |
| More information per draw: exact attention credit | Exact local credit (P3) | lower loss | −0.009 at 1M, −0.005 at 10M, 6% faster |

The full list of experiments, including the ones that failed, is in the final report.

---

## 4. Results Summary

Systems fixes, five paired seeds, 1M tokens, K = 256:

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Step time, public code → full stack | 9.170 s | 3.038 s | 3.02× faster | [`results/fast-stack`](results/fast-stack) |
| Step time, fast path → + three fixes | 4.005 s | 3.038 s | −24.1% ± 0.75 pp | [`results/fast-stack`](results/fast-stack) |
| Best validation loss (three fixes) | 6.0211 | 6.0214 | +0.0003 ± 0.0008 | [`results/fast-stack`](results/fast-stack) |
| Model FLOP utilization | 12.8% | 30.2% | +17.4 pp | [`results/fast-stack`](results/fast-stack) |
| Energy per 1M-token run | 50.0 Wh | 16.3 Wh | −67% | [`results/fast-stack`](results/fast-stack) |
| Peak GPU memory | 6.63 GiB | 6.63 GiB | 0 | [`results/fast-stack`](results/fast-stack) |
| Test loss at 10M tokens vs backprop | 5.232 (DUST) | 4.990 (backprop) | +0.242 | [`tasks/REPORT.md`](tasks/REPORT.md) |
| Training time at 10M, DUST vs backprop | 4,912 s (stock) / 1,899 s (improved) | 56 s | 88× → 34× slower | [`tasks/REPORT.md`](tasks/REPORT.md), [`results/exact-credit`](results/exact-credit) |

**Measurement method:** median step time after discarding warm-up updates, with CUDA-synchronized
timers; every comparison is paired within seed (case − control), reported as mean ± sample SD over
seeds, with decision rules written before each run. One L40S per run.

**Headline result:** profiling-guided systems changes made a DUST update 3.0× faster than the public
code (9.17 → 3.04 s) with validation loss unchanged within 0.001, but DUST still trails backprop by
0.24 test loss at 10M tokens and is 34× slower even after our improvements, because each draw is
both noisy and costs a forward pass.

---

## 5. Repository Structure

```
.
├── README.md               # this file
├── EXPERIMENTS.md          # full command reference for every campaign
├── LICENSE
├── requirements.txt        # pinned versions used for the reported results
├── configs/                # one script per reported configuration
├── dust.py                 # DUST estimator and training loop (public code + our flags)
├── model.py                # GPT model, cached-suffix forward, fast path
├── prepare_data.py         # FineWeb → data/train_{1M,10M}.pt, val.pt, test.pt
├── baselines/backprop.py   # backprop SGD baseline, same model and data
├── new_implementation/     # our modules: allocation, multiplexing, accounting, profiling, tests
├── scripts/                # Slurm jobs, launchers, result verifiers, plotting
├── results/                # audited archives (commands, logs, verifier receipts), figures
├── tasks/                  # REPORT.md (detailed report), ANALYSIS.md, TODO.md
├── presentation/           # project report PDF, presentation script, figures
├── literature/             # papers and bibliographies
└── deliverables/           # final report PDF and presentation
```

The source lives at the root and in `new_implementation/` rather than `src/`, so the upstream
DUST commands keep working. Every campaign's exact command and source commit are recorded in
`results/<campaign>/`.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/nikaslukyanov/dust.git
cd dust
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

**Requirements:** Linux, Python 3.10+ (we used 3.11.5), CUDA 12.8, an NVIDIA GPU with bf16 support
and at least 8 GB memory (runs peak at 6.6 GiB). All reported results used one L40S.

### 6.2 Data

```bash
python prepare_data.py
```

The dataset is not committed. The script downloads FineWeb (ODC-By 1.0) and writes
`data/train_1M.pt`, `data/train_10M.pt`, `data/val.pt` and `data/test.pt`.

### 6.3 Baseline and Optimized Runs

```bash
bash configs/upstream.sh          # public code (full replay)
bash configs/cached_suffix_A.sh   # the paper's method (cached suffix, A)
bash configs/backprop.sh          # backprop SGD baseline
bash configs/optimized.sh         # fast path + running reward baseline + site resume
```

Set `SEED=43` or `TOKENS=10M` to change the seed or budget; each script is one command, listed in
[`configs/README.md`](configs/README.md).

The Slurm jobs that produced the archived results are in `scripts/` (for example
`scripts/fast_stack.sbatch`). `EXPERIMENTS.md` has the command for every campaign.

### 6.4 Evaluation

Each run evaluates validation loss during training and test loss at the best validation step, and
writes `metrics.jsonl` and `result.json` to its output folder. Paired comparisons across seeds:

```bash
python scripts/fast_stack_compare.py results/fast-stack
```

### 6.5 Profiling

```bash
python new_implementation/profile_step.py --help        # Kineto profile of one update
python new_implementation/kernel_breakdown.py --help    # charge kernels to phases and categories
# open the trace in https://ui.perfetto.dev
```

The fast-path traces are stored as the W&B artifact `fast-profile-traces-b8cfcb2`; see
[`results/fast-profile`](results/fast-profile).

### 6.6 Quickstart: Headline Result

These commands reproduce the 3.0× speedup in Section 4 for one seed (about 15 minutes of
GPU time on one L40S, plus the data download):

```bash
python prepare_data.py --tokens 1M
bash configs/upstream.sh
bash configs/optimized.sh
```

Compare `best_val`, `test_at_best_val` and the per-update `train_seconds` in each folder's
`result.json` (`runs/upstream-1M-seed42/`, `runs/optimized-1M-seed42/`). A CPU-only toy run
(`python dust.py --toy`) checks the install without a GPU.

**Checkpoints:** not needed; every result trains from scratch in under 10 minutes at 1M tokens.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/dyf2101-columbia-university/dust-hpml/overview
- **Platform:** Weights & Biases (CoreWeave-hosted).
- **Run tags:** runs are grouped by campaign and seed (for example `fast-stack-seed42`) and tagged with
  the campaign, seed and arm (for example `fast-stack`, `seed42`, `upstream` for the baseline and
  `stack` for the optimized run).
- **Logged:** run configuration, training and validation curves, GPU utilization, memory, power and
  step time, and gradient-quality probes.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** every systems change was compared with its control on held-out
validation and test loss over five paired seeds, with a ±0.005 tolerance set before the run. The
three fixes moved best validation loss by +0.0003 ± 0.0008, smaller than the 0.0026 drift between
two runs of the same code. Gradient cosine to backprop was 0.259–0.261 in every fast arm. Unit tests
check each change against an independent truth (an uninterrupted run, finite differences or
`FlopCounterMode`) with a negative control: `python -m pytest new_implementation/ scripts/`.

**Observations:**

- **Cheaper draws are free:** systems fixes cut time 3.0× with no loss change, because they remove
  memory traffic and launches without changing the estimate.
- **FLOPs did not predict time:** site resume removed 6.8% of FLOPs but only 3.8% of time; the bf16
  squared ReLU removed no FLOPs and 16% of time.
- **Fewer draws lose:** adaptive allocation, multiplexing and their combination all raised loss,
  because at population 256 the estimate is already mostly noise.
- **More information per draw wins:** better reward baselines (P2) and loss-driven allocation (P5)
  lowered loss at equal compute on every seed.
- **Trade-offs:** multiplexing is 32% faster but raises loss by 0.09; exact credit inside a block
  (PR #22) is the largest gain but is no longer purely forward-only.
- **What did not work:** adaptive allocation, Hadamard multiplexing, B+C, adaptive σ (P1) and the
  learned reward baseline (P4).

![Two kinds of gain](presentation/figures/headline.png)

*Left: seconds per update, five seeds. Right: change in test loss at the same FLOPs at 1M tokens, each
change against its own control (batch 4 does not carry over to 10M tokens).*

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

*TODO: each member checks and completes their own rows.*

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code | Writing and debugging experiment code, Slurm scripts and tests; organizing W&B runs; formatting the report and README | `new_implementation/`, `scripts/`, `results/*/README.md`, report | Unit tests against independent truths with negative controls; reran experiments and checked every reported number against the run archives |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and
that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). DUST is by Q Labs:
<https://qlabs.sh/research/dust>.

```bibtex
@misc{team27_2026hpml,
  title  = {Efficient DUST: Profiling and Accelerating Forward-Only Transformer Training},
  author = {Fu, David and Lukyanov, Nikas and Ma, Junyang and Nath, Srabon and Shen, Patrick},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/nikaslukyanov/dust}
}
```

**Contact:** open a GitHub Issue.
