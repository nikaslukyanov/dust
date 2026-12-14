# Fast-path changes together: protocol (written before any result of this run)

Branch `gpu-aware-bc-v2`. Three changes to the fast path were each measured on their own:

| Change | Commit | Measured alone | Where |
|---|---|---|---|
| relu² kept in bf16 | `22d85b7` | update −16.6% (16 updates, 1 seed); −16.1% ± 0.9 and loss −0.0001 ± 0.0003 over 3 seeds | `results/fast-relu2` |
| Head phase compiled | `f2fc5c7` | update −6.1% (16 updates, 1 seed); no full-length loss check | `results/fast-head` |
| Site resume (`--site-resume`) | `0353051` | step −2.9% ± 0.3, same loss, 3 seeds | `results/bc-gpu` |

This run answers two questions on five seeds of full-length training:

1. **Does the compiled head phase leave the loss unchanged?** (`head` against `relu2`)
2. **Do the three savings add up, and is the loss still unchanged?** (`stack` against `base`)

## Setup shared by every arm

- One NVIDIA L40S per job, checked at job start; one job per seed, seeds 42–46; every arm of a seed runs
  in that job, because step times differ between GPUs of the same model.
- 8-layer, 512-wide GPT, FineWeb 1M tokens, population 256, batch 8 × 2,048, 61 updates, stock recipe,
  bf16 autocast, evaluation every 2 updates, gradient probe against backprop every 10.
- Each arm runs from a frozen `git archive` of one commit. The three source trees differ only in the
  code under test (`model.py`'s relu², `dust.py`'s head phase) and files no run reads.

## Arms

| Arm | Source | Flags | What it is |
|---|---|---|---|
| `upstream` | this commit | `--full-replay` (no `--fast`) | the public code's update: eager kernels, full replay, chunk centering |
| `base` | `4319071` | `--fast --reward-baseline running` | the team's fast path and control before these changes |
| `relu2` | `c3cb182` | the same | + relu² in bf16 |
| `head` | this commit | the same | + compiled head phase |
| `stack` | this commit | `+ --site-resume` | + site resume: all three |

Arm order rotates by seed (seed 42 as listed, each later seed starts one arm further on).

`upstream` is a reference for the size of the whole chain. It differs from `base` in three things the
team already measured (cached suffix, `--fast`, the running baseline), so it enters no decision.

## What each job does

1. Records the environment: `nvidia-smi`, the CPU model, the installed packages, the three commits.
2. Warm-up, discarded: 2 updates of each of the four fast configurations, so every timed arm starts with
   its kernels compiled and cached. (In `results/p4-learned-baseline` the first arm of each job paid
   about 9.5 s of compilation, which went into its training time.)
3. Samples the GPU once a second for the whole job (utilisation, memory, power, temperature) and logs
   each arm's start and end time, so the samples can be cut per arm.
4. Runs the five arms. Per arm it keeps `config.json`, `metrics.jsonl` (every update: step time on host
   and GPU clocks, seconds per phase, FLOP counts, peak memory; validation loss every 2 updates; the
   probe's per-group cosine to backprop every 10) and `result.json`. Runs also log to W&B (groups
   `fast-stack-seed42` to `fast-stack-seed46`).

## Measures (`scripts/fast_stack_compare.py`)

Per run: best validation loss, test loss at that checkpoint, median step time (first 3 updates dropped),
training seconds for the 61 updates, median seconds per phase, mean probe cosine, peak memory, and
**seconds to target**: training seconds at the first evaluation at or below the `base` arm's best
validation loss for that seed plus 0.02. (The margin is there because arms with the same loss land
either side of the exact value by chance.)

Comparisons are paired by seed and reported as each seed's delta, the mean, the sample SD and the SE.

## What is already known about noise

- Two runs of the same source and seed differ by up to 0.0026 in best validation loss over 61 updates
  (`results/fast-relu2`): the fast path is not run-to-run deterministic.
- Best validation loss differs between seeds with SD about 0.014.
- Median step time repeats within about 1% inside a job.

## Decision rules, fixed now

**Loss unchanged** between an arm and its reference means: the mean paired difference in best validation
loss is within ±0.005 **and** no seed differs by more than 0.01. **Loss changed** means the mean
difference is outside ±0.005 and beyond 2× its SE. Anything else is inconclusive.

**Faster** means: median step time lower on 5/5 seeds and the mean relative saving above 2× its SE.

1. **Head phase (`head` vs `relu2`)**: passes if faster and loss unchanged. If the loss changed, the
   change is withdrawn from the fast path whatever its speed.
2. **Combined (`stack` vs `base`)**: passes if faster and loss unchanged.
3. **The savings add up** if the mean relative saving of `stack` against `base` is at least 22%. The
   product of the three savings measured alone predicts 24.0%.
4. Reported, not decided: `relu2` vs `base` and `stack` vs `head` (each change in sequence), `base` vs
   `upstream` (the chain before these changes), `stack` vs `upstream` (the whole chain), seconds to
   target for every pair, and the probe's head-group cosine for `head` against `relu2`.

Test loss at the validation-selected checkpoint is secondary and does not affect the decisions.

## Limits known in advance

- One model, one recipe (population 256), one horizon (1M tokens), one GPU model.
- Best checkpoints at 1M tokens usually fall at the last update: no arm will have converged.
- Hardware counters are not available, so utilisation and power come from `nvidia-smi` sampling.
- `upstream` is the public code's configuration run from this repository's code, not the public
  repository itself; `results/upstream-equivalence-verification` is the evidence that they match.
