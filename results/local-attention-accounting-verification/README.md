# Local attention accounting verification

The local attention cost model now charges the clean attention baseline that `DUST.local_errors`
computes before its perturbation draws. Each eligible group and layer costs
`(draws + world) × attention FLOPs`: draws split across ranks, while every rank computes a baseline.
The roofline already counted this work. Training, draw budgets, and roofline formulas are unchanged.

The implementation is based on `2d6e4c6`. Tests first reproduced the discrepancy and incompatible
resume behavior in `aa6d0f7`; the production correction is in `24b6c1b`, and `0399761` restores a test
import caught by the broad suite. Independent probes used the equivalent worker commits `fe5657c`,
`ff07704`, and `a2bca65`. The integrated branch passed 44 accounting and training tests after
comment cleanup. Independent correctness review found no blocker for the one-rank scope.

## Measured discrepancy

The original CPU reproduction uses native PyTorch 2.10 math SDPA on an actual `DUST.estimate`.
It measures within local attention calls to exclude score, credit, and weight-gradient contractions.
For batch 2, context 64, four layers, width 64, and local draws q/v/gate/k/ve = 4/8/4/4/4,
the old analytic local estimate was 167,772,160 FLOPs. Measured local SDPA was 201,326,592 FLOPs.
The missing 33,554,432 FLOPs are exactly 16 clean baseline calls.

The parent reran the original probe after the fix. Cached and full replay both matched
201,326,592 FLOPs. A simulated world of two ranks matched 117,440,512 FLOPs per rank because
the perturbation work halves while baseline work remains. This is a simulated rank execution,
not a distributed hardware test. See [the measured counts](native-sdpa.json).

The tests-first run produced [12 intended failures](red.log), including q attention estimated at
33,554,432 FLOPs versus 41,943,040 measured, and [two A/B rejection failures](red-ab.log).
The same [12 focused cases passed](focused-green.log) after the fix.

The new regression also checks native SDPA through both imported attention aliases. Earlier
forward checks observed transformer blocks and the head; they did not observe local attention.
The default CPU fused SDPA backend did not register its FLOPs with the counter. Needed costs use
an independent enumeration of allowed query/key pairs.

For stock 1M-token, population-256 cached-suffix DUST on one GPU, batch 8, context 2,048:

| Analytic FLOPs per update | Before | Corrected | Added |
|---|---:|---:|---:|
| Needed | 267,762,169,544,704 | 268,673,424,031,744 | 911,254,487,040 (0.3403%) |
| Dense executed | 353,561,707,806,720 | 355,760,731,062,272 | 2,199,023,255,552 (0.6220%) |

The completed [L40S trace](../gpu-diagnostics-verification/README.md) contains 32 baseline and
164 perturbation attention calls in the local phase. No additional GPU job was submitted for
this arithmetic correction. These estimates exclude local score, credit, weight-gradient
contractions, and lower-order elementwise operations. They are not full hardware instruction counts.

## Resume and historical results

Serialized `CostRecord` values and DUST checkpoint `extra` now name
`accounting_version: local-attention-baselines-v1`. The marker is outside the existing run fingerprint.
Each rank rejects missing or unknown versions before its own tracker initialization or artifact writes. The A/B runner
uses the same check before rewinding a checkpoint's metrics, including torn tails.

Artifact-preservation checks cover the one-GPU/CPU runners. Distributed ranks validate their own
checkpoint files; this change does not add atomic rejection across a manually mixed set of rank
checkpoints. No distributed hardware resume test was performed.

Older DUST checkpoints must resume with their original source snapshot. A/B manifests already bind
campaigns to their source files. Archived baseline, A/B, and diagnostics records retain their saved
costs and source identities. The formula correction does not establish a timing or quality change.

## Verification results

- Broad regressions covered 199 distinct passing cases across the initial run and reruns, with one optional
  W&B integration test skipped because the package was unavailable. The
  [initial implementation suite](broad-initial.log) had 138 passes and three failures caused by a
  removed test import. Restoring it passed all 33 accounting tests; the parent's final
  [accounting and training run](integrated-green.log) passed all 44. All
  [58 script tests](scripts-green.log) passed, including valid and rejected A/B recovery.
  The combined 199 is 138 initial passes + three repaired cases + 58 script cases, not a single
  all-green full-suite invocation.
- An independent verifier passed 13 public-command scenarios and six native SDPA/pair cases.
  A real process interruption and resume reproduced model, optimizer, noise state, selected model,
  and complete untimed history. Extending a completed two-step run to three also matched final
  tensors, but retained its scheduled final evaluation at step two.
- A four-step, seven-case A/B campaign recovered from an adaptive-case interruption and torn metrics
  tail. All cases matched uninterrupted states and histories. Rerunning skipped all seven completed
  cases and preserved 46 file hashes. Missing and unknown markers preserved all five direct-run
  files and all 13 files in each interrupted A/B fixture.
- The current source rejected archived A/B run and summary commands without changing 134 files.
  The original source reproduced that summary byte for byte. The baseline summary reproduced all
  7,158 bytes. See [independent verification and hashes](independent-verification.json).
- Independent correctness review also checked odd layer counts, multiplexing, and simulated ranks
  through [native SDPA](independent-native.jsonl). A [genuine legacy checkpoint](legacy-resume.json)
  rejected before tracker initialization and preserved all six case files. Four redundant comments
  were removed; there were no unresolved comment-review findings.

No new GPU execution or distributed hardware check was performed. The earlier L40S profile and
quality jobs completed and were audited separately; the full adaptive training campaign and GPU
roofline calibration remain open.

## Reproduce

Use the repository dependencies with PyTorch 2.10. The verification used CPU Python 3.13 and
`OMP_NUM_THREADS=1`.

```bash
OMP_NUM_THREADS=1 python -m pytest -q new_implementation/test_accounting.py new_implementation/test_training.py scripts/test_ab_experiment.py

OMP_NUM_THREADS=1 python dust.py --toy --device cpu --steps 2 --checkpoint-interval 1 --output runs/accounting-toy
OMP_NUM_THREADS=1 python dust.py --toy --device cpu --steps 3 --checkpoint-interval 1 --resume --output runs/accounting-toy

OMP_NUM_THREADS=1 python scripts/ab_experiment.py run --toy --steps 4 --checkpoint-interval 1 --seeds 42 --output runs/accounting-ab-toy
OMP_NUM_THREADS=1 python scripts/ab_experiment.py run --toy --steps 4 --checkpoint-interval 1 --seeds 42 --output runs/accounting-ab-toy

OMP_NUM_THREADS=1 python scripts/gpu_diagnostics.py profile --dry-run --output runs/accounting-profile-plan
```

The last command prints the stock diagnostic configuration and versioned costs without creating
a run or submitting a job. Full regression commands are `python -m pytest -q -ra new_implementation`
and `python -m pytest -q -ra scripts`. Run historical campaigns from their own saved source directory.
