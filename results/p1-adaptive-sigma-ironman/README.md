# P1 adaptive sigma on Ironman

The P1 port binds the declared GPU to the frozen diagnostic and to any
campaign the diagnostic qualifies. On Ironman, all three arms use one
NVIDIA GeForce RTX 3090 with PyTorch 2.10.0 and CUDA 12.8. The port
keeps the existing data roles, seeds, estimator, optimizer, and decision
criteria. [Ironman design](portability/design.json) ·
[Source delivery and review](transfer/delivery.json)

| Stage | Evidence |
| --- | --- |
| Insomnia L40S smoke and follow-up | Both failed, and no frozen comparison launched. [Terminal job records](insomnia-failure/sacct.txt) |
| Ironman input transfer | Both backprop checkpoints, the data manifest, and the training, validation, and test files match the original file hashes and sizes. [Original identities](transfer/transfer-identity.json) · [Ironman verification](transfer/transfer-verification.json) |
| Ironman initialization attribution | The default process differed in five embedding gradients even between stock repeats. The strict deterministic process matched all 60 gradients across stock, fixed 0.2, and initial EMA. [Independent CPU recomputation](attribution/report.md) |
| Ironman two-update smoke | Passed at `0fbdb26` under strict deterministic CUDA. [Run receipt](smoke/execution.json) · [Independent CPU verification](smoke/independent/report.md) |
| Native frozen experiment | Completed with exit 0 at 22:11:41 UTC on December 8, 2026. The locked gate failed. [Result and cost report](frozen/report.md) · [Execution receipt](frozen/launch.json) · [Dry run](frozen/dry-run.json) |
| Paired 1M training | The campaign and separate test pass were skipped because the locked frozen gate failed. |

## Exactness and attribution

The default CUDA probe used the same inputs and RNG states for four
population-256 cases. Only the five embedding gradients changed across
the six pairs. Replaying the CUDA `index_add_` operation on identical
saved indices and errors also changed those outputs. The strict
deterministic process matched every gradient and replay tensor. This
evidence is for RTX 3090 initialization on training rows 0–7 with model
seed 42 and perturbation seed 17. The L40S report lacks the raw tensors
needed to locate its discrepancy. [Independent report](attribution/report.md) ·
[Default raw metrics](attribution/default.json.gz) ·
[Deterministic raw metrics](attribution/deterministic.json.gz) ·
[Batch file digests](attribution/batch-files.json)

## Native smoke and checkpoint resume

The smoke matched gradient and estimator RNG digests, valid token counts,
and losses for stock, fixed 0.2, and initial EMA. An independent CPU
verifier reopened the uninterrupted and resumed checkpoints after two
updates. It compared the model, optimizer, CPU and CUDA RNG, estimator RNG,
controller state, selected weights, and deterministic history. It also
checked each saved best checkpoint against its selected state. The review
records tensor file hashes and rejected nine comparison controls.
[Smoke output](smoke/smoke.json) · [Checkpoint verification](smoke/independent/verification.json) ·
[Source verification](smoke/independent/staged-source-verification.json)

Exact resume was verified with strict deterministic CUDA on this smoke.
Calibration, held-out evaluation, and any qualified training use default
CUDA for every arm. The frozen comparison supplies the quality and cost
decision.

## Portability and review

- `de60c15` binds the declared GPU and records the runtime in the frozen
  experiment. `e5e802d` carries the hardware identity and the frozen evidence
  into training setup and summary. `0fbdb26` rejects malformed declared
  runtime metadata at diagnostic, calibration, resume, and cross-seed
  boundaries. [Independent resume rejection](portability/independent/check-bound-runtime-green.log)
- At `e5e802d`, the author suite passed 169 portability and campaign
  tests and 118 estimator and training regressions. The staged toy
  campaign completed and reopened all nine cases through the public CLI.
  [Portability suite](portability/author/green-final-regressions.log) ·
  [Model suite](portability/author/green-model-regressions.log.gz) ·
  [Public workflow](portability/author/verified-public-workflow.log)
- At `0fbdb26`, 79 affected tests passed after five runtime-identity
  reproductions failed on the prior source. The independent suite passed
  140 tests at `0fbdb26`. [Author red](portability/author/red-runtime-aliases.log.gz) ·
  [Author green](portability/author/green-runtime-aliases.log) ·
  [Independent suite](portability/independent/pytest-final.log)

## Reproduce the checks

Check the archived bytes from this directory.

```sh
shasum -a 256 -c SHA256SUMS
```

The archive retains JSON metrics, source and input identities, and
receipts. The native tensor files remain on Ironman. To recompute the
attribution from those files on CPU, reproduce the smoke, or regenerate a
completed frozen summary, use the [command guide](commands.md).
