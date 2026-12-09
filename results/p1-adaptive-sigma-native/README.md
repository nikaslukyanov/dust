# Insomnia P1 native preparation

The Insomnia L40S smoke job `14308757` failed with exit `1:0` on
December 8, 2026. Stock, explicit fixed 0.2, and initial adaptive sigma
had identical recorded losses and RNG digests. Their aggregate gradient
digests differed. Slurm follow-up job `14308857` also exited `1:0` after
rejecting the failed smoke in its accounting check. It submitted no
frozen comparison. Both jobs reached terminal states, so no cancellation
was needed. [Slurm accounting](../p1-adaptive-sigma-ironman/insomnia-failure/sacct.txt) ·
[Smoke report](../p1-adaptive-sigma-ironman/insomnia-failure/smoke.json) ·
[Follow-up receipt](../p1-adaptive-sigma-ironman/insomnia-failure/receipt.json)

The smoke used source `c39aa6f2aac8cd5b53a99eb36301d59a6706f73e`.
It stopped before the uninterrupted and resumed two-update comparison.
The surviving reports contain aggregate digests. The L40S run's
per-tensor differences and their cause remain unknown.
[Source and input identities](preparation/smoke/launch.json) ·
[Smoke driver](preparation/smoke/native_sigma_smoke.py)

The queue updates, submissions, and verifier precheck in this directory
record preparation before those jobs ran. CPU setup job `14308749` and
follow-up precheck `14308853` both completed with exit `0:0`. The precheck
verified 85 input digests, ten fixture tests, and five independent boundary
cases. [Setup log](preparation/prepare-14308749.log) ·
[Precheck log](followup/precheck-14308853.log) ·
[Original preparation notes](https://github.com/nikaslukyanov/dust/blob/583ad6a1ae8392e17fa55c55e903759a42894098/results/p1-adaptive-sigma-native/README.md)

The [Ironman archive](../p1-adaptive-sigma-ironman/README.md) documents
the RTX 3090 migration, exactness probes, and current experiment status.

## Verify the preparation archive

Run from this directory.

```sh
shasum -a 256 -c SHA256SUMS
```
