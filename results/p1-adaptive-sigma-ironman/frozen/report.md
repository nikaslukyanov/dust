# Native frozen result

The locked gate returned `fail` on one NVIDIA GeForce RTX 3090. The run finished
at 22:11:41 UTC on December 8, 2026, with exit 0. It retained 90 held-out
estimates and 18 held-out warm-ups, with no failed or discarded attempts.
Three comparisons failed. Initialization versus tuned fixed sigma passed.
The conditional three-seed 1M training campaign and its test pass were skipped.

[Public summary](summary.json.gz) · [Independent reconstruction](independent/native-report.json.gz) ·
[Exit status](frozen.exit) · [Launch](launch.json) · [Raw records](records.tar.gz)

## Locked comparison

The source is `0fbdb2694367eb5e3341922e46157183173435f0`. The calibration selected
fixed sigma 0.4 in all eight blocks. It selected EMA decay 0.5, low threshold
0.35, high threshold 0.65, update interval 1, and one minimum valid observation.
The controller started at 0.2, used separate history, and chose 0.1 in every
held-out block. Each perturbation replicate restored the same sealed history.
This constant choice does not show useful adaptation.

The primary metric is the equal-weight mean of relative squared error for the
eight `mlp.c_fc.weight` matrices. Each paired seed first averages the three
held-out batches at rows 80, 88, and 96. Improvement is control error minus
adaptive error, so a positive value favors adaptive sigma. The CUDA ratio is
the sum of adaptive batch times divided by the sum of control batch times.
Five perturbation seeds, 1000 through 1004, supply sample SDs and Student-t
95% intervals. The protocol uses the rounded critical value 2.776.

Every comparison must have an improvement interval strictly above zero and a
CUDA cost interval at or below 1.05. These thresholds were not changed after
evaluation. All four cost intervals pass. Three quality intervals fail.
[Protocol](protocol.json.gz) · [Selection](selection.json.gz) · [Protocol lock](protocol-lock.json.gz)

| Checkpoint | Control | Mean improvement | Sample SD | 95% interval | CUDA ratio, mean [95% interval] | Decision |
| --- | --- | ---: | ---: | --- | --- | --- |
| seed42-initialization | stock | -0.085223 | 0.007549 | [-0.094595, -0.075851] | 1.000071 [0.999965, 1.000177] | fail |
| seed42-initialization | fixed | 0.127456 | 0.020607 | [0.101873, 0.153040] | 1.000088 [0.999768, 1.000408] | pass |
| seed43-10M-backprop | stock | -662.071899 | 3.524638 | [-666.447614, -657.696184] | 1.000192 [0.999822, 1.000562] | fail |
| seed43-10M-backprop | fixed | -898.417695 | 5.435939 | [-905.166223, -891.669168] | 1.000233 [0.999894, 1.000572] | fail |

The per-seed paired values are below. The raw summary also retains every batch.

| Checkpoint | Control | Seed | Improvement | Host time ratio | CUDA time ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| seed42-initialization | stock | 1000 | -0.096493 | 1.000134 | 1.000134 |
| seed42-initialization | stock | 1001 | -0.083750 | 1.000089 | 1.000085 |
| seed42-initialization | stock | 1002 | -0.084518 | 1.000156 | 1.000156 |
| seed42-initialization | stock | 1003 | -0.086016 | 0.999945 | 0.999941 |
| seed42-initialization | stock | 1004 | -0.075341 | 1.000044 | 1.000041 |
| seed42-initialization | fixed | 1000 | 0.096749 | 1.000049 | 1.000048 |
| seed42-initialization | fixed | 1001 | 0.140977 | 1.000398 | 1.000396 |
| seed42-initialization | fixed | 1002 | 0.131142 | 1.000214 | 1.000213 |
| seed42-initialization | fixed | 1003 | 0.118907 | 0.999696 | 0.999696 |
| seed42-initialization | fixed | 1004 | 0.149507 | 1.000087 | 1.000086 |
| seed43-10M-backprop | stock | 1000 | -662.043101 | 1.000585 | 1.000584 |
| seed43-10M-backprop | stock | 1001 | -666.149001 | 0.999878 | 0.999879 |
| seed43-10M-backprop | stock | 1002 | -659.007964 | 1.000155 | 1.000153 |
| seed43-10M-backprop | stock | 1003 | -664.985338 | 1.000396 | 1.000396 |
| seed43-10M-backprop | stock | 1004 | -658.174093 | 0.999944 | 0.999947 |
| seed43-10M-backprop | fixed | 1000 | -895.977548 | 1.000257 | 1.000258 |
| seed43-10M-backprop | fixed | 1001 | -900.943206 | 0.999843 | 0.999844 |
| seed43-10M-backprop | fixed | 1002 | -892.492249 | 1.000613 | 1.000612 |
| seed43-10M-backprop | fixed | 1003 | -906.519484 | 1.000184 | 1.000184 |
| seed43-10M-backprop | fixed | 1004 | -896.155990 | 1.000268 | 1.000267 |

## Recorded work and timing

Each estimate used 1,616 draws, 145 loss forwards, 22 full loss forwards,
and zero extra treatment forwards. The model ledger assigns 268,673,424,031,744
needed FLOPs and 355,760,731,062,272 executed FLOPs per estimate. These are
analytic counts, not hardware counters. Controller measurement and synchronization
are inside estimator timing. FP32 references and gradient comparisons are outside it.

The following totals include all recorded roles. Warm-ups remain separate.

| Role | Estimates | Host seconds | CUDA seconds | CUDA median ms | CUDA range ms |
| --- | ---: | ---: | ---: | ---: | --- |
| calibration rules | 36 | 461.161 | 461.165 | 12809.669 | 12781.041 to 12839.507 |
| calibration rules warmups | 12 | 153.668 | 153.669 | 12808.628 | 12770.749 to 12832.676 |
| calibration fixed | 36 | 460.957 | 460.961 | 12805.918 | 12766.582 to 12834.775 |
| calibration fixed warmups | 12 | 153.624 | 153.625 | 12802.803 | 12768.761 to 12833.816 |
| calibration fixed confirmation | 12 | 153.446 | 153.448 | 12787.060 | 12784.737 to 12789.699 |
| calibration fixed confirmation warmups | 4 | 51.110 | 51.111 | 12777.383 | 12770.532 to 12785.338 |
| heldout | 90 | 1151.776 | 1151.788 | 12798.560 | 12785.443 to 12805.946 |
| heldout warmups | 18 | 230.292 | 230.295 | 12795.588 | 12774.286 to 12804.591 |
| stock reproduction | 6 | 76.741 | 76.742 | 12790.125 | 12787.336 to 12793.165 |
| stock reproduction warmups | 2 | 25.560 | 25.560 | 12780.064 | 12776.465 to 12783.664 |
| development history | 24 | 306.608 | 306.610 | 12788.248 | 12572.609 to 12899.717 |
| history | 8 | 102.348 | 102.349 | 12792.472 | 12784.861 to 12804.561 |

These are diagnostic timings for the locked configurations, not an end-to-end
training speed claim. The run rotated arm order and used default CUDA for every
arm. A runtime observation showed the assigned GPU at 100% utilization and
one worker at 105% CPU on a 128-core host with load average 44.85. That snapshot
does not identify the limiting kernel or establish a speed advantage. The
independent report retains work counts and timing distributions for each role.
[Runtime observation](runtime-observations.log.gz) · [Execution log](execution.log.gz)

## Evidence and limits

The independent verifier checked 34 source files against the original Git
objects, the checkpoint and token-batch identities, selection, controller counts,
raw squared-error relationships, paired statistics, and the complete cost ledger.
Its known-answer and archive-corruption tests passed 13 cases. The original
public reader checks receipt integrity and summary consistency. It does not
independently enforce every raw-metric algebraic relationship. The independent
checker rejects a raw squared error changed even after its hashes are rebuilt.
[Verifier](independent/verify_frozen.py) · [Fixture results](independent/parent-fixtures.log)

The validation-only follow-up `6058ca1`, after red regression commit `ad506c8`,
adds the missing raw-metric checks to the shared public reader. It verifies
positive integer coordinate counts and the relationships among squared error,
reference norm, relative errors, and per-coordinate MSE. Its 209-test suite
passed, and the public CLI now rejects the coherently rehashed corruption.
Both archived CPU and native summaries and all raw files remain unchanged.
The experiment source remains `0fbdb26`. Independent review passed 78 protocol
tests and rebuilt both reports without changing their bytes.
[Independent correctness and evidence review](review/report.md)
[Red tests](validation/red.log.gz) · [Green suite](validation/green-suites.log.gz) ·
[Public rejection before](validation/archive-red.log.gz) ·
[Public rejection after](validation/archive-green.log.gz) ·
[Author replay and scope](validation/README.txt)

The archived 13-test independent suite intentionally uses the original
`0fbdb26` reader. Its adversarial test demonstrates that reader's acceptance
before the independent algebra check rejects the artifact. Run that historical
suite at its documented source, not at the corrected follow-up.

The archive contains 263 JSON and lock files under `frozen/`, without tensors.
The public CPU replay regenerates a byte-identical summary from the original
source and rejects a changed result file. Reissuing the completed native command
exited zero and preserved all 263 files byte for byte without new estimates.
Public training preparation rejected the failed gate and created no manifest.
[Completed replay](completed-replay.json) · [Transfer verification](transfer-verification.json) ·
[Training refusal](promotion-refusal.json)

Native tensor checks require the original data and checkpoint files.
[Replay and verification commands](../commands.md#regenerate-the-archived-frozen-summary-on-cpu)

The immutable runner order and chained receipts support selection before
held-out evaluation. External polls observed stable sealed hashes during
execution. The first hash poll may follow the first held-out samples, so polls
alone do not establish a wall-clock commitment before evaluation. File mtimes
are not used as proof. [Polls](polls.jsonl)

The intervals quantify Monte Carlo uncertainty at frozen weights on selected
batches. They do not measure independent training-seed generalization, validation
noninferiority, or test quality. Diagnostic data roles are disjoint, but those
rows may have trained the backprop checkpoint. Initialization is shared across
development and evaluation. The 10M checkpoint was excluded from selection.

Exact checkpoint resume was verified only in the separate strict deterministic
two-update smoke. The frozen run used default CUDA. The failed L40S smoke and
follow-up remain in the archive. No new 10M training, population ladder, or
controller search follows this negative gate.
