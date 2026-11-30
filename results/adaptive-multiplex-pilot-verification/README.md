# Frozen adaptive multiplexing on one L40S

Slurm job `14176925` completed all 18 cells in 35 minutes and 2 seconds on one NVIDIA L40S.
Each frozen state used the same eight FineWeb training rows. The two states were seed-42
initialized weights and an existing seed-42 1M backprop checkpoint. Each estimator used the
pilot's shared starting recipe, 256 direct-population draws, and 1,616 total draws. BF16
estimates used a strict FP32 backprop reference with one sequence per backward pass.

The six adaptive methods per state used seeds 300 through 307 for calibration. All nine
methods used seeds 400 through 407 for evaluation. Each phase used three discarded warm-ups at
seeds 490 through 492. In total, the job completed 96 retained calibration estimates, 144
retained evaluation estimates, and 90 warm-ups. See the [launch](archive/launch.json),
[runtime manifest](archive/diagnostics/manifest.json), and [Slurm accounting](archive/d-frozen-sacct-20261130.txt.gz).

## Frozen gradient quality and ordinary estimate time

Each cosine is a mean over eight perturbation seeds, with sample SD shown for mean-group
cosine. Mean-group cosine averages signed cosines of the full gradient groups. MLP cosine
weights each input and output matrix equally. Event times are warm-up-discarded CUDA event
medians in seconds per estimate.

| Method | Initialized group | Initialized MLP | Initialized event s | 1M backprop group | 1M backprop MLP | 1M backprop event s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.2110 ± 0.0132 | 0.1900 | 7.383 | 0.2081 ± 0.0131 | 0.1233 | 7.365 |
| B variance | 0.2369 ± 0.0087 | 0.1455 | 7.909 | 0.2275 ± 0.0151 | 0.0854 | 7.939 |
| B agreement | 0.2016 ± 0.0198 | 0.1611 | 6.824 | 0.1880 ± 0.0106 | 0.0907 | 5.915 |
| C Hadamard | 0.2002 ± 0.0088 | 0.1384 | 5.021 | 0.1970 ± 0.0148 | 0.1115 | 5.031 |
| C Rademacher | 0.1890 ± 0.0120 | 0.1098 | 5.021 | 0.1948 ± 0.0058 | 0.0844 | 5.030 |
| D Hadamard variance | 0.2181 ± 0.0149 | 0.1285 | 6.002 | 0.2041 ± 0.0113 | 0.0858 | 6.000 |
| D Hadamard agreement | 0.1960 ± 0.0107 | 0.1317 | 5.113 | 0.1918 ± 0.0153 | 0.0975 | 4.411 |
| D Rademacher variance | 0.2130 ± 0.0188 | 0.1007 | 6.000 | 0.2064 ± 0.0180 | 0.0657 | 6.001 |
| D Rademacher agreement | 0.1817 ± 0.0106 | 0.1070 | 5.008 | 0.1828 ± 0.0081 | 0.0745 | 4.464 |

D Hadamard variance gained mean-group cosine over fixed C Hadamard in both states. The paired
mean changes were +0.0179 ± 0.0173 initialized and +0.0071 ± 0.0211 after backprop. The paired
MLP cosine changes were −0.0100 ± 0.0048 and −0.0257 ± 0.0041. The event clock rose by 0.988 s
and 0.971 s per estimate on average. Both Rademacher variance comparisons showed the same
directions of change in mean-group cosine, MLP cosine, and event time. Both D variance
recipes increased embedding draws from 10 to 74 and needed 194.084 TFLOPs per estimate.
Their same-code C controls needed 155.766 TFLOPs.

Across the two D Hadamard policies, agreement had higher MLP cosine, lower analytic FLOPs,
and lower event medians in both states. Variance had higher mean-group cosine. Against fixed
C Hadamard, D Hadamard agreement lost MLP cosine in both states. Its paired event time rose
0.092 s at initialization and fell 0.619 s after backprop. Every D method ran faster than its
same-policy B control in these observations. D ties writers and hidden counts at each block
with a quantum of four and a minimum of eight. B allocates those counts separately with a
quantum of two and a minimum of four. Each D versus B contrast includes the changed allocation
constraints and coded replay.

The job rotates methods in each seed round. Job `14177063` shared host `ins057` during the
last 182 seconds. The saved per-sample clocks lack wall timestamps for isolating that overlap.
The timing describes this allocation and these measured estimates. Each perturbation seed is
one paired repetition within a frozen condition. The two states have one model each, and
held-out training loss was outside this experiment. The bounded training comparison remains
pending, with larger D runs gated on training quality and timed work. See the
[full quality, timing, recipes, and paired differences](summary.json).

## Calibration cost and verification

Each state totals 48 retained calibration estimates and 18 calibration warm-ups. Retained
calibration took 285.906 s on the CUDA event clock for initialized weights and 281.392 s
for the 1M backprop checkpoint. With calibration warm-ups, those totals were 391.280 s
and 386.798 s. The summed analytic costs were 12.347 and 12.120 petaFLOPs of needed work,
or 16.517 and 16.221 petaFLOPs with dense-executed attention. Calibration includes split
estimation, and its retained clocks include split readout and allocator work. Those costs
are outside ordinary estimate timings. Analytic FLOPs include a clean forward and charge
shared writer-hidden replay once. They exclude split measurement, allocator operations, and
reference backward.

Run from the repository root with standard-library Python.

```bash
python3 results/adaptive-multiplex-pilot-verification/verify.py |   cmp results/adaptive-multiplex-pilot-verification/summary.json -
python3 -O results/adaptive-multiplex-pilot-verification/verify.py |   cmp results/adaptive-multiplex-pilot-verification/summary.json -
python3 -m pytest -q results/adaptive-multiplex-pilot-verification/test_verify.py
```

The verifier checks the archived receipts, source, state and batch identities, exact seed and
method rosters, FP32 and BF16 precision records, draw and FLOP accounting, calibration phase
costs, per-seed quality arithmetic, and all 20 paired contrasts. It checks the calibration
receipt contents and digest and replays all 96 allocator transitions using three hash-checked
Python modules from the frozen Git source tar. The replay uses recorded split statistics.
Calibration warm-up clocks are archived. Evaluation warm-up counts are archived, while the
ordinary timing distributions use the retained samples.

The archive binds the original checkpoint by digest and records model and batch identity
before and after the estimates. Its input hashes refer to the original checkpoint and FineWeb
data. The archive omits the checkpoint tensors, data tensors, and raw gradients. The verifier
checks standard error and the squared-bias identity against the saved norms, dot products, and
variance. Full-group norms use FP32 reductions, and matrix norms use FP64. Individual scalar bias cannot be recovered from the pooled scalar norms, though the
joint identity is checked. The calibration receipt binds recipes and calibration seeds to
the state. The frozen runner persists the receipt before evaluation. Historical write order
comes from the tested runner.

The [inventory](archive/inventory.json) lists every original, its byte count and SHA-256,
and the stored digest for compressed members. The source tar, diagnostic result, and padded scheduler and device logs are
losslessly compressed. The scheduler metadata transfer envelope duplicated files already
listed in the inventory. To restage from the original launch and completed evidence directories,
pass a new output path.

```bash
python3 results/adaptive-multiplex-pilot-verification/stage.py \
  runs/todo-completion-development/d-frozen-launch \
  runs/todo-completion-development/d-frozen-evidence \
  /tmp/dust-frozen-restaged
python3 results/adaptive-multiplex-pilot-verification/verify.py /tmp/dust-frozen-restaged | \
  cmp results/adaptive-multiplex-pilot-verification/summary.json -
```
