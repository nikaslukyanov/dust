# Native B optimizer and C learning-rate pilots

On the validation objective, fixed B128 tilted and adaptive variance interval 4 both selected
matrix learning rate **0.25** and momentum **0.90**. Fixed-full, fixed-half, Hadamard, and
Rademacher in the C pilot all selected matrix learning rate **0.25** at the fixed momentum
**0.95**. The archive covers all 34 cases and their native checkpoint audit receipts.
[Verified results](summary.json)

Each case ran 16 updates on one NVIDIA L40S using the same 8-layer, width-512 model, the FineWeb
1M training file, and the same 544 validation sequences. A run used 128 training sequences
from its seed's permutation, or 262,144 prediction tokens. Cases within each seed shared
the permutation and initialization. Selection used the first checkpoint attaining the minimum
validation loss in each run, then averaged those minima over the two tuning seeds. Candidate
ties follow the declared rate order and then the declared momentum order for B. Both campaigns
left test evaluation disabled. Seeds 42, 43, and 44 are reserved for separate final training
and evaluation. Every paired summary below uses treatment minus control within a seed, then
reports the mean and sample standard deviation across the two tuning seeds. The results
describe these pilot runs.

## B equal-draw and executed-FLOP comparisons

Seeds 91 and 92 ran both methods at every optimizer setting. Each run used 1,488 draws per
update and 23,808 draws in total, including 128 direct draws per update. The secondary view
uses the fixed recipe's modeled dense-executed budget of 2,868,625,836,867,584 training FLOPs
and a 16-update ceiling. It selects among the checkpoints observed at or below both caps.
The primary view determines the selected optimizer settings.

| Matrix LR | Momentum | Fixed best mean | Adaptive best mean | Paired adaptive − fixed | Fixed capped mean | Adaptive capped mean |
|---:|---:|---:|---:|---:|---:|---:|
| 0.175 | 0.90 | 6.944098 | 6.944793 | +0.000695 ± 0.000089 | 6.944098 | 6.995353 |
| 0.175 | 0.95 | 6.991720 | 6.984035 | −0.007685 ± 0.003238 | 6.991720 | 7.002776 |
| 0.250 | 0.90 | 6.898003 | 6.901034 | +0.003030 ± 0.007859 | 6.898003 | 6.920968 |
| 0.250 | 0.95 | 6.943421 | 6.917864 | −0.025557 ± 0.031164 | 6.943421 | 6.926667 |

Under the cap at the selected settings, both adaptive runs used their step-14 checkpoints.
The fixed runs used their step-16 checkpoints. The paired adaptive minus fixed difference was
**+0.022965 ± 0.036051**. Each adaptive checkpoint left 349,644,697,632,768 of the allowed
modeled FLOPs unused. The cap uses recorded checkpoints, so checkpoint spacing controls the
unused work. [Original B summary](archive/b-optimizer/campaign/summary.json) ·
[Original B selection](archive/b-optimizer/campaign/selection.json)

The selected adaptive runs recorded allocation decisions after steps 4, 8, 12, and 16.
The embedding draw count was 8 at the first update, then 20, 26, and 28 at updates 5, 9,
and 13. The saved recipe for a possible next update had 30 embedding draws. The decisions
moved draws among the writers, hidden layers, and embedding while keeping the total fixed.
Allocation decisions took 4.29 ms and 4.21 ms across the runs on seeds 91 and 92, respectively.
The original summary retains every allocation change for all candidates.
[Original B summary](archive/b-optimizer/campaign/summary.json)

## C same-rate controls

Seeds 93 and 94 ran both matrix learning rates for each method, with momentum 0.95.
Stock A, at learning rate 0.25 and momentum 0.95, was a reference with mean best validation
loss 6.879318. The candidate set used the calibrated full recipe. Fixed-half halved the
writers and hidden draw counts. All four candidates kept the same hub, embedding, head,
local attention, and scalar counts. The learning rate changes ordinary matrix groups together.
The token embedding, value embedding, and scalar rates stayed at 1000, 0.3, and 0.03,
respectively. The pilot cannot isolate reward centering.

| Candidate | Best mean at LR 0.125 | Best mean at LR 0.25 | Best steps at LR 0.25, seeds 93 and 94 |
|---|---:|---:|---:|
| Fixed-full | 7.018144 | 6.886013 | 16, 16 |
| Fixed-half | 7.011796 | 6.874591 | 16, 16 |
| Hadamard | 7.007306 | 6.977687 | 16, 14 |
| Rademacher | 7.011350 | 6.890242 | 16, 16 |

| Treatment − control | Matching rule | Paired difference at LR 0.125 | Paired difference at LR 0.25 |
|---|---|---:|---:|
| Fixed-half − fixed-full | Halved writer and hidden draws | −0.006349 ± 0.008650 | −0.011422 ± 0.022424 |
| Hadamard − fixed-full | Equal direct draws | −0.010838 ± 0.016359 | +0.091674 ± 0.193552 |
| Hadamard − fixed-half | Equal suffix rows and modeled training FLOPs | −0.004490 ± 0.007709 | +0.103096 ± 0.171127 |
| Rademacher − fixed-full | Equal direct draws | −0.006794 ± 0.016650 | +0.004229 ± 0.054493 |
| Rademacher − fixed-half | Equal suffix rows and modeled training FLOPs | −0.000445 ± 0.008000 | +0.015651 ± 0.032069 |

Full and coded cases used 256 direct draws per update. A coded writer and its hidden partner
share a suffix replay, so each code executed 144 direct forward rows per update, including
embedding replays. Fixed-half also executed 144 rows with 144 direct draws. These controls
match the modeled needed and dense-executed FLOPs. The model excludes code construction,
decoding, and estimator reassembly. [Original C summary](archive/c-retune/campaign/summary.json) ·
[Original C selection](archive/c-retune/campaign/selection.json)

## Work and timing at the selected settings

Counts and time totals cover all 16 updates. Each time is a mean across the two seeds. For
the median columns, first compute the median of the 13 step samples after discarding the first
three updates in each seed, then average the two medians. The JSON records per-seed host and
CUDA event distributions. Step time includes the work inside the training step, including
allocation decisions. Case elapsed time also includes evaluation, checkpoint writes, and
other work in the case. These timings describe the recorded runs. Individual steps share a
run and do not constitute independent repetitions.

| Method | Total draws | Needed PFLOPs | Dense-executed PFLOPs | Training (s) | Case elapsed (s) | Median host step (ms) | Median CUDA step (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B fixed | 23,808 | 2.109 | 2.869 | 67.341 | 92.538 | 4213.101 | 4214.346 |
| B adaptive | 23,808 | 2.117 | 2.880 | 68.028 | 94.039 | 4252.160 | 4252.139 |
| C stock A reference | 25,856 | 4.299 | 5.692 | 128.723 | 152.755 | 8045.362 | 8046.549 |
| C fixed-full | 25,856 | 4.186 | 5.544 | 125.879 | 151.481 | 7867.587 | 7868.772 |
| C fixed-half | 24,064 | 2.583 | 3.485 | 79.992 | 106.724 | 5002.313 | 5003.549 |
| C Hadamard | 25,856 | 2.583 | 3.485 | 82.179 | 105.852 | 5135.321 | 5136.543 |
| C Rademacher | 25,856 | 2.583 | 3.485 | 82.061 | 105.764 | 5126.329 | 5127.555 |

## Verify the archive

Run from the repository root with Python 3.11 or newer. The verifier requires the
repository-relative [B pilot arithmetic helpers](../../b-pilot/verify_archive.py). It uses the
Python standard library and never executes trainer code from the archived source tars.

```bash
native=results/tuning-verification/native
rebuilt=$(mktemp)
python3 -IB "$native/verify.py" > "$rebuilt" && cmp "$rebuilt" "$native/summary.json"
python3 -OIB "$native/verify.py" > "$rebuilt" && cmp "$rebuilt" "$native/summary.json"
python3 -B -m unittest discover -s "$native" -p test_verify.py
rm "$rebuilt"
```

The verifier checks the exact compact file roster, original source and data identities, Slurm
accounting, runtime, seed order, optimizer settings, and case completion hashes. It recomputes
the per-update draw and FLOP ledgers, allocation changes, validation choices, timing summaries,
and paired statistics from the original metric rows. It compares both reconstructed summaries
and selections with the original JSON values. The archive preserves all 79 B and 87 C compact
campaign files byte for byte, with raw-file hashes in the inventory. The source tars retain every
original byte after gzip decompression and are about 65 and 68 MiB. [Archive SHA-256 inventory](archive/SHA256SUMS)

| Campaign | Training jobs | Summary job | Full CPU audit job | Source |
|---|---|---|---|---|
| B optimizer | 14176893, 14176894 | 14176937 | 14177024 | [d67a1a2](archive/b-optimizer/source.tar.gz) |
| C retune | 14176922, 14176923 | 14176938 | 14177025 | [3f451c3](archive/c-retune/source.tar.gz) |

The full CPU audit checked saved model and optimizer tensors, best-checkpoint tensors, saved
RNG state, allocator state, checkpoint timing, and training and validation data identity.
The portable verifier checks the CPU receipts against pinned digests, per-case file receipts,
seed and RNG identities, and matching Slurm logs. Raw model, optimizer, and gradient tensors
are absent from this portable archive. The original full states remain at the campaign paths
recorded below. Neither verification reruns GPU gradients or reevaluates losses.
[Auditor instructions](../README.md) · [B CPU receipt](archive/audit/b-optimizer.json) ·
[C CPU receipt](archive/audit/c-retune.json)

The complete case directories with `state.pt` and `best.pt` are under these cluster paths.

- B optimizer at `/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/b-optimizer-d67a1a2-20261129`.
  [B submission](archive/b-optimizer/launch/submission-plan.json) ·
  [B Slurm accounting](archive/b-optimizer/sacct.txt) · [B CPU audit log](archive/audit/b-optimizer-14177024.log)
- C retune at `/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/c-retune-3f451c3-20261130`.
  [C submission](archive/c-retune/launch/submission-plan.json) ·
  [C Slurm accounting](archive/c-retune/sacct.txt) · [C CPU audit log](archive/audit/c-retune-14177025.log)
