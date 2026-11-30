# Three-seed fixed versus adaptive allocation on L40S

Both adaptive policies had higher validation loss and higher selected-checkpoint test loss than
stock fixed allocation in seeds 42, 43, and 44. Adaptive agreement used 20.04% fewer needed
analytic FLOPs and 17.18% less recorded training time on average. Adaptive variance used 3.99%
more needed FLOPs and 2.66% more training time. All cases used the same draw budget and SGD settings.

## Training protocol

Each seed ran seven cases for 61 updates on one NVIDIA L40S using the frozen
`f145cd2c1ff6a127932bb56a5b3b230b73902581` snapshot. The cached-suffix model has eight layers,
width 512, and vocabulary 4,096. Each run used 999,424 FineWeb training prediction tokens
(61 × 8 sequences × 2,048 tokens) and 544 sequences per held-out split. The runtime used bf16
autocast, PyTorch 2.10.0+cu128, CUDA 12.8, Python 3.11.5, and high float32 matmul precision.
Case order rotated by one position per seed. [Manifest and runtime requirements](manifest.json)

Every update used 256 direct-loss draws and 1,616 draws across all groups. The recipe used base
learning rate 0.25 and momentum 0.95, with the existing parameter-group rates unchanged.
Attention-internal credit decay was 0.98 per token of lag. Adaptive policies made
decisions every four updates, with EMA 0.7 and movement rate 0.5. Effective starting recipes
apply the four-draw floor to the units each policy can move. Each measurement-only case
collects split statistics without reallocating. Its fixed control uses the same effective recipe.
Stock fixed allocation is the control for the two adaptive policies. [Requested and effective recipes](manifest.json)

The first minimum validation loss selects the checkpoint whose test loss is reported. Each
run evaluated before training, after step 1, every two updates, and at step 61. Sixteen cases
selected step 61 and five selected step 60. Step-time quantiles use updates 4 through 61.
The recorded training time includes all 61 updates and excludes evaluation, checkpoint writes,
and work outside the update timer. [Independent arithmetic and per-seed results](independent-audit.json)

## Results

Each value is the mean ± sample standard deviation across three training seeds. Step time is
the per-run median for the host clock or CUDA events. Analytic needed FLOPs count allowed
attention keys, and analytic dense-executed FLOPs count all keys for dense masked attention.
Both include clean local-attention baselines. The counts estimate matmul work. The campaign
has no hardware counter or profiler trace for these runs.

| Case | Best validation loss | Test loss at best validation | Host step, s | CUDA step, s | Training, s | Needed PFLOPs | Dense-executed PFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | 6.08153 ± 0.01508 | 6.06732 ± 0.01384 | 8.0244 ± 0.0244 | 8.0255 ± 0.0244 | 489.65 ± 1.40 | 16.389 ± 0.000 | 21.701 ± 0.000 |
| `adaptive-variance` | 6.17200 ± 0.02832 | 6.15991 ± 0.02851 | 8.2766 ± 0.0159 | 8.2765 ± 0.0159 | 502.68 ± 1.19 | 17.043 ± 0.000 | 22.577 ± 0.000 |
| `adaptive-agreement` | 6.28802 ± 0.04456 | 6.27709 ± 0.04444 | 6.5985 ± 0.0477 | 6.5984 ± 0.0476 | 405.50 ± 6.60 | 13.105 ± 0.233 | 17.376 ± 0.308 |
| `fixed-variance` | 6.07542 ± 0.00941 | 6.06235 ± 0.00963 | 7.8755 ± 0.0579 | 7.8767 ± 0.0579 | 480.08 ± 3.21 | 16.008 ± 0.000 | 21.198 ± 0.000 |
| `measure-variance` | 6.07667 ± 0.01198 | 6.06382 ± 0.01256 | 7.9295 ± 0.0570 | 7.9294 ± 0.0570 | 483.66 ± 3.46 | 16.008 ± 0.000 | 21.198 ± 0.000 |
| `fixed-agreement` | 6.09481 ± 0.02575 | 6.08268 ± 0.02388 | 7.7540 ± 0.0324 | 7.7552 ± 0.0324 | 473.41 ± 2.15 | 15.673 ± 0.000 | 20.758 ± 0.000 |
| `measure-agreement` | 6.09298 ± 0.02514 | 6.08079 ± 0.02347 | 7.8270 ± 0.0333 | 7.8269 ± 0.0332 | 477.32 ± 1.97 | 15.673 ± 0.000 | 20.758 ± 0.000 |

Loss deltas are treatment minus control. Timing and FLOP reductions are
`100 × (1 − treatment / control)`, so negative reductions indicate increases. The audit
computes each difference and reduction within a seed before taking its mean and sample
standard deviation. Each comparison has three observations. The JSON includes every pair,
its min/max, and complete allocation histories. [Independent audit](independent-audit.json)

| Treatment | Control | Δ validation | Δ test | Host step reduction, % | Training reduction, % | Needed FLOP reduction, % | Dense-executed FLOP reduction, % |
|---|---|---:|---:|---:|---:|---:|---:|
| `adaptive-variance` | `fixed` | +0.09047 ± 0.01347 | +0.09259 ± 0.01492 | −3.14 ± 0.34 | −2.66 ± 0.41 | −3.99 ± 0.00 | −4.03 ± 0.00 |
| `adaptive-agreement` | `fixed` | +0.20649 ± 0.05070 | +0.20977 ± 0.05074 | +17.77 ± 0.78 | +17.18 ± 1.57 | +20.04 ± 1.42 | +19.93 ± 1.42 |
| `measure-variance` | `fixed-variance` | +0.00124 ± 0.00258 | +0.00147 ± 0.00298 | −0.69 ± 0.20 | −0.74 ± 0.23 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `measure-agreement` | `fixed-agreement` | −0.00184 ± 0.00165 | −0.00189 ± 0.00181 | −0.94 ± 0.11 | −0.83 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The measurement-only pairs had identical effective allocation and analytic cost at every update.
Recorded training time increased by a mean of 3.58 seconds for variance and 3.91 seconds for
agreement. The allocator's cumulative timer was about 15–16 ms in the measurement-only cases.
That timer covers the allocator call inside training. The paired host step times cover the
whole update, including split measurement. Small BF16 loss differences persisted in the matched
runs. Use these timing differences as descriptive comparisons. A timing breakdown or causal
estimate of idle time requires matched profiling. [Seed-level timings and cost totals](independent-audit.json)

The adaptive comparisons cover one model, one training horizon, and the shipped SGD settings.
They show the observed loss and compute trade-offs for those settings. Smaller budgets, tuning,
the interval sweep, and 10M-token training remain open. [Project checklist](../../tasks/TODO.md)

## Job and storage accounting

The first three GPU jobs reached the 50 GiB home quota during checkpoint writes. The campaign
moved to education storage after SHA-256 verification of 409 files. The original path now links
to the verified copy. Recovery restored step 10 for `fixed-variance` (42), `measure-variance` (43),
and `fixed-agreement` (44), and reused nine completed cases. Each interrupted case had recorded
metrics through step 20. The replacements rewound those tails and ran the remaining updates from
the saved states. [Incident record](recovery/incident.json) · [Copy verification](recovery/copy-verification.json) · [Recovery preflight](recovery/preflight-result.json)

| Seed | Original job | Node | Allocated s | Status | Replacement job | Node | Allocated s | Status |
|---|---:|---|---:|---|---:|---|---:|---|
| 42 | 14163885 | ins038 | 1,921 | FAILED 2:0 | 14165624 | ins057 | 2,162 | COMPLETED 0:0 |
| 43 | 14163886 | ins038 | 1,913 | FAILED 2:0 | 14165626 | ins057 | 2,154 | COMPLETED 0:0 |
| 44 | 14163887 | ins039 | 1,879 | FAILED 2:0 | 14165628 | ins059 | 2,208 | COMPLETED 0:0 |

Slurm allocated one L40S per listed job. The failed attempts used **1.58694 GPU-hours** and the
replacements used **1.81222 GPU-hours**, for **3.39917 GPU-hours** total. The summed restored
update timers across the 21 cases amount to **2.76026 GPU-hours**. The restored timers omit the
discarded pre-resume work and time outside the update timer. Slurm includes those seconds. CPU
jobs 14163884 (setup), 14165622 (recovery preflight), and 14166896 (audit) each exited `0:0` with
zero allocated GPUs. The job accounting excludes Slurm's duplicate batch and extern rows.
[Slurm accounting](slurm-accounting.txt) · [Recorded original and audit commands](submit-lines.txt) · [Recovery commands](recovery/submission.json)

## Evidence and verification

The [campaign archive](campaign-records.tar.gz) preserves 105 raw files, including each case's
configuration, metrics, result, and completion receipt. It also includes GPU environment
records, NVIDIA SMI reports, logs for both attempts, and the trainer's [summary](summary.json).
[SHA-256 inventory](SHA256SUMS) · [Archive identity](campaign-records-identity.json)

CPU job 14166896 opened and audited all 21 full checkpoint sets on Insomnia. It checked the
source snapshot, FineWeb identity and ordered training data, exact histories, selected weights
against the embedded best state, model and SGD momentum tensors, next recipe, allocator state,
and RNG fingerprints. The full `best.pt` and `state.pt` files remain in the
education-storage campaign directory in the [relocation record](recovery/submission.json).
The cluster audit recorded the trainer's test loss at the validation-selected checkpoint.
A second test-split evaluation was outside its scope. The local audit checks the cluster
receipts and archived records. Rechecking checkpoint tensors or reevaluating test loss requires
the cluster's weights and data. [Cluster audit code](audit.py) · [Checkpoint receipts](checkpoints.json) · [Audit log](job-14166896.log)

From the repository root, verify the evidence and reproduce the local arithmetic audit:

```bash
(cd results/ab-three-seed && shasum -a 256 -c SHA256SUMS)
python3 -m unittest discover -s results/ab-three-seed -p test_verify_records.py
python3 results/ab-three-seed/verify_records.py | diff -u results/ab-three-seed/independent-audit.json -
```

The verifier uses the Python standard library. It checks the SHA-256 of the shipped
`SHA256SUMS` before checking the 21 raw files against it. It reads the sealed archive without
extracting paths, checks all 1,281 updates and 693 validation evaluations, and recalculates the
analytic charges for each active recipe. It matches the production summary against independent
timing, allocation, and seed-pair arithmetic. The tests cover known arithmetic, invalid archive
members, missing or corrupt files, and substitutions of checkpoint receipts, Slurm accounting,
or the audit log with refreshed inventory entries.
