# Final native training evidence

These three campaigns used one NVIDIA L40S per seed. Each method ran on all
three seeds, with case order rotated by seed.

| Campaign | Seeds | Updates per case | Methods | Native verification job |
| --- | --- | ---: | --- | ---: |
| [Selected B](archive/b-selected) | 42, 43, 44 | 61 | Fixed B128 tilted and adaptive variance allocation, both at learning rate 0.25 and momentum 0.90 | 14177364 |
| [Bounded D](archive/d-training) | 95, 96, 97 | 16 | Custom fixed A, agreement B, fixed Hadamard C, and Hadamard with agreement allocation D | 14177467 |
| [Full 10M controls](archive/controls-10m) | 42, 43, 44 | 610 | Selected fixed DUST and SGD backpropagation | 14177336 |

The bounded D recipes all start from the custom 1,616-draw recipe. D versus B
changes both the coding and the allocation units and constraints. At the final
modeled executed FLOPs of C, D had higher best observed validation loss on every
seed. The differences were 0.165, 0.053, and 0.107 loss units. The 16-update
results did not support extending D. This decision uses validation and work.

## Verify the archive

Run from the repository root with Python 3.10 or later.

```sh
python3 results/final-training-verification/verify_final_training.py > /tmp/final-training.json
```

The verifier checks each campaign's pinned checksum inventory, roster, launch
and source identity, data and seed runtime metadata, completion seals, and
native verification receipt. It matches each seed's metrics to Slurm stdout.
It recomputes the first minimum validation checkpoint, analytic training work
from the active recipes, host training time, allocation changes, and host and
GPU timing percentiles by linear interpolation after dropping three warmup updates. It then recomputes
the official summaries, including within-seed differences and relative changes.

The JSON contains each campaign's original manifest and summary, the recomputed
summary, the verification receipt identities, and Slurm job timestamps. Each
entry in `runs` contains a seed, case name, original `records` and `result`,
the manifest case as `config`, and the full original config as `metadata`.

## Scope of the evidence

Each `source.tar.gz` is a scoped export from the frozen native Git commit. It
contains exactly the source files named in the manifest and the tokenizer. The
original full-tree `git archive` checksum remains in the launch evidence.
Gzip preserves the original bytes of the seed logs and device snapshots.

The B and D summary jobs verified all saved DUST states after preparation
rechecked the ordered data identities. The controls audit inspected all three
DUST states and the six sets of best weights, then matched its summary against
the original trainer's summary. The local archive preserves the original
scalar results and the native audit evidence. It contains no tensors. Test
losses are values recorded at the validation-selected checkpoints. Allocator
seconds are recorded totals and fall within measured training time.

The Slurm records include the start, end, and node for each job, plus observed
same-user GPU job overlaps. The records use Eastern time. Host exclusivity is unknown. Timing and loss comparisons describe three paired seeds on the
recorded allocations. Modeled training FLOPs describe the accounting model.
