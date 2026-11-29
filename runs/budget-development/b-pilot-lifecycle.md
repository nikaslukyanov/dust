# B pilot lifecycle verification

The CPU pilot used two seeds and 15 validation-only cases per seed. The GPU pilot is pending.

## Recovery

The recovery tests at `f64e217` were red. They reproduced test evaluation with `testing=None`,
rewrites before rejecting a malformed checkpoint, and a text decoder error on a torn UTF-8 tail.
The committed recovery implementation at `39e3d1d` passed 26 focused checks. The original
adaptive multiplexing resume test now appends a torn UTF-8 record after the saved checkpoint.

The public campaign test sends SIGTERM after the real step 1 atomic checkpoint write in
seed 81's `variance-gradient-i1` case. It appends a torn UTF-8 record, then reruns the same
five-update campaign. The saved next recipe changes hidden draws from `[12, 4, 4, 4]` to
`[10, 6, 4, 4]`. The test compares against an uninterrupted run of the same case. The recovered
model, optimizer, RNG states, allocator, next recipe, and untimed records match exactly.
The recovery tests also check a torn ASCII record and rejection of malformed checkpoints
with every pre-existing case file unchanged.

The pilot retry validates model weights, saved best weights, and SGD momentum before
rewriting case files. Recovery and summary check elapsed time and allocation measurements
on every committed update. The manifest bind compares the JSON types as well as the values
in the version 2 manifest.

## Campaign and launcher

The frozen runs at `7915a35` passed 42 pilot, planner, and recovery checks and 218 regressions.
The two-seed CLI produced 30 five-file receipts and 13 paired comparisons. The test checks full
320-row permutations,
the three validation steps, the independent draw totals, and verified skips on retry. It also
checks pre-checkpoint archival, corrupt receipt rejection, first-best selection on a plateau,
and independent expected paired statistics. The v1 plan byte hashes match the original pins.
The compatibility follow-up at `976263f` covers standalone planner imports, the diagnostic
source checksum, and rejection of incorrectly typed launch seed IDs.

Run the checks in a PyTorch environment with pytest. Keep source and Git HEAD fixed while they run.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B -m pytest -q -p no:cacheprovider \
  scripts/test_b_pilot.py scripts/test_b_pilot_recovery.py scripts/test_campaign_matrix.py
python3 -B -m pytest -q -p no:cacheprovider \
  scripts/test_ab_experiment.py scripts/test_ab_results.py scripts/test_check_baseline_results.py \
  scripts/test_gpu_diagnostics.py new_implementation/test_checkpoint.py \
  new_implementation/test_training.py new_implementation/test_allocation.py \
  new_implementation/test_multiplexing.py new_implementation/test_accounting.py \
  new_implementation/test_suffix.py new_implementation/test_gradient_check.py
```

The launcher printed one `ab-b-pilot` setup command and two seed commands for 81 and 82.
Both seed commands used `--dependency=afterok:DRYRUN`. Shell parsing recovered the exact
paths and job arguments. The output directory and Python bytecode caches stayed absent.

```bash
env -u PYTHONDONTWRITEBYTECODE python3 scripts/launch_ab.py --dry-run --matrix b-pilot --output "/tmp/dust B pilot 'dry run'"
```

The setup script passed `bash -n`. A local probe used a recording interpreter to verify that
the setup branch reached `prepare` and wrote its readiness marker without issuing
`venv` or `pip install`. The prepare test verified the test-file checksum, including rejection
after tampering, while loading only train and validation tensors. CUDA setup and training
have yet to run on Insomnia.
