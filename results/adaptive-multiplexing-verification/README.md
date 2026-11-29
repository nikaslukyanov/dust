# Adaptive multiplexing CPU verification

Track D ties each block's writer and hidden allocations and measures equal halves of complete
code sequences. Source `eb278224501933a12c7d822f8f59d5953f5ab5f5` passed implementation and independent
CPU review. Real-model CUDA and live NCCL verification remain pending.

The [verification record](verification.json) separates red/green commits and test counts. The
frozen core suite passed 152 tests, with one optional W&B skip; all 23 A/B tests passed. The
independent review exercised 400 scalar-B compatibility cases and real process recovery. It
found two startup/provenance issues. Missing or extra local groups now reject before creating
artifacts, and D records coded-sequence and uncoded-chunk centering separately. The fix passed
72 selected tests and a fresh independent 12-case check. Estimator and allocator formulas did
not change in that fix.

Both Hadamard and Rademacher fixed-C runs matched interval-zero D exactly at the shared toy
population 136. Compared values included gradients, model state, momentum, RNG, losses, draw
counts and analytic work. The allocator uses the current recipe for each logged update; decisions
apply to the next update. Exact draw budgets and FLOP caps with legal rounding slack passed
known-answer checks and 3,840 pure-Python lattice cases.

The [process-recovery transcript](process-recovery.log) records actual termination after an
allocation-changing checkpoint for variance/draws and agreement/FLOPs. Both resumed to the same
three-step horizon and matched uninterrupted state and untimed histories. Reopening completed
runs preserved checkpoint bytes. [Legacy B/C checkpoint resumes](legacy-resume.log) also matched.
Malformed tied checkpoints and saved next-step recipes rejected without changing artifacts.
A torn metrics tail remains a separately tracked direct-resume limitation.

From the repository root, use a fresh output path:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -p no:cacheprovider -q new_implementation/test_allocation.py new_implementation/test_multiplexing.py
python3 -B results/adaptive-multiplexing-verification/verify_cpu_cli.py runs/d-cpu-verification
```

The second command is the recorded subprocess verification script. It needs CPU Torch and
terminates its own child processes after a checkpoint appears. The [user-facing commands](../../README.md#adaptive-multiplexing-on-cpu)
show the matched starting recipe, measurement-only control and resume flags. All source files
must remain unchanged during source-identity-sensitive campaign tests.

No adaptive quality or speed improvement is claimed. A bounded real-model CUDA pilot must pass
before training comparisons, and actual distributed collectives remain a separate gate.

## Functional CUDA verifier

The verifier compares split measurement on and off, fixed C with interval-zero D, and interrupted
runs with uninterrupted runs. It terminates the training child after the real checkpoint writer
saves a changed allocation. It then starts a new child with the same three-step horizon and
checks exact recovery.

Use a clean checkout and a fresh output directory for the CPU rehearsal.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -IB \
  results/adaptive-multiplexing-verification/verify_functional.py verify \
  --device cpu --output /tmp/dust-d-cpu-proof
```

For CUDA, run the script from the extracted source archive on one L40S in the pinned PyTorch
2.10.0+cu128 environment. Supply the archive, its SHA-256, and the FineWeb directory containing
`manifest.json`, `train_1M.pt`, `val.pt`, and `test.pt`.

```bash
python -IB "$source/results/adaptive-multiplexing-verification/verify_functional.py" verify \
  --device cuda --data-dir "$data" --source-archive "$archive" --source-sha256 "$sha256" \
  --output "$proof" --work-dir "$scratch/cases"
```

The CUDA profile uses the full 488-row training permutation and eight rows per held-out split.
The two changing-allocation cases use `rate=1.0` to exercise a decision in the short run.
`specification.json` records these settings, the exact recipe, and source and data hashes.
`proof.json` requires all seven checks and 15 child attempts with their expected exit codes.
`frozen.json` records model and buffer hashes, per-code tensor comparisons, loss, token and
forward counts, and split statistics. The child logs record Torch's effective intra-op and
inter-op thread counts alongside the OMP and MKL environment variables. Keep the raw case
files on scratch with `--work-dir`. The verifier excludes timing and peak memory from exact
comparisons.
