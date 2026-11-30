# Distributed checkpoint recovery

A multi-rank run publishes `state.pt.distributed.json` after every rank stages its
checkpoint. The descriptor identifies one generation, the training step, and the
SHA-256 of each rank file. A rank file carries the model, optimizer, allocator,
and that rank's RNG state. If staging or publication fails, the previous
descriptor still identifies a complete checkpoint.

On resume, each rank checks its payload, including the model and optimizer
tensors, RNG, next-step recipe, and history. Rank zero checks the committed
metrics prefix against its history. All ranks must agree before the trainer
restores state or writes run artifacts. Reopening a completed run verifies its
metrics, best weights, and result and returns without rewriting them.

Keep the descriptor and its listed payloads together. Each save retains all
previous generations and may leave staged files after a failure. There is no
automatic cleanup. Legacy `state.pt.rankN` files have no shared commit record and
require the source snapshot that created them. Single-process runs still use
`state.pt`.

`dust.py` sets a five-minute NCCL process-group timeout. When you call
`train()` directly, initialize the process group with a timeout appropriate
for the time ranks can spend waiting at a collective.

## Run the verifier

From a clean checkout with PyTorch installed, start the local CPU verification.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -IB \
  results/distributed-validation-verification/verify_distributed.py \
  --backend gloo --output /tmp/dust-gloo-proof
```

For GPU verification, use an allocated node with two visible BF16-capable CUDA
devices and a prepared 1M data directory. Run the verifier once and let it
start and audit both ranks. Use a fresh work directory on node-local scratch
for the retained checkpoint files.

```bash
/path/to/cuda-venv/bin/python -IB \
  results/distributed-validation-verification/verify_distributed.py \
  --backend nccl --data-dir /path/to/data \
  --output /path/to/evidence --work-dir /path/to/scratch/checkpoints
```

If you run from an extracted `git archive HEAD` tarball, pass
`--source-archive /path/to/source.tar --source-sha256 SHA256`. The verifier
checks each source file against the archive. It records the data, source,
rank runtimes, exit codes, and committed file hashes with the results.
`proof.json` marks the run complete after every required check and both exits
for every case pass.

## Gloo verification

The verifier completed 24 launches with two real Gloo ranks each. It checked
pooled split statistics with known values, fixed versus interval-0 equality
for B and D, both adaptive policies for each track, and exact interrupted
recovery after SIGTERM at step 2 of 3. It checked a malformed payload hash
and injected failures at both rank staging and descriptor publication. The
staged-write failures preserved the previous committed checkpoint.

Both backends use a legal two-rank recipe. Gloo uses the scale-8 toy model
recipe with four local draws per group. NCCL uses the full model and prepared
FineWeb rows, with `nrep=2`, a batch of two, and a separate recipe with enough
draws for two complete coded sequences on each rank. The stock K256 and K1024
recipes fail the two-rank count check. The adaptive cases use allocation rate
one so they reallocate within three steps.

## NCCL verification

Job `14175534` completed on two L40S GPUs. The archived proof covers pooled
statistics, fixed and interval-0 controls, four interrupted recoveries, and
three injected checkpoint faults. [Native NCCL archive and local verifier](gpu/README.md).
