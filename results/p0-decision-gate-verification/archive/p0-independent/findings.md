# P0 independent verification

P0 is ready to fork at `3408e8853190bddc68dc325d1e8b1d8bad3f606c`. I found no release-blocking defect. This verdict covers P0 measurement and protocol code. The public CPU comparator returned `inconclusive`.

## Evidence

- The detached `e182e488106b65b1ec831df9b047fa942c3148f6` checkout passed 87 focused tests and 187 regression tests. The regression suite covered fast path, local horizon, allocation, checkpoints, gradient checks, accounting and the campaign. PyTorch emitted its existing unfused FlexAttention warning. [Focused log](focused-tests.log) · [Regression log](regression-tests.log)
- I ran the public stock toy command at initialization and with a checkpoint produced by four public toy backprop steps, at offsets 0 and 16. Twelve distinct executions exercised a complete two-checkpoint, two-batch roster. P0 only exposes stock, so all three CPU labels used stock settings. The comparator gave the four comparisons zero quality deltas, null CUDA costs and an inconclusive decision. [Public comparison](cli-cases/decision.json)
- I reconstructed the batches and reran FP32 reference and seeded estimates outside the public CLI. Independent tensor reductions reproduced each matrix's errors, norms and cosine, the Q/K/V and hidden group metrics, and the hidden per-block metrics. Independent stacked samples reproduced the empirical bias and sample variance. Instrumentation observed 138 draw units, 34 loss-forward calls and 18 full loss-forward calls per toy estimate. Known vectors checked zero-reference and zero-estimate null rules. [Observation checks](observations.log) · [Reproducible check](verify_observations.py)
- The stock public toy run matched `67ddf57` for row and model identity, recipe, seeds, clean loss, and matrix bias and variance. The largest absolute change in a legacy matrix cosine or norm field was below `5e-14`. The old and new code use different float64 reductions. [Base and synthetic protocol checks](protocol-check.log)
- A known five-seed fixture demonstrated equal matrix and batch weighting, Student-t intervals over seed means, and ratio-of-summed cost per seed. A mean CUDA ratio below the tolerance still yielded an inconclusive result where the interval crossed it. An upper endpoint exactly at 1.05 passed, and a trained-checkpoint interval above it failed. The fixture used fabricated CUDA times on CPU. [Reproducible check](verify_protocol.py)
- The CLI rejected a changed protocol checksum, missing or duplicate roster entries, changed manifest or result bytes, an absent receipt, a partial result with a recalculated receipt, and a required nonfinite metric with a recalculated receipt. The pure gate rejected mismatched source, model, batch, options, execution setting, seeds, CUDA timing and restored history hash. Validation checkpoint selection honored the inclusive cap, earliest tie, missing eligible row and backwards cumulative time. [Protocol check log](protocol-check.log)
- The native dry run preserved population 256, the exact archived 10M recipe and analytic costs, row offset 80 and perturbation seeds 1000 through 1004. A stub `sbatch` recorded no call, and the preview created no launch directory. The archived manifest identifies rows 0 through 7 of `train_1M.pt` and the audited seed-43 checkpoint. [Dry run](dry-run.log) · [Archive recipe cross-check](archive-plan-check.log)
- The final increment only renames locals, removes comments and clarifies a fixture. The detached checkout update was denied by the read-only Git metadata, so I used a Git archive of the exact final revision for final-tip replay. The final archive passed 37 focused quality and protocol tests. A fresh public toy run matched the prior records for batch, model, draw and call counts, deterministic metrics, bias and variance. I checked its receipt and all 30 source hashes against the corresponding Git blobs. [Final focused log](final-focused-tests.log) · [Final receipt check](final-receipt-check.log)

## Scope for P1

P0 validates the history receipt and every measured sample's restored-state hash against its locked protocol. P1 must generate and seal one history snapshot per checkpoint, use it across all adaptive evaluation cells and warm-ups, and bind it to the full reserved roster. The generic P0 parser allows the protocol to declare per-cell histories or no history. The native device, arithmetic and scheduler behavior still need the planned Insomnia verification.

## Replay

Run these commands from the detached P0 source. The evidence checks `verify_observations.py` and `verify_protocol.py` document the complete roster and expected decisions. Use fresh destinations for CLI replays.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
p0_python=/Users/patrick/Documents/school/hpml/dust/runs/todo-completion-development/venv/bin/python
"$p0_python" -m pytest -p no:cacheprovider new_implementation/test_quality_metrics.py new_implementation/test_quality_protocol.py scripts/test_gpu_diagnostics.py
"$p0_python" -m pytest -p no:cacheprovider new_implementation/test_fast.py new_implementation/test_local_horizon.py new_implementation/test_allocation.py new_implementation/test_checkpoint.py new_implementation/test_distributed_checkpoint.py new_implementation/test_gradient_check.py new_implementation/test_accounting.py scripts/test_ab_experiment.py scripts/test_ab_results.py scripts/test_campaign_matrix.py
"$p0_python" scripts/gpu_diagnostics.py quality --toy --scales 1 --seeds 0 1 2 --output /path/to/fresh/toy
```
