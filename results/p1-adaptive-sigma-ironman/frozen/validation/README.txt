Goal: reject internally inconsistent raw per-matrix metrics in the public quality reader without changing estimation or scientific criteria.

Base: edaeaf0. Red regression commit: ad506c8. Green fix commit: 6058ca1.
Red evidence: red.log reports 26 failed, 9 passed, 43 deselected. Every failure is the missing ValueError for corrupt or absent raw fields. archive-red.log shows the repaired-hash corruption accepted by the public summarize CLI with exit 0.

Fix: quality_protocol._read_samples validates every per_matrix row before primary-score aggregation. Existing finite-number validation rejects booleans and nonnumbers. Coordinates must be a positive integer. The reader checks relative_squared_error = squared_error / ref_norm / ref_norm, relative_error = sqrt(relative_squared_error), and mse = squared_error / coordinates. Both relative fields must be null when ref_norm is zero. Relative tolerance is 1e-12 with zero absolute tolerance, allowing float64 square-root roundoff without masking tiny-magnitude corruption.

Boundary Discipline places the check at the shared reader. Test Behavior, Not Implementation drives compare_quality and the public summarize CLI. No estimator, schema, function signature, decision threshold, or archived evidence changes.

Run from this worktree with:
PYTHONPATH=.:new_implementation:scripts /Users/patrick/Documents/school/hpml/dust/runs/todo-completion-development/venv/bin/python -B runs/metric-validation/replay.py

The replay verifies full report equality and every archive file hash before and after reading both archives. It then copies the CPU frozen archive, doubles one matrix squared_error, repairs its result receipt and paired completion hashes, removes the copied summary, and drives scripts/sigma_experiment.py summarize. The fixed reader rejects the copy with exit 1 before writing a summary.

archive-green.log: native decision fail, 90 samples, 0 discarded attempts; CPU decision inconclusive, 90 samples, 1 discarded attempt. Original native source remains 0fbdb26. Both reports and all archived files remain unchanged.

green-protocol.log: 78 passed.
green-suites.log: 209 passed in 63.28s. Combined quality, protocol, sigma control/checkpoint, experiment/campaign, and GPU diagnostic suite.

Independent correctness review is parent-arranged and pending at author handoff. No push or GPU rerun.

Warnings were Torch flex-attention compilation guidance and an unwritable pytest cache inherited from the parent root configuration. Neither failed a test.
