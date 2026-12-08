# Reproduce independent P1 verification

Run from the clean detached `p1-integration-verify` worktree on `87f9a8be04e7c41f82bd9b9dc1230da34937ffe3`. Set `fixtures` to this evidence directory and `output` to a new absolute directory. The scripts expect a fresh output. Copy the scripts and scheduler sentinel there.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
dust_python="$PWD/../../../todo-completion-development/venv/bin/python"
fixtures="$PWD/../../p1-final-independent"
output="$PWD/../../p1-final-independent-rerun"
mkdir "$output"
cp "$fixtures"/*.py "$output/"
cp -R "$fixtures/dry-run-sentinel" "$output/"
git rev-parse HEAD
shasum -a 256 tasks/p1-protocol-draft.json

"$dust_python" "$output/run_frozen_interruption.py" "$output"
"$dust_python" "$output/verify_frozen_artifacts.py" "$PWD" "$output/frozen-verified"
"$dust_python" "$output/trace_warmup_restore.py" "$output/frozen-verified" "$output"
"$dust_python" "$output/run_frozen_negative_checks.py" "$output" receipts

"$dust_python" "$output/run_campaign_checks.py" "$output"
"$dust_python" "$output/verify_campaign_artifacts.py" "$output"
"$dust_python" "$output/run_precheckpoint_retry_check.py" "$output"
"$dust_python" "$output/check_strict_load.py" "$output"
"$dust_python" "$output/check_staged_gate.py" "$output"
"$dust_python" "$output/check_launcher_boundary.py" "$output"

PYTHONPATH=. "$dust_python" -m pytest -q -ra -p no:cacheprovider \
  --basetemp "$output/cutoff-target-fixtures" "$output/verify_resume_and_cutoff.py" \
  -k 'test_cpu_cutoff or test_cuda_elapsed or test_cuda_cutoff_rejects'

"$dust_python" -m pytest -q -p no:cacheprovider --basetemp "$output/regression-fixtures" \
  new_implementation/test_sigma_control.py new_implementation/test_sigma_checkpoint.py \
  new_implementation/test_checkpoint.py new_implementation/test_fast.py \
  new_implementation/test_local_horizon.py new_implementation/test_allocation.py \
  new_implementation/test_training.py new_implementation/test_gradient_check.py \
  new_implementation/test_suffix.py new_implementation/test_cuda_cutoff.py \
  new_implementation/test_quality_protocol.py new_implementation/test_quality_metrics.py \
  scripts/test_sigma_experiment.py scripts/test_sigma_campaign.py \
  scripts/test_gpu_diagnostics.py scripts/test_ab_experiment.py scripts/test_ab_results.py

PATH="$output/dry-run-sentinel:$PATH" P1_SBATCH_SENTINEL="$output/dry-run-sentinel/invoked-frozen" \
  "$dust_python" scripts/sigma_experiment.py all --slurm --dry-run \
  --draft tasks/p1-protocol-draft.json --data-dir "$output/staged-gate-fixture/data" \
  --calibration-checkpoint "$output/calibration placeholder.pt" \
  --evaluation-checkpoint "$output/evaluation placeholder.pt" --output "$output/diagnostic dry run"
test ! -e "$output/dry-run-sentinel/invoked-frozen"
test ! -e "$output/diagnostic dry run"
rg -n '^#SBATCH.*(gres|constraint)' scripts/{diagnostics_gpu,ab_gpu}.sbatch
```

The public CLI drivers save their exact invocation and exit code to individual logs. The two native promotion fixtures use synthetic token files. The launcher fixture replaces the evidence reader, snapshot writer, and scheduler function with local fixtures. The staged prepare fixture invokes the real CLI with no CUDA and no scheduler. The cutoff fixture injects timing and loss observations while the real CPU trainer performs updates and saves weights.
