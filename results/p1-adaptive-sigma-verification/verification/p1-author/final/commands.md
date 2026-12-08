# Author verification

Run from the P1 checkout. The local interpreter is `runs/todo-completion-development/venv/bin/python` in the original workspace.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
```

The full public runs and 286-test regression use `87f9a8be04e7c41f82bd9b9dc1230da34937ffe3`.

```bash
python scripts/sigma_experiment.py all --toy --draft tasks/p1-protocol-draft.json --output "$P1_EVIDENCE/frozen-public"
python scripts/sigma_experiment.py summarize --output "$P1_EVIDENCE/frozen-public"
python "$P1_EVIDENCE_PARENT/verify_public_campaign.py" "$P1_EVIDENCE"
python "$P1_EVIDENCE/verify_public_frozen.py" "$P1_EVIDENCE"
python "$P1_EVIDENCE/verify_precheckpoint_retry.py" "$P1_EVIDENCE"
python -m pytest -q -p no:cacheprovider \
  new_implementation/test_sigma_control.py new_implementation/test_sigma_checkpoint.py \
  new_implementation/test_cuda_cutoff.py new_implementation/test_checkpoint.py \
  new_implementation/test_distributed_checkpoint.py new_implementation/test_fast.py \
  new_implementation/test_local_horizon.py new_implementation/test_allocation.py \
  new_implementation/test_training.py new_implementation/test_batch_size.py \
  new_implementation/test_quality_protocol.py scripts/test_gpu_diagnostics.py \
  scripts/test_sigma_experiment.py scripts/test_ab_experiment.py scripts/test_ab_results.py \
  scripts/test_campaign_matrix.py scripts/test_sigma_campaign.py
```

The first frozen invocation receives SIGINT after the first retained sample in its first held-out timing pair. The same command resumes and verifies the completed sweep on a third invocation. The campaign driver interrupts adaptive seed 42 after its first committed update. The retry driver separately interrupts after a real update and before its first checkpoint.

The staged setup fix and its 17-test boundary regression use `a5071a2618c05db7c0f33e5d3d96fcc0e5846f3e`.

```bash
python -m pytest -q -p no:cacheprovider scripts/test_sigma_campaign.py \
  scripts/test_ab_experiment.py scripts/test_campaign_matrix.py \
  -k 'sigma_campaign or verified_data or shell_quotes or legacy_default'
```
