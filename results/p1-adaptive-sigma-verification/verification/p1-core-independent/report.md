# Independent verification of the P1 estimator and checkpoint

Hold native promotion of `e7f48477ca862394e6af654b2a082a16f5ff06f0`. The CPU estimator checks and same-configuration recovery passed. Public training resumed across execution changes and accepted a controller state that disagreed with the committed training history. Reviewed against `3408e88`.

## Findings

1. **High. Resume permits changes to execution.** A step-1 antithetic EMA run resumed with antithetic disabled. A plain EMA run resumed with `--fast` enabled. The fast continuation saved 31 weight tensors that differed from a two-step plain control, while the saved config still said fast was disabled. The single-rank fingerprint omits fast and checks antithetic only when the requested run enables it. It checks the fingerprint after invoking checkpoint restoration. [Fingerprint](../worktrees/p1-core-verify/dust.py#L1104) · [Validation order](../worktrees/p1-core-verify/dust.py#L1202) · [Antithetic resume](antithetic-mismatch.log) · [Fast resume](fast-mismatch.log) · [Weight comparison](mismatch-evidence.log)
2. **High. Resume accepts controller state that contradicts the committed history.** I replaced only the step-2 controller block rows with a different, internally valid bounded transition. The CLI accepted the checkpoint. The existing step-2 log chose 0.1 for every block, and the resumed step 3 used 0.4 for every block. The saved latest controller record can be checked against the already committed checkpoint history and metrics before restoring state. [Controller validation](../worktrees/p1-core-verify/new_implementation/sigma_control.py#L105) · [Public recovery](corrupt-controller.log) · [Scale comparison](mismatch-evidence.log)
3. **Medium. The preservation context leaks an explicit frozen-history commit.** Running `estimate()` and `commit_sigma()` inside `preserve_estimation_state()` restored the RNGs, then left committed position 2 in place of position 1. The current gradient probe uses estimates without committing and passed both committed and pending state preservation. The shared context should also preserve committed position and records when wrapping committed frozen-history work. [Preservation context](../worktrees/p1-core-verify/dust.py#L296) · [Fixture result](fixtures.log)
4. **Medium. An incompatible chunk size yields false draw counts after direct recipe replacement.** With hidden counts unchanged and `nrep` replaced by 3, the estimate accepted counts of four, four, two, and two. The recorded forwards executed three, three, zero, and zero hidden draws. Valid-observation denominators were inflated accordingly. The training entry point already rejects schedules and allocation with enabled sigma. [Recipe validation](../worktrees/p1-core-verify/dust.py#L761) · [Observed counts](mismatch-evidence.log)
5. **Low. Checkpoint field type validation is incomplete.** The loader accepted and canonicalized a boolean block identifier, a floating-point draw count, and a boolean EMA when each compared equal to the correct numeric value. Invalid numeric counts, scales and nonfinite EMA did fail before mutation in the independent checks. [State comparison](../worktrees/p1-core-verify/new_implementation/sigma_control.py#L130) · [Fixture result](fixtures.log)

## Passing behavior

- Real masked toy estimates matched bit-for-bit for stock, explicit stock, fixed 0.2, and the controller's initial 0.2, including weights after SGD, forward calls, ordered noise tensors, and perturbation RNG. The same checks covered cached suffix, full replay, and antithetic estimates. A mixed fixed scale changed only hidden gradients. Independently counted raw zero and valid token rewards agreed with controller records. [Independent checks](verify_core.py#L84)
- Hand-computed errors and actual jitter agreed across two reward chunks for independent and antithetic estimates. The fixture expected seven zeros in twelve valid observations, an aggregate across both chunks and both batch rows. Directly observed hidden-forward jitter stayed at 0.2 for the estimate that requested 0.4, then matched the separately configured fixed 0.4 estimator after commit. [Hand fixture](verify_core.py#L130) · [Causality fixture](verify_core.py#L364)
- Independent tests covered both bounds, the update interval, threshold equality, missing observations, nonfinite valid rewards, gradient failure, and optimizer failure. A synthetic optimizer exception before any weight write left model and committed controller state unchanged and cleared pending state. Checkpointing a pending estimate preserved the existing file. Stock could restore a payload with the legacy field layout. Both directions of enabled and stock incompatibility, fixed versus adaptive, and changed EMA configuration rejected before mutating weights, optimizer, or RNG. [Lifecycle checks](verify_core.py#L162) · [Checkpoint checks](verify_core.py#L230)
- The five-step public CLI run matched the run interrupted at step 1 and resumed with gradient probes. Model, optimizer, both RNG states, controller state, committed sigma sequence, deterministic training and validation metrics, selected checkpoint tensors, and final test result were identical. Timing and probe-only fields were excluded. [Uninterrupted CLI](straight.log) · [Interrupted CLI](interrupted.log) · [Resumed CLI](resumed.log) · [Equality check](verify_core.py#L347)
- The repository regression selection passed 117 tests. PyTorch emitted one warning about its unfused CPU FlexAttention path. The independent suite recorded 13 passes and five failures that reproduce findings 3 through 5. The public CLI logs separately reproduce findings 1 and 2. [Repository regression log](regressions.log) · [Independent fixture log](fixtures.log)

## Commands

Run from `runs/p0-p1-development/worktrees/p1-core-verify`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
dust_python=../../../todo-completion-development/venv/bin/python
evidence=../../p1-core-independent
"$dust_python" -m pytest -q -p no:cacheprovider \
  new_implementation/test_sigma_control.py new_implementation/test_sigma_checkpoint.py \
  new_implementation/test_checkpoint.py new_implementation/test_fast.py \
  new_implementation/test_local_horizon.py new_implementation/test_allocation.py \
  new_implementation/test_training.py new_implementation/test_gradient_check.py \
  new_implementation/test_suffix.py
PYTHONPATH=. "$dust_python" -m pytest -q -p no:cacheprovider --tb=short \
  --basetemp "$evidence/fixtures" "$evidence/verify_core.py"
```

The CLI run used `dust.py --toy --device cpu --checkpoint-interval 1` and the sigma configuration below. The straight run used `--steps 5`. The interrupted run used `--steps 1`, followed by `--steps 5 --probe-interval 1 --resume`. The second run in each execution-identity reproduction used `--steps 2 --resume`. The command outputs and final checkpoints are in this evidence directory.

```json
{"kind":"ema","decay":0.5,"low":0.25,"high":0.75,"update_interval":2,"minimum_valid_observations":1}
```

Verified the normal model and estimator paths under Prove It Works. Applied Test Behavior, Not Implementation by comparing observed forwards, saved weights and state, and hand-calculated rewards. This slice used CPU only and predates diagnostic and campaign integration.
