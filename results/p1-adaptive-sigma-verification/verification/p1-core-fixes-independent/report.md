# Independent P1 core verification

All six accepted sigma and resume findings pass on `8c8ea00e06f3f96308cdf1932706c5d5f6819d52`. The cutoff selects and persists eligible weights on a healthy resume. A separate failure lets a corrupt cutoff checkpoint understate elapsed CUDA update time and select weights beyond the cap. The cutoff failure should block capped campaign promotion until it is fixed. Native CUDA and campaign integration are outside this CPU verdict. [Accepted findings](../review-findings.json) · [Commands](commands.md)

| Finding | Independent result |
| --- | --- |
| P1-R1 | Adding and removing `--antithetic` both exit with an execution mismatch. [Add](add-antithetic.log) · [Remove](remove-antithetic.log) |
| P1-R2 | Adding and removing `--fast` both exit with an execution mismatch. [Add](add-fast.log) · [Remove](remove-fast.log) |
| P1-R3 | An explicit frozen-history commit inside `preserve_estimation_state()` restores the prior committed position, block records, pending estimate, and both CPU RNGs. The exception case passes too. [Original fixtures](fixtures.log) · [Exception case](resume-and-cutoff.log) |
| P1-R4 | Controller restore rejects boolean block and EMA fields and a floating-point draw count, including substitutions numerically equal to the original values. [Old-head failures](red-fixtures.log) · [Fixed head](fixtures.log) |
| P1-R5 | Changing `nrep` to 3 or replacing the hidden draw counts rejects before a model forward or perturbation RNG use. Checked fixed and EMA policies. [Old-head failure](red-fixtures.log) · [Fixed head](resume-and-cutoff.log) |
| P1-R6 | A standalone controller accepts the substitute all-0.4 transition at step 2. The public trainer rejects it because committed history chose 0.1. Separate CLI runs reject a wrong controller position, contradictory checkpoint history, changed metrics, and a truncated metrics prefix. [Block rows](reject-controller-rows.log) · [Position](reject-controller-position.log) · [Saved history](reject-saved-history.log) · [Metrics](reject-metrics.log) · [Truncation](reject-short-metrics.log) |

All nine public CLI rejection cases preserve SHA-256 hashes of every run file. The same arguments driven through `dust.main()` preserve the model, optimizer, controller, perturbation RNG, and PyTorch RNG states from before the checkpoint restore. The instrumented run observed zero writes to the global RNG. [Independent tests](verify_resume_and_cutoff.py) · [Test results](resume-and-cutoff.log)

Uninterrupted five-step training and a step-1 checkpoint resumed with gradient probes match exactly. The comparison covers model and optimizer tensors, RNGs, controller state, committed sigma history, deterministic train and validation metrics, selected weights, and final test loss. The marked recovery run emits probe results for steps 2 through 5. An actual `e7f48477ca862394e6af654b2a082a16f5ff06f0` stock checkpoint resumes on the fixed head using explicit stock mode, with exact agreement with the uninterrupted stock control. [Uninterrupted EMA](straight.log) · [Interrupted EMA](interrupted.log) · [Resumed EMA](resumed.log) · [Old stock checkpoint](legacy-stock-interrupted.log) · [Stock resume](legacy-stock-resumed.log)

## Cutoff verification

A real CPU training run using `dust.train()` reports `cuda-unavailable` before and after resume, emits null cumulative GPU time, and writes no `best-cap.pt`. A second run injects CUDA event values and controlled validation losses while real CPU updates produce model weights. It selects every tensor from step 2 at the inclusive 0.2-second boundary, persists that selection across resume, and publishes a capped checkpoint with the reported file hash. The ordinary best checkpoint contains the different step-4 weights at 0.3 seconds. No validation is fabricated at step 3. The injected values exercise trainer bookkeeping and selection. They do not measure CUDA. [Cutoff tests](verify_resume_and_cutoff.py) · [Test results](resume-and-cutoff.log)

Changing only `extra.cutoff.ms` from 200.0 to 0.0 in a saved checkpoint leaves its step-2 metrics at 0.2 seconds. Resume accepts the conflict and reports step 3 at 0.1 seconds. It then publishes step 4 as eligible at 0.2 seconds. The four retained step measurements total 0.4 seconds. The cutoff report claims zero overrun. Compare persisted cutoff timing and selection with the committed metrics before restoration. [Reproduction code](observe_cutoff_corruption.py) · [Observed failure](cutoff-conflicting-time.log)

## Test results

- The repository CPU regression selection passed 127 tests. PyTorch emitted one warning about CPU FlexAttention using an unfused implementation. [Regression log](regressions.log)
- The 18 original independent fixtures and 18 additional independent tests passed. Five targeted cases reproduced the prior failures at `e7f4847`. [Original fixtures](fixtures.log) · [Additional tests](resume-and-cutoff.log) · [Old-head reproduction](red-fixtures.log)
- The first cutoff test compared a Python dictionary with an `OrderedDict` from `model.state_dict()` and failed before comparing tensors. The rerun normalizes the collection type and compares every saved tensor. [Fixture correction evidence](resume-and-cutoff-fixture-failure.log)

Prove It Works shaped the use of the public CLI, actual saved files, and the fresh resume attempts. Test Behavior, Not Implementation shaped the checks that compare live state and on-disk results, including directly observed validation weights. [Independent tests](verify_resume_and_cutoff.py)
