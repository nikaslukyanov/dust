# Verify the final 10M controls

Use the audit after both controls finish for seeds 42, 43, and 44. The native verifier pins campaign `controls-10m` to source commit `43ad4c7898ee80d5a01c8423db213b027368029b`. Each case must cover 610 updates with 4,880 training sequences.

Run the verifier on a CPU host with PyTorch 2.10. Use the campaign directory containing `launch.json`, `manifest.json`, the `source/` snapshot, and all three seed directories. Use the original prepared data directory with `manifest.json`, `train_10M.pt`, `val.pt`, and `test.pt`.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B \
    results/final-controls-verification/audit.py \
    /path/to/campaign /path/to/prepared-data /path/to/audit-receipt.json
```

Place the receipt outside both input directories. Keep the verifier and `results/tuning-verification/audit.py` in their repository paths so the verifier can load the shared checkpoint checks.

The verifier checks source, tokenizer, and data hashes, all three loaded tensors, each full training permutation, the recorded L40S runtime, and case file hashes. It verifies the saved DUST model, optimizer, random generator states, and best weights. Backprop supplies best weights and case metadata. The verifier checks each loss and clock record, recomputes work and timing summaries, and selects the first minimum validation loss. It checks the recorded test loss and its test tensor identity. The loss values come from the original training run.

The receipt includes the six case reports and a new summary computed by the frozen source. The comparison uses one paired observation per seed. The verifier reads the campaign and checks its file sizes, modification times, and hashes again before it writes the receipt.

## Verify a CPU fixture

Train the full toy matrix from an extracted snapshot of the pinned commit. Use an empty campaign directory except for its `source/` directory.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B \
    /path/to/campaign/source/scripts/ab_experiment.py run \
    --toy --matrix controls-10m --output /path/to/campaign

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B \
    results/final-controls-verification/audit.py \
    /path/to/campaign /path/to/toy-receipt.json --toy
```

The toy receipt records `mode: cpu-toy` and five updates per case. The native command requires the pinned L40S manifest and original prepared data.
