# Validation-only B pilot

The pilot completed 30 cases on NVIDIA L40S GPUs. Seeds 81 and 82 each ran 15 cases for
16 updates and 262,144 training tokens per case. Every case used the same model, prepared
1M-token training split, and validation schedule. The results are inconclusive for optimizer
or allocation choice. No adaptive case improved best validation loss on both seeds.

## Paired results

Loss change is treatment minus its matched control. Positive timing and FLOP percentages
mean the treatment used less than its control. The percentages are means of two within-seed
comparisons. The machine summary gives both seed values, sample standard deviations, and
ranges. Individual updates and layers are not independent repetitions. [Machine summary](paired-summary.json)

| Treatment | Control | Best loss Δ, seed 81 | Best loss Δ, seed 82 | Training time saved | Case elapsed saved | Needed FLOPs saved | Dense-executed FLOPs saved |
|---|---|---:|---:|---:|---:|---:|---:|
| `b128-uniform` | `b128-tilted` | −0.02619 | +0.02317 | +4.36% | +3.55% | +4.75% | +4.60% |
| `b256-uniform` | `b256-tilted` | +0.01997 | +0.01078 | +14.60% | +13.50% | +17.70% | +17.60% |
| `measure-variance` | `b128-tilted` | 0.00000 | 0.00000 | −0.64% | +0.15% | 0.00% | 0.00% |
| `measure-agreement` | `b128-tilted` | 0.00000 | 0.00000 | −0.61% | +0.19% | 0.00% | 0.00% |
| `variance-update-i1` | `b128-tilted` | −0.00298 | +0.07766 | −0.65% | +0.25% | −0.68% | −0.67% |
| `variance-update-i4` | `b128-tilted` | −0.01247 | +0.00477 | −0.66% | +0.17% | −0.39% | −0.38% |
| `variance-update-i8` | `b128-tilted` | +0.00880 | +0.03442 | −0.67% | +0.23% | −0.20% | −0.19% |
| `variance-gradient-i1` | `b128-tilted` | +0.03295 | +0.04361 | −0.20% | −0.37% | +0.50% | +0.49% |
| `variance-gradient-i4` | `b128-tilted` | +0.00594 | +0.01651 | −0.24% | +0.50% | +0.44% | +0.43% |
| `variance-gradient-i8` | `b128-tilted` | +0.00237 | +0.00615 | −0.44% | +0.34% | +0.20% | +0.19% |
| `agreement-update-i1` | `b128-tilted` | +0.00240 | +0.09252 | +5.86% | +5.03% | +7.75% | +7.52% |
| `agreement-update-i4` | `b128-tilted` | −0.00250 | +0.04305 | +3.09% | +2.91% | +4.47% | +4.34% |
| `agreement-update-i8` | `b128-tilted` | +0.00878 | +0.04264 | +1.55% | +0.88% | +2.52% | +2.44% |

B128 paid 128 direct draws and 1,488 total draws per update. B256 paid 256 and 1,616.
Both paid 1,024 head draws, 328 local attention draws, and eight two-sided residual-scalar
draws. The two B256 profiles also matched direct draws by group. Suffix replay work still
depended on which layer received the draws. The variance allocator could move 96 draws across
writers, hidden layers, and embeddings. Agreement could also move the 32 hub draws. Decisions
take effect on the next update. A step-16 decision is saved in the next recipe. Training draw
and FLOP totals end at update 16.

Both measurement-only cases exactly matched their fixed control's recorded training and
validation losses. Their post-warmup host medians were 0.74% to 0.94% higher across the four
pairs, with 4.10 ms to 4.75 ms of allocator time per case.

Training time sums all 16 host update timers and includes allocator work. Full-case elapsed time
includes validation and checkpointing. Host and CUDA-event percentiles use updates 4 through 16.
The largest timed phase in the tilted controls was writer and hidden suffix replay. The pilot
used one run per case per seed at learning rate 0.25 and momentum 0.95. Its timers and modeled
matmul FLOPs leave the hardware limiter unresolved. [FLOP conventions](../gpu-calibration/README.md)

## Source and checkpoint evidence

- Setup job `14168031` and seed jobs `14168032` and `14168033` completed with exit `0:0`.
  The seed jobs took 24m 50s and 24m 33s on separate nodes. The raw startup NVIDIA-SMI
  reports and runtime records are in each seed directory. Both runs used PyTorch 2.10.0,
  CUDA 12.8, and BF16 autocast. [Original evidence](evidence.tar.gz)
- The frozen source commit is `b2b9e7c05bb39078437b24baa47f80c36fcfc6d6`. The source tar
  matches all 284 original file hashes, including the 19 files in the manifest and the
  tokenizer. The manifest also binds the prepared data and each seed's training permutation.
  [Source tar](source.tar.gz)
- CPU audit job `14175311` completed with exit `0:0`. It checked all 30 full states and
  validation-selected weight files, including tensor and momentum layouts, loaded data
  fingerprints, allocator state, and completion checksums. It checked the stored CUDA RNG
  bytes and round-tripped the CPU RNG. CUDA RNG replay and validation reevaluation would
  require separate execution. The archive retains the receipts instead of checkpoint weights.
  [Native audit in the original evidence](evidence.tar.gz)
- The first CPU audit job `14175218` stopped on an incorrect record-reader import with
  exit `1:0`. The corrected script passed a CPU smoke check before the successful retry.
  Both scheduler records, the original error, the smoke output, and the corrected script
  are archived. [Original evidence](evidence.tar.gz)

## Reproduce the summaries

Use Python 3.11 or newer for byte-for-byte sample standard deviations. The standalone
verifier uses the standard library and reads the archive without modifying it.

```bash
cd results/b-pilot
python3 -O verify_archive.py | cmp - paired-summary.json
python3 -O verify_archive.py --official-summary | shasum -a 256
python3 -B test_verify_archive.py
```

The second command prints
`b69107fd84860df970d308b3929245fb7d6259e54fc8063492e51a492cd34625`.
The verifier matches every field of the archived official summary. It checks all 480 updates,
300 validation records, all 30 compact and native checkpoint receipts, and the 13 pairs. To
inspect the original official summary, run `tar -xOzf evidence.tar.gz summary.json`. To inspect
the original checkpoint receipts, substitute `checkpoints.json` for `summary.json`.
