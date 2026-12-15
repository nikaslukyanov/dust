# P2 frozen checks: 10M checkpoint and held-out batches

Result of the protocol in `PROTOCOL.md`, written before any estimate. **The rule passed.** At population 256,
both `running` and `clean` beat stock `mean` on writer and hidden cosine at every checkpoint and batch:
40 of 40 checks, each on 5 of 5 paired seeds.

## How it was run

- Code: branch `p2-frozen-verify` (commit `10c6758` = `eaa7954` plus the runner `scripts/p2_frozen_verify.sh`;
  estimator and diagnostic unchanged).
- Hardware: 4× NVIDIA L40S outside the course cluster, torch 2.10.0+cu128 (`env.txt`, `nvidia-smi.txt`).
- Checkpoints, downloaded from the GitHub releases and hash-checked (recorded in each `manifest.json`):
  `10m` = backprop seed 43 at 10M (`feef79e6…`), `fixed` = 1M DUST seed 42 (`18fe7bb4…`), `init` = seed 42 at
  initialization.
- All 30 arm folders complete. Summary: `p2_compare.txt` / `p2_compare.json` from
  `python scripts/p2_compare.py results/p2-frozen-extra`.

## Primary metric: paired cosine gain over `mean` at population 256

Seed-mean difference, 5 seeds; every entry was positive on 5 of 5 seeds.

| Checkpoint | Batch | `running` writers | `running` hidden | `clean` writers | `clean` hidden |
|---|---|---:|---:|---:|---:|
| init | val0 | +0.067 | +0.049 | +0.077 | +0.057 |
| init | val8 | +0.066 | +0.045 | +0.078 | +0.052 |
| init | val16 | +0.057 | +0.040 | +0.069 | +0.047 |
| fixed (1M) | val0 | +0.083 | +0.062 | +0.090 | +0.067 |
| fixed (1M) | val8 | +0.070 | +0.052 | +0.077 | +0.056 |
| fixed (1M) | val16 | +0.065 | +0.042 | +0.072 | +0.047 |
| 10m | train | +0.030 | +0.023 | +0.028 | +0.021 |
| 10m | val0 | +0.054 | +0.045 | +0.051 | +0.041 |
| 10m | val8 | +0.034 | +0.030 | +0.031 | +0.026 |
| 10m | val16 | +0.029 | +0.025 | +0.026 | +0.022 |

Estimator variance relative to `mean` at 256: `running` 0.55–0.56 (init), 0.61–0.63 (fixed), 0.66–0.67 (10m);
`clean` 0.50–0.51, 0.58–0.60, 0.68–0.70.

## Descriptive: larger populations

- **init, 1,024:** both arms still better (+0.014 to +0.020, 5/5).
- **fixed, 1,024:** `running` writers −0.003 and hidden +0.003; `clean` −0.004 to −0.009. Same pattern as the
  earlier P2 run on the training batch.
- **10m, 1,024:** both arms worse on every batch, 0/5 seeds. `running` −0.010 to −0.016 (variance 1.08–1.10×),
  `clean` −0.022 to −0.033 (1.20–1.21×).
- **10m, 4,096 (train batch):** `running` +0.010 (5/5, variance 0.95×), `clean` −0.034 to −0.036 (1.21×).

So the gain is a small-population effect. On the trained 10M model at 1,024 draws `running` costs a little and
`clean` costs more; `running` stays the safer choice when the population grows.

## Cross-check on the course cluster

The same four jobs also ran on Insomnia (jobs 14430343–46, source `eaa7954`, one L40S each, driver 550.54).
Three finished; `init` stopped after 4 of 9 arms with `OSError: [Errno 122] Disk quota exceeded`. On the 26
overlapping arms, 159 cosines differ from the run above by at most 8e-10, with no change of sign in any paired
difference. Logs and the summary are in `insomnia-crosscheck/`; large result files were not copied.

The first cluster submission failed before any estimate (missing `requirements.txt`); see the deviation note in
`PROTOCOL.md`.
