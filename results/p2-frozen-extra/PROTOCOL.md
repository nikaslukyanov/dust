# P2 frozen checks: 10M checkpoint and held-out batches (written before any result)

Question: do the population-256 gains of `running` and `clean` over stock `mean` hold at the 10M backprop
checkpoint and on batches the models did not train on?

- Source: frozen archive of eaa7954, unchanged estimator and diagnostic.
- Checkpoints: `init` (seed 42), `fixed` (runs/midpoint-seed42/track2/fixed/best.pt, 1M DUST), and `10m`
  (seed-43 10M backprop best.pt, SHA-256 feef79e687079a00a8c78694523bc0ef8c0b136b3fe49c332fc8f449f12a5f63).
- Batches: `train` (rows 0-7 of train_1M.pt, the earlier batch) and `val0`, `val8`, `val16` (rows 0-7, 8-15
  and 16-23 of val.pt). Validation rows were used to select checkpoints but never for updates.
- Arms: mean, running, clean. Perturbation seeds 0-4, paired. One warmup, FP32 reference at chunk 1.
- Runs: `10m` on `train` at populations 256, 1024, 4096. All three checkpoints on each val batch at 256, 1024.
- Primary metric: writers and hidden cosine to the FP32 backprop reference at population 256, paired
  treatment minus `mean`. The gain holds if the seed-mean difference is positive for both groups in every
  checkpoint and batch. Results at 1024 and 4096 are descriptive.

## Deviation (2026-12-15)

The first submission (jobs 14395863-66) failed before any estimate: the source snapshot lacked
requirements.txt, which the diagnostic records. It was copied from eaa7954 unchanged and the same four jobs
were resubmitted. The failed logs are in failed-20261214/.
