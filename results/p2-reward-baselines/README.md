# P2: direct-draw reward baselines

This experiment compares four ways to treat direct-draw rewards in the DUST gradient estimator,
using frozen-model `gpu_diagnostics quality` runs on one L40S. The source was commit `752d032`.
The four arms:

- `mean` is the stock behavior: chunk-mean centering.
- `clean` subtracts no baseline.
- `running` subtracts the per-token mean of earlier chunks in the same call.
- `antithetic` keeps the stock baseline but uses antithetic perturbation pairs.

Each arm ran at two checkpoints. `init` is the seed-42 initialization. `fixed` is
`runs/midpoint-seed42/track2/fixed/best.pt`. Every run used populations 256, 1024 and 4096 and
perturbation seeds 0–4, with an FP32 backprop reference at reference chunk 1 and warmup 1.

All 8 Slurm jobs (14355409–14355419) completed with exit `0:0` in about 18 minutes each. All 24
populations report `status: complete`. The full table is [`p2_compare.txt`](p2_compare.txt), and
the machine-readable version is [`p2_compare.json`](p2_compare.json). Each arm directory keeps its
launch plan, Slurm submission, environment, `nvidia-smi` output and raw `diagnostics/result.json`.

## Results

The `mean`, `clean` and `running` arms share perturbation seeds, so their differences from `mean`
are paired per seed. `antithetic` draws its noise differently and is compared by seed means only.
The variance figures are summed per-coordinate estimator variance relative to the `mean` arm.

Writer-group cosine to the backprop reference, with variance relative to `mean` in parentheses:

| checkpoint | population | mean | clean | running | antithetic |
|---|---|---|---|---|---|
| init  | 256  | 0.186 | 0.251 (0.51) | 0.241 (0.56) | 0.190 (1.00) |
| init  | 1024 | 0.427 | 0.446 (0.89) | 0.444 (0.90) | 0.340 (1.72) |
| init  | 4096 | 0.640 | 0.656 (0.89) | 0.654 (0.91) | 0.564 (1.73) |
| fixed | 256  | 0.257 | 0.326 (0.61) | 0.321 (0.63) | 0.270 (0.89) |
| fixed | 1024 | 0.579 | 0.567 (1.06) | 0.573 (1.02) | 0.492 (1.55) |
| fixed | 4096 | 0.800 | 0.793 (1.06) | 0.809 (0.93) | 0.738 (1.56) |

- **Population 256:** `clean` and `running` cut estimator variance by 37–49% in the large groups
  (writers, hidden, embedding) at both checkpoints. Writer cosine rose by 0.055–0.069 on every
  one of the 5 paired seeds.
- **Initial checkpoint at 1024 and 4096:** both arms still help, with variance ×0.89–0.93 and
  cosine +0.01–0.02 on 5/5 seeds in most groups.
- **Trained checkpoint at 1024 and 4096:** `clean` is slightly worse in writers and hidden
  (variance ×1.03–1.06, 0/5 seeds improved). `running` is neutral at 1024 (writers −0.006, variance ×1.02) and better at
  4096, with variance ×0.90–0.94 and 5/5 seeds improved in every direct-draw group except gate (4/5).
- **Antithetic:** little or no gain at 256, and clearly worse at 1024 and 4096, with variance ×1.55–1.89 and
  writer cosine 0.06–0.09 lower.
- **Head group:** the cosine is identical across arms, so the reward baseline does not affect it.
- **Cost:** host time per estimate is unchanged within 1% (about 8 s, 34 s and 133 s at 256,
  1024 and 4096).

**Takeaway:** `running` is the safest default. It roughly matches `clean` where baseline removal
helps most (small populations), and on the trained checkpoint it is the only arm that is never more
than 0.006 writer cosine behind `mean` and that improves at population 4096. `antithetic` should not be used at these population sizes.
These are single-batch, frozen-model diagnostics. They measure estimator quality, not training
outcomes. Training results at population 256 are in [p2-training](../p2-training/README.md).

## Reproduce

```bash
python scripts/launch_diagnostics.py quality --output runs/p2-reward-baselines/<ckpt>-<arm> \
  --seed 42 [--checkpoint runs/midpoint-seed42/track2/fixed/best.pt] \
  --populations 256 1024 4096 --seeds 0 1 2 3 4 --reference-chunk 1 --warmup 1 \
  [--reward-baseline clean|running | --antithetic]
python scripts/p2_compare.py runs/p2-reward-baselines --json p2_compare.json
```

## First attempt

The first submission on Dec 7 (jobs 14304911–14304918, at commit `551ef0e`) failed within one
second with `module: command not found` ([log](first-attempt-failure.log)). Those jobs were
submitted from a non-login SSH shell, so the jobs did not inherit the Lmod `module` function.
Commit `752d032` fixed this by making every sbatch script source `/etc/profile.d/modules.sh` when
`module` is undefined. The resubmitted arguments matched the originals exactly.
