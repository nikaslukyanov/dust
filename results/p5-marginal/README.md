# Priority 5: the marginal value of a draw, by group (2026-12-10)

Slurm jobs 14354921 (state 0, `ins060`, 29 min) and 14354922 (state 30, `ins039`, 32 min), one L40S
each, `scripts/p5_marginal.sbatch` at `70f648f`. `new_implementation/marginal_allocation.py`:
1M recipe, population 256, batch 8, seed 42, `--fast`, bf16, 32 paired noise seeds per arm.

**Question.** Method B allocated draws by gradient noise and lost. Does a different signal, the
**drop in loss after one update** when one group gets more draws, rank the groups clearly enough to
build a better allocation?

**Protocol.**
- Start from one model and optimizer state: initialization (state 0) or after 30 stock DUST updates
  (state 30, with momentum).
- For each of six groups, scale only that group's draws by ×0.5 and ×1.5 (whole chunks).
- Take one SGD step, then measure the loss on 32 validation rows (rows 32–63 are reserved).
- With per-group noise streams (`DUST.noise_streams`), every other group sees identical noise, so
  each paired difference reflects the count change alone.
- Each arm also records its gradient error against FP32 backprop on the probe batch.

"Drop" is dev loss at ×0.5 minus dev loss at ×1.5, the mean over 32 seeds ± SE. Positive means more
draws helped.

| Group | Extra work (×0.5→×1.5) | State 0 drop (z) | State 30 drop (z) | Gradient error, own group |
| --- | ---: | ---: | ---: | --- |
| writers, blocks 0–3 | 95 TFLOP, +1.25 s | −0.1e-5 (−0.2) | −4.3e-5 (−0.5) | falls, z ≈ 370–390 |
| writers, blocks 4–7 | 6.5 TFLOP, +0.09 s | +0.2e-5 (+0.5) | −2.4e-5 (−0.7) | falls, z ≈ 270–350 |
| hidden, blocks 0–3 | 95 TFLOP, +1.31 s | −0.0e-5 (−0.2) | −0.3e-5 (−0.2) | falls, z ≈ 720–750 |
| hidden, blocks 4–7 | 6.5 TFLOP, +0.10 s | −0.0e-5 (−0.1) | +0.3e-5 (+0.2) | falls, z ≈ 380–420 |
| attention outputs (hubs) | 21 TFLOP, +0.26 s | −0.2e-5 (−1.1) | +2.5e-5 (+1.4) | q/k/v error falls, z ≈ 190–380 |
| token embedding | 11 TFLOP, +0.14 s | **+0.5e-5 (+2.1)** | **+2.9e-5 (+2.6)** | falls, z ≈ 310–430 |

Base dev loss: 8.1421 at state 0, 6.5174 at state 30. Across seeds the base dev loss varies by
0.006 and 0.002; the paired differences are about 100× smaller.

## Result: negative

- **More draws make every group's gradient much more accurate** (z of 190–750 on every group), as
  expected.
- **That barely changes the loss after an update.** Tripling a group's draws (×0.5 → ×1.5) moves
  the next dev loss by at most 3e-5. Only the token embedding passes z ≈ 2, and with 12 comparisons
  that is borderline. Over the 61 updates of a 1M run this would add up to about 0.002, well under
  the 3-seed SD of a training run (about 0.014).
- **No group ranking is clear enough for a reallocation.** The P5 decision gate (clear separation
  between groups) is not met. The only candidate, moving draws to the token embedding, is the
  direction the old variance allocator took, and it lost by +0.093 test over 3 seeds.
- **This explains why allocation keeps failing at this scale.** It agrees with the flat draw-count
  curve (halving writer/hidden draws cost +0.013 test) and with the batch-size result: at 1M tokens
  and population 256, what limits DUST is the number of updates, not the accuracy of each update.

## Limits

- One-step probes. A group whose value only shows over many updates (for example through momentum)
  would be missed. A multi-step probe would cost about 10× more per arm.
- One seed (42), one batch per state, 1M recipe at population 256, batch 8.
- The gradient-error column is the squared error summed over each group's parameters. It is not
  comparable across groups with different parameter counts and learning rates.

Files: `state{0,30}/probe/{manifest,result}.json` (every arm × seed record, with per-group gradient
error), `state{0,30}/probe.log`, the Slurm logs, `commit.txt`, `gpu.txt`, `nvidia-smi.txt`.
Also in W&B (`dyf2101-columbia-university/dust-hpml`, group `p5-marginal`).
