# P4, a learned prior for the reward baseline: results (2026-12-14)

The protocol, split, arms and stop rules were fixed before any GPU result: [PROTOCOL.md](PROTOCOL.md).
Source `9b70dcd` on `p4-learned-baseline`. Every stage ran. **The learned prior is a negative result
by the training rule:** it lowers validation loss on every seed, by less than the 0.01 the protocol
required.

| Stage | Decision | Evidence |
|---|---|---|
| 0. Headroom (`frozen/stage0.txt`) | proceed | an ideal per-token baseline has 0.868× (writers) and 0.882× (hidden) the variance of the better existing rule; the gate needed ≤ 0.90 in one of them |
| 2. Held-out estimate quality (`frozen/heldout.txt`) | `const` pass, `token` pass | relative error against `clean`: −0.94% and −1.19%; against `running`: −4.88% and −5.13%; estimate time 1.004× |
| 3. Training (`training.txt`) | `clean`, `const`, `token` all **negative** | no arm lowers validation loss within the control's time by 0.01 |

## Stage 3: training, 61 updates, decision seeds 43–46

| Arm | Best validation | Test at best | Best validation − `running` (paired) | Lower on |
|---|---:|---:|---:|---|
| `running` (control) | 6.0239 | 6.0111 | | |
| `clean` | 6.0189 | 6.0058 | −0.0050 ± 0.0015 | 4/4 |
| `const` (prior with no token features) | 6.0170 | 6.0043 | −0.0069 ± 0.0015 | 4/4 |
| `token` (prior with token features) | 6.0154 | 6.0025 | −0.0084 ± 0.0012 | 4/4 |

- **The gain is consistent and small.** The token prior beats the control on every decision seed by
  about seven standard errors, and beats `clean` by 0.0034 ± 0.0007 (4/4). The largest of these is
  still under the 0.01 the protocol set as worth a new moving part.
- **Most of what there is to gain needs no learning.** The constant prior gets 0.0019 of the 0.0034
  over `clean`; the token features add 0.0015.
- **This is the size the plan predicted.** The headroom analysis put the ceiling of a perfect baseline
  at 12–18% of estimate variance, worth about 0.02 in loss. The priors recover about 1% of estimate
  error against `clean` (stage 2), and the dominant noise is the term no baseline removes.
- **`clean` beats `running` here** (−0.0050, 4/4). The frozen stages agree: `clean` has the lower
  variance in every group at stage 0, and about 4% lower relative error on the held-out split. P2
  chose `running` as the team's control; this deserves a paired check at P2's seeds before the
  control changes.
- Controller cost: the tape took 185 GPU-seconds once, each fit 0.1 s, and the prior adds 0.4% to the
  estimate time. Cost is not what makes this negative.

## The decision metric was noisier than planned

The rule uses validation loss within the control's training time. In every job the first arm took
about 9.5 s longer than the others (257–259 s against 248–250 s): the fast path compiles in the first
arm, and later arms reuse the cache. An arm that ran first therefore loses its last evaluation under
the cap, and a control that ran first gives its job a looser cap. Arm order rotates, so each arm is
first on exactly one decision seed, which makes this noise and not bias, but it is the whole spread of
the capped metric:

| Arm − `running` | Capped validation (the rule) | Best validation |
|---|---:|---:|
| `clean` | +0.0035 ± 0.0174 | −0.0050 ± 0.0015 |
| `const` | +0.0066 ± 0.0150 | −0.0069 ± 0.0015 |
| `token` | +0.0053 ± 0.0144 | −0.0084 ± 0.0012 |

Both columns are above −0.01, so the decision is the same either way. A later protocol should discard
a warm-up run per job, or cap on update count.

## Deviations from the protocol

- **Where it ran.** The L40S queue on the course cluster was more than a day deep, so each job ran the
  same job script on one NVIDIA L40S outside that queue. Numbers in log and `nvidia-smi` file names
  are run ids, not Slurm job ids. Package versions match the cluster environment (torch 2.10.0+cu128)
  and the data files have the hashes P2 recorded.
- The frozen job ran before W&B was configured; its summary was logged afterwards from the same files
  with `scripts/p4_log_frozen.py`.
- Two training jobs wrote the same job-level log name, so `logs/` has four training logs for five
  seeds. Every arm's own log is in its seed folder.

## Files

`frozen/` (stage 0 and stage 2 scores and reports, the two fitted priors and their hashes, the fit
reports, the tape and checkpoint logs), `seed4{2..6}/<arm>/{config.json,metrics.jsonl,result.json,
wandb_id.txt}` with each arm's log and the seed's `comparison.txt`, `training.txt`, `training.json`,
`logs/`, `commit.txt`. In W&B (`dyf2101-columbia-university/dust-hpml`): groups `p4-seed42` to
`p4-seed46` and the run `p4-frozen/9b70dcd`.
