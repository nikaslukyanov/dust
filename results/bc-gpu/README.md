# Site resume and block-0 pass sharing on GPU: results (2026-12-14)

The protocol, arms and decision rules were fixed before any GPU result: [PROTOCOL.md](PROTOCOL.md).
Source `d0045de` on `gpu-aware-bc-v2`. All three stages ran; `decisions.txt` is
`scripts/bc_compare.py` applied to this folder.

| Rule | Decision | Evidence (paired over seeds 42, 43, 44) |
|---|---|---|
| 1. Site resume (`running-site` vs `running`) | **pass** | median step −2.88% ± 0.32 pp (SE 0.19), lower on 3/3; best validation differs by at most 0.0015 |
| 2. Pass sharing (`cprime` vs `chubs`) | **fail** | median step −11.53% ± 0.18 pp, lower on 3/3; mean best validation +0.0113 ± 0.0187, over the 0.01 limit |
| 3. Coding against the control (`cprime` vs `running`) | **negative** | no coded run reaches the stock run's validation loss, so there is no time to target |
| 4. P2 under `--fast` (`running` vs `mean`) | replicates | best validation −0.058 ± 0.014, lower on 3/3 (P2 reported −0.057 ± 0.013) |

## Stage 2: training, 61 updates, means over three seeds

| Arm | Best validation | Test at best | Median step | Against `running` |
|---|---:|---:|---:|---|
| `mean` | 6.0817 | 6.0672 | 4.028 s | +0.058 loss, same time |
| `running` (control) | 6.0235 | 6.0102 | 4.040 s | |
| `running-site` | 6.0237 | 6.0105 | 3.924 s | same loss, −2.9% time |
| `chubs` | 6.1146 | 6.0999 | 2.669 s | +0.091 ± 0.017 loss, −33.9% time |
| `cprime` | 6.1259 | 6.1108 | 2.361 s | +0.102 ± 0.022 loss, −41.6% time |

- **Site resume is kept.** It is exact (stage 1: validation loss identical at every evaluation for
  16 updates, with and without the running baseline and under coding) and saves 2.9% of the step.
  `results/fast-profile` explains why the saving is this small: it removes attention work, and
  attention is 3% of GPU time on the fast path.
- **Pass sharing removes what it was built to remove** (the embedding and scalars phases, 0.35 s of
  c-hubs' 2.67 s step) but misses its loss rule by 0.001. The three seed deltas are +0.020, +0.024 and
  −0.010, so three seeds do not resolve a difference of this size; the rule was fixed in advance and
  the decision stands as a fail.
- **Coding is negative against the running baseline.** With `running`, uncoded DUST is 0.09 better in
  loss than c-hubs, and the coded arms cannot use that baseline. A coded arm would need a baseline of
  its own before its 34–42% lower step time could count.

## Stage 1: systems, 16 updates, seed 42 (`systems-seed42/comparison.txt`)

| Check | Result |
|---|---|
| F2 exact: `site` vs `mean`, `running-site` vs `running`, `chubs-site` vs `chubs` | largest validation difference 0 over 10 evaluations, all three |
| F2 saves time | 4.027 → 3.932 s, 4.034 → 3.928 s, 2.669 → 2.614 s |
| C1 removes two phases | `shared0` reports no embedding or scalars phase; 2.669 → 2.401 s |

## Deviations from the protocol

- **Source commit.** A first systems job at `2be1a89` ran all eight arms and then stopped in the
  summary tool (`compare_runs.py` assumed every run has an embedding phase). `d0045de` fixes that tool
  and adds its test; no estimator or training code differs. Every stage was rerun from `d0045de`, and
  nothing from the first job is used here.
- **Where it ran.** The L40S queue on the course cluster was more than a day deep, so each job ran the
  same job script on one NVIDIA L40S outside that queue. The numbers in log and `nvidia-smi` file
  names are run ids, not Slurm job ids. The environment has the cluster environment's package
  versions (torch 2.10.0+cu128) and the data files have the hashes P2 recorded.
- Site resume's two arms drift apart by up to 0.0015 in best validation over 61 updates although they
  are identical for the first 16. The protocol allowed 0.01.

## Files

`seed4{2,3,4}/<arm>/{config.json,metrics.jsonl,result.json,wandb_id.txt}`, `seed4*/<arm>.log`,
`seed4*/comparison.txt`, `systems-seed42/`, `logs/`, `decisions.txt`, `commit.txt`. The training runs
are in W&B (`dyf2101-columbia-university/dust-hpml`, groups `bc-gpu-seed42` to `bc-gpu-seed44`).
