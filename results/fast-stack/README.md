# The fast-path changes together: results (2026-12-14)

The protocol, arms and decision rules were fixed before any result: [PROTOCOL.md](PROTOCOL.md).
Source `4cebad6` on `gpu-aware-bc-v2`; five seeds (42–46), five arms per seed, one NVIDIA L40S per
seed. `decisions.txt` is `scripts/fast_stack_compare.py` applied to this folder.

| Rule | Decision | Evidence (paired over five seeds) |
|---|---|---|
| 1. Head phase (`head` vs `relu2`) | **pass** | step −6.00% ± 0.20 pp (SE 0.09), lower on 5/5; best validation +0.0005 ± 0.0011, largest seed difference 0.0020 |
| 2. Combined (`stack` vs `base`) | **pass** | step −24.11% ± 0.75 pp (SE 0.33), lower on 5/5; best validation +0.0003 ± 0.0008, largest seed difference 0.0011 |
| 3. The savings add up | **yes** | combined saving 24.1%; the three savings measured alone predicted 24.0%; the rule needed 22% |

The three changes make the team's fast path **1.32× faster at the same loss**, and the whole chain from
the public code's update is now **3.02× faster** with 0.056 lower validation loss (the loss gain is
P2's running baseline, not these changes).

## Means over the five seeds

| Arm | Best validation | Test at best | Median step | Training time | GPU utilisation | GPU power | Energy, 61 updates | FLOP utilisation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `upstream` (public code's update) | 6.0770 | 6.0631 | 9.170 s | 559.2 s | 98.6% | 322 W | 49.99 Wh | 12.8% |
| `base` (team's fast path) | 6.0211 | 6.0076 | 4.005 s | 245.4 s | 95.3% | 313 W | 21.33 Wh | 24.6% |
| `relu2` | 6.0206 | 6.0072 | 3.360 s | 206.0 s | 94.8% | 315 W | 18.03 Wh | 29.3% |
| `head` | 6.0212 | 6.0080 | 3.158 s | 194.0 s | 93.9% | 315 W | 16.97 Wh | 31.2% |
| `stack` (+ site resume) | 6.0214 | 6.0081 | 3.038 s | 186.7 s | 93.6% | 315 W | 16.32 Wh | 30.2% |

FLOP utilisation is the model's executed FLOPs per update over the median step, against the L40S's
362 TFLOP/s bf16 peak. Site resume lowers it because it removes FLOPs (attention) that were cheap to
execute. Peak memory is 6.63 GiB in every arm.

## Each change in sequence

| Step | Median step | Best validation | Energy |
|---|---:|---:|---:|
| `base` → `relu2` | −16.09% ± 0.61 pp, 5/5 | −0.0004 ± 0.0009 | −15.4% |
| `relu2` → `head` | −6.00% ± 0.20 pp, 5/5 | +0.0005 ± 0.0011 | −5.9% |
| `head` → `stack` | −3.79% ± 0.35 pp, 5/5 | +0.0002 ± 0.0003 | −3.9% |
| `base` → `stack` | −24.11% ± 0.75 pp, 5/5 | +0.0003 ± 0.0008 | −23.5% |
| `upstream` → `base` | −56.33% ± 0.05 pp, 5/5 | −0.0559 ± 0.0095 | −57.3% |
| `upstream` → `stack` | −66.86% ± 0.30 pp, 5/5 | −0.0556 ± 0.0095 | −67.4% |

- **Every loss difference among the four fast arms is inside run-to-run drift.** Two runs of the same
  source differ by up to 0.0026 (`results/fast-relu2`); the largest difference here is 0.0020.
- **Each saving reproduces what was measured alone:** 16.1% (16.6% and 16.1% before), 6.0% (6.1%), and
  3.8% for site resume (2.9% on the old fast path; the same absolute saving is a larger share of a
  shorter step).
- **Seconds to target fall with the step:** −23.9% for `stack` against `base`, reached on every seed.
  `upstream` never reaches the target, because its estimator is the one P2 improved.
- **The gradient probe agrees.** Mean cosine to backprop is 0.259–0.261 in all four fast arms, and the
  head group's cosine moves by 0.0000 ± 0.0008 when the head phase is compiled.
- **Site resume is exact where the runs stay deterministic:** `stack` and `head` have the same best
  validation loss to the last digit on seeds 42 and 43, and differ by at most 0.0006 on the others.

## Where the time went (median seconds per phase, mean over seeds)

| Arm | direct | hubs | local | head | scalars | embedding | clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `upstream` | 6.763 | 0.781 | 0.559 | 0.273 | 0.459 | 0.300 | 0.031 |
| `base` | 2.737 | 0.265 | 0.356 | 0.276 | 0.210 | 0.142 | 0.016 |
| `relu2` | 2.219 | 0.214 | 0.354 | 0.278 | 0.162 | 0.112 | 0.015 |
| `head` | 2.219 | 0.214 | 0.356 | 0.075 | 0.162 | 0.113 | 0.015 |
| `stack` | 2.111 | 0.202 | 0.356 | 0.076 | 0.163 | 0.112 | 0.015 |

Each change moves only the phases it should: relu² every phase that runs the MLP, the head change the
head phase, site resume the direct and hubs phases. The local phase (0.356 s) has not moved since the
fast path was built and is now the second largest; it is the next target named in
`results/fast-profile`.

## GPU utilisation and energy

- Utilisation falls from 98.6% to 93.6% along the chain while power stays near 315 W. Each change
  removed GPU work without removing host work, so the host's share of the step grows; the remaining
  phases with many short kernels (scalars, local) are where that shows.
- Energy for the 61 updates falls with time, from 50.0 Wh to 16.3 Wh, because power barely changes.
- Utilisation and power are `nvidia-smi` samples once a second (236–730 per arm), not hardware
  counters; `nvidia-smi`'s utilisation is the share of time any kernel was running.

## Deviations from the protocol

- **Where it ran.** As in `results/bc-gpu`: the course cluster's L40S queue was more than a day deep,
  so each job ran the same job script on one NVIDIA L40S outside that queue. Numbers in log names are
  run ids. `seed4*/environment.txt` lists the installed packages (the cluster environment's versions,
  torch 2.10.0+cu128); Python is 3.11.12 where the cluster has 3.11.5. `cpu.txt` reports 24 cores of
  an unnamed model.
- None in arms, measures or rules.

## Limits

- One model, one recipe (population 256), one horizon (1M tokens), one GPU model.
- The fast path is not run-to-run deterministic over a full run, so "loss unchanged" means within a
  drift of about 0.003, not bit-identical.
- `upstream` is the public code's configuration run from this repository.

## Files

`seed4{2..6}/<arm>/{config.json,metrics.jsonl,result.json,wandb_id.txt}`, each arm's log, the four
warm-up logs, `comparison.txt`, `gpu-samples.csv`, `arm-times.csv`, `nvidia-smi.txt`, `cpu.txt`,
`runtime.txt`, `environment.txt`, `sources.txt` (hashes of `model.py` and `dust.py` per tree);
`logs/`, `decisions.txt`, `comparison.json`, `commit.txt`, `sources-commits.txt`. The 25 runs are in
W&B (`dyf2101-columbia-university/dust-hpml`, groups `fast-stack-seed42` to `fast-stack-seed46`).
