# Offline trace and roofline verification

The verified implementation is `7cfe904004e82c247dc92366cc1cc1ad5d8d362a`, based on
`21338ef6a26b82d5aafa1198edff95d5ae47ddf7`. The checks cover local Kineto reduction and the
analytic B and C estimate ledgers. Matched GPU captures, production NVTX and Nsight Systems
timelines, and measured roofline calibration remain pending.

## Red and green checks

| Behavior | Tests first | Implementation | Failure before the fix |
|---|---|---|---|
| Offline Kineto reduction | `7295d65` | `57c0605` | The reducer module was missing. |
| Split and coded ledgers | `b787e27` | `b4c46b2` | The estimate, split, and coded keyword options were rejected. |
| Per-window kernel evidence and incoming ownership | `b208c60` | `fb3ba60` | Copy-only and zero-duration windows appeared complete. A delayed kernel made its receiving window appear complete. |
| Outgoing ownership | `ac7b346` | `7cfe904` | Four regressions reported `complete` where the issuing window should report `degraded`. |

The final head passed 88 focused tests with CPU PyTorch 2.10.0. Run from the repository root
with the project's test dependencies installed.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q -p no:cacheprovider \
    new_implementation/test_trace_summary.py scripts/test_summarize_trace.py \
    new_implementation/test_roofline.py new_implementation/test_accounting.py
```

## Independent checks

- The public CLI flagged windows with no positive kernel duration, activity issued from outside
  the receiving window, and positive-duration work that escaped its issuing window. The
  ownership checks covered nested runtime and driver calls, delayed work in the next window
  and between windows, and the excluded window end. Observed occupancy, copy bytes, and the
  issuing phase were preserved. Total idle was null in the affected windows.
- An independent endpoint sweep matched the historical export's 63,201 kernel, 54 copy, and
  nine memset records. Device 0 showed 5,339,344,626 ns busy and 163,517,211 ns of interior gaps.
  All 63,264 activity records linked to a CUDA API. The audit counted 91 kernels that started
  before the issuing API returned. The legacy envelope has null leading, trailing, and total idle.
- Native CPU calls checked matmul work, reassemblies, and noise generation. The checks covered
  split measurement with odd chunk counts and coded work with full and cached suffix replay.
  The coded forward was charged once per chunk. At `nrep=1`, the ledger counts singleton noise
  contractions as matmul FLOPs. The native dispatcher used elementwise multiplication in the
  checked fixture. The matched K256 recipe uses `nrep=2`.
- All 32 serialized stock roofline reports matched the base byte for byte across both saved model
  configurations, four populations, both replay modes, and both attention models. Training,
  accounting, checkpoint versions, and schema-2 profiler reports retain their existing behavior.

## Reproduce the historical summary

The [historical C summary](historical-c-summary.json) comes from the
`origin/gpu-experiment-scripts` export at `e56749636bdcfaf3644d312c38c9beb6dac8793d`.
The gzip SHA-256 is `48c0a230b693d03ec571f21e7a01599010f1796bd457c540909ac45d15f94073`.
This is evidence for offline reduction of an existing capture. Fetch the historical branch
if the source commit is missing. Use a new output file when rerunning.

```bash
mkdir -p runs/profile-calibration-verification
git show e56749636bdcfaf3644d312c38c9beb6dac8793d:results/midpoint-seed42/profile-multiplex/cached-suffix/trace.json.gz \
    > runs/profile-calibration-verification/historical-c.json.gz
shasum -a 256 runs/profile-calibration-verification/historical-c.json.gz
python3 -S scripts/summarize_trace.py --kineto runs/profile-calibration-verification/historical-c.json.gz --output runs/profile-calibration-verification/historical-c-summary.json
python3 -S - <<'PYTHON'
import json
from pathlib import Path

report = Path('runs/profile-calibration-verification/historical-c-summary.json')
reference = Path('results/profile-calibration-verification/historical-c-summary.json')
assert json.loads(report.read_text()) == json.loads(reference.read_text())
PYTHON
```

See the [offline CLI](../../README.md#offline-profile-analysis) and
[roofline Python API](../../new_implementation/README.md#model-estimate-costs) for other inputs.
