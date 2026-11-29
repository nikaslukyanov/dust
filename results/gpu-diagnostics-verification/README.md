# Frozen-model diagnostics verification

The diagnostic commands are implemented and verified on CPU and one L40S at `87ac6d3`.
Real L40S checks at `88c5bf0` and `4ef4ac0` exposed two profiler-reporting defects. Schema 2
reports CPU durations and explicit CUDA annotation spans. Both final GPU jobs completed with
exit `0:0`, and their artifact audits passed.

Use the [reproduction commands](../../README.md#frozen-model-diagnostics) for the CPU toy modes,
Slurm dry runs, and L40S launches. Each diagnostic uses one frozen model and batch. It does not
train a model or establish a quality or speed advantage for adaptive allocation.

## Implementation and CPU checks

`scripts/gpu_diagnostics.py` wraps the existing profiling, accounting, and gradient utilities.
It saves manifests and raw results, keeps three timing scopes separate, checks frozen weights,
and reports unavailable populations without silently changing their recipes. The Slurm launcher
snapshots committed source. Existing outputs are preserved.

- [83 existing regression checks](tests/existing-regressions.log) passed before the additions.
  These cover profiling, gradients, accounting, roofline, A/B campaigns, and baseline summaries.
- [31 focused checks](tests/green-focused.log) passed after the corrections. These include the
  new diagnostics, existing profiler tests, A/B snapshot reuse, and A/B launch dry runs.
- The schema-2 correction passed [30 diagnostics and profiler checks](tests/phase-spans-green.log)
  on PyTorch 2.10. The [red fixtures](tests/phase-spans-red-torch-2.10.log) distinguished a CPU
  duration of 60, an attached kernel total of 12, and a CUDA span of 48 microseconds. They also
  covered an absent CUDA annotation. A final wording change passed [both focused cases](tests/phase-spans-final-focused-green.log).
- A fresh schema-2 [CPU CLI artifact](cpu/schema2-result.json) passed a separate
  [trace audit](cpu/schema2-audit.json). Both active estimates appear in all seven phases,
  the summed CPU durations match, and every GPU span is null.
- [Four regressions failed before their fixes](tests/red.log). The profiler fixture reported
  CPU/device totals of `0/48` instead of the independently specified `60/12`.
- The statistical fixture rejected a [population-SD mutation](tests/statistics-mutation.log).
  Its known sample SD of `0.25` became `0.204124`, demonstrating that the check detects the
  wrong convention.
- Independent public-command checks verified [seed boundaries](cpu/alias.json), both
  [early](cpu/race-rev-parse.json) and [staging](cpu/race-archive.json) launch races,
  [A/B compatibility](cpu/ab.json), and [non-finite checkpoint rejection](cpu/nonfinite-result.json).
  Each race submitted once and preserved the winning metadata byte for byte.
- A real [CPU profile](cpu/profile-result.json) matched all seven phase durations and counts
  in its trace. Its [manifest](cpu/profile-manifest.json) matched an independent runtime probe.
  Earlier quality runs matched exactly after excluding timings; 82 seed-level aggregates
  were independently recomputed.

The [review findings](review-findings.md) record the defects and fixes. Full development logs,
CPU traces, temporary fixtures, and verification scripts remain under
`runs/gpu-diagnostics-development/` in the working checkout. Model checkpoint fixtures and
large traces are not committed here.

## Initial L40S evidence

| Check | Job | Source | Slurm result | Verification result |
|---|---:|---|---|---|
| Real-model profile | 14151783 | `88c5bf0` | Completed, `0:0` | Ordinary timing/backend evidence passed; phase CPU summary failed audit. |
| Real-model quality, population 256, seeds 0/1 | 14151784 | `88c5bf0` | Completed, `0:0` | Raw metrics and summaries passed. |
| CPU toy on a GPU allocation | 14151785 | `88c5bf0` | Completed, `0:0` | CUDA was hidden; CUDA timing values were null. |
| Profiler event probe | 14151798 | Diagnostic probe | Completed, `0:0` | Established the CPU/CUDA phase-name collision. |

The real-model checks used one NVIDIA L40S, PyTorch `2.10.0+cu128`, Python 3.11.5, bf16 DUST,
an FP32 chunked quality reference, and batch 8 by context 2,048. The model was initialized
with seed 42, with no trained checkpoint. Both commands used the same first eight FineWeb
training rows and the same model hash. See the raw [profile](initial/profile/manifest.json)
and [quality](initial/quality/manifest.json) manifests.

The script requested eight CPU threads and 64 GiB host memory. Slurm's memory-per-CPU policy
raised the task to 11 threads and allocated 12 hardware threads. The runtime manifests record
11, not eight. [Resource policy](initial/slurm-resource-policy.txt) and
[terminal accounting](initial/slurm.txt) retain the actual allocation.

The [trace audit](initial/trace-audit.json) found 1,160 memory-efficient SDPA calls and 1,160
associated CUTLASS bf16 attention kernels. PyTorch collapses nested duplicate operator nodes;
the raw trace's 2,124 outer-wrapper records include 964 nested duplicates. This observation
identifies the backend of this run and does not retroactively identify older baseline jobs.

The unprofiled pass discarded three warm-up estimates and retained five. Its median CUDA-event
time was 8.04191 seconds, range 7.99350 to 8.07684 seconds. It excludes the optimizer and data
loading. This is one diagnostic repetition on one initialized model, not a comparative benchmark.
The synchronized phase pass and profiler pass were separate. The original phase CPU summary
was wrong because a CUDA annotation overwrote each same-name CPU annotation. The
[corrected expression replay](probe-replay.json) selects the CPU durations and the associated
device kernel totals from the captured GPU events.

The [artifact audit](initial/artifact-audit.json) independently checked data/source identities,
unchanged model hashes, percentiles, quality summaries, FLOPs, and MFU arithmetic. The full
initial profile trace remains on Insomnia at
`/insomnia001/home/pts2125/hpml/runs/gpu-diagnostics-88c5bf0-20261128T063649Z/profile/diagnostics/trace.json`.
Its SHA-256 is `8070ade582144eb158dfeed6c60047c1e64e6f12c9a33b7fbccda9145b18aade`.

## Device-attribution correction

Jobs `14151824` and `14151825` completed with exit `0:0` at `4ef4ac0`. All seven CPU phase
durations matched the trace, and the [quality audit](phase-total-failure/quality-audit.json)
passed. The [profile result](phase-total-failure/profile-result.json) still overstated device
totals because PyTorch 2.10 attached duplicate kernel charges to host overhead records.

The [independent reconstruction](phase-total-failure/attribution.json) reproduces all seven
incorrect totals within 0.000001 microseconds. In the direct phase, 5.788282 seconds of linked
device activity plus 2.972790 seconds of duplicate charges produced the reported 8.761072 seconds.
The duplicate charges are not measurements of overhead duration. The original
[failing audit](phase-total-failure/audit-failure.log) is preserved.

Schema 2 replaces `device_total_us` with `device_span_us`. It reads the elapsed CUDA annotation
span separately from the CPU duration. GPU spans include idle gaps and instrumentation.
Kernel busy time requires a separate measurement. The raw PyTorch table remains available with
an attribution caveat. The training algorithm, pinned runtime, ordinary timing, and quality
calculations are unchanged. Independent code and comment review found no blocking issues.

## Final L40S verification

Source `87ac6d3` is staged at
`/insomnia001/home/pts2125/hpml/runs/gpu-diagnostics-87ac6d3-20261129T012652Z`.
The [terminal Slurm record](final/slurm.txt) shows profile job `14161455` completed in 2m43s
and quality job `14161456` in 24s, both on `ins038`. Each had a 15-minute limit.
The earlier [queue observation](pending-gpu.json) remains as historical evidence.

The [final artifact audit](final/artifact-audit.json) verifies all 19 source-file digests,
data identities, unchanged model hashes, recipes, raw timings, summary arithmetic, and analytic
costs. Both commands used the same initialized model and first eight FineWeb rows. Their manifests
record the actual runtime flags, including the default CUDA nondeterminism.

All seven CPU phase durations and CUDA annotation spans match the
[raw trace audit](final/trace-audit.json) within 0.01 microseconds. The trace contains 1,160
memory-efficient SDPA calls and 1,160 linked CUTLASS bf16 attention kernels. The raw
[PyTorch table](final/profile/profile.txt) remains subject to its documented device-attribution caveat.

The separate unprofiled pass discarded three warm-up estimates and retained five. Median CUDA-event
time was 8.00552 seconds, range 7.97185 to 8.03794 seconds. These are estimates on one initialized
model and batch, not independent training runs or a comparative performance result.
The population-256 [quality check](final/quality/result.json) used perturbation seeds 0 and 1,
strict FP32 chunked backprop, and bf16 DUST. All 41 summary metrics passed independent recomputation.

The full trace remains at the staged run's `profile/diagnostics/trace.json`. Its SHA-256 is
`1469ab9ce29110352bbfc02bacaa1859036bb745140ffbcfe89d117cefbcbe87` and its size is 206,983,747 bytes.
The compact artifacts include the exact [profile](final/profile/submit-command.txt) and
[quality](final/quality/submit-command.txt) submission commands.

```bash
ssh insomnia 'squeue --start -j 14161455,14161456; sacct -X -j 14161455,14161456 -o JobID,State,ExitCode,Elapsed,NodeList'
bash runs/gpu-diagnostics-development/gpu-verification/collect-final.sh
```

The collection script remains in the development evidence directory. It refuses to call a
pending run complete. Its schema-2 audit compares the reported spans with raw GPU annotations.
The existing cluster checkout remains [clean on `patrick-next-steps`](final/insomnia-after.txt)
at `8a99feed`. The A/B branch and completed results are preserved.

## Remaining scientific work

The cost formulas report approximately `2.67762e14` needed and `3.53562e14` dense-executed
FLOPs per estimate. Dividing those by the ordinary median and the L40S's dense bf16 peak gives
modeled MFU of 9.24% and 12.20% for the final profile at `87ac6d3`. These are analytic estimates,
not complete hardware-counter measurements. In particular, the trace exposed 32 local attention baseline recomputes omitted
by the existing formulas. A separate [accounting task](../../tasks/TODO.md) records that gap.

The full population sweep, paper comparison, larger-population resource limits, trained-checkpoint
GPU diagnostics, calibrated roofline, and multiplexing diagnostics remain unverified. Quality
timings have no discarded warm-up samples. Gradient seeds are repetitions on one model and
batch; they are not independent training runs. No adaptive-allocation performance claim follows
from these diagnostics.
