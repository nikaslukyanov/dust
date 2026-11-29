# Independent schema 2 hardware verification

The bounded frozen-model diagnostics goal is complete. Live Slurm accounting shows profile job `14161455` and quality job `14161456` both ended `COMPLETED` with exit `0:0` on `ins038`. The jobs ran for 2 minutes 43 seconds and 24 seconds respectively. Each used one NVIDIA L40S and PyTorch `2.10.0+cu128`. [Slurm accounting](../gpu-verification/final/slurm.txt)

## Source and input identity

- A fresh Git archive of `87ac6d3d680313688502b4d154d995627191584a` matched the collected archive byte for byte. Its SHA-256 also matched the remote archive and the recorded submission hash. All 19 source-file digests in each manifest matched both the Git blobs and the archive entries. Both launch hashes matched. The collected manifests and results matched their remote checksums, and every published final evidence file matched its collected counterpart. [Profile manifest](../gpu-verification/final/profile/diagnostics/manifest.json), [quality manifest](../gpu-verification/final/quality/diagnostics/manifest.json)
- The read-only remote data probe reproduced all recorded digests, including the tensor digest for the first eight FineWeb rows. The two manifests agreed on the prepared data, tokenizer, and batch identity. They also agreed on the seed-42 model hash, and both jobs recorded the same model hash before and after their diagnostics. Live Git status showed the existing Insomnia checkout clean on `patrick-next-steps` at `8a99feed`. [Data probe](../gpu-verification/final/data-probe.json), [artifact audit](../gpu-verification/final/artifact-audit.json), [checkout record](../gpu-verification/final/insomnia-after.txt)

## Raw trace and scalar summaries

Rerunning `audit-trace.py` against the remote raw trace and `audit-artifacts.py --final` against the collected files reproduced both audit outputs byte for byte. A separate pass over the raw trace found exactly one CPU and one CUDA annotation per phase for the single active estimate. Reported CPU durations differed from the raw durations by less than 0.000001 microseconds. Each CUDA span differed by 0.002 microseconds, within the existing 0.01-microsecond audit tolerance. The schema 2 result contains `device_span_us` for each phase. [Trace audit](../gpu-verification/final/trace-audit.json), [profile result](../gpu-verification/final/profile/diagnostics/result.json)

| Phase | Raw CPU duration (µs) | Raw CUDA annotation span (µs) |
|---|---:|---:|
| Clean | 10491.697 | 31363.551 |
| Direct | 5677986.496 | 5833151.850 |
| Embedding | 338814.820 | 305258.764 |
| Hubs | 573352.433 | 590199.261 |
| Head | 484652.980 | 325915.081 |
| Local | 484357.890 | 568072.722 |
| Scalars | 549672.507 | 464568.511 |

- The 206,983,747-byte trace SHA-256 independently matched `1469ab9ce29110352bbfc02bacaa1859036bb745140ffbcfe89d117cefbcbe87`. The trace linked 1,160 CUTLASS bf16 attention kernels to memory-efficient SDPA. The CUDA spans describe the annotated timeline, which includes idle gaps and profiler overhead. The raw table retains its PyTorch device-attribution caveat. [Trace audit](../gpu-verification/final/trace-audit.json), [profiler table](../gpu-verification/final/profile/diagnostics/profile.txt)
- I recomputed both sets of ordinary timing percentiles from five retained samples after three warm-ups. Median CUDA-event time was 8.00552 seconds, with a range of 7.97185 to 8.03794 seconds. The artifact audit also reproduced analytic FLOPs and modeled MFU. These values describe the stock population-256 recipe on this model and batch. [Profile result](../gpu-verification/final/profile/diagnostics/result.json), [artifact audit](../gpu-verification/final/artifact-audit.json)
- I recomputed the mean and sample standard deviation for clean loss and four scalars in each of ten groups. All 41 summaries matched the population-256 quality records for perturbation seeds 0 and 1. The FP32 reference used one sequence per chunk and recorded a loss of 8.318515539169312. [Quality result](../gpu-verification/final/quality/diagnostics/result.json)
- The local schema 2 CPU trace contains two annotations for every phase. Their summed durations match the profile, and every CUDA span is null. The archived regression logs show both targeted failures before the change and 30 passes afterward. The CUDA-visible CPU-toy test was job `14151785` at schema 1. [CPU trace audit](../../../results/gpu-diagnostics-verification/cpu/schema2-audit.json), [red log](../../../results/gpu-diagnostics-verification/tests/phase-spans-red-torch-2.10.log), [green log](../../../results/gpu-diagnostics-verification/tests/phase-spans-green.log), [initial GPU evidence](../../../results/gpu-diagnostics-verification/README.md#initial-l40s-evidence)

## Scope

The final jobs ran the production Slurm script and diagnostic entry point from committed snapshots. The verification submission script staged and dispatched those jobs directly. The launcher has separate CPU dry-run and race evidence. [Submission record](../gpu-verification/final/profile/submit-command.txt), [review findings](../../../results/gpu-diagnostics-verification/review-findings.md)

The final public report's timing, trace, and quality claims match the evidence. The full population sweep, trained-checkpoint GPU diagnostics, paper comparison, calibrated roofline, multiplexing diagnostics, and training A/B campaign remain separate. The analytic FLOP accounting omission remains tracked. [Verification report](../../../results/gpu-diagnostics-verification/README.md), [open tasks](../../../tasks/TODO.md)

Prove It Works guided the choice to inspect the actual remote trace, the live Slurm state, and the recorded outputs. All cluster checks used read-only commands.
