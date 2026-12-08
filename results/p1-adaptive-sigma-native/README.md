# P1 native verification

Native results are pending. Cluster access was restored on December 8, 2026.
CPU setup job `14308749` completed with exit `0:0` on `ins011`.
The setup verified Python 3.11.5, PyTorch 2.10.0 with CUDA 12.8, the
source snapshot, and the Slurm command. It did not run a GPU estimate.
[Setup accounting](preparation/setup-sacct.txt) ·
[Setup log](preparation/prepare-14308749.log)

One-L40S smoke job `14308757` is queued. The job retains the same
submission handle after a time-limit change to 15 minutes and a move to
the allowed `burst` queue. It requests one L40S and 64 GiB of host memory.
Slurm expands the eight requested CPU threads to eleven for that memory
request. Burst jobs can be interrupted. Automatic requeue is disabled
because this smoke requires a fresh output directory.
[Submission](preparation/smoke/submission.json) ·
[Time limit](preparation/smoke/time-limit-update.json) ·
[Queue change](preparation/smoke/queue-update.json) ·
[Cluster queue policy](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/1169162241/New%2BQueue%2BSystem)

The native source is pinned to
`c39aa6f2aac8cd5b53a99eb36301d59a6706f73e`. The smoke checks stock,
explicit fixed 0.2, and initial adaptive estimates, then compares
uninterrupted and resumed two-update training. Training rows 16 through
23 serve as smoke validation data. Final validation and test data are
unused. [Launch and input hashes](preparation/smoke/launch.json) ·
[Smoke driver](preparation/smoke/native_sigma_smoke.py) ·
[Slurm script](preparation/smoke/smoke.sbatch)

Calibration and held-out frozen evaluation have not started. The frozen
comparison requires a verified native smoke. The three-seed training
campaign requires the predeclared frozen quality and CUDA cost gates to
pass. No native quality or speed conclusion is available.
[Protocol](../../tasks/p1-protocol-draft.json) ·
[Completed CPU verification](../p1-adaptive-sigma-verification/README.md)

## Automatic follow-up

CPU verifier job `14308857` depends on termination of smoke job `14308757`.
It requires successful accounting for the smoke and both Slurm substeps,
the pinned source and data, and exact persisted weights, optimizer, RNG,
controller, and deterministic history. It compares selected tensors across
both runs and against each checkpoint's selected state. Different archive
serialization is allowed. Both file hashes are retained.

The verifier submits the existing frozen comparison only after every
check passes. A missing, failed, or incompatible result stops promotion.
An existing verification directory prevents another submission. The
verifier does not submit training jobs.
[Dependency submission](followup/submission.json) ·
[Driver](followup/promote.py) · [Pinned inputs](followup/inputs.json)

Compute-node precheck `14308853` completed with exit `0:0` on `ins096`.
It verified 85 input digests. Ten fixture tests and five independent
boundary cases passed. The behavioral red test showed that matching
checkpoint states with incorrect data identities previously reached a
mock launch. These checks validate the follow-up, not the native experiment.
[Precheck accounting](followup/precheck-sacct.txt) ·
[Precheck output](followup/precheck-14308853.log) ·
[Red test](verification/behavior-red.log) ·
[Green tests](verification/green.log) ·
[Independent review](verification/independent/report.md)

## Inspect the submitted job

These commands inspect the existing submission and do not submit a new job.

```sh
ssh insomnia 'squeue -j 14308757,14308857 -o "%i|%T|%R|%S|%l|%q|%P"'
ssh insomnia 'sacct -n -P -j 14308749,14308757,14308853,14308857 --format=JobIDRaw,State,ExitCode,Elapsed,NodeList,ReqTRES,AllocTRES'
ssh insomnia 'cat /insomnia001/depts/edu/users/pts2125/dust-p0-p1-20261208-c39aa6f/smoke/output/smoke.json'
ssh insomnia 'cat /insomnia001/depts/edu/users/pts2125/dust-p0-p1-20261208-c39aa6f/smoke-verification-14308757/receipt.json'
```

The smoke receipt is absent until the job runs. Require successful
scheduler accounting and verified, nonempty artifacts before reporting
completion. Test-only job numbers in the preparation log are scheduling
previews, not submitted jobs.

Verify this preparation archive from its directory with
`shasum -a 256 -c SHA256SUMS`. The scripts and input bundle are specific
to the recorded remote paths and job. The fixture test source records the
original verification workspace. It is not a portable public test entry point.
The submitted dependency runs on Slurm without this chat. No chat wake-up
is configured. Final experiment review and result archiving remain pending.
