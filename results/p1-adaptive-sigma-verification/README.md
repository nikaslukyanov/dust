# P1 adaptive sigma CPU verification

The public frozen gate returned `inconclusive` on CPU at
`87f9a8be04e7c41f82bd9b9dc1230da34937ffe3`. It retained 90 matched
estimates and 18 held-out warm-ups. The run used seed-42 initialization
and a synthetic checkpoint from one seed-43 DUST update. Both evaluation
points also ran the separate rows 0–7 stock check. The archived report
accounts for the discarded attempt separately. CUDA cost ratios are
null. This CPU verification submitted zero Slurm jobs. Its archived
native-status receipt records the earlier SSH timeout. Access was restored
on December 8, and native verification is now queued. Native calibration,
frozen measurements, and conditional training remain pending.
[Native preparation and job status](../p1-adaptive-sigma-native/README.md) ·
[Earlier native status](verification/native-status.json) ·
[Frozen and retry audit](verification/p1-author/final/verify_public_frozen.log)

An uninterrupted toy campaign and a campaign interrupted with SIGINT
after adaptive seed 42 committed step 1 both finished nine cases. Each
campaign crossed three policies with training seeds 42, 43, and 44. The
independent run found exact equality for model and optimizer tensors,
RNG state, controller state, sigma history, deterministic metrics,
selected validation weights, and test losses. It excluded clock fields.
The separate test command followed selection. A second interruption
before the first saved checkpoint exercised retry accounting.
[Independent comparison](verification/p1-final-independent/campaign-independent.log) ·
[Author comparison](verification/p1-author/final/campaign-public.log)

The toy campaign verifies training and recovery. Its report includes
paired per-seed validation loss deltas at equal updates, draws, and
executed FLOPs. CUDA cutoff and noninferiority are unavailable. Native
quality and speed effects remain unmeasured.
[Independent final report](verification/p1-final-independent/report.md)

## Regenerate the reports

Run from the repository root with PyTorch 2.10.0. The verified replay
used Python 3.13.5 on Darwin arm64. Set `P1_PYTHON` to an absolute
interpreter path if needed.

```sh
(
	set -eu
	bundle="$PWD/results/p1-adaptive-sigma-verification"
	p1_python="${P1_PYTHON:-python3}"
	replay=$(mktemp -d "${TMPDIR:-/tmp}/dust-p1-replay.XXXXXX")

	(cd "$bundle" && shasum -a 256 -c SHA256SUMS)
	tar -xzf "$bundle/source.tar.gz" -C "$replay"
	tar -xzf "$bundle/runs.tar.gz" -C "$replay"
	(cd "$replay/source" && shasum -a 256 -c "$bundle/source.sha256" > /dev/null)
	(cd "$replay/runs" && shasum -a 256 -c "$bundle/runs.sha256" > /dev/null)
	export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
	PYTHONPATH="$replay/source/scripts" "$p1_python" "$bundle/replay.py" "$replay"
)
```

The script prints the temporary paths to the frozen and resumed campaign
summaries. Both reports must match the original bytes. The frozen
report uses the public verifier, including the calibration, stock
reproduction, sealed controller history, paired samples, warm-ups, and
discarded attempt. The campaign report checks the retained files
against the original receipts and uses the pinned validators for scalar
metrics, sigma transitions, CUDA status, and within-seed comparisons.
Replay from a fresh directory matches the original absolute paths,
command arrays, identities, and digests byte for byte. The replay
rejected an altered protocol, missing calibration result, altered
discarded progress, altered metrics, and an altered reference summary. [Replay checks](verification/replay.log)

The compact archive omits model and optimizer checkpoint files. Their
original hashes appear in the receipts and the omitted tensor inventory.
The campaign replay rebuilds the scalar report. Tensor equality, separate
test evaluation, and full public campaign completion checks come from
the recorded live runs. Unpack `verification.tar.gz` for detailed
commands, review findings, raw logs, and the verification scripts. The
original reports refer to some scratch paths and tensors outside the
archive. Create fresh runs with the repository's toy commands when you
need those tensors or want to rerun training.
[Omitted tensors](omitted-tensors.sha256) ·
[Toy, Slurm preview, resume, and summary commands](../../README.md#hidden-activation-sigma-experiment)

## Source and review evidence

The source snapshot contains the 36 files pinned across the frozen and
training manifests, plus the committed protocol draft. The CPU evidence
retains the exact source identifiers from each run.
[Source snapshot](source.tar.gz) · [File digests](source.sha256) ·
[Author development design](verification/p1-author/design.md)

The final author suite passed 286 tests. The independent suite passed
261, with five separate cutoff tests. The independent public frozen
and campaign readers rejected 14 frozen evidence mutations. The
historical reviews document faults and fixes at their respective points
in the branch. [Author regression log](verification/p1-author/final/regressions.log.gz) ·
[Independent regression log](verification/p1-final-independent/regressions-rerun.log.gz) ·
[Author commands](verification/p1-author/final/commands.md) ·
[Estimator review at e7f4847](verification/p1-core-independent/report.md) ·
[Resume review at 8c8ea00](verification/p1-core-fixes-independent/report.md) ·
[Integration review at dadc955](verification/p1-integration-independent/findings.md)

At the broad CPU verification revision, staged setup accepted a
fabricated native passing envelope. The staged setup fix at
`a5071a2618c05db7c0f33e5d3d96fcc0e5846f3e` makes setup reverify the
frozen evidence before it publishes a training manifest. The author
passed 17 focused checks at that revision. The independent reviewer
passed 19 focused tests and exercised the archived public prepare and
launcher commands. The direct seed command trusts its prepared local
manifest. The normal Slurm route verifies frozen evidence at setup.
[Failing reproduction](verification/p1-author/staged-gate-red.log.gz) ·
[Focused regression](verification/p1-author/final/staged-gate-final-head.log) ·
[Staged setup patch](verification/p1-author/final/staged-gate.patch.gz) ·
[Release summary](verification/p1-author/final/release-summary.json) ·
[Independent staged setup review](verification/p1-gate-independent/report.md)
