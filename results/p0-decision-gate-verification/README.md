# P0 CPU decision gate

The public quality comparator returned `inconclusive` at P0 commit
`3408e8853190bddc68dc325d1e8b1d8bad3f606c`. The release roster contains
12 separate CPU diagnostics. They cross seed-42 initialization and a
seed-42 checkpoint selected after two toy backprop steps with two
eight-row batches at offsets 16 and 24 and three stock case labels.
Every diagnostic retained perturbation seeds 0, 1, and 2 after one warm-up.

All four comparisons have zero paired quality deltas, a 95% interval of
`[0.0, 0.0]`, and a null CUDA cost ratio. The primary measure was relative
squared gradient error, with equal weight for each of the four
`mlp.c_fc.weight` matrices and each batch within a perturbation seed.
The CPU run verifies pairing, metric aggregation, and receipt validation.
The toy gate leaves adaptive sigma, native L40S execution, CUDA cost, and
training effects untested.
[Sealed protocol](archive/live-toy-roster-release/protocol.json) ·
[Decision](archive/live-toy-roster-release/comparison.json) ·
[Release receipt](archive/p0-author/release-summary.json)

## Regenerate the decision

Run from the repository root with Python and PyTorch 2.10.0. The
verified replay used Python 3.13.5 on Darwin arm64. Set `P0_PYTHON` to
an absolute interpreter path if `python3` uses a different environment.
The command prints the decision and its temporary output path. A
successful `cmp` confirms that the report matches the original bytes.

```sh
(
    set -eu
    bundle="$PWD/results/p0-decision-gate-verification"
    p0_python="${P0_PYTHON:-python3}"
    replay=$(mktemp -d "${TMPDIR:-/tmp}/dust-p0-replay.XXXXXX")

    (cd "$bundle" && shasum -a 256 -c SHA256SUMS)
    mkdir "$replay/source"
    cp -R "$bundle/archive/live-toy-roster-release" "$replay/"
    tar -xzf "$bundle/archive/source.tar.gz" -C "$replay/source"
    tar -xzf "$bundle/archive/toy-runs.tar.gz" -C "$replay"
    (cd "$replay/source" && shasum -a 256 -c "$bundle/archive/source.sha256")
    (cd "$replay" && shasum -a 256 -c "$bundle/archive/toy-runs.sha256")

    cd "$replay/live-toy-roster-release"
    shasum -a 256 -c protocol.sha256
    protocol_sha=$(cut -d ' ' -f 1 protocol.sha256)
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
    "$p0_python" "$replay/source/scripts/compare_quality.py" \
        --protocol protocol.json --protocol-sha256 "$protocol_sha" \
        --roster roster.json --output "$replay/comparison.json"
    cmp comparison.json "$replay/comparison.json"
)
```

The source tar is a scoped Git export of the 30 files pinned by the
protocol, plus the toy backprop entry point pinned by its run config.
The raw run tar contains the manifest, result, and receipt of every
roster entry and of the standalone offset-zero stock diagnostic. The
archive preserves original bytes, including the paths in the manifests
and recorded commands. The replay uses the original roster's relative
paths under the extracted `live-toy-roster-release/` directory.
The original checkpoint path and digest are in the trained manifests.
The archive retains the backprop config and metrics. Model and optimizer
tensors are omitted. The comparator works from recorded scalars and
identities.
[Source tar](archive/source.tar.gz) ·
[Raw run tar](archive/toy-runs.tar.gz) ·
[Original commands](archive/live-toy-roster-release/diagnostic-commands.json) ·
[Backprop command](archive/live-toy-roster-release/backprop-command.json) ·
[Comparator command](archive/live-toy-roster-release/comparison-command.json)

## CPU verification

The author logs record the failing fixtures before each change and the
passing checks after it. The separate source-drift record explains the
single failure in the 302-test author regression run. HEAD changed
during a diagnostic, so the diagnostic aborted and left no success
receipt. The author reran that exact diagnostic test successfully at
fixed HEAD.
[Author red and green logs](archive/p0-author/red-green-logs.tar.gz) ·
[Source-drift record](archive/p0-author/source-drift-regression-evidence.json) ·
[Final public roster check](archive/p0-author/live-toy-roster-release.log)

The independent reviewer passed 87 focused and 187 regression tests on
`e182e488`, then passed 37 focused tests and checked a fresh public toy
receipt and all 30 manifest source hashes at the P0 tip. Independent
tensor checks covered matrix errors, norms, cosines, bias, sample
variance, and observed draw and forward counts. Synthetic gate checks
used fabricated CUDA times to test decision boundaries. The L40S
launcher check was a dry run. The independent scripts and logs record
that separate run and refer to its original source and inputs.
[Independent findings](archive/p0-independent/findings.md) ·
[Final source receipt verification](archive/p0-independent/final-receipt-check.log) ·
[Launcher dry run](archive/live-toy-roster-release/launcher-dry-run.json)

The independent findings refer to the original filename
`regression-tests.log`. Its archived copy is gzip-compressed.
[Independent regression log](archive/p0-independent/regression-tests.log.gz)

The archive replay reproduced the comparison byte for byte. In a scratch
copy, the comparator rejected changes to the locked protocol, comparison
source, manifest, and result. It also rejected a partial result with an
updated receipt. Each check returned exit code 1 and left no report.
The archive pass reran 38 tests at the fixed P0 tip, including the public
diagnostic test that caught source drift earlier.
[Corruption checks](archive/replay-checks/corruption.log) ·
[Exact-tip tests](archive/replay-checks/final-tip-tests.log)
