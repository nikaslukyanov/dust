# Higher code-rate pilot on one L40S

Slurm job `14176900` completed on `ins057` in 5m27s with exit `0:0`. The
pilot has 42 complete cells, 336 retained estimates, and 126 reported discarded
warm-ups. It used one NVIDIA L40S with driver 550.54.14, Python 3.11.5, and
PyTorch 2.10.0+cu128. [Slurm accounting](archive/sacct.txt) ·
[GPU inventory](archive/nvidia-smi.txt.gz) · [Runtime and protocol](archive/diagnostics/manifest.json)

The two frozen states are seed-42 initialization and the validation-selected
seed-42 1M backprop checkpoint. Both use the first eight verified FineWeb 1M
training rows at context 2,048, block 3, σ 0.2, `nrep=2`, and 24 passes. Each
state shares one clean capture and one strict FP32 reference across all cells.
The reference uses chunk size one with autocast and TF32 off. Estimates use
bf16 autocast and the `high` float32 matmul setting. Method order rotates for
perturbation seeds 200–207 within each grouping. The three warm-ups repeat
seed 200 and rotate the first method in the same way.
[Checkpoint provenance](../gradient-quality-verification/README.md)

## Cosine by grouping and state

Each matrix contributes equally to the parameter-gradient cosine. The
`three-matrices` grouping puts each block-3 matrix in its own group.
`writer-hidden-hub` puts the two output projections in a shared writer group
and adds the input derivative of the attention output projection as its third
group. `adjacent-writers` instead adds the two block-4 output projections.
The hub activation-error cosine is reported separately from the three matrix
gradients in the hub grouping.

These are means ± sample SD across eight perturbation seeds per cell. The
seeds vary perturbations on the same frozen weights and input batch.

| State | Grouping and score | Separate | Separate/3 | Joint | H4 | H8 | R4 | R8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Initialized | Three matrices | 0.417 ± 0.009 | 0.278 ± 0.015 | 0.225 ± 0.021 | 0.326 ± 0.010 | 0.239 ± 0.015 | 0.221 ± 0.013 | 0.185 ± 0.020 |
| Initialized | Writer-hidden-hub matrices | 0.349 ± 0.009 | 0.219 ± 0.011 | 0.203 ± 0.018 | 0.256 ± 0.016 | 0.191 ± 0.017 | 0.182 ± 0.019 | 0.154 ± 0.024 |
| Initialized | Hub activation error | 0.14952 ± 0.00025 | 0.08700 ± 0.00022 | 0.08221 ± 0.00023 | 0.10616 ± 0.00030 | 0.07575 ± 0.00036 | 0.07980 ± 0.00776 | 0.06650 ± 0.00381 |
| Initialized | Adjacent writers and hidden | 0.391 ± 0.007 | 0.255 ± 0.011 | 0.219 ± 0.020 | 0.290 ± 0.010 | 0.214 ± 0.008 | 0.198 ± 0.028 | 0.173 ± 0.016 |
| 1M backprop | Three matrices | 0.180 ± 0.016 | 0.107 ± 0.017 | 0.147 ± 0.016 | 0.211 ± 0.014 | 0.184 ± 0.010 | 0.170 ± 0.017 | 0.147 ± 0.020 |
| 1M backprop | Writer-hidden-hub matrices | 0.185 ± 0.015 | 0.111 ± 0.011 | 0.144 ± 0.006 | 0.195 ± 0.020 | 0.170 ± 0.017 | 0.161 ± 0.022 | 0.127 ± 0.019 |
| 1M backprop | Hub activation error | 0.04188 ± 0.00026 | 0.02404 ± 0.00039 | 0.03255 ± 0.00017 | 0.04728 ± 0.00030 | 0.04211 ± 0.00049 | 0.03771 ± 0.00272 | 0.03261 ± 0.00171 |
| 1M backprop | Adjacent writers and hidden | 0.145 ± 0.009 | 0.087 ± 0.011 | 0.117 ± 0.009 | 0.163 ± 0.015 | 0.141 ± 0.015 | 0.116 ± 0.013 | 0.104 ± 0.007 |

The differences below subtract the two method scores at each seed before
computing the mean and sample SD. The last column is computed from the
archived samples. The native result stores the `separate/3` contrasts.

| State | Grouping and score | H4 − Separate/3 | H8 − Separate/3 | H8 − H4 |
|---|---|---:|---:|---:|
| Initialized | Three matrices | +0.048 ± 0.015 | −0.039 ± 0.015 | −0.087 ± 0.012 |
| Initialized | Writer-hidden-hub matrices | +0.037 ± 0.021 | −0.028 ± 0.018 | −0.065 ± 0.014 |
| Initialized | Hub activation error | +0.01915 ± 0.00031 | −0.01126 ± 0.00042 | −0.03041 ± 0.00028 |
| Initialized | Adjacent writers and hidden | +0.035 ± 0.017 | −0.041 ± 0.015 | −0.076 ± 0.009 |
| 1M backprop | Three matrices | +0.104 ± 0.017 | +0.077 ± 0.010 | −0.027 ± 0.015 |
| 1M backprop | Writer-hidden-hub matrices | +0.085 ± 0.023 | +0.059 ± 0.014 | −0.025 ± 0.022 |
| 1M backprop | Hub activation error | +0.02324 ± 0.00039 | +0.01807 ± 0.00059 | −0.00517 ± 0.00044 |
| 1M backprop | Adjacent writers and hidden | +0.075 ± 0.020 | +0.053 ± 0.018 | −0.022 ± 0.009 |

H4 had higher mean cosine than the row-matched separate control in all six
matrix comparisons and both hub comparisons. H8 was below that control on
initialization and above it on the 1M checkpoint. H8 had lower mean cosine
than H4 for all eight reported scores. The summary retains target-level and
group-level contrasts for all methods against `separate/3`, plus H8 against H4.
[Verified summary](summary.json)

## Work and timing

| Method | Logical suffix rows | Batched suffix calls | Shared suffix calls | Applied rows per group | Independent Gaussian directions per group | Code sequences per group |
|---|---:|---:|---:|---:|---:|---:|
| Separate | 72 | 36 | 0 | 24 | 24 | 0 |
| Separate/3 | 24 | 12 | 0 | 8 | 8 | 0 |
| Joint | 24 | 12 | 12 | 24 | 24 | 0 |
| H4 or R4 | 24 | 12 | 12 | 24 | 6 | 6 |
| H8 or R8 | 24 | 12 | 12 | 24 | 3 | 3 |

One logical row covers all eight sequences. Every direction draws a Gaussian
field at each site in its group. Hadamard uses fixed sequences and Rademacher
redraws signs per sequence. H4 columns 1, 2, and 3 have nonzero triple
products for the three distinct columns, which alias cross-group quadratic
terms into the decoded result. H8 columns 1, 2, and 4 cancel those terms and
use half as many directions at 24 rows. The Rademacher triple products
average to zero under independent symmetric signs. The realized signs are
unarchived. The pilot couples the change in cancellation to a change in the
number of Gaussian directions.

The same-block `separate/3`, Joint, and coded methods have 17.53 trillion
needed and 22.27 trillion dense-executed suffix matmul FLOPs per estimate.
The adjacent-block `separate/3` uses 16.43 and 20.89 trillion, respectively.
Eight of its rows start at block 4. All 24 Joint and coded rows start at
block 3. The counts are analytic and cover suffix block and head matmuls.
RNG, decoding, reassembly, reference, and clean capture are outside that
suffix ledger. Each frozen state records one full-batch clean capture
separately.

Across the six conditions, `separate/3` CUDA event medians were 489.7–513.9
ms and the pooled observed range was 489.3–514.3 ms. H4 medians were
548.2–564.5 ms, with a pooled range of 548.0–565.4 ms. H8 medians were
547.8–563.6 ms, with a pooled range of 547.4–564.4 ms. For H4 minus
`separate/3`, the eight-seed paired mean was 36.6–73.7 ms across the six
conditions, with sample SDs of 0.3–0.5 ms. H8 minus `separate/3` was
36.2–72.7 ms, with SDs of 0.3–0.6 ms. The adjacent comparisons include the
different replay start. The summary has per-cell medians and observed
ranges for each clock, and per-condition paired timing differences.

Timing includes reseeding, direct or coded estimation, reassembly, and
normalization. Reference, capture, quality statistics, and warm-ups are
outside the retained intervals. The host clock ends before the final CUDA
timing synchronization. The CUDA event interval can include gaps in GPU
activity. Nsight job `14176898` held another GPU on the same host throughout
the pilot. These timings describe one allocation. The limiting phase,
run-to-run repeatability, and end-to-end training performance remain
unmeasured. [Shared host accounting](archive/host-overlap.txt)

## Verify or reproduce

Use Python 3.11 or newer. The verifier needs the standard library and its
sibling `archive/` directory. Run from the repository root.

```bash
(
  proof=$(mktemp)
  trap 'rm -f "$proof"' EXIT
  python3 -IB results/multiplex-code-rates-verification/verify_code_rates.py > "$proof" &&
    cmp "$proof" results/multiplex-code-rates-verification/summary.json
)
```

The verifier checks the pinned inventory, original byte counts and digests,
the launch and Slurm receipts, the Git archive's commit, and 31 native
source-file fingerprints plus the tokenizer digest. It checks the frozen
states, target shapes, precision, seed order, and reported warm-up counts.
It recomputes the work ledger, code triple products, equal-target cosine
aggregates, scalar means and SDs, timing quantiles, and within-seed
contrasts. The native records keep the 336 sample observations. Warm-up
records are limited to the schedule and discard counts.
[Inventory](archive/inventory.json) · [Raw result](archive/diagnostics/result.json.gz)

The reported scalar variance trace, sample norms, and reference dot
products constrain the empirical bias norm and standard-error norm. The
verifier checks those identities. The archive contains scalar observations
and tensor digests. Recomputing the original norms, gradient cosines,
variance trace, or empirical bias vector from tensors requires the original
vectors. Population bias, training-seed variation, convergence, and held-out
validation performance are outside this frozen pilot.

To repeat the native run, first stage the source and its identity receipts
from the repository root. The extracted directory must be named `source`,
with `source.tar` and `launch.json` in its parent directory.

```bash
archive_dir="$PWD/results/multiplex-code-rates-verification/archive"
repro_dir=$(mktemp -d)
mkdir "$repro_dir/source"
gzip -dc "$archive_dir/source.tar.gz" > "$repro_dir/source.tar"
cp "$archive_dir/launch.json" "$repro_dir/launch.json"
tar -xf "$repro_dir/source.tar" -C "$repro_dir/source"
cd "$repro_dir/source"
```

Set `fineweb_data` and `checkpoint` to absolute paths for the manifest-verified
FineWeb data and checkpoint, and `new_output` to a fresh output directory.
Run the following with the reported PyTorch environment and one L40S.
The original Slurm script includes the source, launch, and checkpoint hash
checks and the scratch data copy.

```bash
python3 -IB scripts/multiplex_rate_diagnostics.py \
  --data-dir "$fineweb_data" --include-initialized --checkpoint "$checkpoint" \
  --seed 42 --layers 3 --sigmas 0.2 --nrep 2 --passes 24 \
  --seeds 200 201 202 203 204 205 206 207 --reference-chunk 1 --warmup 3 \
  --output "$new_output"
```

The Git archive is from commit `4c0f9481b89b026498045158f89de0259f72e5a4`.
The complete tar occupies about 68 MiB in lossless gzip, mostly due to
calibration traces tracked at the source commit.
[Original source tar](archive/source.tar.gz) · [Launch record](archive/launch.json) ·
[Native batch script](archive/diagnostics.sbatch) · [Input hashes](archive/inputs.sha256)
