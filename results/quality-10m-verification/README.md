# Frozen 10M gradient quality on one L40S

Slurm job 14177318 finished in 46 minutes 34 seconds with exit `0:0`. It measured DUST gradient cosine against strict FP32 backprop at populations 256, 1,024, 4,096, and 16,384. It used the best checkpoint from the seed 43 backprop run after 610 updates, one frozen batch, one discarded warm-up at each population, and perturbation seeds 0, 1, and 2. [Native launch](evidence/launch.json) · [Checkpoint audit](evidence/checkpoint-audit/receipt.json)

## Verify the archive

Run these commands from the repository root. The verifier uses the Python standard library and works with Python 3.12.

```sh
python3.12 -B results/quality-10m-verification/verify.py
python3.12 -B -O results/quality-10m-verification/verify.py
python3.12 -B -m unittest discover -s results/quality-10m-verification
```

The CLI prints the signed local-minus-paper offsets, sample SDs, and adjacent trends. To read the original records from Python, add this directory to the import path and call `verify.verify()`. It returns the original `manifest` and `result`, plus `comparison_rows`, `trends`, `paper`, `artifact_sha256`, and `limitations`.

The verifier checks the archived source and input identities against a pinned inventory. It recomputes equal-weight means across defined matrices, seed means and sample SDs, timing percentiles, scalar variance and empirical bias identities, and fit residuals. The original weights, input tensors, and gradient vectors are outside this archive. The checks cover saved scalars and provenance.

## Evidence and protocol

- `evidence/result.json.gz`, `evidence/manifest.json`, and `evidence/launch.json` preserve the native records. Gzip files decompress to the original bytes. The manifest contains the runtime settings and the seed 43 model-state SHA-256, which agrees with the after-run hash in the result. [Inventory](artifact-sha256.json) · [Native checksums](evidence/native-files.sha256) · [Slurm accounting](evidence/sacct.txt)
- The source tar is a scoped Git export of commit `a6993a7ed943b7de8af4fb3609def49dccccb03c`. It contains all 27 files named in the diagnostic manifest and the tokenizer. The launcher staged a full Git export for the Slurm job. The preserved staging record and a read-only regeneration on the cluster both give its SHA-256. [Scoped tar](evidence/source.tar.gz) · [Full tar digest](evidence/source-full.sha256) · [Staging record](evidence/launch/staging.log)
- Slurm job 14177317 verified the original backprop checkpoint, selected step, and 610 training updates. The quality manifest records the same `best.pt` hash. The original audit receipt and its input code are under `evidence/checkpoint-audit/`. [Receipt](evidence/checkpoint-audit/receipt.json) · [Audit log](evidence/checkpoint-audit/job-14177317.log)
- The diagnostic uses the first eight rows of verified `train_1M.pt`, each with 2,048 prediction targets. The BF16 estimator and FP32 reference see the same rows. The reference disables autocast and TF32, sums cross-entropy in one-sequence chunks, and divides by the valid target count. [Manifest](evidence/manifest.json) · [Prepared-data manifest](evidence/data-manifest.json)
- Population counts the direct-loss draws. Head and local attention draws are additional. At 16,384 the shipped 10M recipe uses 6,272 writer draws, 6,272 MLP-input draws, 3,200 attention-output draws, and 640 token-embedding draws. Its attention-internal credit decay uses 0.99 where applied, compared with 0.98 for the three smaller recipes. [Native dry run](evidence/launch/native-dry-run.log) · [Paper Appendix E](https://qlabs.sh/research/dust/appendix.html#population-allocation)

Slurm records a shared host during the diagnostic. B42 job 14177359 ran on `ins038` from 23:01:18 to 23:13:00, and B43 job 14177360 ran on the same host from 23:13:00 to 23:24:25. Quality job 14177318 ran on `ins038` across both intervals. These overlaps describe node scheduling. The timing diagnostics cover the allocations and conditions recorded in the native archive. [Overlapping Slurm jobs](evidence/sacct-overlap.txt)

## Figure 5 comparison

Figure 5 displays fitted curves for backprop-trained checkpoints. The published coordinates below come from the 10M panel of the archived SVG. One vertical coordinate step is about 0.00053 cosine. That step describes digitization precision. The paper gives neither repeat measurements nor uncertainty for these curves. Public materials leave the exact Figure 5 checkpoint, batch, reference arithmetic, and per-population allocation unspecified. The paper's numerically matching training allocations appear in Appendix E. [Figure 5](https://qlabs.sh/research/dust/#fig-5) · [Archived HTML](../../literature/general/dust_qlabs_webpage.html#L743) · [Paper Section 4.2](https://qlabs.sh/research/dust/#emergence-of-backprop-like-gradients) · [Paper Appendix E](https://qlabs.sh/research/dust/appendix.html#population-allocation)

The SVG also stores the fitted coefficients. Evaluating them at these four populations differs from the rounded digitized ordinates by at most 0.000319 cosine, below one coordinate step. Both methods give the same offset signs and adjacent trends.

For each perturbation seed, `per_layer_type` gives every defined matrix cosine equal weight. MLP pools eight input and eight output projections. Q, K, and V average eight matrices each. The LM head has one matrix. The local sample SD describes perturbation spread at this fixed checkpoint and batch. Agreement within the paper's noise remains open. [Paper Appendix G](https://qlabs.sh/research/dust/appendix.html#cosine-fit-parameters)

Regenerate the published fit values from the repository root.

```sh
python3.12 -B results/quality-10m-verification/extract_figure5.py \
  literature/general/dust_qlabs_webpage.html
```

### Local means and published ordinates

The local seed mean and the published fit both increase at every adjacent tested population for all five layer types. The local Q, K, and V means are below the published ordinates through 4,096 draws and above them at 16,384. The largest absolute offset is +0.11900 for V at 16,384 draws. The LM head is above the fit at all four populations, with offsets from +0.00126 to +0.01748.

| Population | Layer type | Local mean | Local sample SD | Paper fit | Local minus paper |
|---:|---|---:|---:|---:|---:|
| 256 | MLP | 0.075684 | 0.001147 | 0.094480 | -0.018796 |
| 256 | Q | 0.015027 | 0.000662 | 0.066879 | -0.051852 |
| 256 | K projection | 0.004345 | 0.000802 | 0.024947 | -0.020602 |
| 256 | V | 0.009514 | 0.006071 | 0.042463 | -0.032949 |
| 256 | LM head | 0.607185 | 0.001425 | 0.589703 | +0.017482 |
| 1,024 | MLP | 0.190048 | 0.002352 | 0.185244 | +0.004804 |
| 1,024 | Q | 0.062914 | 0.004316 | 0.132696 | -0.069782 |
| 1,024 | K projection | 0.018598 | 0.004671 | 0.049894 | -0.031296 |
| 1,024 | V | 0.029697 | 0.004357 | 0.084926 | -0.055229 |
| 1,024 | LM head | 0.837504 | 0.000636 | 0.825372 | +0.012132 |
| 4,096 | MLP | 0.329686 | 0.002217 | 0.344480 | -0.014794 |
| 4,096 | Q | 0.195048 | 0.002251 | 0.258493 | -0.063445 |
| 4,096 | K projection | 0.060725 | 0.000825 | 0.099257 | -0.038532 |
| 4,096 | V | 0.118403 | 0.004863 | 0.167728 | -0.049325 |
| 4,096 | LM head | 0.950218 | 0.000464 | 0.946391 | +0.003827 |
| 16,384 | MLP | 0.494624 | 0.000604 | 0.552548 | -0.057924 |
| 16,384 | Q | 0.526783 | 0.002167 | 0.473461 | +0.053322 |
| 16,384 | K projection | 0.204307 | 0.001519 | 0.193206 | +0.011101 |
| 16,384 | V | 0.436409 | 0.002130 | 0.317410 | +0.118999 |
| 16,384 | LM head | 0.986931 | 0.000102 | 0.985669 | +0.001262 |

### Fit residuals

The local fits use the paper's functional form across four population means. Q, K, and V reach the fitted ceiling bound of 1, with fitted scale `c` beyond the largest tested population. Their ceilings are weakly constrained by this ladder.

| Layer type | Fitted ceiling | Fitted scale | RMSE |
|---|---:|---:|---:|
| MLP | 0.655077 | 12,258.88 | 0.009938 |
| Q | 1.000000 | 61,234.97 | 0.059826 |
| K projection | 1.000000 | 493,372.47 | 0.025452 |
| V | 1.000000 | 106,027.36 | 0.064666 |
| LM head | 1.000000 | 437.74 | 0.000329 |
