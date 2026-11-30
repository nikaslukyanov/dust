"""Verify the saved seed-43 10M quality ladder and compare its cosines with Figure 5."""

from collections import defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import shlex
from statistics import mean, stdev
import sys
import tarfile
import zlib

from extract_figure5 import LAYER_TYPES, POPULATIONS, SVG_SHA256, csv_text, paper_fits

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2]
ARCHIVE_INVENTORY_SHA256 = "76d9c96f99b97c8ce37afd6294ae0bde42d88ed37b2f5bfdd753291d363df83a"
SOURCE_COMMIT = "a6993a7ed943b7de8af4fb3609def49dccccb03c"
SOURCE_FULL_SHA256 = "2fa2c08d107e507a4a2181089a2d803aabb8f8d7443f2562d83f3dd3f5abf03a"
SOURCE_EXPORT_SHA256 = "2f1ad7929fc86b04117bbabb7cae4d8468b8b5cfc6667bf58eb8fee9399cabed"
LAUNCH_SHA256 = "334d91329e4a232741e4fc25890f6a7c33b2654aa3395ef523ee4f36afb48d26"
RECEIPT_SHA256 = "0dacaad7187a213dedcbee0f4bd3d97daaaca9dc467f3cc420836c76577be144"
CHECKPOINT_SHA256 = "feef79e687079a00a8c78694523bc0ef8c0b136b3fe49c332fc8f449f12a5f63"
MODEL_STATE_SHA256 = "71daec133d9fd87ee8ee5700dbae1ba56fbc5201fe59198b5c2950fe372a935f"
DATA_MANIFEST_SHA256 = "72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215"
BATCH_TENSOR_SHA256 = "1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951"
TRAIN_FILE = "train_1M.pt"
JOB = "14177318"
AUDIT_JOB = "14177317"
REMOTE = "/insomnia001/depts/edu/users/pts2125/dust-todo-20261129"
CHECKOUT = f"{REMOTE}/quality-10m-source-a6993a7"
BATCH = f"{REMOTE}/quality-10m-a6993a7-20261130"
CHECKPOINT = f"{REMOTE}/controls-10m-43ad4c7-20261130/seed-43/backprop/best.pt"
PAPER_CSV = "figure5-dust-10m-fits.csv"
PAPER_HTML = HERE.parents[1] / "literature/general/dust_qlabs_webpage.html"
AUDIT_CODE = ("audit.sbatch", "seed43_backprop.py", "results/final-controls-verification/audit.py",
              "results/tuning-verification/audit.py")
EVIDENCE_FILES = {
    "data-manifest.json", "environment.txt", f"job-{JOB}.log.gz", "launch.json", "manifest.json",
    "native-files.sha256", "nvidia-smi.txt.gz", "result.json.gz", "sacct.txt", "sacct-overlap.txt",
    "source-full.sha256", "source.tar.gz", "submission.json",
    *(f"launch/{name}" for name in ("native-dry-run.log", "plan.json", "scheduler.txt.gz", "stage.sh",
                                    "staging.log", "submission.log")),
    *(f"checkpoint-audit/{name}" for name in (
        *AUDIT_CODE, "inputs.sha256", f"job-{AUDIT_JOB}.log", "purpose.json", "receipt.json",
        "sacct.txt.gz", "submission.txt")),
}
LIMITATIONS = [
    "The local sample SD describes three perturbation seeds on one checkpoint and one fixed batch.",
    "Figure 5 ordinates come from digitized fitted curves. SVG coordinate precision is not statistical uncertainty.",
    "Agreement within noise remains open without the paper's replicate data, checkpoint, and batch identities.",
    "The verifier checks saved scalars and provenance. It does not rerun CUDA or recompute gradient vectors.",
    "The fit residuals describe the four tested populations. They do not establish a GPU quality or speed ranking.",
]
NORM_METRICS = ("cosine", "rel_norm", "ref_norm", "est_norm")
DRAW_GROUPS = ("embedding", "gate", "head", "hidden", "k", "q", "scalars", "v", "ve", "writers")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def close(actual, expected, context):
    valid = actual is None if expected is None else (
        type(actual) in (float, int) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
    )
    require(valid, f"{context}: expected {expected}, got {actual}")


def verify_seed_summary(summary, values, context, *, count=True):
    defined = [value for value in values if value is not None]
    require(set(summary) == ({"mean", "sample_sd", "n"} if count else {"mean", "sample_sd"}),
            f"{context}: unexpected summary fields")
    if count:
        require(summary["n"] == len(defined), f"{context}: wrong finite seed count")
    close(summary["mean"], mean(defined) if defined else None, f"{context} mean")
    close(summary["sample_sd"], stdev(defined) if len(defined) > 1 else None, f"{context} sample SD")


def verify_timing(timing, samples):
    for channel, sample_key in (("host", "host_ms"), ("gpu", "cuda_event_ms")):
        values = sorted(sample[sample_key] for sample in samples)
        require(values[0] > 0, f"{channel}: expected positive times")
        for label, fraction in (("median", .5), ("p10", .1), ("p90", .9)):
            position = (len(values) - 1) * fraction
            lo, hi = math.floor(position), math.ceil(position)
            expected = values[lo] + (values[hi] - values[lo]) * (position - lo)
            key = f"{channel}_{label}_ms"
            close(timing[key], expected, key)


def verify_matrix_statistics(stats, matrices, coordinates, name):
    count = len(matrices)
    require(stats["seed_count"] == count and stats["coordinates"] == coordinates,
            f"{name}: wrong matrix statistics dimensions")
    variance, error, bias = (stats[key] for key in (
        "sample_variance_per_coordinate", "standard_error_norm", "empirical_bias_norm"))
    require(min(variance, error, bias) >= 0, f"{name}: negative matrix statistics")
    variance_sum = variance * coordinates
    close(error * error, variance_sum / count, f"{name} squared standard error")

    # E[||estimate||²] minus the finite-sample variance term gives ||seed mean||².
    ref_norm = matrices[0]["ref_norm"]
    for matrix in matrices[1:]:
        close(matrix["ref_norm"], ref_norm, f"{name} reference norm")
    estimate_mean_sq = mean(m["est_norm"] ** 2 for m in matrices) - variance_sum * (count - 1) / count
    mean_dot = ref_norm * mean(m["est_norm"] * (m["cosine"] or 0.0) for m in matrices)
    close(bias * bias, estimate_mean_sq + ref_norm * ref_norm - 2 * mean_dot,
          f"{name} squared empirical bias")


def compare_paper(populations, paper):
    rows = []
    for population in populations:
        k = population["population"]
        for name in LAYER_TYPES:
            local = population["summary"]["per_layer_type"][name]["cosine"]
            published = paper[k][name]
            rows.append(dict(population=k, layer_type=name, local_mean=local["mean"],
                             local_sample_sd=local["sample_sd"], paper_fit=published,
                             difference=local["mean"] - published))

    def direction(before, after):
        return "increase" if after > before else "decrease" if after < before else "flat"

    trends = {}
    for name in LAYER_TYPES:
        series = [row for row in rows if row["layer_type"] == name]
        trends[name] = [dict(from_population=a["population"], to_population=b["population"],
                             local=direction(a["local_mean"], b["local_mean"]),
                             paper=direction(a["paper_fit"], b["paper_fit"]))
                        for a, b in zip(series, series[1:])]
    return rows, trends


def match_fields(record, context, **expected):
    for name, value in expected.items():
        actual = record[name]
        require(type(actual) is type(value) and actual == value, f"{context}: unexpected {name}")


def matrix_layout():
    """The expected names, layer types, and sizes for the archived 8-block model."""
    matrices = {"lm_head.weight": ("head", None, 4096 * 512),
                "transformer.wte.weight": ("embedding", None, 4096 * 512)}
    projections = {
        "attn.c_q": ("q", 512 ** 2), "attn.c_k": ("k", 512 ** 2), "attn.c_v": ("v", 512 ** 2),
        "attn.c_proj": ("attn_out", 512 ** 2),
        "mlp.c_fc": ("mlp_in", 4 * 512 ** 2), "mlp.c_proj": ("mlp_out", 4 * 512 ** 2),
    }
    for layer in range(8):
        for projection, (layer_type, coordinates) in projections.items():
            matrices[f"transformer.h.{layer}.{projection}.weight"] = layer_type, layer, coordinates
    for layer in range(1, 8, 2):
        matrices[f"transformer.h.{layer}.attn.ve_gate.weight"] = "gate", layer, 8 * 32
        matrices[f"value_embeds.{layer}.weight"] = "ve", layer, 4096 * 512
    return matrices


def verify_memory(memory, capacity):
    require(0 < memory["resident_bytes"] <= memory["peak_allocated_bytes"] <= capacity,
            "Unexpected CUDA memory accounting")


def verify_sample(sample, layout, capacity):
    verify_memory(sample["cuda_memory"], capacity)
    matrices = sample["per_matrix"]
    require(matrices.keys() == layout.keys(), "Unexpected matrix names")
    by_type = defaultdict(list)
    for name, (layer_type, layer, _) in layout.items():
        matrix = matrices[name]
        match_fields(matrix, name, layer_type=layer_type, layer=layer)
        ref, est, cosine = (matrix[key] for key in ("ref_norm", "est_norm", "cosine"))
        require(all(type(norm) in (int, float) and norm >= 0 for norm in (ref, est)), f"{name}: invalid norm")
        close(matrix["rel_norm"], est / ref if ref else None, f"{name} norm ratio")
        defined = type(cosine) in (int, float) and -1 <= cosine <= 1
        require(defined if ref and est else cosine is None, f"{name}: invalid cosine")
        by_type[layer_type].append(cosine)
    by_type["mlp"] = by_type["mlp_in"] + by_type["mlp_out"]
    summary = sample["per_layer_type"]
    require(summary.keys() == by_type.keys(), "Unexpected layer types")
    for layer_type, values in by_type.items():
        defined = [value for value in values if value is not None]
        metrics = summary[layer_type]
        match_fields(metrics, layer_type, total_matrices=len(values), defined_matrices=len(defined))
        close(metrics["cosine"], mean(defined) if defined else None, f"{layer_type} matrix-mean cosine")


def verify_population(row, plan, capacity, layout):
    k = plan["population"]
    context = f"K={k}"
    match_fields(row, context, status="complete", population=k, recipe=plan["recipe"],
                 analytic_cost=plan["analytic_cost"])
    samples = row["samples"]
    require(len(samples) == len(SEEDS), f"{context}: wrong perturbation seed count")
    for sample, seed in zip(samples, SEEDS):
        match_fields(sample, f"{context} perturbation", seed=seed)
        verify_sample(sample, layout, capacity)
        require(set(sample["per_group"]) == set(DRAW_GROUPS), f"{context}: unexpected legacy groups")

    summary = row["summary"]
    verify_seed_summary(summary["clean_loss"], [s["clean_loss"] for s in samples],
                        f"{context} clean loss", count=False)
    for field, metrics in (("per_matrix", NORM_METRICS), ("per_layer_type", ("cosine",)),
                           ("per_group", NORM_METRICS)):
        require(summary[field].keys() == samples[0][field].keys(), f"{context}: unexpected {field} names")
        for name, summaries in summary[field].items():
            require(set(summaries) == set(metrics), f"{context} {name}: unexpected sampled metrics")
            for metric in metrics:
                verify_seed_summary(summaries[metric], [s[field][name][metric] for s in samples],
                                    f"{context} {name} {metric}", count=field != "per_group")
    statistics = row["matrix_statistics"]
    require(statistics.keys() == layout.keys(), f"{context}: unexpected matrix statistics")
    for name, stats in statistics.items():
        verify_matrix_statistics(stats, [s["per_matrix"][name] for s in samples], layout[name][2], name)
    verify_timing(row["timing"], samples)


def verify_fits(fits, populations):
    require(fits.keys() == populations[0]["summary"]["per_layer_type"].keys(), "Unexpected fitted layer types")
    for name, fit in fits.items():
        observed = [row["summary"]["per_layer_type"][name]["cosine"] for row in populations]
        require(all(item["n"] == len(SEEDS) for item in observed), f"{name}: incomplete seed means")
        cosines = [item["mean"] for item in observed]
        match_fields(fit, name, status="complete", populations=list(POPULATIONS),
                     cosines=cosines, point_count=len(POPULATIONS), reason=None)
        ceiling, scale = fit["c_max"], fit["c"]
        require(0 < ceiling <= 1 and scale >= 0, f"{name}: unbounded fit")
        boundaries = []
        if scale == 0:
            boundaries.append("c=0")
        if math.isclose(ceiling, 1, rel_tol=0, abs_tol=1e-10):
            boundaries.append("c_max=1")
        match_fields(fit, name, boundaries=boundaries, weak_ceiling_coverage=max(POPULATIONS) < scale)
        rmse = math.sqrt(mean((ceiling / math.sqrt(1 + scale / k) - y) ** 2 for k, y in zip(POPULATIONS, cosines)))
        close(fit["rmse"], rmse, f"{name} fit RMSE")


def verify_result(result, manifest):
    require(result.get("status") == "complete", "The quality result must be complete")
    match_fields(result, "result", schema_version=2, command="quality", reason=None,
                 artifacts={"manifest": "manifest.json", "result": "result.json"},
                 model_state_sha256_after=manifest["model_state"]["sha256"])
    quality = result["quality"]
    reference = quality["reference"]
    match_fields(reference, "FP32 reference", precision="fp32", float32_matmul_precision="highest",
                 chunk=1, valid_targets=8 * 2048, autocast_enabled=False, cuda_matmul_allow_tf32=False,
                 cudnn_allow_tf32=False)
    capacity = manifest["runtime"]["gpu_memory_bytes"]
    verify_memory(reference["cuda_memory"], capacity)
    match_fields(quality["timing"], "quality timing", warmup=1)
    populations = quality["populations"]
    require([row["population"] for row in populations] == list(POPULATIONS), "Unexpected result populations")
    layout = matrix_layout()
    for row, plan in zip(populations, manifest["recipes"]):
        verify_population(row, plan, capacity, layout)
    verify_fits(quality["fit_by_layer_type"], populations)
    return populations


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def read_gzip(path):
    return gzip.decompress(path.read_bytes())


def read_json(content):
    def finite(text):
        value = float(text)
        require(math.isfinite(value), f"Non-finite JSON number {text}")
        return value

    return json.loads(content, parse_float=finite, parse_constant=finite)


def verify_inventory(directory, evidence):
    allowed = {"artifact-sha256.json", "evidence", PAPER_CSV, "README.md",
               "extract_figure5.py", "test_verify.py", "verify.py", "__pycache__"}
    unexpected = {path.name for path in directory.iterdir()} - allowed
    require(not unexpected, f"Unexpected archive entries: {sorted(unexpected)}")
    inventory_path = directory / "artifact-sha256.json"
    require(not inventory_path.is_symlink(), "Unexpected checksum inventory symlink")
    inventory_bytes = inventory_path.read_bytes()
    inventory = read_json(inventory_bytes)
    require(not evidence.is_symlink(), "Unexpected evidence directory symlink")
    actual = set()
    for path in evidence.rglob("*"):
        require(not path.is_symlink(), f"Unexpected evidence symlink {path.relative_to(evidence)}")
        if path.is_file():
            actual.add(path.relative_to(evidence).as_posix())
    require(actual == EVIDENCE_FILES, f"Missing or extra evidence files: {sorted(actual ^ EVIDENCE_FILES)}")
    expected = {f"evidence/{name}" for name in EVIDENCE_FILES} | {PAPER_CSV}
    require(set(inventory) == expected, "Unexpected archive checksum inventory")
    for filename, digest in inventory.items():
        path = directory / filename
        require(not path.is_symlink() and sha256(path.read_bytes()) == digest,
                f"Checksum mismatch: {filename}")
    return inventory, sha256(inventory_bytes)


def shipped_recipe(k):
    scale = k // 256
    writers = [scale * n for n in (38, 32, 16, 10, 6, 4, 2, 2)]
    hubs = [scale * n for n in (6, 6, 4, 2, 2, 2, 2, 2)]
    special = k == 16384
    if special:
        writers = [2176, 1792, 896, 512, 384, 256, 128, 128]
        hubs = [768, 640, 512, 256, 256, 256, 256, 256]
    local = {name: scale * count for name, count in dict(q=2, v=20, gate=6, k=12, ve=8).items()}
    return dict(writers=writers, hidden=writers, hubs=hubs, embedding=10 * scale, head=4 * k, local=local,
                nrep=16 if special else 2 if k == 256 else 8,
                lr=.175 if k == 256 else .25, momentum=.95, gamma=.99 if special else .98)


def verify_launch(evidence, manifest):
    launch_bytes = (evidence / "launch.json").read_bytes()
    require(sha256(launch_bytes) == LAUNCH_SHA256, "Unexpected native launch SHA-256")
    launch = read_json(launch_bytes)
    match_fields(launch, "native launch", commit=SOURCE_COMMIT)
    plan = launch["plan"]
    dry_run, sbatch, inner = (evidence / "launch/native-dry-run.log").read_text().strip().rsplit("\n", 2)
    require(read_json(dry_run) == plan and shlex.split(sbatch) == launch["sbatch_argv"]
            and shlex.split(inner) == [*launch["inner_argv_before_scratch"], "$scratch"],
            "Dry run disagrees with native launch")
    submitted = (evidence / "launch/submission.log").read_text().splitlines()
    require(submitted == [sbatch, f"Submitted Slurm job {JOB}"], "Unexpected launch submission record")
    handoff = read_json((evidence / "launch/plan.json").read_bytes())
    match_fields(handoff, "launch plan", status="submitted", source_commit=SOURCE_COMMIT,
                 source_archive_sha256=SOURCE_FULL_SHA256, source_checkout=CHECKOUT, batch=BATCH,
                 candidate_checkpoint=CHECKPOINT, candidate_seed=43, job=int(JOB),
                 populations=list(POPULATIONS), perturbation_seeds=SEEDS, warmup=1, recipe_tokens="10M",
                 checkpoint_audit_job=int(AUDIT_JOB), checkpoint_audit_receipt_sha256=RECEIPT_SHA256,
                 checkpoint_sha256=CHECKPOINT_SHA256)
    match_fields(plan, "native plan", schema_version=2, command="quality", mode="l40s", seed=43,
                 checkpoint=CHECKPOINT, data_dir=f"{CHECKOUT}/data",
                 config=dict(n_layer=8, sequence_len=2048, vocab_size=4096, n_head=8, n_kv_head=8,
                             n_embd=512, window_pattern="SSSL", batch_size=8),
                 options=dict(populations=list(POPULATIONS), seeds=SEEDS, reference_chunk=1, warmup=1,
                              recipe_tokens="10M"),
                 execution=dict(suffix=True, world=1, multiplex=None, precision="bf16",
                                float32_matmul_precision="high", inference_mode=True,
                                perturbation_rng=dict(seed_argument="--seeds", reseed_before_estimate=True,
                                                      warmup_seed=0),
                                reference=dict(precision="fp32", float32_matmul_precision="highest", chunk=1)))
    require([row["population"] for row in plan["recipes"]] == list(POPULATIONS), "Unexpected planned populations")
    for row in plan["recipes"]:
        k = row["population"]
        recipe = shipped_recipe(k)
        match_fields(row, f"K={k} launch", recipe=recipe)
        cost = row["analytic_cost"]
        direct_draws = sum(recipe["writers"]) + sum(recipe["hidden"]) + sum(recipe["hubs"]) + recipe["embedding"]
        match_fields(cost, f"K={k} launch cost", population_K=k, direct_forwards=direct_draws,
                     world=1, batch=8, suffix=True)
        require(direct_draws == k, f"K={k}: recipe does not sum to the requested population")

    match_fields(manifest, "manifest", **{name: value for name, value in plan.items() if name != "data_dir"})
    match_fields(manifest, "manifest", cwd=f"{BATCH}/source")
    data_dir = manifest["data_dir"]
    scratch = Path(data_dir)
    require(scratch.parent == Path("/tmp") and scratch.name.startswith(f"dust-diagnostics-{JOB}-"),
            "Unexpected staged data directory")
    argv = launch["inner_argv_before_scratch"]
    expected = [argv[0], f"{manifest['cwd']}/{argv[1]}", *argv[2:], data_dir]
    match_fields(manifest, "manifest", reproduction_argv=expected)
    match_fields(manifest["source"], "manifest source", commit=SOURCE_COMMIT, launch_sha256=LAUNCH_SHA256)
    match_fields(manifest["model_state"], "model state", model_seed=43, initialization="checkpoint",
                 sha256=MODEL_STATE_SHA256, checkpoint=dict(path=CHECKPOINT, sha256=CHECKPOINT_SHA256))


def verify_source(evidence, manifest):
    # The cluster regenerated the full launch digest. Only the relevant Git tree members are stored here.
    require((evidence / "source-full.sha256").read_text().split() == [SOURCE_FULL_SHA256, "-"],
            "Unexpected full source archive digest")
    require(SOURCE_FULL_SHA256 in (evidence / "launch/staging.log").read_text(), "Missing staged source digest")
    source = manifest["source"]["files"]
    require(len(source) == 27, "Unexpected diagnostic source file count")
    files = {**source, "tokenizer/tokenizer.json": manifest["data"]["tokenizer_sha256"]}
    expected_dirs = {str(Path(name).parent) for name in files} - {"."}
    original = read_gzip(evidence / "source.tar.gz")
    require(sha256(original) == SOURCE_EXPORT_SHA256, "Unexpected scoped Git archive digest")
    with tarfile.open(fileobj=io.BytesIO(original)) as archive:
        require(archive.pax_headers.get("comment") == SOURCE_COMMIT, "Git source archive commit mismatch")
        members = archive.getmembers()
        require(len(members) == len(files) + len(expected_dirs), "Unexpected Git source archive member count")
        require({m.name for m in members if m.isdir()} == expected_dirs and
                {m.name for m in members if m.isfile()} == files.keys(), "Unexpected Git source archive members")
        for name, digest in files.items():
            require(sha256(archive.extractfile(name).read()) == digest, f"Source hash mismatch: {name}")


def verify_checkpoint(evidence):
    audit = evidence / "checkpoint-audit"
    receipt = (audit / "receipt.json").read_bytes()
    require(sha256(receipt) == RECEIPT_SHA256, "Unexpected checkpoint audit receipt SHA-256")
    receipt = read_json(receipt)
    match_fields(receipt, "checkpoint receipt", status="pass", matrix="controls-10m", mode="l40s",
                 scope="single-backprop-checkpoint-provenance")
    original = receipt["verified_case"]
    match_fields(original, "checkpoint receipt", seed=43, case="backprop", path="seed-43/backprop",
                 updates=610, best_step=610)
    require(original["checksums"]["best.pt"] == CHECKPOINT_SHA256, "Checkpoint hash disagrees with its audit")
    require((audit / "submission.txt").read_text().strip() == AUDIT_JOB, "Unexpected checkpoint audit job")
    require(any(line.split()[:1] == [AUDIT_JOB] and line.split()[2:4] == ["COMPLETED", "0:0"]
                for line in read_gzip(audit / "sacct.txt.gz").decode().splitlines()), "Checkpoint audit job did not complete")
    checksums = dict(line.split()[::-1] for line in (audit / "inputs.sha256").read_text().splitlines())
    require(set(checksums) == set(AUDIT_CODE), "Unexpected checkpoint audit code inventory")
    for name, digest in checksums.items():
        require(sha256((audit / name).read_bytes()) == digest, f"Checkpoint audit input hash mismatch: {name}")


def verify_runtime_and_data(evidence, manifest):
    runtime = manifest["runtime"]
    match_fields(runtime, "runtime", device="cuda:0", system="Linux", torch="2.10.0+cu128", gpu="NVIDIA L40S",
                 cuda="12.8", compute_capability=[8, 9], gpu_memory_bytes=47803596800,
                 torch_threads=11, float32_matmul_precision="high")
    match_fields(read_json((evidence / "submission.json").read_bytes()), "submission", job_id=JOB)
    environment = (evidence / "environment.txt").read_text().splitlines()
    require(environment[:3] == [f"Slurm job {JOB}", "Allocated CPU threads 11", "ins038"],
            "Unexpected Slurm runtime environment")
    require("NVIDIA L40S" in read_gzip(evidence / "nvidia-smi.txt.gz").decode(), "Unexpected NVIDIA device")
    sacct = (evidence / "sacct.txt").read_text().strip().split("|")
    require(sacct[:3] == [JOB, "COMPLETED", "0:0"] and sacct[4] == environment[2] and sacct[6] != "Unknown",
            "Quality job did not complete successfully on the recorded node")

    data_bytes = (evidence / "data-manifest.json").read_bytes()
    require(sha256(data_bytes) == DATA_MANIFEST_SHA256, "Unexpected prepared-data manifest SHA-256")
    data = read_json(data_bytes)
    match_fields(manifest["data"], "frozen batch", source=TRAIN_FILE, first_row=0, row_count=8,
                 shape=[8, 2049], dtype="torch.int64", tensor_sha256=BATCH_TENSOR_SHA256,
                 manifest_sha256=DATA_MANIFEST_SHA256, tokenizer_sha256=data["tokenizer_sha256"],
                 files={TRAIN_FILE: data["files"][TRAIN_FILE]["sha256"]})


def verify_original_native_files(evidence, result_bytes):
    native = {
        "diagnostics/result.json": result_bytes,
        "diagnostics/manifest.json": (evidence / "manifest.json").read_bytes(),
        "nvidia-smi.txt": read_gzip(evidence / "nvidia-smi.txt.gz"),
        f"job-{JOB}.log": read_gzip(evidence / f"job-{JOB}.log.gz"),
        **{name: (evidence / name).read_bytes() for name in ("environment.txt", "launch.json", "submission.json")},
    }
    checksums = dict(line.split()[::-1] for line in (evidence / "native-files.sha256").read_text().splitlines())
    require(checksums == {name: sha256(content) for name, content in native.items()},
            "Original native file hashes do not match the cluster checksum record")


def verify(directory=HERE):
    """Return the validated original manifest, result, and descriptive paper comparison."""
    directory = Path(directory)
    evidence = directory / "evidence"
    try:
        inventory, inventory_sha256 = verify_inventory(directory, evidence)
        manifest = read_json((evidence / "manifest.json").read_bytes())
        result_bytes = read_gzip(evidence / "result.json.gz")
        result = read_json(result_bytes)
        verify_launch(evidence, manifest)
        verify_source(evidence, manifest)
        verify_checkpoint(evidence)
        verify_runtime_and_data(evidence, manifest)
        populations = verify_result(result, manifest)
        verify_original_native_files(evidence, result_bytes)
        page = PAPER_HTML.read_bytes()
        require(csv_text(page).encode() == (directory / PAPER_CSV).read_bytes(),
                "Figure 5 CSV disagrees with the published SVG")
        rows, trends = compare_paper(populations, paper_fits(page))
        require(inventory_sha256 == ARCHIVE_INVENTORY_SHA256, "Checksum does not match the original archive inventory")
    except (OSError, EOFError, KeyError, TypeError, AttributeError, IndexError, OverflowError,
            tarfile.TarError, zlib.error) as error:
        raise ValueError(f"Malformed quality archive: {error}") from error
    paper = dict(url="https://qlabs.sh/research/dust/#fig-5", svg_sha256=SVG_SHA256,
                 csv_sha256=inventory[PAPER_CSV], coordinate_precision=0.1 / 188.4)
    return dict(status="pass", manifest=manifest, result=result, comparison_rows=rows, trends=trends,
                limitations=LIMITATIONS.copy(), paper=paper, artifact_sha256=inventory,
                result_sha256=sha256(result_bytes))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: verify.py [ARCHIVE_DIRECTORY]")
    try:
        report = verify(*sys.argv[1:])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({name: report[name] for name in (
        "status", "result_sha256", "comparison_rows", "trends", "paper", "limitations")}, indent=2))
