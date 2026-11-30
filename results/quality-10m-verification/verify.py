"""Verify the saved seed-43 10M quality ladder and compare its cosines with Figure 5."""

from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev

from extract_figure5 import LAYER_TYPES, POPULATIONS

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2]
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
        require(ref >= 0 and est >= 0, f"{name}: negative norm")
        close(matrix["rel_norm"], est / ref if ref else None, f"{name} norm ratio")
        defined = cosine is not None and -1 <= cosine <= 1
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
    require([sample["seed"] for sample in samples] == SEEDS, f"{context}: wrong perturbation seeds")
    for sample in samples:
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
