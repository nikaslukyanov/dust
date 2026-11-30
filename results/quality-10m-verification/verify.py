"""Verify the saved seed-43 10M quality ladder and compare its cosines with Figure 5."""

import math
from pathlib import Path
from statistics import mean, stdev

from extract_figure5 import LAYER_TYPES, POPULATIONS

HERE = Path(__file__).resolve().parent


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
