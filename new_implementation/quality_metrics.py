from collections import defaultdict
import math
from statistics import mean, stdev

import torch

from groups import layer_of, param_group


def _matrix_types(gradients):
    types = {}
    for name in sorted(gradients):
        if gradients[name].ndim != 2:
            continue
        group = param_group(name)
        if group == 'writers':
            group = 'mlp_out' if '.mlp.' in name else 'attn_out'
        types[name] = 'mlp_in' if group == 'hidden' else group
    return types


def _matrices_by_type(matrix_types):
    by_type = defaultdict(list)
    for name, layer_type in matrix_types.items():
        by_type[layer_type].append(name)
    if 'mlp_in' in by_type and 'mlp_out' in by_type:
        by_type['mlp'] = by_type['mlp_in'] + by_type['mlp_out']
    return by_type


def _tensor_totals(reference, estimate):
    r, e = reference.flatten().double(), estimate.flatten().double()
    error = r - e
    return r.dot(r).item(), e.dot(e).item(), r.dot(e).item(), error.dot(error).item(), r.numel()


def _metrics(totals):
    ref_squared, est_squared, dot, squared_error, coordinates = totals
    ref_norm, est_norm = math.sqrt(ref_squared), math.sqrt(est_squared)
    relative_squared_error = squared_error / ref_squared if ref_squared else None
    cosine = dot / (ref_norm * est_norm) if ref_norm and est_norm else None
    return dict(
        cosine=min(max(cosine, -1), 1) if cosine is not None else None,
        rel_norm=est_norm / ref_norm if ref_norm else None, ref_norm=ref_norm, est_norm=est_norm,
        squared_error=squared_error, mse=squared_error / coordinates, coordinates=coordinates,
        relative_squared_error=relative_squared_error,
        relative_error=math.sqrt(relative_squared_error) if relative_squared_error is not None else None,
    )


def compare_tensor(reference, estimate):
    return _metrics(_tensor_totals(reference, estimate))


def _pooled_metrics(rows):
    return _metrics(tuple(map(sum, zip(*rows))))


def _matrix_comparisons(matrix_types, totals):
    matrices = {
        name: dict(layer_type=layer_type, layer=layer_of(name), **_metrics(totals[name]))
        for name, layer_type in matrix_types.items()
    }
    layer_types = {}
    for layer_type, names in _matrices_by_type(matrix_types).items():
        metrics = _pooled_metrics(totals[name] for name in names)
        cosines = [matrices[name]['cosine'] for name in names if matrices[name]['cosine'] is not None]
        metrics.update(cosine=mean(cosines) if cosines else None, defined_matrices=len(cosines),
                       total_matrices=len(names))
        layer_types[layer_type] = metrics
    return matrices, layer_types


def compare_matrices(reference, estimate):
    """Compare matrices and retain the equal-matrix-weighted layer-type cosine."""
    matrix_types = _matrix_types(reference)
    totals = {name: _tensor_totals(reference[name], estimate[name]) for name in matrix_types}
    return _matrix_comparisons(matrix_types, totals)


def _grouped(values, aggregate):
    groups = defaultdict(list)
    blocks = defaultdict(lambda: defaultdict(list))
    for name, value in values.items():
        group, block = param_group(name), layer_of(name)
        groups[group].append(value)
        if block is not None:
            blocks[str(block)][group].append(value)
    return dict(
        per_group={group: aggregate(rows) for group, rows in groups.items()},
        per_block={block: {group: aggregate(rows) for group, rows in by_group.items()}
                   for block, by_group in blocks.items()},
    )


def compare_gradients(reference, estimate):
    """Compare normalized gradient tensors once, then pool their statistics by group and block."""
    totals = {name: _tensor_totals(reference[name], estimate[name]) for name in sorted(reference)}
    matrices, layer_types = _matrix_comparisons(_matrix_types(reference), totals)
    return dict(**_grouped(totals, _pooled_metrics), per_matrix=matrices, per_layer_type=layer_types)


def grouped_statistics(statistics):
    def aggregate(rows):
        seed_count = rows[0]['seed_count']
        coordinates = sum(row['coordinates'] for row in rows)
        variance_sum = (sum(row['sample_variance_per_coordinate'] * row['coordinates'] for row in rows)
                        if seed_count > 1 else None)
        return dict(
            seed_count=seed_count, coordinates=coordinates,
            empirical_bias_norm=math.hypot(*(row['empirical_bias_norm'] for row in rows)),
            sample_variance_per_coordinate=variance_sum / coordinates if variance_sum is not None else None,
            standard_error_norm=math.sqrt(variance_sum / seed_count) if variance_sum is not None else None,
        )

    return _grouped(statistics, aggregate)


def _seed_summary(values):
    defined = [value for value in values if value is not None]
    n = len(defined)
    return dict(mean=mean(defined) if n else None, sample_sd=stdev(defined) if n > 1 else None, n=n)


ERROR_METRICS = ('squared_error', 'mse', 'relative_squared_error', 'relative_error', 'coordinates')


def summarize_matrix_samples(samples):
    def summarize(field, metrics):
        return {
            name: {metric: _seed_summary(sample[field][name][metric] for sample in samples) for metric in metrics}
            for name in samples[0][field]
        }

    return dict(
        per_matrix=summarize('per_matrix', ('cosine', 'rel_norm', 'ref_norm', 'est_norm', *ERROR_METRICS)),
        per_layer_type=summarize('per_layer_type', ('cosine', *ERROR_METRICS)),
    )


class MatrixStatistics:
    """Online statistics with one float64 running mean per selected tensor on CPU.

    Empirical bias compares the finite-seed mean to the reference. It includes sampling error
    and can be positive for an unbiased estimator.
    """

    def __init__(self, reference, *, matrices_only=True):
        self.reference = {name: tensor for name, tensor in reference.items() if not matrices_only or tensor.ndim == 2}
        self.seed_count = 0
        self.means = {}
        self.squared_deviations = {}

    def add(self, estimate):
        self.seed_count += 1
        for name in self.reference:
            value = estimate[name].detach().flatten().to(device='cpu', dtype=torch.float64, copy=True)
            if self.seed_count == 1:
                self.means[name] = value
                self.squared_deviations[name] = 0.0
                continue
            running_mean = self.means[name]
            delta = value.sub_(running_mean)
            running_mean.add_(delta, alpha=1 / self.seed_count)
            self.squared_deviations[name] += delta.dot(delta).item() * (self.seed_count - 1) / self.seed_count

    def summary(self):
        results = {}
        for name, running_mean in self.means.items():
            reference = self.reference[name].detach().flatten().to(device='cpu', dtype=torch.float64)
            coordinates = running_mean.numel()
            variance_sum = self.squared_deviations[name] / (self.seed_count - 1) if self.seed_count > 1 else None
            results[name] = dict(
                seed_count=self.seed_count,
                coordinates=coordinates,
                empirical_bias_norm=(running_mean - reference).norm().item(),
                sample_variance_per_coordinate=variance_sum / coordinates if variance_sum is not None else None,
                standard_error_norm=math.sqrt(variance_sum / self.seed_count) if variance_sum is not None else None,
            )
        return results


def _refine_minimum(objective, left, right):
    ratio = (math.sqrt(5) - 1) / 2
    a, b = right - ratio * (right - left), left + ratio * (right - left)
    fa, fb = objective(a), objective(b)
    for _ in range(60):
        if fa[0] <= fb[0]:
            right, b, fb = b, a, fa
            a = right - ratio * (right - left)
            fa = objective(a)
        else:
            left, a, fa = a, b, fb
            b = left + ratio * (right - left)
            fb = objective(b)
    return (a, fa) if fa[0] <= fb[0] else (b, fb)


def fit_population_cosines(points):
    """Fit c_max / sqrt(1 + c / K) to signed cosine observations by bounded least squares."""
    points = [(k, cosine) for k, cosine in points if cosine is not None and math.isfinite(cosine)]
    populations = [k for k, _ in points]
    cosines = [cosine for _, cosine in points]
    fit = dict(populations=populations, cosines=cosines, point_count=len(points), c_max=None, c=None,
               rmse=None, boundaries=[], weak_ceiling_coverage=None)
    if len(set(populations)) < 2:
        return dict(fit, status='unavailable', reason='Need two distinct complete populations with defined cosines.')

    largest = max(populations)
    ratios = [largest / k for k in populations]

    def objective(largest_basis):
        squared = largest_basis * largest_basis
        basis = [1 / math.sqrt(squared + (1 - squared) * ratio) for ratio in ratios]
        amplitude = sum(h * y for h, y in zip(basis, cosines)) / sum(h * h for h in basis)
        amplitude = min(largest_basis, max(0.0, amplitude))
        error = sum((amplitude * h - y)**2 for h, y in zip(basis, cosines))
        return error, amplitude

    smallest = min(populations)
    octaves = math.ceil(math.log2(largest / smallest))
    linear_grid = {i / 256 for i in range(257)}
    population_scale_grid = {1 / math.sqrt(1 + (smallest / largest) * 2**(i / 4))
                             for i in range(-40, 4 * octaves + 41)}
    grid = sorted(linear_grid | population_scale_grid)
    values = [objective(t) for t in grid]
    candidates = list(zip(grid, values))
    for i in range(1, len(grid) - 1):
        prev, current, following = (values[j][0] for j in (i - 1, i, i + 1))
        if current <= min(prev, following) and current < max(prev, following):
            candidates.append(_refine_minimum(objective, grid[i - 1], grid[i + 1]))
    candidates.append(_refine_minimum(objective, grid[0], grid[1]))
    candidates.append(_refine_minimum(objective, grid[-2], grid[-1]))
    t, (error, amplitude) = min(candidates, key=lambda candidate: candidate[1][0])
    fit['rmse'] = math.sqrt(error / len(points))
    if amplitude == 0:
        return dict(fit, status='unidentifiable', c_max=0.0, boundaries=['c_max=0'],
                    reason='The fitted curve is zero for every population.')

    ceiling = amplitude / t
    scale = largest * (1 - t * t) / (t * t)
    boundaries = [name for name, at_boundary in
                  (('c=0', scale == 0), ('c_max=1', math.isclose(ceiling, 1, abs_tol=1e-10, rel_tol=0)))
                  if at_boundary]
    return dict(fit, status='complete', reason=None, c_max=ceiling, c=scale, boundaries=boundaries,
                weak_ceiling_coverage=largest < scale)


def fit_quality_curves(reference, populations):
    complete = [row for row in populations if row['status'] == 'complete']
    return {
        layer_type: fit_population_cosines([
            (row['analytic_cost']['population_K'], row['summary']['per_layer_type'][layer_type]['cosine']['mean'])
            for row in complete
        ])
        for layer_type in _matrices_by_type(_matrix_types(reference))
    }
