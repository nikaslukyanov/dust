import json
import math

import pytest
import torch

from gradient_check import compare


def matrix(x, y):
    return torch.tensor([[x, y]], dtype=torch.float32)


def test_layer_types_weight_each_defined_matrix_equally():
    from quality_metrics import compare_matrices

    first = 'transformer.h.0.mlp.c_proj.weight'
    second = 'transformer.h.1.mlp.c_proj.weight'
    zero_estimate = 'transformer.h.2.mlp.c_proj.weight'
    zero_reference = 'transformer.h.3.mlp.c_proj.weight'
    attention = 'transformer.h.0.attn.c_proj.weight'
    mlp_input = 'transformer.h.0.mlp.c_fc.weight'
    ref = {first: matrix(1, 0), second: matrix(10, 0), zero_estimate: matrix(1, 0),
           zero_reference: matrix(0, 0), attention: matrix(1, 0), mlp_input: matrix(2, 0),
           'resid_lambdas': torch.tensor([1.])}
    est = {**ref, second: matrix(-10, 0), mlp_input: matrix(-4, 0),
           zero_estimate: matrix(0, 0), zero_reference: matrix(1, 0)}
    matrices, types = compare_matrices(ref, est)
    assert 'resid_lambdas' not in matrices
    assert compare({first: ref[first], second: ref[second]}, {first: est[first], second: est[second]})[
        'per_group']['writers']['cosine'] == pytest.approx(-99 / 101)
    assert matrices[second] == dict(layer_type='mlp_out', layer=1, cosine=-1,
                                    rel_norm=1, ref_norm=10, est_norm=10, squared_error=400,
                                    mse=200, relative_squared_error=4, relative_error=2, coordinates=2)
    assert matrices[zero_estimate]['cosine'] is None
    assert matrices[zero_estimate]['rel_norm'] == 0
    assert matrices[zero_reference]['cosine'] is None
    assert matrices[zero_reference]['rel_norm'] is None
    mlp_out = types['mlp_out']
    assert (mlp_out['cosine'], mlp_out['defined_matrices'], mlp_out['total_matrices']) == (0, 2, 4)
    assert mlp_out['squared_error'] == 402
    assert mlp_out['coordinates'] == 8
    assert types['attn_out']['cosine'] == 1
    assert types['mlp_in']['cosine'] == -1
    assert types['mlp']['cosine'] == pytest.approx(-1 / 3)
    json.dumps([matrices, types], allow_nan=False)


def test_matrix_statistics_use_measured_gradient_mean_and_sample_variance():
    from quality_metrics import MatrixStatistics, compare_matrices, summarize_matrix_samples

    name = 'lm_head.weight'
    reference = {name: matrix(3, 0)}
    stats = MatrixStatistics(reference)
    samples = []
    for estimate in (matrix(3, 1), matrix(1, -1)):
        stats.add({name: estimate})
        per_matrix, per_layer_type = compare_matrices(reference, {name: estimate})
        samples.append(dict(per_matrix=per_matrix, per_layer_type=per_layer_type))
    report = stats.summary()[name]
    assert report == dict(seed_count=2, coordinates=2, empirical_bias_norm=1,
                          sample_variance_per_coordinate=2, standard_error_norm=pytest.approx(math.sqrt(2)))
    cosines = [3 / math.sqrt(10), 1 / math.sqrt(2)]
    summary = summarize_matrix_samples(samples)
    expected = dict(mean=pytest.approx(sum(cosines) / 2), n=2,
                    sample_sd=pytest.approx(abs(cosines[0] - cosines[1]) / math.sqrt(2)))
    assert summary['per_matrix'][name]['cosine'] == expected
    assert summary['per_layer_type']['head']['cosine'] == expected
    per_matrix, per_layer_type = compare_matrices(reference, {name: matrix(0, 0)})
    undefined = dict(per_matrix=per_matrix, per_layer_type=per_layer_type)
    one = summarize_matrix_samples([samples[0], undefined])
    assert one['per_matrix'][name]['cosine'] == dict(mean=pytest.approx(cosines[0]), n=1, sample_sd=None)
    none = summarize_matrix_samples([undefined, undefined])
    assert none['per_layer_type']['head']['cosine'] == dict(mean=None, n=0, sample_sd=None)


@pytest.mark.parametrize('populations, cosines, ceiling, scale, rmse', [
    ([1, 3, 9], [0.4, 0.8 / math.sqrt(2), 0.4 * math.sqrt(3)], 0.8, 3, 0),
    ([1, 9], [0.4, 0.4 * math.sqrt(3)], 0.8, 3, 0),
    ([1, 4, 16], [-0.05, 0.22, 0.46], 1, 79.7357, 0.09770315),
    ([1, 4, 16], [1 / math.sqrt(5), 1 / math.sqrt(2), 1 / math.sqrt(1.25)], 1, 4, 0),
    ([1, 4, 16], [0.75] * 3, 0.75, 0, 0),
    ([1, 100, 10_000, 100_000_000], [-0.42, 0.71, -0.19, 0.24],
     0.212276923, 23.8861262, 0.401870745),
])
def test_bounded_cosine_fit_preserves_signed_points(populations, cosines, ceiling, scale, rmse):
    from quality_metrics import fit_population_cosines

    fit = fit_population_cosines(list(zip(populations, cosines)))
    assert fit['status'] == 'complete'
    assert fit['populations'] == populations
    assert fit['cosines'] == cosines
    assert fit['point_count'] == len(populations)
    assert fit['c_max'] == pytest.approx(ceiling, abs=1e-7)
    assert fit['c'] == pytest.approx(scale, abs=1e-4)
    assert fit['rmse'] == pytest.approx(rmse, abs=1e-7)
    assert ('c=0' in fit['boundaries']) == (scale == 0)
    assert ('c_max=1' in fit['boundaries']) == (ceiling == 1)
    assert fit['weak_ceiling_coverage'] == (max(populations) < scale)


def test_cosine_fit_reports_unavailable_and_unidentifiable_curves():
    from quality_metrics import fit_population_cosines

    insufficient = fit_population_cosines([(256, 0.3)])
    assert insufficient['status'] == 'unavailable' and insufficient['point_count'] == 1
    assert insufficient['populations'] == [256] and insufficient['cosines'] == [0.3]
    assert all(insufficient[key] is None for key in ('c_max', 'c', 'rmse'))
    zero = fit_population_cosines([(256, -0.3), (1024, -0.4)])
    assert zero['status'] == 'unidentifiable' and zero['c_max'] == 0 and zero['c'] is None
    assert zero['rmse'] == pytest.approx(math.sqrt((0.3**2 + 0.4**2) / 2))
    json.dumps([insufficient, zero], allow_nan=False)


def test_direct_squared_error_and_zero_reference_conventions():
    from quality_metrics import compare_tensor

    report = compare_tensor(matrix(3, 4), matrix(0, 8))
    assert report == dict(cosine=0.8, rel_norm=1.6, ref_norm=5, est_norm=8,
                          squared_error=25, mse=12.5, relative_squared_error=1,
                          relative_error=1, coordinates=2)
    report = compare_tensor(matrix(0, 0), matrix(3, 4))
    assert report == dict(cosine=None, rel_norm=None, ref_norm=0, est_norm=5,
                          squared_error=25, mse=12.5, relative_squared_error=None,
                          relative_error=None, coordinates=2)
    near = torch.tensor([1e10, 1.], dtype=torch.float64)
    assert compare_tensor(near, torch.tensor([1e10, 2.], dtype=torch.float64))['squared_error'] == 1


def test_group_and_block_metrics_pool_error_across_coordinates():
    from quality_metrics import MatrixStatistics, compare_gradients, grouped_statistics

    first = 'transformer.h.0.mlp.c_fc.weight'
    second = 'transformer.h.1.mlp.c_fc.weight'
    reference = {first: matrix(3, 4), second: torch.tensor([[0.], [2.], [0.]])}
    estimate = {first: matrix(0, 8), second: torch.tensor([[0.], [0.], [0.]])}
    report = compare_gradients(reference, estimate)
    hidden = report['per_group']['hidden']
    assert hidden['coordinates'] == 5
    assert hidden['mse'] == pytest.approx(29 / 5)
    assert hidden['relative_squared_error'] == pytest.approx(1)
    assert hidden['cosine'] == pytest.approx(4 / math.sqrt(29))
    assert report['per_block']['1']['hidden']['cosine'] is None
    assert report['per_block']['0']['hidden']['squared_error'] == 25
    assert report['per_layer_type']['mlp_in']['cosine'] == pytest.approx(0.8)
    stats = MatrixStatistics(reference)
    stats.add(estimate)
    stats.add(reference)
    grouped = grouped_statistics(stats.summary())
    assert grouped['per_group']['hidden']['empirical_bias_norm'] == pytest.approx(math.sqrt(29) / 2)
    assert grouped['per_group']['hidden']['sample_variance_per_coordinate'] == pytest.approx(29 / 10)
    assert grouped['per_block']['1']['hidden']['sample_variance_per_coordinate'] == pytest.approx(2 / 3)
