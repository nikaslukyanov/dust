from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path.cwd()
ARTIFACTS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation'), str(ROOT / 'scripts')]

import torch

from dust import DUST, Recipe, make_model
from gradient_check import estimate_gradients, reference_gradients
from quality_metrics import MatrixStatistics, compare_gradients
from toy import TOY_CONFIG, toy_sequences

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def close(a, b):
    assert isclose(a, b, rel_tol=1e-10, abs_tol=1e-18), (a, b)

def row_digest(*tensors):
    return sha256(b''.join(t.contiguous().numpy().tobytes() for t in tensors)).hexdigest()

def metrics(ref, est):
    cross = torch.sum(ref * est).item()
    rr = torch.sum(torch.square(ref)).item()
    ee = torch.sum(torch.square(est)).item()
    ss = torch.sum(torch.square(est - ref)).item()
    return dict(coordinates=ref.numel(), squared_error=ss, mse=ss / ref.numel(),
                ref_norm=sqrt(rr), est_norm=sqrt(ee),
                rel_norm=sqrt(ee / rr) if rr else None,
                relative_squared_error=ss / rr if rr else None,
                relative_error=sqrt(ss / rr) if rr else None,
                cosine=cross / sqrt(rr * ee) if rr and ee else None)

def verify_values(actual, expected):
    for key, value in expected.items():
        if value is None:
            assert actual[key] is None, key
        else:
            close(actual[key], value)

def variance_metrics(ref, estimates):
    n = len(estimates)
    matrix = torch.stack(estimates)
    variance = torch.var(matrix, dim=0, correction=1)
    return dict(seed_count=n, coordinates=ref.numel(),
                empirical_bias_norm=torch.linalg.vector_norm(matrix.mean(dim=0) - ref).item(),
                sample_variance_per_coordinate=variance.mean().item(),
                standard_error_norm=sqrt(variance.sum().item() / n))

def flat(params, names):
    return torch.cat([params[name].reshape(-1).to(torch.float64) for name in names])

def check_cell(label, row_offset, checkpoint=None):
    path = ARTIFACTS / f'stock-{label}-{row_offset}'
    manifest, result, receipt = [read(path / f'{name}.json') for name in ('manifest', 'result', 'receipt')]
    assert result['status'] == 'complete'
    assert digest(path / 'manifest.json') == receipt['manifest_sha256'] == result['manifest_sha256']
    assert digest(path / 'result.json') == receipt['result_sha256']
    assert manifest['source'] == result['source_after']
    assert all(digest(ROOT / name) == checksum for name, checksum in manifest['source']['files'].items())
    assert result['model_state_sha256_after'] == manifest['model_state']['sha256']
    rows = torch.cat((toy_sequences(8, 42), toy_sequences(248, 43)))[row_offset:row_offset + 8]
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    batch = result['batch_after']
    assert batch['first_row'] == row_offset and batch['row_count'] == 8
    assert row_digest(rows) == batch['tensor_sha256'] == manifest['data']['tensor_sha256']
    assert row_digest(x, y) == batch['input_target_sha256'] == manifest['data']['input_target_sha256']
    assert manifest['runtime']['device'] == 'cpu'
    torch.set_float32_matmul_precision('high')
    model = make_model(TOY_CONFIG, torch.device('cpu'), 42).eval()
    if checkpoint:
        assert digest(checkpoint) == manifest['model_state']['checkpoint']['sha256']
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    reference, ref_loss = reference_gradients(model, x, y, chunk=1)
    assert result['quality']['reference']['float32_matmul_precision'] == 'highest'
    assert result['quality']['reference']['autocast_enabled'] is False
    close(result['quality']['reference']['loss'], ref_loss)
    population, = result['quality']['populations']
    settings = Recipe(**population['recipe'])
    estimator = DUST(model, settings, seed=42)
    observed_calls = Counter()
    original_losses = estimator.losses
    observed_draws = Counter()
    for_method = {'direct_errors': 1, 'head_error': 0, 'local_errors': 1, 'scalar_gradients': 0}

    def count_draws(method_name):
        original = getattr(estimator, method_name)
        draw_index = for_method[method_name]

        def counted(*args, **kwargs):
            value = original(*args, **kwargs)
            observed_draws[method_name] += args[draw_index] * (len(value) if method_name == 'local_errors' else 1)
            return value

        return counted

    def tracked_losses(x, y, resume=None, streams=None):
        observed_calls['all'] += 1
        if resume is None:
            observed_calls['full'] += 1
        return original_losses(x, y, resume, streams)
    obs = []
    hidden = [name for name in sorted(reference) if name.endswith('.mlp.c_fc.weight')]
    assert len(hidden) == 4
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(estimator, 'losses', tracked_losses))
            stack.enter_context(torch.inference_mode())
            for method_name in for_method:
                stack.enter_context(patch.object(estimator, method_name, count_draws(method_name)))
            for sample in population['samples']:
                observed_calls.clear()
                observed_draws.clear()
                estimates, clean_loss = estimate_gradients(estimator, x, y, seed=sample['seed'])
                close(sample['clean_loss'], clean_loss)
                assert sample['cuda_event_ms'] is None
                assert sample['host_ms'] > 0
                work = population['estimator_work']
                assert work['loss_forward_calls'] == observed_calls['all'] == 34
                assert work['full_loss_forward_calls'] == observed_calls['full'] == 18
                assert observed_draws == {'direct_errors': 34, 'head_error': 64, 'local_errors': 32, 'scalar_gradients': 8}
                assert work['total_draws'] == sum(observed_draws.values()) == 138
                assert work['extra_treatment_forward_calls'] == 0
                obs.append(estimates)
                for name in sample['per_matrix']:
                    verify_values(sample['per_matrix'][name], metrics(flat(reference, [name]), flat(estimates, [name])))
                for name in hidden:
                    block = str(int(name.split('.')[2]))
                    verify_values(sample['per_block'][block]['hidden'], metrics(flat(reference, [name]), flat(estimates, [name])))
                verify_values(sample['per_group']['hidden'], metrics(flat(reference, hidden), flat(estimates, hidden)))
                for role, suffix in (('q', '.attn.c_q.weight'), ('k', '.attn.c_k.weight'), ('v', '.attn.c_v.weight')):
                    names = [name for name in reference if name.endswith(suffix)]
                    verify_values(sample['per_group'][role], metrics(flat(reference, names), flat(estimates, names)))
    finally:
        estimator.close()
    for name, stat in population['matrix_statistics'].items():
        verify_values(stat, variance_metrics(flat(reference, [name]), [flat(est, [name]) for est in obs]))
    verify_values(population['group_statistics']['per_group']['hidden'],
                  variance_metrics(flat(reference, hidden), [flat(est, hidden) for est in obs]))
    for name in hidden:
        block = name.split('.')[2]
        verify_values(population['group_statistics']['per_block'][block]['hidden'],
                      variance_metrics(flat(reference, [name]), [flat(est, [name]) for est in obs]))
    print(f'{label}/{row_offset}: verified 3 seeds, all matrices, Q/K/V, hidden groups and blocks, 34/18 measured loss calls, 138 draws')

def check_known_vectors():
    first = 'transformer.h.0.mlp.c_fc.weight'
    second = 'transformer.h.1.mlp.c_fc.weight'
    reference = {first: torch.tensor([[3., 4.]]), second: torch.zeros((1, 2))}
    estimates = {first: torch.tensor([[0., 4.]]), second: torch.tensor([[1., 2.]])}
    observed = compare_gradients(reference, estimates)
    verify_values(observed['per_matrix'][first], dict(squared_error=9, mse=4.5, ref_norm=5,
                  est_norm=4, cosine=0.8, rel_norm=0.8, relative_squared_error=0.36, relative_error=0.6))
    verify_values(observed['per_matrix'][second], dict(squared_error=5, mse=2.5, cosine=None,
                  rel_norm=None, relative_squared_error=None, relative_error=None))
    zero_estimates = {first: torch.zeros((1, 2)), second: torch.zeros((1, 2))}
    verify_values(compare_gradients(reference, zero_estimates)['per_matrix'][first],
                  dict(cosine=None, rel_norm=0, relative_error=1, relative_squared_error=1))
    stats = MatrixStatistics(reference)
    for xy in [(1., 3.), (3., 3.), (5., 9.)]:
        stats.add({first: torch.tensor([xy]), second: reference[second]})
    verify_values(stats.summary()[first], dict(seed_count=3, coordinates=2, empirical_bias_norm=1,
                  sample_variance_per_coordinate=8, standard_error_norm=sqrt(16 / 3)))
    print('known vectors: direct squared error, relative norms, cosine null rules, sample variance, bias passed')

if __name__ == '__main__':
    check_known_vectors()
    ckpt = ARTIFACTS / 'toy-backprop' / 'best.pt'
    for offset in (0, 16):
        check_cell('init', offset)
        check_cell('trained', offset, ckpt)
