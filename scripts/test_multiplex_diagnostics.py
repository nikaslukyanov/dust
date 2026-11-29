import hashlib
import json
import math
import os
import py_compile
import subprocess
import sys

import pytest
import torch

from gpu_diagnostics import ROOT, TOY_CONFIG, make_model


def cli(tmp_path, *args, source=ROOT, name='comparison'):
    output = tmp_path / name
    command = source / 'scripts/multiplex_diagnostics.py'
    run = subprocess.run([sys.executable, str(command), '--toy', '--output', str(output), *map(str, args)],
                         cwd=source, capture_output=True, text=True)
    return run, output


def read(path):
    return json.loads(path.read_text())



def small_comparison(tmp_path, **kwargs):
    return cli(tmp_path, '--methods', 'joint', '--passes', 2, **kwargs)


def untimed_evidence(output):
    manifest, result = read(output / 'manifest.json'), read(output / 'result.json')
    for state in result['frozen_states']:
        del state['capture']['host_ms'], state['capture']['cuda_event_ms']
    for cell in result['cells']:
        del cell['timing']
        for sample in cell['samples']:
            del sample['host_ms'], sample['cuda_event_ms']
    return {key: manifest[key] for key in ('source', 'runtime', 'data')}, result


def shadow_toy(directory):
    official = ROOT / 'new_implementation/toy.py'
    (directory / 'toy.py').write_text(f'''from pathlib import Path
__file__ = {str(official)!r}
exec(compile(Path(__file__).read_bytes(), __file__, 'exec'))
original_sequences = toy_sequences

def toy_sequences(*args, **kwargs):
    return original_sequences(*args, **kwargs).roll(1, dims=1)
''')


def test_inherited_pythonpath_preserves_untimed_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv('PYTHONPATH', raising=False)
    plain, plain_output = small_comparison(tmp_path, name='plain')
    assert plain.returncode == 0, plain.stderr
    inherited = tmp_path / 'inherited'
    inherited.mkdir()
    shadow_toy(inherited)
    monkeypatch.setenv('PYTHONPATH', str(inherited))
    shadowed, shadowed_output = small_comparison(tmp_path, name='shadowed')
    assert shadowed.returncode == 0, shadowed.stderr
    assert read(plain_output / 'manifest.json')['data'] == read(shadowed_output / 'manifest.json')['data']
    assert untimed_evidence(plain_output) == untimed_evidence(shadowed_output)


def test_cli_rejects_preloaded_foreign_project_module(tmp_path, monkeypatch):
    shadow_toy(tmp_path)
    (tmp_path / 'sitecustomize.py').write_text(f'import sys\n'
                                              f'sys.path.insert(0, {str(ROOT)!r})\n'
                                              f'import toy\n')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    run, output = small_comparison(tmp_path)
    assert run.returncode == 1, run.stderr
    assert 'toy' in run.stderr
    assert read(output / 'result.json')['status'] == 'failed'


def test_cli_rejects_checkout_source_drift(tmp_path):
    checkout = tmp_path / 'checkout'
    subprocess.run(['git', 'clone', '--quiet', '--shared', str(ROOT), str(checkout)], check=True)
    source_file = checkout / 'requirements.txt'
    source_file.write_text(source_file.read_text() + '\n')
    run, output = small_comparison(tmp_path, source=checkout)
    assert run.returncode == 1, run.stderr
    assert 'requirements.txt' in run.stderr
    assert read(output / 'result.json')['status'] == 'failed'


def write_archive(path, *pathspec):
    subprocess.run(['git', 'archive', '--format=tar', '-o', str(path), 'HEAD', *pathspec],
                   cwd=ROOT, check=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def staged_source(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    archive = tmp_path / 'source.tar'
    digest = write_archive(archive)
    subprocess.run(['tar', '-xf', str(archive), '-C', str(source)], check=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    (tmp_path / 'launch.json').write_text(json.dumps(dict(commit=commit, source_archive_sha256=digest)))
    return source


def test_cli_accepts_sealed_staging(tmp_path, staged_source):
    run, output = small_comparison(tmp_path, source=staged_source)
    assert run.returncode == 0, run.stderr
    manifest = read(output / 'manifest.json')
    launch = read(tmp_path / 'launch.json')
    assert manifest['source']['commit'] == launch['commit']
    assert manifest['source']['source_archive_sha256'] == launch['source_archive_sha256']
    assert manifest['source']['launch_sha256'] == hashlib.sha256((tmp_path / 'launch.json').read_bytes()).hexdigest()
    result = read(output / 'result.json')
    assert result['status'] == 'complete'
    assert result['source_after'] == manifest['source']


@pytest.mark.parametrize('change, reason', [
    ('stale commit', 'commit'),
    ('wrong digest', 'source_archive_sha256'),
    ('missing archive', 'source.tar'),
    ('missing launch', 'launch.json'),
    ('missing member', 'requirements.txt'),
    ('extracted drift', 'requirements.txt'),
])
def test_cli_rejects_unbound_staging(tmp_path, staged_source, change, reason):
    launch = tmp_path / 'launch.json'
    archive = tmp_path / 'source.tar'
    if change == 'stale commit':
        launch.write_text(json.dumps(dict(read(launch), commit='d98522039c6fc290e938f2a499b9b0a305a596e1')))
    elif change == 'wrong digest':
        launch.write_text(json.dumps(dict(read(launch), source_archive_sha256='0' * 64)))
    elif change == 'missing archive':
        archive.unlink()
    elif change == 'missing launch':
        launch.unlink()
    elif change == 'missing member':
        digest = write_archive(archive, '--', '.', ':(exclude)requirements.txt')
        launch.write_text(json.dumps(dict(read(launch), source_archive_sha256=digest)))
    elif change == 'extracted drift':
        source_file = staged_source / 'requirements.txt'
        source_file.write_text(source_file.read_text() + '\n')
    run, output = small_comparison(tmp_path, source=staged_source)
    assert run.returncode == 1, run.stderr
    assert reason in run.stderr
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert [cell['status'] for cell in result['cells']] == ['pending']


def write_stale_toy_bytecode(source):
    toy = source / 'new_implementation/toy.py'
    original = toy.read_bytes()
    times = toy.stat()
    altered = original.replace(b' + 3) % ALPHABET', b' + 4) % ALPHABET')
    assert altered != original and len(altered) == len(original)
    toy.write_bytes(altered)
    os.utime(toy, ns=(times.st_atime_ns, times.st_mtime_ns))
    py_compile.compile(toy, doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    toy.write_bytes(original)
    os.utime(toy, ns=(times.st_atime_ns, times.st_mtime_ns))


def test_cli_ignores_stale_timestamp_bytecode(tmp_path, staged_source):
    before, before_output = small_comparison(tmp_path, source=staged_source, name='plain')
    assert before.returncode == 0, before.stderr

    write_stale_toy_bytecode(staged_source)
    after, after_output = small_comparison(tmp_path, source=staged_source, name='stale-bytecode')
    assert after.returncode == 0, after.stderr
    assert read(before_output / 'manifest.json')['data'] == read(after_output / 'manifest.json')['data']
    assert untimed_evidence(before_output) == untimed_evidence(after_output)


def test_cli_rejects_startup_loaded_stale_bytecode(tmp_path, staged_source, monkeypatch):
    write_stale_toy_bytecode(staged_source)
    module_dir = staged_source / 'new_implementation'
    (tmp_path / 'sitecustomize.py').write_text(
        f'import sys\nsys.path.insert(0, {str(module_dir)!r})\nimport toy\n'
    )
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))

    run, output = small_comparison(tmp_path, source=staged_source)
    assert run.returncode == 1, run.stderr
    assert 'Project modules loaded before the diagnostic CLI started' in run.stderr
    assert 'toy' in run.stderr
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert [cell['status'] for cell in result['cells']] == ['pending']


def test_staged_dry_run_needs_no_source_seal_and_writes_no_bytecode(tmp_path, staged_source):
    (tmp_path / 'source.tar').unlink()
    (tmp_path / 'launch.json').unlink()
    run, output = cli(tmp_path, '--dry-run', source=staged_source)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)['mode'] == 'cpu-toy'
    assert not output.exists()
    assert not list(staged_source.rglob('__pycache__'))


@pytest.mark.parametrize('options, reason', [
    (['--layers', 0, 0], 'unique'),
    (['--layers', 4], '0 through 3'),
    (['--sigmas', 'nan'], 'finite'),
    (['--sigmas', 0], 'positive'),
    (['--methods', 'joint', 'joint'], 'unique'),
    (['--methods', 'separate/2', '--nrep', 4, '--passes', 4], 'divisible'),
    (['--methods', 'hadamard', '--nrep', 2, '--passes', 6], 'code'),
    (['--seeds', 1, 2], 'five'),
    (['--seeds', 1, 2, 3, 4, 4], 'unique'),
    (['--warmup', 2], 'three'),
    (['--reference-chunk', 9], 'between'),
    (['--checkpoint', 'missing-checkpoint.pt'], 'missing-checkpoint.pt'),
])
def test_bad_configuration_leaves_no_output(tmp_path, options, reason):
    run, output = cli(tmp_path, *options)
    assert run.returncode == 2
    assert reason in run.stderr
    assert not output.exists()


def test_dry_run_does_not_write_and_refuses_output_reuse(tmp_path):
    run, output = cli(tmp_path, '--dry-run', '--layers', 3, 0, '--sigmas', 0.4, 0.1, '--nrep', 2, 8,
                      '--methods', 'joint', 'hadamard')
    assert run.returncode == 0, run.stderr
    plan = json.loads(run.stdout)
    cells = plan['cells']
    assert len(cells) == 16
    assert [tuple(c[key] for key in ('nrep', 'layer', 'sigma', 'method')) for c in cells[:4]] == [
        (2, 3, 0.4, 'joint'), (2, 3, 0.4, 'hadamard'), (2, 3, 0.1, 'joint'), (2, 3, 0.1, 'hadamard'),
    ]
    assert not output.exists()
    output.mkdir()
    repeated, _ = cli(tmp_path)
    assert repeated.returncode == 2
    assert list(output.iterdir()) == []


@pytest.mark.parametrize('method, draws, directions, forwards, shrinkage', [
    ('separate', 8, 8, 16, 0.5),
    ('separate/2', 4, 4, 8, 0.5),
    ('joint', 8, 8, 8, 0.5),
    ('hadamard', 8, 2, 8, 1.0),
    ('rademacher', 8, 2, 8, 0.75),
])
def test_work_counts_match_native_suffix_calls_and_preserve_rng(monkeypatch, method, draws, directions,
                                                                 forwards, shrinkage):
    from multiplex_experiment import DUST, estimate, experiment_recipe, work_counts
    from toy import toy_sequences

    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=2)
    rows = toy_sequences(2, seed=2)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    forward_from = model.forward_from
    calls = []

    def counted(start, stream, x0, tokens, *args, **kwargs):
        calls.append((start, len(tokens)))
        return forward_from(start, stream, x0, tokens, *args, **kwargs)

    monkeypatch.setattr(model, 'forward_from', counted)
    estimator = DUST(model, experiment_recipe(2), seed=7)
    try:
        estimator.capture(x, y)
        old_gradients, _ = estimate(estimator, method, 3, 8)
        old_rng = estimator.generator.get_state()
        calls.clear()
        estimator.generator.manual_seed(10)
        with torch.inference_mode():
            estimator.capture(x, y)
            gradients, _ = estimate(estimator, method, 3, 8)
        assert torch.equal(estimator.generator.get_state(), old_rng)
        assert all(torch.equal(value, old_gradients[name]) for name, value in gradients.items())
    finally:
        estimator.close()

    work = work_counts(TOY_CONFIG, 2, 3, 2, 8, method)
    assert work['logical_suffix_rows'] == forwards
    assert work['batched_suffix_calls'] == forwards // 2
    assert calls == [(0, 2)] + [(3, 4)] * (forwards // 2)
    assert work['suffix_sequence_rows'] == sum(batch for _, batch in calls[1:])
    # One 64-wide block, 64 tokens per sequence, plus the 4096-column head.
    common = 2 * 128 * (12 * 64**2 + 64 * 4096)
    assert work['suffix_flops']['needed'] == forwards * (common + 4 * 2 * 2080 * 64)
    assert work['suffix_flops']['dense_executed'] == forwards * (common + 4 * 2 * 4096 * 64)
    for group in ('writers', 'hidden'):
        observed = work['per_group'][group]
        assert observed['applied_draw_rows'] == draws
        assert observed['independent_gaussian_directions'] == directions
        assert observed['independent_code_sequences'] == (2 if method in ('hadamard', 'rademacher') else 0)
        assert observed['centering_shrinkage'] == shrinkage


def test_signed_equal_matrix_mean_and_concatenated_cosine():
    from multiplex_experiment import block_groups, sample_quality

    groups = block_groups(0)
    attn, mlp, hidden = [site + '.weight' for site in groups['writers'] + groups['hidden']]
    reference = {attn: torch.tensor([[3., 0.]]), mlp: torch.tensor([[0., 1.]]), hidden: torch.zeros(1, 2)}
    estimate = {attn: torch.tensor([[-3., 0.]]), mlp: torch.tensor([[4., 1.]]), hidden: torch.ones(1, 2)}

    result = sample_quality(reference, estimate, 0)
    assert result['per_matrix'][attn]['cosine'] == -1
    assert result['per_matrix'][mlp]['cosine'] == pytest.approx(1 / math.sqrt(17))
    assert result['per_matrix'][hidden]['cosine'] is None
    assert result['per_matrix'][hidden]['rel_norm'] is None
    assert result['per_group']['writers']['cosine'] == pytest.approx((-1 + 1 / math.sqrt(17)) / 2)
    assert result['per_group']['layer']['cosine'] == result['per_group']['writers']['cosine']
    assert result['per_group']['hidden']['defined_matrices'] == 0
    assert result['legacy_concatenated_group_cosine']['writers'] == pytest.approx(-8 / math.sqrt(260))
    assert result['legacy_concatenated_group_cosine']['hidden'] is None

    zero_estimate = sample_quality(reference, {name: torch.zeros_like(g) for name, g in estimate.items()}, 0)
    assert zero_estimate['per_matrix'][attn]['cosine'] is None
    assert zero_estimate['per_matrix'][attn]['rel_norm'] == 0
    assert zero_estimate['per_group']['writers']['cosine'] is None


def test_strict_reference_restores_precision_grad_and_buffer_identity():
    from gpu_diagnostics import model_state_hash
    from multiplex_experiment import strict_reference
    from toy import toy_sequences

    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=2)
    rows = toy_sequences(2, seed=2)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    before = model_state_hash(model, include_nonpersistent_buffers=True)
    initial_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('medium')
    try:
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            gradients, settings = strict_reference(model, x, y, [3], chunk=1)
            assert torch.is_inference_mode_enabled()
            assert torch.is_autocast_enabled('cpu')
        assert torch.get_float32_matmul_precision() == 'medium'
    finally:
        torch.set_float32_matmul_precision(initial_precision)
    assert len(gradients) == 3
    assert all(name.startswith('transformer.h.3.') and value.dtype == torch.float32
               for name, value in gradients.items())
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    assert settings['float32_matmul_precision'] == 'highest'
    assert settings['autocast_enabled'] is False
    assert settings['valid_targets'] == 128
    assert model_state_hash(model, include_nonpersistent_buffers=True) == before
    model.cos.add_(1)
    assert model_state_hash(model, include_nonpersistent_buffers=True) != before


def test_cli_matrix_records_frozen_sources_checkpoint_and_seed_results(tmp_path):
    checkpoint = tmp_path / 'trained.pt'
    torch.save(make_model(TOY_CONFIG, torch.device('cpu'), seed=17).state_dict(), checkpoint)
    run, output = cli(tmp_path, '--checkpoint', checkpoint, '--include-initialized', '--layers', 3, 2,
                      '--methods', 'separate/2', 'hadamard', '--passes', 4, '--seeds', 15, 1, 9, 3, 8)
    assert run.returncode == 0, run.stderr
    manifest, result = read(output / 'manifest.json'), read(output / 'result.json')
    assert manifest['source']['commit'] == subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name in ('scripts/multiplex_diagnostics.py', 'new_implementation/multiplex_experiment.py'):
        assert manifest['source']['files'][name] == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert result['source_after'] == manifest['source']
    assert manifest['data']['shape'] == [8, 65]
    assert result['status'] == 'complete'
    assert len(result['cells']) == 8
    assert len(result['frozen_states']) == 2
    assert result['frozen_states'][0]['checkpoint'] is None
    assert result['frozen_states'][1]['checkpoint']['sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert result['frozen_states'][0]['model_state_sha256'] != result['frozen_states'][1]['model_state_sha256']
    for state in result['frozen_states']:
        assert state['model_state_sha256'] == state['model_state_sha256_after']
        assert state['batch_sha256'] == manifest['data']['tensor_sha256']
        assert state['reference']['float32_matmul_precision'] == 'highest'
        assert state['capture']['batched_forward_calls'] == 1
    for cell in result['cells']:
        assert cell['status'] == 'complete'
        assert cell['work']['logical_suffix_rows'] == 4
        assert [sample['seed'] for sample in cell['samples']] == [15, 1, 9, 3, 8]
        assert [sample['method_position'] for sample in cell['samples']] == (
            [0, 1, 0, 1, 0] if cell['method'] == 'separate/2' else [1, 0, 1, 0, 1])
        assert all(sample['cuda_event_ms'] is None for sample in cell['samples'])
        host = cell['timing']['host']
        raw_host = [sample['host_ms'] for sample in cell['samples']]
        assert host['min_ms'] == min(raw_host)
        assert host['median_ms'] == sorted(raw_host)[2]
        assert host['max_ms'] == max(raw_host)


    from gradient_check import reference_gradients
    from multiplex_experiment import DUST, estimate, experiment_recipe
    from toy import toy_sequences

    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=42).eval()
    rows = toy_sequences(8, 42)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    reference, _ = reference_gradients(model, x, y, chunk=1)
    name = 'transformer.h.3.attn.c_proj.weight'
    estimator = DUST(model, experiment_recipe(2))
    gradients = []
    try:
        estimator.capture(x, y)
        for seed in (15, 1, 9, 3, 8):
            estimator.generator.manual_seed(seed)
            estimate_by_name, _ = estimate(estimator, 'separate/2', 3, 4, 0.2)
            gradients.append(estimate_by_name[name].double() / y.numel())
    finally:
        estimator.close()
    stack = torch.stack(gradients)
    expected_variances = stack.var(0)
    first = result['cells'][0]
    observed = first['matrix_statistics'][name]
    assert observed['empirical_bias_norm'] == pytest.approx((stack.mean(0) - reference[name]).norm().item())
    assert observed['sample_variance_per_coordinate'] == pytest.approx(expected_variances.mean().item())
    assert observed['standard_error_norm'] == pytest.approx((expected_variances.sum().item() / 5) ** 0.5)
    cosines = [sample['per_matrix'][name]['cosine'] for sample in first['samples']]
    cosine_summary = first['summary']['per_matrix'][name]['cosine']
    assert cosine_summary['mean'] == pytest.approx(sum(cosines) / 5)
    assert cosine_summary['sample_sd'] == pytest.approx(
        (sum((value - cosine_summary['mean']) ** 2 for value in cosines) / 4) ** 0.5)


def test_bad_checkpoint_preserves_partial_matrix_on_failure(tmp_path):
    checkpoint = tmp_path / 'broken.pt'
    torch.save({'invalid': torch.ones(1)}, checkpoint)
    run, output = cli(tmp_path, '--checkpoint', checkpoint, '--include-initialized', '--methods', 'joint',
                      '--passes', 2)
    assert run.returncode == 1, run.stderr
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert [cell['status'] for cell in result['cells']] == ['complete', 'pending']
    assert result['error']['type'] == 'RuntimeError'
    assert len(result['cells'][0]['samples']) >= 5
    assert result['cells'][1]['samples'] == []


def test_failed_estimate_keeps_completed_seed_observations(tmp_path, monkeypatch):
    import multiplex_diagnostics as diagnostics
    import multiplex_experiment as experiment

    estimate = experiment.estimate
    calls = 0

    def fail_after_one_saved_seed(*args):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise FloatingPointError('injected estimate failure')
        return estimate(*args)

    monkeypatch.setattr(experiment, 'estimate', fail_after_one_saved_seed)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    output = tmp_path / 'failure'
    assert diagnostics.main(['--toy', '--output', str(output), '--methods', 'joint', '--passes', '2']) == 1
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    cell = result['cells'][0]
    assert cell['status'] == 'failed'
    assert cell['error']['type'] == 'FloatingPointError'
    assert [sample['seed'] for sample in cell['samples']] == [100]
    state = result['frozen_states'][0]
    assert state['model_state_sha256'] == state['model_state_sha256_after']
