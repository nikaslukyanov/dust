from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def cli(*args, script='gpu_diagnostics.py', env=None):
    return subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / script), *map(str, args)],
        env=env,
        cwd=ROOT, text=True, capture_output=True, check=False,
    )


def read_json(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize(('name', 'count', 'bf16', 'torch_version', 'cuda', 'error'), [
    ('NVIDIA GeForce RTX 3090', 1, True, '2.10.0+cu128', '12.8', None),
    ('NVIDIA L40S', 1, True, '2.10.0+cu128', '12.8', 'RTX 3090'),
    ('NVIDIA GeForce RTX 3090', 2, True, '2.10.0+cu128', '12.8', 'exactly one'),
    ('NVIDIA GeForce RTX 3090', 1, False, '2.10.0+cu128', '12.8', 'bfloat16'),
    ('NVIDIA GeForce RTX 3090', 1, True, '2.10.0+cu126', '12.6', 'CUDA 12.8'),
    ('NVIDIA GeForce RTX 3090', 1, True, '2.9.0+cu128', '12.8', 'PyTorch 2.10.0'),
])
def test_frozen_runtime_requires_the_declared_single_bf16_gpu(
    monkeypatch, name, count, bf16, torch_version, cuda, error,
):
    import torch

    from gpu_diagnostics import diagnostic_runtime

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name=name, total_memory=2**34))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (8, 6))
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **_: bf16)
    monkeypatch.setattr(torch, '__version__', torch_version)
    monkeypatch.setattr(torch.version, 'cuda', cuda)
    execution = dict(float32_matmul_precision='high')
    plan = dict(mode='cuda', expected_gpu='NVIDIA GeForce RTX 3090', execution=execution)
    if error:
        with pytest.raises(ValueError, match=error):
            diagnostic_runtime(False, plan)
    else:
        runtime = diagnostic_runtime(False, plan)
        assert (runtime['gpu'], runtime['gpus'], runtime['bf16_supported'], runtime['cuda']) == (name, 1, True, cuda)
        with pytest.raises(ValueError, match='L40S'):
            diagnostic_runtime(False, dict(mode='l40s', execution=execution))
        name = 'NVIDIA L40S'
        legacy = diagnostic_runtime(False, dict(mode='l40s', execution=execution))
        declared = diagnostic_runtime(False, dict(mode='l40s', expected_gpu=name, execution=execution))
        assert legacy['gpu'] == name
        assert declared == dict(legacy, gpus=1, bf16_supported=True)


def test_profile_toy_writes_evidence(tmp_path):
    output = tmp_path / 'toy profile'
    run = cli('profile', '--toy', '--output', output, '--warmup', 1, '--repeats', 2, '--active', 2)
    assert run.returncode == 0, run.stderr
    manifest = read_json(output / 'manifest.json')
    result = read_json(output / 'result.json')

    assert manifest['runtime']['device'] == 'cpu'
    assert manifest['runtime']['float32_matmul_precision'] == 'high'
    assert isinstance(manifest['runtime']['deterministic_algorithms'], bool)
    assert isinstance(manifest['runtime']['cuda_matmul_allow_tf32'], bool)
    assert set(manifest['runtime']['cudnn']) == {'enabled', 'deterministic', 'benchmark', 'allow_tf32'}
    assert all(isinstance(flag, bool) for flag in manifest['runtime']['cudnn'].values())
    assert manifest['config']['batch_size'] == 8
    assert manifest['recipes'][0]['scale'] == 1
    assert manifest['data']['shape'] == [8, 65]
    assert len(manifest['data']['tensor_sha256']) == 64
    assert result['model_state_sha256_after'] == manifest['model_state']['sha256']
    assert result['status'] == 'complete'
    profile = result['profile']
    ordinary = profile['ordinary_timing']
    assert ordinary['warmup_discarded'] == 1
    assert len(ordinary['host_ms']) == 2
    assert ordinary['host_p10_ms'] <= ordinary['host_median_ms'] <= ordinary['host_p90_ms']
    assert ordinary['cuda_event_ms'] == []
    assert profile['mfu']['needed'] is None
    assert 'CUDA' in profile['mfu']['reason']
    phase_names = {
        'clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars',
    }
    assert set(profile['synchronized_phase_timing']['seconds']) == phase_names
    phases = profile['profiler']['phases']
    assert set(phases) == phase_names | {'readout'}
    for phase in phases.values():
        assert phase['count'] == 2
        assert phase['cpu_total_us'] > 0
        assert set(phase) == {'count', 'cpu_total_us', 'device_span_us'}
        assert phase['device_span_us'] is None
    assert manifest['schema_version'] == result['schema_version'] == 2
    assert profile['profiler']['sdpa']['operators']['aten::scaled_dot_product_attention'] > 0
    assert 'Self CPU' in (output / result['artifacts']['table']).read_text()
    with (output / result['artifacts']['trace']).open() as trace:
        assert sum(bool(re.search(r'"name"\s*:\s*"dust/clean"', line)) for line in trace) == 2
    assert profile['profiler']['record_shapes'] is False
    assert profile['profiler']['profile_memory'] is False


def test_profile_rejects_nonfinite_checkpoint(tmp_path):
    import torch
    from gpu_diagnostics import TOY_CONFIG, make_model

    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=42)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float('nan')
    checkpoint = tmp_path / 'nonfinite.pt'
    torch.save(model.state_dict(), checkpoint)
    output = tmp_path / 'profile'
    run = cli('profile', '--toy', '--output', output, '--checkpoint', checkpoint,
              '--warmup', 0, '--repeats', 1)
    result = read_json(output / 'result.json')
    assert (run.returncode, result['status']) == (1, 'failed')
    assert result['error']['type'] == 'FloatingPointError'
    assert 'Non-finite clean loss' in run.stderr
    manifest = read_json(output / 'manifest.json')
    assert manifest['model_state']['checkpoint']['path'] == str(checkpoint)
    assert not (output / 'trace.json').exists()


@pytest.mark.parametrize('cuda_span', [48.0, None], ids=['cuda-annotation', 'missing-cuda-annotation'])
def test_profiler_phase_totals_use_separate_cpu_and_cuda_annotations(tmp_path, monkeypatch, cuda_span):
    import torch
    import gpu_diagnostics as diagnostics

    device = torch.autograd.DeviceType
    averages = [
        SimpleNamespace(key='dust/clean', count=2, device_type=device.CPU,
                        cpu_time_total=60.0, device_time_total=12.0),
    ]
    if cuda_span is not None:
        averages.append(SimpleNamespace(key='dust/clean', count=2, device_type=device.CUDA,
                                        cpu_time_total=0.0, device_time_total=48.0))
    profiler = SimpleNamespace(key_averages=lambda: averages, events=lambda: ())

    def profile_estimate(*args, trace_path, **kwargs):
        trace_path.touch()
        return 'test profiler', profiler

    estimator = SimpleNamespace(estimate=lambda x, y: ({'head': torch.ones(1)}, 1, 1.0),
                                close=lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(diagnostics, 'DUST', lambda *args, **kwargs: estimator)
    monkeypatch.setattr(diagnostics, 'profile_estimate', profile_estimate)
    args = diagnostics.parse_args(['profile', '--output', str(tmp_path), '--warmup', '0',
                                   '--repeats', '1', '--active', '2'])
    result = {'artifacts': {}}
    diagnostics.run_profile(args, None, SimpleNamespace(is_cuda=True), None,
                            diagnostics.diagnostic_plan(args)['recipes'][0], result)
    assert result['profile']['profiler']['phases'] == {
        'clean': {'count': 2, 'cpu_total_us': 60.0, 'device_span_us': cuda_span},
    }


def test_profile_dry_run_leaves_no_output(tmp_path):
    output = tmp_path / 'plan'
    run = cli('profile', '--output', output, '--dry-run')
    assert run.returncode == 0, run.stderr
    plan = json.loads(run.stdout)
    assert plan['config']['sequence_len'] == 2048
    assert plan['recipes'][0]['population'] == 256
    assert plan['recipes'][0]['analytic_cost']['flops_total_executed'] > 0
    assert plan['options'] == {'warmup': 3, 'repeats': 5, 'active': 1}
    assert not output.exists()


def test_profile_refuses_nonempty_output(tmp_path):
    marker = tmp_path / 'manifest.json'
    marker.write_text('previous run')
    run = cli('profile', '--output', tmp_path, '--toy')
    assert run.returncode != 0
    assert 'nonempty' in run.stderr
    assert marker.read_text() == 'previous run'
    assert list(tmp_path.iterdir()) == [marker]


@pytest.mark.parametrize('args', [
    ('--repeats', 0), ('--active', 0), ('--warmup', -1), ('--seed', -1),
    ('--populations', 256), ('--toy', '--data-dir', 'somewhere'),
])
def test_profile_rejects_invalid_options_before_creating_output(tmp_path, args):
    output = tmp_path / 'invalid'
    run = cli('profile', '--output', output, *args)
    assert run.returncode != 0
    assert 'error:' in run.stderr
    assert not output.exists()


def test_quality_toy_writes_raw_samples_and_summary(tmp_path):
    output = tmp_path / 'quality'
    run = cli('quality', '--output', output, '--toy', '--scales', 1, 2, '--seeds', 10, 20)
    assert run.returncode == 0, run.stderr
    manifest = read_json(output / 'manifest.json')
    result = read_json(output / 'result.json')
    assert [entry['scale'] for entry in manifest['recipes']] == [1, 2]
    assert manifest['execution']['float32_matmul_precision'] == 'high'
    assert result['status'] == 'complete'
    assert result['model_state_sha256_after'] == manifest['model_state']['sha256']
    quality = result['quality']
    assert quality['reference']['float32_matmul_precision'] == 'highest'
    assert quality['reference']['chunk'] == 1
    assert quality['reference']['loss'] > 0
    assert quality['timing']['warmup'] == manifest['options']['warmup'] == 1
    assert quality['reference']['valid_targets'] == 512
    assert quality['reference']['autocast_enabled'] is False
    assert quality['reference']['cuda_memory'] is None
    assert result['source_after'] == manifest['source']
    assert result['batch_after']['input_target_sha256'] == manifest['data']['input_target_sha256']
    assert read_json(output / 'receipt.json') == dict(
        schema_version=1, manifest_sha256=hashlib.sha256((output / 'manifest.json').read_bytes()).hexdigest(),
        result_sha256=hashlib.sha256((output / 'result.json').read_bytes()).hexdigest(),
    )
    assert 'new_implementation/quality_metrics.py' in manifest['source']['files']
    planner = 'scripts/campaign_matrix.py'
    assert manifest['source']['files'][planner] == hashlib.sha256((ROOT / planner).read_bytes()).hexdigest()
    assert quality['fit_by_layer_type']['head']['populations'] == [
        row['analytic_cost']['population_K'] for row in quality['populations']
    ]
    assert [row['scale'] for row in quality['populations']] == [1, 2]
    for row in quality['populations']:
        assert row['status'] == 'complete'
        assert [sample['seed'] for sample in row['samples']] == [10, 20]
        for sample in row['samples']:
            assert sample['clean_loss'] > 0
            assert sample['host_ms'] > 0
            assert sample['cuda_event_ms'] is None
            assert sample['cuda_memory'] is None
            assert sample['per_matrix']['lm_head.weight']['layer_type'] == 'head'
            assert sample['per_layer_type']['head']['cosine'] == sample['per_matrix']['lm_head.weight']['cosine']
            head = sample['per_group']['head']
            assert head['coordinates'] > 0
            assert head['mse'] == pytest.approx(head['squared_error'] / head['coordinates'])
        assert row['estimator_work']['total_draws'] == row['analytic_cost']['total_draws']
        assert row['estimator_work']['loss_forward_calls'] == 17 + row['analytic_cost']['direct_forwards'] // 2
        assert row['estimator_work']['extra_treatment_forward_calls'] == 0
        assert result['manifest_sha256'] == hashlib.sha256((output / 'manifest.json').read_bytes()).hexdigest()
        assert row['summary']['per_group']['head']['cosine']['sample_sd'] > 0
        assert row['summary']['per_layer_type']['head']['cosine']['n'] == 2
        assert row['matrix_statistics']['lm_head.weight']['seed_count'] == 2


def test_quality_summary_uses_sample_sd_over_seeds():
    from gpu_diagnostics import summarize_quality

    samples = [
        dict(seed=0, clean_loss=3, per_group={'head': dict(cosine=0.25, rel_norm=1, ref_norm=4, est_norm=4)}),
        dict(seed=1, clean_loss=5, per_group={'head': dict(cosine=0.50, rel_norm=2, ref_norm=4, est_norm=8)}),
        dict(seed=2, clean_loss=7, per_group={'head': dict(cosine=0.75, rel_norm=3, ref_norm=4, est_norm=12)}),
    ]
    assert summarize_quality(samples) == dict(
        clean_loss=dict(mean=5, sample_sd=2),
        per_group={'head': dict(
            cosine=dict(mean=0.5, sample_sd=0.25), rel_norm=dict(mean=2, sample_sd=1),
            ref_norm=dict(mean=4, sample_sd=0), est_norm=dict(mean=8, sample_sd=4),
        )},
    )


def test_quality_rejects_aliased_perturbation_seeds(tmp_path):
    output = tmp_path / 'aliased seeds'
    run = cli('quality', '--toy', '--output', output, '--scales', 1, '--seeds', 0, 2**32)
    assert run.returncode == 2, run.stderr
    assert '--seeds' in run.stderr
    assert not output.exists()


@pytest.mark.parametrize('completed_before_oom', [0, 1])
def test_quality_oom_reports_unavailable_and_removes_hooks(tmp_path, monkeypatch, completed_before_oom):
    import torch
    import gpu_diagnostics as diagnostics

    output = tmp_path / 'oom'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    estimators = []
    first_calls = 0

    def reference(model, x, y, *, precision, chunk, **kwargs):
        assert precision == 'fp32' and chunk == 1
        planned = read_json(output / 'result.json')['quality']['populations']
        assert [row['status'] for row in planned] == ['pending'] * 3
        return {'lm_head.weight': torch.tensor([[1., 2.]])}, 2.0

    def estimate(estimator, x, y, *, seed):
        nonlocal first_calls
        assert torch.get_float32_matmul_precision() == 'high'
        assert torch.is_inference_mode_enabled()
        estimators.append(estimator)
        if estimator.settings.embedding == 2:
            first_calls += 1
            if first_calls == (1 if completed_before_oom == 0 else 3):
                raise torch.cuda.OutOfMemoryError('test OOM')
        return {'lm_head.weight': torch.tensor([[1., 2.]])}, 3.0

    monkeypatch.setattr(diagnostics, 'reference_gradients', reference)
    monkeypatch.setattr(diagnostics, 'estimate_gradients', estimate)
    assert diagnostics.main(['quality', '--toy', '--output', str(output), '--scales', '1', '2', '4']) == 1
    result = read_json(output / 'result.json')
    assert result['status'] == 'partial'
    assert not (output / 'receipt.json').exists()
    first, *complete = result['quality']['populations']
    assert first['status'] == 'unavailable'
    assert first['recipe'] == read_json(output / 'manifest.json')['recipes'][0]['recipe']
    assert first['error'] == {'type': 'OutOfMemoryError', 'message': 'test OOM'}
    assert len(first['samples']) == completed_before_oom
    assert all(row['status'] == 'complete' and len(row['samples']) == 3 for row in complete)
    fit = result['quality']['fit_by_layer_type']['head']
    assert fit['populations'] == [row['analytic_cost']['population_K'] for row in complete]
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for estimator in estimators for module in estimator.modules.values())


def test_quality_warmup_reseeds_and_excludes_warmup_timing(tmp_path, monkeypatch):
    import torch
    import gpu_diagnostics as diagnostics

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(diagnostics, 'reference_gradients',
                        lambda *a, **kw: ({'lm_head.weight': torch.tensor([[1., 0.]])}, 2.0))
    calls = []

    def estimate(estimator, x, y, *, seed):
        assert torch.is_inference_mode_enabled()
        calls.append(seed)
        return {'lm_head.weight': torch.tensor([[float(seed), 1.]])}, 3.0

    monkeypatch.setattr(diagnostics, 'estimate_gradients', estimate)
    results = []
    for warmup in (1, 0):
        elapsed = iter([900] * warmup + [10, 20])

        @contextmanager
        def timer(meters):
            yield
            meters.record_step(next(elapsed))

        monkeypatch.setattr(diagnostics, 'measure', timer)
        calls.clear()
        output = tmp_path / str(warmup)
        argv = ['quality', '--toy', '--output', str(output), '--scales', '1', '--seeds', '4', '9',
                '--warmup', str(warmup)]
        assert diagnostics.main(argv) == 0
        assert calls == [4] * warmup + [4, 9]
        row, = read_json(output / 'result.json')['quality']['populations']
        timing = row.pop('timing')
        assert timing['host_median_ms'] == 15
        assert timing['host_p10_ms'] == 11
        assert timing['host_p90_ms'] == 19
        assert [sample['host_ms'] for sample in row['samples']] == [10, 20]
        results.append(row)
    assert results[0] == results[1]


def test_stock_quality_cost_axes(tmp_path):
    import gpu_diagnostics as diagnostics

    args = diagnostics.parse_args(['quality', '--output', str(tmp_path), '--populations', '256'])
    cost = diagnostics.diagnostic_plan(args)['recipes'][0]['analytic_cost']
    assert cost['population_K'] == cost['direct_forwards'] == 256
    assert cost['total_draws'] == 1616
    assert cost['flops_total'] == 268_673_424_031_744
    assert cost['flops_total_executed'] == 355_760_731_062_272
    assert cost['flops_clean_forward'] == 1_116_876_046_336
    assert cost['flops_clean_forward_executed'] == 1_443_109_011_456
    assert cost['forward_equivalents'] == pytest.approx(240.55796067356655)
    assert cost['forward_equivalents_executed'] == pytest.approx(246.52380952380952)


def test_quality_10m_plan_uses_shipped_recipes(tmp_path):
    from dust import recipe

    output = tmp_path / '10M plan'
    run = cli('quality', '--output', output, '--recipe-tokens', '10M', '--dry-run')
    assert run.returncode == 0, run.stderr
    plan = json.loads(run.stdout)
    populations = (256, 1024, 4096, 16384)
    assert plan['options']['recipe_tokens'] == '10M'
    assert [row['population'] for row in plan['recipes']] == list(populations)
    assert [row['recipe'] for row in plan['recipes']] == [asdict(recipe('10M', k)) for k in populations]
    largest = plan['recipes'][-1]['recipe']
    assert largest['writers'] == largest['hidden'] == [2176, 1792, 896, 512, 384, 256, 128, 128]
    assert largest['hubs'] == [768, 640, 512, 256, 256, 256, 256, 256]
    assert largest['gamma'] == 0.99
    assert not output.exists()


def test_quality_10m_runtime_uses_planned_recipe_and_cost(tmp_path, monkeypatch):
    import torch
    import gpu_diagnostics as diagnostics
    from dust import GPTConfig, make_model, recipe

    args = diagnostics.parse_args(['quality', '--output', str(tmp_path), '--recipe-tokens', '10M',
                                   '--populations', '16384', '--seeds', '4', '9', '--warmup', '0'])
    plan = diagnostics.diagnostic_plan(args)
    config = replace(GPTConfig(), sequence_len=8, vocab_size=256, n_embd=64, n_head=2, n_kv_head=2)
    model = make_model(config, torch.device('cpu'), args.seed).eval()
    x = torch.zeros((1, 8), dtype=torch.long)
    gradients = {'lm_head.weight': torch.tensor([[1., 2.]])}
    monkeypatch.setattr(diagnostics, 'reference_gradients', lambda *a, **kw: (gradients, 2.0))
    observed = []

    def estimate(estimator, x, y, *, seed):
        observed.append((estimator.settings, seed))
        return gradients, 3.0

    monkeypatch.setattr(diagnostics, 'estimate_gradients', estimate)
    assert diagnostics.run_quality(args, model, x, x, plan, {})
    expected = recipe('10M', 16384)
    assert observed == [(expected, 4), (expected, 9)]
    row, = read_json(tmp_path / 'result.json')['quality']['populations']
    assert row['status'] == 'complete'
    assert row['recipe'] == asdict(expected)
    assert row['analytic_cost'] == plan['recipes'][0]['analytic_cost']
    assert row['analytic_cost']['population_K'] == 16384


@pytest.mark.parametrize('argv, paired, digest', [
    ('profile', False, 'f480be477659e49840ed9ded7f00dae0ae0dc967deb9ef11b013b2bd5c605c6a'),
    ('quality', False, '85e74d82d9d96459cf596968c2a8c4ed4f3e413beeb502034de7087284756860'),
    ('quality --recipe-tokens 1M', False, '85e74d82d9d96459cf596968c2a8c4ed4f3e413beeb502034de7087284756860'),
    ('calibrate --case stock', False, '616938c5bff11263509869a47bc0ac70a0b552530f501cc5ddb5e73234d9a41c'),
    ('calibrate --case matched', False, 'b5f4aa3beac3b3b3d8e9badeb261abe77e45ce987b6b18ec4c35957d441d6ea3'),
    ('calibrate --case split', False, 'f8b23aa91481c2d5decf9dd2d0ac76f4d9b553f1a7dff30947e693ffc8bad01f'),
    ('calibrate --case hadamard', False, 'fb8f02e7fc4e9be4300c4f04bf2ba0e5b652e5d41e0c272261c070d98d823351'),
    ('calibrate --case rademacher', False, '03ede7c002ce708980833fee831a89f1858aab587c06f53f9a3c1c63f02b25f5'),
    ('--case split --nsys /dust-diagnostic-compatibility/nsys --warmup 0 --repeats 2', True,
     '5d9f7d3237f0074d11fd15a43765ca572e35cc3bce74d478f693af1089fbaa94'),
])
def test_diagnostic_legacy_dry_run_plan_bytes(argv, paired, digest):
    from gpu_diagnostics import diagnostic_plan, parse_args

    common = ['--output', '/dust-diagnostic-compatibility/output',
              '--data-dir', '/dust-diagnostic-compatibility/data',
              '--checkpoint', '/dust-diagnostic-compatibility/checkpoint.pt']
    plan = diagnostic_plan(parse_args([*argv.split(), *common], paired=paired))
    assert hashlib.sha256((json.dumps(plan, indent=2) + '\n').encode()).hexdigest() == digest


@pytest.mark.parametrize('argv, paired', [
    (['profile'], False),
    (['calibrate', '--case', 'stock'], False),
    (['capture-nsys', '--case', 'stock'], False),
    (['--case', 'stock'], True),
])
def test_recipe_tokens_is_quality_only(tmp_path, capsys, argv, paired):
    from gpu_diagnostics import parse_args

    output = tmp_path / 'invalid'
    with pytest.raises(SystemExit) as error:
        parse_args([*argv, '--output', str(output), '--recipe-tokens', '10M'], paired=paired)
    assert error.value.code == 2
    assert 'unrecognized arguments: --recipe-tokens 10M' in capsys.readouterr().err
    assert not output.exists()


def test_quality_rejects_toy_10m_recipe_before_creating_output(tmp_path):
    output = tmp_path / 'invalid'
    run = cli('quality', '--output', output, '--toy', '--recipe-tokens', '10M')
    assert run.returncode == 2
    assert '--recipe-tokens 10M requires GPU diagnostics' in run.stderr
    assert not output.exists()


def test_checkpoint_loading_is_strict(tmp_path):
    import torch

    checkpoint = tmp_path / 'bad checkpoint.pt'
    torch.save({}, checkpoint)
    output = tmp_path / 'strict'
    run = cli('quality', '--output', output, '--toy', '--checkpoint', checkpoint)
    assert run.returncode == 1
    assert 'Missing key(s)' in run.stderr
    result = read_json(output / 'result.json')
    assert result['status'] == 'failed'
    manifest = read_json(output / 'manifest.json')
    assert manifest['model_state']['initialization'] == 'checkpoint'
    assert len(manifest['model_state']['checkpoint']['sha256']) == 64


@pytest.mark.parametrize('opts, expected', [
    (['--toy', '--populations', '256'], '--populations'),
    (['--scales', '1'], '--scales'),
    (['--populations', '512'], '--populations'),
    (['--seeds', '0'], '--seeds'),
    (['--seeds', '0', '0'], '--seeds'),
    (['--reference-chunk', '9'], '--reference-chunk'),
    (['--warmup', '-1'], '--warmup must be non-negative'),
])
def test_quality_rejects_mixed_or_unsupported_options(tmp_path, capsys, opts, expected):
    from gpu_diagnostics import parse_args

    output = tmp_path / 'invalid'
    with pytest.raises(SystemExit) as error:
        parse_args(['quality', '--output', str(output), *opts])
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize('recipe_tokens', [None, '1M', '10M'])
def test_launcher_dry_run_writes_nothing_and_preserves_arguments(tmp_path, recipe_tokens):
    output = tmp_path / 'profile job'
    data = tmp_path / 'input data'
    checkpoint = tmp_path / 'checkpoint with spaces.pt'
    sbatch = tmp_path / 'sbatch'
    submission = tmp_path / 'submission marker'
    sbatch.write_text(f'#!/bin/sh\ntouch {shlex.quote(str(submission))}\n')
    sbatch.chmod(0o755)
    selection = [] if recipe_tokens is None else ['--recipe-tokens', recipe_tokens]
    run = cli('quality', '--output', output, '--data-dir', data, '--checkpoint', checkpoint,
              '--populations', 256, 1024, '--seeds', 4, 9, '--reference-chunk', 2, '--warmup', 0,
              *selection, '--dry-run', script='launch_diagnostics.py',
              env={**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']})
    assert run.returncode == 0, run.stderr
    *plan_lines, sbatch_line, inner_line = run.stdout.splitlines()
    plan = json.loads('\n'.join(plan_lines))
    assert [entry['population'] for entry in plan['recipes']] == [256, 1024]
    submit_args, inner_args = shlex.split(sbatch_line), shlex.split(inner_line)
    expected = [
        'quality', '--output', str(output / 'diagnostics'), '--seed', '42', '--checkpoint',
        str(checkpoint), '--populations', '256', '1024', '--seeds', '4', '9', '--reference-chunk', '2',
        '--warmup', '0',
    ]
    if recipe_tokens == '10M':
        expected.extend(selection)
        assert plan['options']['recipe_tokens'] == '10M'
    else:
        assert 'recipe_tokens' not in plan['options']
    assert submit_args == [
        'sbatch', '--parsable', f'--output={output / "job-%j.log"}',
        str(output / 'source/scripts/diagnostics_gpu.sbatch'), str(ROOT), str(output), str(data), *expected,
    ]
    assert inner_args == [
        str(ROOT / '.venv/baseline-cu128/bin/python'), 'scripts/gpu_diagnostics.py',
        *expected, '--data-dir', '$scratch',
    ]
    assert not output.exists()
    assert not submission.exists()


def test_concurrent_diagnostic_launch_submits_once(tmp_path):
    checkout = tmp_path / 'checkout'
    subprocess.run(['git', 'clone', '--quiet', '--shared', str(ROOT), str(checkout)], check=True)
    for name in ('launch_diagnostics.py', 'launch_ab.py'):
        shutil.copyfile(ROOT / 'scripts' / name, checkout / 'scripts' / name)
    subprocess.run(['git', '-C', str(checkout), '-c', 'user.name=Diagnostics test',
                    '-c', 'user.email=diagnostics@example.test', 'commit', '--quiet',
                    '--allow-empty', '-am', 'Prepare launcher fixture'], check=True)
    python = checkout / '.venv/baseline-cu128/bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    data = tmp_path / 'data'
    data.mkdir()
    for name in ('train_1M.pt', 'manifest.json'):
        (data / name).touch()

    reached = tmp_path / 'reached'
    release = tmp_path / 'release'
    submissions = tmp_path / 'submissions'
    real_git = shutil.which('git')
    git_script = tmp_path / 'git'
    git_script.write_text(f'''#!{sys.executable}
import os
from pathlib import Path
import sys
import time

if os.getenv('PAUSE_TEST_LAUNCH') == '1' and sys.argv[-2:] == ['rev-parse', 'HEAD']:
    Path({str(reached)!r}).touch()
    deadline = time.monotonic() + 40
    while not Path({str(release)!r}).exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)
os.execv({real_git!r}, [{real_git!r}, *sys.argv[1:]])
''')
    sbatch = tmp_path / 'sbatch'
    sbatch.write_text(f'''#!/bin/sh
echo submitted >> {shlex.quote(str(submissions))}
wc -l < {shlex.quote(str(submissions))}
''')
    git_script.chmod(0o755)
    sbatch.chmod(0o755)

    env = {**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}
    output = tmp_path / 'same output'
    command = [sys.executable, 'scripts/launch_diagnostics.py', 'profile',
               '--output', str(output), '--data-dir', str(data)]
    with subprocess.Popen(command, cwd=checkout, env={**env, 'PAUSE_TEST_LAUNCH': '1'},
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as first:
        try:
            deadline = time.monotonic() + 15
            while not reached.exists():
                assert first.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            assert not output.exists()
            second = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True, timeout=30)
            assert second.returncode == 0, second.stderr
            launch = (output / 'launch.json').read_bytes()
            submission = (output / 'submission.json').read_bytes()
        finally:
            release.touch()
        _, errors = first.communicate(timeout=40)

    assert (first.returncode, submissions.read_text().splitlines()) == (1, ['submitted']), errors
    assert (output / 'launch.json').read_bytes() == launch
    assert (output / 'submission.json').read_bytes() == submission


def test_quality_batch_offset_preserves_stock_rows_and_selects_disjoint_rows(tmp_path):
    import gpu_diagnostics as diagnostics
    import torch

    def read(offset):
        args = diagnostics.parse_args(['quality', '--toy', '--scales', '1', '--batch-offset',
                                       str(offset), '--output', str(tmp_path)])
        plan = diagnostics.diagnostic_plan(args)
        assert plan['options']['batch_offset'] == offset
        assert plan['execution']['treatment'] == {'kind': 'stock'}
        assert plan['execution']['estimator']['local_horizon'] == 0
        return diagnostics.frozen_rows(args, plan)

    first, stock = read(0)
    later, shifted = read(5)
    assert torch.equal(first, diagnostics.toy_sequences(8, 42))
    assert torch.equal(first[5:], later[:3])
    assert (stock['first_row'], shifted['first_row'], shifted['row_count']) == (0, 5, 8)
    assert shifted['tensor_sha256'] == diagnostics.data_hash(later)
    assert stock['tensor_sha256'] != shifted['tensor_sha256']


def test_quality_native_batch_offset_uses_valid_rows(tmp_path, monkeypatch):
    import gpu_diagnostics as diagnostics
    import torch

    rows = torch.arange(20).repeat(2049, 1).T.contiguous()
    path = tmp_path / 'train_1M.pt'
    torch.save(dict(chunks=[rows[:10], rows[10:]], valid_counts=[9, 10],
                    batch_size=10, sequence_size=2049), path)
    monkeypatch.setattr(diagnostics, 'verify_data', lambda *args: {'files': {path.name: 'verified'}})

    def read(offset):
        args = diagnostics.parse_args(['quality', '--populations', '256', '--data-dir', str(tmp_path),
                                       '--output', str(tmp_path / 'out'), '--batch-offset', str(offset)])
        return diagnostics.frozen_rows(args, diagnostics.diagnostic_plan(args))

    batch, identity = read(7)
    assert batch[:, 0].tolist() == [7, 8, 10, 11, 12, 13, 14, 15]
    assert identity['first_row'] == 7
    assert identity['files'] == {path.name: 'verified'}
    with pytest.raises(ValueError, match='rows'):
        read(12)


def test_quality_offset_launcher_dry_run_forwards_offset(tmp_path):
    output = tmp_path / 'new diagnostic'
    run = cli('quality', '--dry-run', '--populations', 256, '--batch-offset', 16, '--output', output,
              script='launch_diagnostics.py')
    assert run.returncode == 0, run.stderr
    assert run.stdout.count('--batch-offset 16') == 2
    assert not output.exists()


def test_quality_forwards_hidden_sigma_in_plan_and_estimate(tmp_path):
    import gpu_diagnostics as diagnostics

    output = tmp_path / 'fixed-sigma'
    treatment = dict(kind='fixed', scales=[0.4, 0.2, 0.1, 0.2])
    argv = ['quality', '--toy', '--scales', '1', '--warmup', '0', '--seeds', '3', '4',
            '--sigma-json', json.dumps(treatment), '--output', str(output)]
    assert diagnostics.main(argv) == 0
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['execution']['treatment'] == treatment
    assert 'sigma' not in manifest['execution']['estimator']
    result = json.loads((output / 'result.json').read_text())
    for sample in result['quality']['populations'][0]['samples']:
        assert [block['used_sigma'] for block in sample['sigma']] == treatment['scales']
        assert [block['zero_count'] for block in sample['sigma']] == [None] * 4
