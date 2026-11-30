import json
import shlex

import pytest

from test_gpu_diagnostics import cli


CASES = ('stock', 'matched', 'split', 'hadamard', 'rademacher')


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('toy', [False, True], ids=['l40s', 'toy'])
def test_calibration_plan_keeps_matched_work(case, toy, tmp_path):
    from gpu_diagnostics import diagnostic_plan, parse_args

    args = ['calibrate', '--case', case, '--output', str(tmp_path / 'unused')]
    if toy:
        args.append('--toy')
    plan = diagnostic_plan(parse_args(args))
    workload, = plan['recipes']
    settings = workload['recipe']
    multiplex = case if case in ('hadamard', 'rademacher') else None
    assert plan['options'] == dict(case=case, warmup=3, repeats=5)
    assert plan['execution']['split'] is (case == 'split')
    assert plan['execution']['multiplex'] == multiplex
    assert plan['execution']['active'] == 1
    assert plan['execution']['suffix'] is True
    assert plan['execution']['world'] == 1
    assert plan['execution']['perturbation_rng'] == dict(initial_seed=45, reseed_before_estimate=False)
    assert plan['config']['batch_size'] == 8
    assert settings == workload['requested_recipe']
    assert settings['nrep'] == 2
    if toy:
        assert plan['config']['sequence_len'] == 64
        assert workload['scale'] == 2
        assert settings['writers'] == settings['hidden'] == [8, 8, 4, 4]
        assert settings['hubs'] == [4, 4, 4, 4]
        assert settings['embedding'] == 4
        assert settings['head'] == 64
        population, total_draws, shared_passes = 68, 172, 24
    else:
        assert plan['config']['sequence_len'] == 2048
        assert workload['population'] == 256
        writers = [38, 32, 16, 10, 6, 4, 2, 2] if case == 'stock' else [36, 32, 16, 8, 8, 4, 4, 4]
        hubs = [6, 6, 4, 2, 2, 2, 2, 2] if case == 'stock' else [4, 4, 4, 2, 2, 2, 2, 2]
        assert settings['writers'] == settings['hidden'] == writers
        assert settings['hubs'] == hubs
        assert settings['embedding'] == 10
        assert settings['head'] == 1024
        assert settings['local'] == dict(q=2, v=20, gate=6, k=12, ve=8)
        assert (settings['lr'], settings['momentum'], settings['gamma']) == (0.25, 0.95, 0.98)
        population, total_draws, shared_passes = 256, 1616, 112
    costs = workload['analytic_cost']
    assert set(costs) == {'needed', 'dense_executed'}
    for count, cost in costs.items():
        assert cost['count'] == ('executed' if count == 'dense_executed' else count)
        assert cost['population_K'] == population
        assert cost['total_draws'] == total_draws
        assert cost['direct_forwards'] == population - (shared_passes if multiplex else 0)
    expected_code = dict(passes=shared_passes, chunks=shared_passes // 2,
                         code_sequences=shared_passes // 4, group_draws=2 * shared_passes,
                         independent_group_directions=shared_passes // 2, noise_fields=3 * shared_passes // 4)
    assert workload['coded_direct'] == (expected_code if multiplex else None)
    hypotheses = workload['detailed_roofline_hypotheses']
    assert set(hypotheses) == {'efficient', 'math'}
    for report in hypotheses.values():
        assert report['settings']['scope'] == 'estimate'
        assert report['hardware']['dram_bytes_per_s'] == 864e9
        assert 'split_statistics host readout' in report['settings']['excluded']
        assert 'readout' in report['phases']
        assert 'apply' not in report['phases']


def test_calibration_dry_runs_write_nothing_and_forward_case(tmp_path):
    output = tmp_path / 'calibration output'
    data = tmp_path / 'training data'
    checkpoint = tmp_path / 'frozen model.pt'
    arguments = ['calibrate', '--case', 'split', '--output', output, '--data-dir', data,
                 '--checkpoint', checkpoint, '--seed', 11, '--warmup', 0, '--repeats', 2, '--dry-run']
    direct = cli(*arguments)
    launcher = cli(*arguments, script='launch_diagnostics.py')
    assert direct.returncode == launcher.returncode == 0, (direct.stderr, launcher.stderr)
    *plan, sbatch, inner = launcher.stdout.splitlines()
    assert json.loads(direct.stdout) == json.loads('\n'.join(plan))
    forwarded = ['calibrate', '--output', str(output / 'diagnostics'), '--seed', '11',
                 '--checkpoint', str(checkpoint), '--case', 'split', '--warmup', '0', '--repeats', '2']
    assert shlex.split(sbatch)[-len(forwarded):] == forwarded
    assert shlex.split(inner)[1:] == ['scripts/gpu_diagnostics.py', *forwarded, '--data-dir', '$scratch']
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('invalid, expected', [
    (['--case', 'bad'], "argument --case: invalid choice: 'bad'"),
    (['--active', '2'], 'unrecognized arguments: --active 2'),
    (['--warmup', '-1'], '--warmup must be non-negative'),
    (['--repeats', '0'], '--repeats must be positive'),
])
def test_calibration_rejects_invalid_options(tmp_path, capsys, invalid, expected):
    from gpu_diagnostics import main

    with pytest.raises(SystemExit) as error:
        main(['calibrate', '--case', 'stock', '--output', str(tmp_path / 'unused'), *invalid])
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def comparison_trace():
    def row(category, name, ts, dur, **args):
        return dict(cat=category, ph='X', name=name, ts=ts, dur=dur, pid=42, tid=1, args=args)

    def kernel(ts, dur, correlation):
        return row('kernel', 'attention math kernel', ts, dur, correlation=correlation,
                   device=0, context=1, stream=7)

    return {'traceEvents': [
        row('user_annotation', 'dust/estimate', 0, 100),
        row('user_annotation', 'dust/clean', 1, 44),
        row('cuda_runtime', 'cudaLaunchKernel', 5, 4, correlation=1),
        row('cuda_driver', 'cuLaunchKernel', 6, 2, correlation=1),
        kernel(10, 20, 1),
        kernel(15, 23, 1),
        row('user_annotation', 'dust/direct', 45, 35),
        row('cuda_runtime', 'cudaLaunchKernel', 46, 8, correlation=2),
        kernel(50, 15, 2),
        row('cuda_runtime', 'cudaMemcpyAsync', 55, 1, correlation=3),
        row('gpu_memcpy', 'Memcpy DtoH', 60, 10, correlation=3, device=0, context=1, stream=7, bytes=64),
        row('user_annotation', 'dust/capture_drain', 90, 6),
        row('cuda_runtime', 'cudaDeviceSynchronize', 91, 3, correlation=4),
    ]}


@pytest.fixture
def compare(comparison_trace):
    from new_implementation.trace_summary import read_kineto, reduce_trace

    def compare(*, is_cuda=True, backend='math', linked_calls=1, root_calls=1, cuda_median=0.05,
                sdpa=None, summary=None):
        from gpu_diagnostics import SDPA_BACKENDS
        from calibration import compare_capture

        def model(kernels, floor):
            launch = kernels * 5e-6
            return dict(kernels=kernels, compute_s=floor / 2, memory_s=floor / 4,
                        roofline_s=floor, launch_s=launch, predicted_s=max(launch, floor))

        hypothesis = dict(hardware={'launch_s': 5e-6}, total=model(15, 50e-6),
                          phases={'clean': model(4, 20e-6), 'direct': model(11, 30e-6)})
        workload = dict(detailed_roofline_hypotheses={'math': hypothesis, 'efficient': hypothesis})
        operator = next((key for key, value in SDPA_BACKENDS.items() if value == backend), 'unknown')
        if sdpa is None:
            sdpa = dict(observed_backends=[backend], operators={'aten::scaled_dot_product_attention': root_calls,
                                                               operator: 1},
                        linked_backend_calls={backend: linked_calls},
                        root_coverage=dict(public_calls=root_calls, by_backend={backend: linked_calls},
                                           failures={}, orphan_backend_calls=0))
        timing = dict(gpu_median_ms=cuda_median, host_median_ms=0.025)
        if summary is None:
            summary = reduce_trace(*read_kineto(comparison_trace))
        return compare_capture(summary, timing, sdpa, workload, is_cuda=is_cuda)

    return compare


def test_comparison_uses_unique_launches_and_disjoint_unions(compare):
    report = compare()
    assert report['status'] == 'complete'
    measured = report['measured']
    assert measured['estimate_window_ns'] == 100_000
    assert measured['kernel_union_ns'] == 43_000
    assert measured['busy_ns'] == 48_000
    assert measured['idle_ns'] == 52_000
    assert measured['copy_union_ns'] == 10_000
    assert measured['copy_bytes_by_direction'] == {'DtoH': 64}
    assert measured['work_partition_ns'] == dict(kernel_only=38_000, memory_only=5_000, overlap=5_000, idle=52_000)
    assert measured['phase_partition_ns'] == dict(clean=28_000, direct=20_000, idle=52_000)
    assert measured['estimate_window_over_ordinary_host_median'] == pytest.approx(4)
    assert measured['estimate_window_over_ordinary_cuda_event_median'] == pytest.approx(2)
    measured_apis = measured['host_apis']
    assert measured_apis['raw_by_class']['launch']['sum'] == 14_000
    assert measured_apis['thread_union_by_class_ns']['launch'] == 12_000
    assert measured_apis['linked_launches']['count'] == 2
    assert measured_apis['linked_launches']['sum'] == 12_000
    assert measured_apis['raw_by_class']['capture_drain']['sum'] == 3_000
    assert measured['final_device_drain'] == dict(
        reason=None, last_submission_end_ns=56_000, last_activity_end_ns=70_000, host_process=42, host_thread=1,
        annotation_row=11, annotation_boundary_ns=[90_000, 96_000], api_row=12, api_name='cudaDeviceSynchronize',
        api_correlation=4, api_boundary_ns=[91_000, 94_000],
    )
    model = report['modeled_comparison']
    assert model['attention'] == 'math'
    assert model['host_issue_seconds_per_linked_launch'] == pytest.approx(6e-6)
    assert model['original_seconds_per_launch'] == 5e-6
    assert model['total']['kernel_union_over_roofline'] == pytest.approx(43 / 50)
    assert model['total']['original_predicted_s'] == pytest.approx(75e-6)
    assert model['total']['calibrated_predicted_s'] == pytest.approx(90e-6)
    assert model['total']['estimate_window_minus_calibrated_s'] == pytest.approx(10e-6)
    assert model['total']['measured_launch_count_predicted_s'] == pytest.approx(50e-6)
    assert model['phases']['clean']['measured_kernel_union_ns'] == 28_000
    assert model['phases']['direct']['measured_activity_union_ns'] == 20_000
    assert model['phases']['direct']['kernel_union_over_roofline'] == pytest.approx(0.5)


@pytest.mark.parametrize('mutation', ['missing_kernel', 'unlinked', 'missing_window', 'extra_window',
                                      'missing_phase', 'missing_launch'])
def test_comparison_rejects_incomplete_gpu_evidence(comparison_trace, compare, mutation):
    events = comparison_trace['traceEvents']
    if mutation == 'missing_kernel':
        events[:] = [event for event in events if event['cat'] != 'kernel']
    elif mutation == 'unlinked':
        events[4]['args']['correlation'] = 8
    elif mutation == 'missing_window':
        del events[0]
    elif mutation == 'extra_window':
        events.append({**events[0], 'ts': 150})
    elif mutation == 'missing_phase':
        del events[8]
    elif mutation == 'missing_launch':
        for event in events:
            if event['name'] in ('cudaLaunchKernel', 'cuLaunchKernel'):
                event['name'] = 'cudaOther'
    report = compare()
    assert report['status'] in ('degraded', 'unavailable')
    assert report['reason']
    assert report['modeled_comparison'] is None


@pytest.mark.parametrize('mutation', [
    'missing_marker', 'missing_api', 'zero_marker', 'zero_api', 'event_sync', 'stream_sync',
    'wrong_marker_thread', 'wrong_api_thread', 'early_submission', 'early_completion',
    'later_launch', 'later_memset',
])
def test_comparison_requires_final_device_drain(tmp_path, comparison_trace, compare, mutation):
    from test_summarize_trace import run_cli

    events = comparison_trace['traceEvents']
    marker, api = events[-2:]
    if mutation == 'missing_marker':
        events.remove(marker)
    elif mutation == 'missing_api':
        events.remove(api)
    elif mutation in ('zero_marker', 'zero_api'):
        (marker if mutation == 'zero_marker' else api)['dur'] = 0
    elif mutation in ('event_sync', 'stream_sync'):
        api['name'] = 'cudaEventSynchronize' if mutation == 'event_sync' else 'cudaStreamSynchronize'
    elif mutation == 'wrong_marker_thread':
        marker['tid'] = api['tid'] = 2
    elif mutation == 'wrong_api_thread':
        api['tid'] = 2
    elif mutation in ('early_submission', 'early_completion'):
        marker['ts'] = 2 if mutation == 'early_submission' else 61
        api['ts'] = marker['ts'] + 1
    else:
        late_api = 'cudaLaunchKernel' if mutation == 'later_launch' else 'cudaMemsetAsync'
        events.append(dict(api, name=late_api, ts=97, dur=1, args={'correlation': 5}))

    trace_path, summary_path = tmp_path / 'trace.json', tmp_path / 'summary.json'
    trace_path.write_text(json.dumps(comparison_trace))
    completed = run_cli(trace_path, summary_path)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'complete'

    report = compare(summary=summary)
    assert report['status'] == 'degraded'
    assert 'drain' in report['reason']
    assert report['measured']['busy_ns'] == 48_000
    drain = summary['windows'][0]['final_device_drain']
    assert drain['reason'] and drain == report['measured']['final_device_drain']
    assert report['modeled_comparison'] is None


@pytest.mark.parametrize('name', ['cudaLaunchKernel', 'cudaMemcpyAsync', 'cudaMemsetAsync'])
@pytest.mark.parametrize('tid', [1, 2], ids=['estimate_thread', 'other_thread'])
def test_comparison_rejects_submission_crossing_estimate_end(comparison_trace, compare, name, tid):
    baseline = compare()['measured']
    events = comparison_trace['traceEvents']
    events.append(dict(events[-1], name=name, tid=tid, ts=97, dur=8, args={'correlation': 5}))

    report = compare()
    assert report['status'] == 'degraded'
    assert report['modeled_comparison'] is None
    measured = report['measured']
    assert measured['busy_ns'] == 48_000
    assert measured['host_apis'] == baseline['host_apis']
    assert measured['final_device_drain']['last_submission_end_ns'] == 105_000
    assert measured['final_device_drain']['reason'] == 'drain_precedes_end_of_work_submission'


@pytest.mark.parametrize('pid, ts', [(42, -5), (42, 100), (42, 101), (43, 98)],
                         ids=['ends_at_start', 'starts_at_end', 'after_window', 'other_process'])
def test_final_drain_ignores_submissions_outside_estimate(comparison_trace, pid, ts):
    from new_implementation.trace_summary import read_kineto, reduce_trace

    events = comparison_trace['traceEvents']
    window, *_, marker, api = events
    submission = dict(api, name='cudaLaunchKernel', pid=pid, ts=ts, dur=5, args={'correlation': 5})
    events[:] = [window, marker, api, submission]

    summary = reduce_trace(*read_kineto(comparison_trace))
    drain = summary['windows'][0]['final_device_drain']
    assert drain['last_submission_end_ns'] is None
    assert drain['reason'] is None


@pytest.mark.parametrize('sync_end', [70, 77], ids=['at_sync_return', 'before_sync_return'])
def test_comparison_can_observe_activity_finishing_during_drain(comparison_trace, compare, sync_end):
    marker, api = comparison_trace['traceEvents'][-2:]
    marker.update(ts=60, dur=30)
    api.update(ts=62, dur=sync_end - 62)
    assert compare()['status'] == 'complete'


def test_comparison_keeps_occupancy_for_legacy_summary(comparison_trace, compare):
    from new_implementation.trace_summary import read_kineto, reduce_trace

    summary = reduce_trace(*read_kineto(comparison_trace))
    del summary['windows'][0]['final_device_drain']
    report = compare(summary=summary)
    assert report['status'] == 'degraded'
    assert report['measured']['busy_ns'] == 48_000
    assert report['measured']['final_device_drain'] is None
    assert report['modeled_comparison'] is None


@pytest.mark.parametrize('args', [
    {'backend': 'flash'}, {'backend': 'unknown'}, {'linked_calls': 0}, {'root_calls': 2},
])
def test_comparison_requires_all_attention_calls_to_have_linked_supported_backend(compare, args):
    report = compare(**args)
    assert report['status'] == 'unavailable'
    assert report['measured']['busy_ns'] == 48_000
    assert report['modeled_comparison'] is None


def test_comparison_requires_ordinary_cuda_events(compare):
    report = compare(cuda_median=0)
    assert report['status'] == 'unavailable'
    assert report['measured']['estimate_window_over_ordinary_cuda_event_median'] is None
    assert report['modeled_comparison'] is None


def test_comparison_has_no_gpu_claim_on_cpu(compare):
    report = compare(is_cuda=False)
    assert report['status'] == 'unavailable'
    assert report['measured'] is None
    assert report['modeled_comparison'] is None


@pytest.mark.parametrize('case', CASES)
def test_calibration_toy_cli_preserves_artifacts_and_replay_counts(tmp_path, case):
    import hashlib
    from pathlib import Path

    from test_gpu_diagnostics import ROOT, read_json

    output = tmp_path / case
    run = cli('calibrate', '--toy', '--case', case, '--output', output, '--warmup', 1, '--repeats', 1)
    assert run.returncode == 0, run.stderr
    manifest = read_json(output / 'manifest.json')
    result = read_json(output / 'result.json')
    comparison = read_json(output / 'comparison.json')
    summary = read_json(output / 'trace-summary.json')
    assert manifest['command'] == result['command'] == 'calibrate'
    assert manifest['runtime']['device'] == 'cpu'
    assert manifest['model_state']['sha256'] == result['model_state_sha256_after']
    assert manifest['options'] == dict(case=case, warmup=1, repeats=1)
    assert result['status'] == 'complete'
    assert result['calibration']['ordinary_timing']['warmup_discarded'] == 1
    assert len(result['calibration']['ordinary_timing']['host_ms']) == 1
    assert result['calibration']['ordinary_timing']['cuda_event_ms'] == []
    assert summary['status'] == comparison['status'] == 'unavailable'
    assert comparison['measured'] is None
    assert comparison['modeled_comparison'] is None
    assert comparison['model_mfu']['needed'] is None
    assert comparison['model_mfu']['dense_executed'] is None
    assert summary['input']['sha256'] == comparison['input_sha256']['trace.json']
    assert set(comparison['input_sha256']) == {'manifest.json', 'trace.json', 'profile.txt', 'trace-summary.json'}
    for filename, digest in comparison['input_sha256'].items():
        assert hashlib.sha256((output / filename).read_bytes()).hexdigest() == digest
    assert result['artifacts']['comparison'] == 'comparison.json'
    for source in ('dust.py', 'scripts/gpu_diagnostics.py', 'scripts/launch_diagnostics.py',
                   'new_implementation/calibration.py', 'new_implementation/profiling.py',
                   'scripts/summarize_trace.py', 'new_implementation/trace_summary.py'):
        assert manifest['source']['files'][source] == hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    assert Path(manifest['reproduction_argv'][1]).name == 'gpu_diagnostics.py'
    assert len(summary['windows']) == 1
    assert summary['windows'][0]['scope'] == 'estimate_window'
    assert summary['windows'][0]['duration_ns'] > 0

    trace = read_json(output / 'trace.json')['traceEvents']
    direct, = [event for event in trace if event.get('cat') == 'user_annotation'
               and event.get('ph') == 'X' and event['name'] == 'dust/direct']
    sdpa_calls = sum(event.get('cat') == 'cpu_op' and event.get('ph') == 'X'
                     and event['name'] == 'aten::scaled_dot_product_attention'
                     and direct['ts'] <= event['ts'] < direct['ts'] + direct['dur'] for event in trace)
    fixed_suffix_attention_calls, coded_suffix_attention_calls = 68, 34
    assert sdpa_calls == (coded_suffix_attention_calls if case in ('hadamard', 'rademacher')
                          else fixed_suffix_attention_calls)


def test_calibration_continues_rng_and_excludes_split_statistics(tmp_path, monkeypatch):
    import hashlib

    import torch
    import gpu_diagnostics as diagnostics
    from test_gpu_diagnostics import read_json

    draws, estimators = [], []

    class Estimator:
        def __init__(self, model, settings, seed, *, suffix, multiplex):
            self.generator = torch.Generator().manual_seed(seed + 3)
            self.suffix, self.multiplex = suffix, multiplex
            self.closed = False
            estimators.append(self)

        def estimate(self, x, y):
            assert self.measure_split
            draws.append(torch.rand((), generator=self.generator).item())
            return {'head': torch.ones(1)}, 1, 1.0

        def close(self):
            self.closed = True

    monkeypatch.setattr(diagnostics, 'DUST', Estimator)
    output = tmp_path / 'rng'
    assert diagnostics.main(['calibrate', '--toy', '--case', 'split', '--output', str(output),
                             '--seed', '11', '--warmup', '2', '--repeats', '2']) == 0
    assert draws == torch.rand(5, generator=torch.Generator().manual_seed(14)).tolist()
    estimator, = estimators
    assert estimator.suffix and estimator.multiplex is None and estimator.closed

    generator = torch.Generator().manual_seed(14)
    for _ in range(4):
        torch.rand((), generator=generator)
    expected_hash = hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()
    ordinary = read_json(output / 'result.json')
    assert ordinary['calibration']['pre_capture_rng_sha256'] == expected_hash
    draws.clear()
    monkeypatch.setattr(diagnostics, 'capture_nsys_estimate', lambda estimator, x, y: estimator.estimate(x, y))
    args = diagnostics.parse_args(['capture-nsys', '--case', 'split', '--output', str(tmp_path / 'capture'),
                                   '--seed', '11', '--warmup', '2', '--repeats', '2'])
    captured = {}
    diagnostics.run_nsys_capture(args, None, None, None, diagnostics.diagnostic_plan(args), captured)
    assert draws == torch.rand(5, generator=torch.Generator().manual_seed(14)).tolist()
    assert captured['capture_nsys']['pre_capture_rng_sha256'] == expected_hash
    assert captured['capture_nsys']['replayed_estimates'] == 4
    assert captured['capture_nsys']['estimate_validated'] is True
    assert estimators[-1].closed


def test_calibration_preserves_trace_when_reducer_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import gpu_diagnostics as diagnostics
    from test_gpu_diagnostics import read_json

    def profile_estimate(*args, trace_path, **kwargs):
        trace_path.write_text('truncated Kineto export')
        return 'partial profiler table', SimpleNamespace(key_averages=lambda: [], events=lambda: ())

    estimator = SimpleNamespace(estimate=lambda x, y: ({'head': torch.ones(1)}, 1, 1.0),
                                generator=torch.Generator(), close=lambda: None)
    monkeypatch.setattr(diagnostics, 'DUST', lambda *args, **kwargs: estimator)
    monkeypatch.setattr(diagnostics, 'profile_estimate', profile_estimate)
    output = tmp_path / 'reducer-error'
    assert diagnostics.main(['calibrate', '--toy', '--case', 'matched', '--output', str(output),
                             '--warmup', '0', '--repeats', '1']) == 1
    result = read_json(output / 'result.json')
    assert result['status'] == 'failed'
    assert len(result['calibration']['ordinary_timing']['host_ms']) == 1
    assert result['calibration']['trace_reducer']['returncode'] == 2
    assert 'Expecting value' in result['calibration']['trace_reducer']['stderr']
    assert (output / result['artifacts']['trace']).read_text() == 'truncated Kineto export'
    assert (output / result['artifacts']['table']).read_text() == 'partial profiler table'
    assert not (output / 'comparison.json').exists()


def test_sdpa_evidence_uses_operator_links_to_positive_device_kernels():
    from types import SimpleNamespace

    import torch
    from gpu_diagnostics import sdpa_evidence

    device = torch.autograd.DeviceType

    def event(key, kind, *, kernels=(), children=(), count=1):
        return SimpleNamespace(key=key, device_type=kind, kernels=kernels, cpu_children=children, count=count)

    def metadata(name, duration):
        return SimpleNamespace(name=name, duration=duration)

    leaf = event('aten::_efficient_attention_forward', device.CPU,
                 kernels=[metadata('fmha_foo', 1), metadata('orphan', 2)])
    efficient = event('aten::_scaled_dot_product_efficient_attention', device.CPU, children=[leaf])
    math = event('aten::_scaled_dot_product_attention_math', device.CPU,
                 kernels=[metadata('Memcpy DtoH', 1), metadata('zero_duration', 0)])
    efficient_root = event('aten::scaled_dot_product_attention', device.CPU, children=[efficient], count=2)
    math_root = event('aten::scaled_dot_product_attention', device.CPU, children=[math])
    events = [efficient_root, math_root, efficient, math, leaf, *(event(name, device.CUDA)
                                                                for name in ('fmha_foo', 'Memcpy DtoH', 'zero_duration'))]
    report = sdpa_evidence([efficient_root, efficient, math], events, include_links=True)
    assert report['observed_backends'] == ['efficient', 'math']
    assert report['linked_backend_calls'] == {'efficient': 1}
    assert report['linked_device_names'] == {'efficient': {'fmha_foo': 1}}
    assert report['root_coverage'] == dict(public_calls=2, by_backend={'efficient': 1},
                                          failures={'missing_linked_cuda_kernels': 1}, orphan_backend_calls=0)


@pytest.fixture
def sdpa_tree_evidence():
    from torch.autograd import DeviceType
    from torch.autograd.profiler_util import EventList, FunctionEvent

    from gpu_diagnostics import sdpa_evidence

    def collect(intervals, *, include_links=True):
        names = {'public': 'aten::scaled_dot_product_attention',
                 'math': 'aten::_scaled_dot_product_attention_math', 'leaf': 'aten::bmm'}
        events = EventList(use_device='cuda')
        for index, (kind, start, end) in enumerate(intervals, 1):
            event = FunctionEvent(index, names[kind], 1, start, end, stack=[])
            if kind == 'leaf':
                event.append_kernel('attention kernel', 0, 1)
            events.append(event)
        events.append(FunctionEvent(100, 'attention kernel', 7, 100, 101, stack=[],
                                    device_type=DeviceType.CUDA))
        events._build_tree()
        return sdpa_evidence(events.key_averages(), events, include_links=include_links)

    return collect


@pytest.mark.parametrize('intervals, covered, failures, orphans', [
    pytest.param([('public', 0, 8), ('math', 10, 18), ('leaf', 11, 16)], {},
                 {'missing_backend_descendant': 1}, 1, id='linked_sibling'),
    pytest.param([('public', 0, 20), ('math', 2, 8), ('leaf', 3, 7), ('math', 10, 18), ('leaf', 11, 16),
                  ('public', 22, 30)], {}, {'multiple_backend_descendants': 1, 'missing_backend_descendant': 1},
                 0, id='ambiguous_root'),
    pytest.param([('public', 0, 10), ('math', 2, 8), ('leaf', 3, 7), ('public', 12, 16),
                  ('math', 18, 26), ('leaf', 20, 24)], {'math': 1}, {'missing_backend_descendant': 1},
                 1, id='incomplete_root'),
    pytest.param([('public', 0, 20), ('public', 1, 16), ('math', 2, 14), ('leaf', 3, 12), ('leaf', 17, 19),
                  ('math', 21, 30), ('leaf', 22, 29)], {}, {'shared_backend_descendant': 2},
                 1, id='shared_backend'),
])
def test_comparison_requires_per_root_sdpa_backend_coverage(compare, sdpa_tree_evidence, intervals,
                                                            covered, failures, orphans):
    evidence = sdpa_tree_evidence(intervals)
    assert evidence['observed_backends'] == ['math']
    assert evidence['linked_backend_calls'] == {'math': evidence['operators']['aten::scaled_dot_product_attention']}
    report = compare(sdpa=evidence)
    assert report['status'] == 'unavailable'
    assert report['measured']['busy_ns'] == 48_000
    assert report['modeled_comparison'] is None
    assert evidence['root_coverage'] == dict(public_calls=evidence['operators']['aten::scaled_dot_product_attention'],
                                            by_backend=covered, failures=failures, orphan_backend_calls=orphans)


def test_comparison_uses_deduplicated_public_sdpa_tree(compare, sdpa_tree_evidence):
    intervals = [('public', 0, 20), ('public', 1, 19), ('math', 2, 18), ('leaf', 3, 16)]
    evidence = sdpa_tree_evidence(intervals)
    assert evidence['operators']['aten::scaled_dot_product_attention'] == 1
    assert evidence['linked_backend_calls'] == {'math': 1}
    assert evidence['root_coverage'] == dict(public_calls=1, by_backend={'math': 1}, failures={}, orphan_backend_calls=0)
    assert compare(sdpa=evidence)['status'] == 'complete'
    legacy = sdpa_tree_evidence(intervals, include_links=False)
    assert legacy == dict(operators=evidence['operators'], observed_backends=['math'],
                          trace_kernel_name_matches={'attention kernel': 1},
                          trace_kernel_name_filter=('attention', 'fmha'))
