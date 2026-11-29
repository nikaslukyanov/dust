"""Recipes and comparison arithmetic for frozen-estimate Kineto captures."""
from dataclasses import asdict, replace

from accounting import analytic_cost
from multiplexing import KINDS
from roofline import ATTENTION_KERNELS, roofline


CASES = ('stock', 'matched', 'split', *KINDS)
SDPA_BACKENDS = {
    'aten::_scaled_dot_product_attention_math': 'math',
    'aten::_scaled_dot_product_cudnn_attention': 'cudnn',
    'aten::_scaled_dot_product_efficient_attention': 'efficient',
    'aten::_scaled_dot_product_flash_attention': 'flash',
    'aten::_scaled_dot_product_flash_attention_for_cpu': 'cpu_flash',
}


def calibration_workload(settings, config, batch, *, align, split, multiplex):
    if align:
        writers = [36, 32, 16, 8, 8, 4, 4, 4]
        settings = replace(settings, writers=writers, hidden=writers.copy(), hubs=[4, 4, 4, 2, 2, 2, 2, 2])
    costs = {
        label: analytic_cost(settings, config, batch=batch, multiplex=multiplex is not None, count=count).as_dict()
        for label, count in (('needed', 'needed'), ('dense_executed', 'executed'))
    }
    reports = {}
    for attention in ATTENTION_KERNELS:
        report = roofline(settings, config, batch=batch, attention=attention, scope='estimate',
                          split=split, multiplex=multiplex)
        report['hardware']['dram_bytes_per_s'] = report['hardware'].pop('hbm_bytes_per_s')
        report['phases'] = {name: asdict(phase) for name, phase in report['phases'].items()}
        report['total'] = asdict(report['total'])
        reports[attention] = report
    return dict(
        requested_recipe=asdict(settings), recipe=asdict(settings), analytic_cost=costs,
        coded_direct=reports[ATTENTION_KERNELS[0]]['settings'].get('coded_direct'),
        detailed_roofline_hypotheses=reports,
    )


def _compare_phase(phase, observed, issue_s):
    kernel_ns = observed['work']['kernel']['union_ns']
    floor_s = phase['roofline_s']
    launch_s = phase['kernels'] * issue_s
    return dict(
        measured_kernel_union_ns=kernel_ns, measured_activity_union_ns=observed['union_ns'],
        compute_s=phase['compute_s'], dram_s=phase['memory_s'], roofline_s=floor_s,
        kernel_union_over_roofline=kernel_ns * 1e-9 / floor_s if floor_s else None,
        estimated_launch_count=phase['kernels'], original_launch_s=phase['launch_s'],
        original_predicted_s=phase['predicted_s'], calibrated_launch_s=launch_s,
        calibrated_predicted_s=max(floor_s, launch_s),
    )


def compare_capture(summary, timing, sdpa, workload, *, is_cuda):
    """Pair one device's observed occupancy with the analytic estimate for its observed backend."""
    report = dict(
        schema_version=1, status='unavailable', reason='CUDA evidence is unavailable on CPU.',
        trace_status=summary['status'], trace_reasons=summary['reasons'],
        ordinary_timing=timing, sdpa=sdpa, measured=None, modeled_comparison=None,
    )
    if not is_cuda:
        return report
    windows = summary['windows']
    if len(windows) != 1 or windows[0]['scope'] != 'estimate_window':
        return dict(report, status='degraded', reason='Expected one explicit estimate window.')
    window, = windows
    if summary['status'] != 'complete' or window['status'] != 'complete':
        return dict(report, status='degraded' if summary['status'] != 'unavailable' else 'unavailable',
                    reason='Incomplete GPU evidence. See trace reasons.')
    if len(window['devices']) != 1:
        return dict(report, status='degraded', reason='Expected activity from one GPU.')

    device, = window['devices']
    elapsed_ns = window['duration_ns']
    elapsed_s = elapsed_ns * 1e-9
    idle_ns = device['idle']['total_ns']
    host_ms = timing['host_median_ms']
    cuda_ms = timing.get('gpu_median_ms', 0)
    phases = device['phases']
    work = device['work']
    host_apis = window['host_apis']
    launches = host_apis['linked_launches']
    report['measured'] = dict(
        device=device['device'], estimate_window_ns=elapsed_ns, busy_ns=device['busy_ns'], idle_ns=idle_ns,
        kernel_union_ns=work['kernel']['union_ns'], kernel_activity_count=work['kernel']['count'],
        copy_union_ns=work['copy']['union_ns'], copy_bytes_by_direction=device['copy_bytes_by_direction'],
        copies_missing_byte_count=device['copies_missing_byte_count'],
        work_partition_ns=dict(**device['work_partition_ns'], idle=idle_ns),
        phase_partition_ns=dict(**device['phase_partition_ns'], idle=idle_ns),
        phase_activity=phases, host_apis=host_apis, attribution=device['attribution'],
        estimate_window_over_ordinary_host_median=elapsed_s * 1000 / host_ms if host_ms else None,
        estimate_window_over_ordinary_cuda_event_median=elapsed_s * 1000 / cuda_ms if cuda_ms else None,
        timing_scope='The Kineto annotation covers one estimate and its final drain. The ordinary '
                     'samples time the same estimate recipe without Kineto. The clocks and boundaries '
                     'differ. Their ratios describe the instrumentation difference.',
    )

    hypotheses = workload['detailed_roofline_hypotheses']
    expected_phases = next(iter(hypotheses.values()))['phases']
    missing = [name for name in expected_phases
               if name not in phases or not phases[name]['work']['kernel']['union_ns']]
    if missing:
        return dict(report, status='degraded', reason=f'Missing kernel activity in {", ".join(missing)}.')
    if not launches['count'] or not launches['sum']:
        return dict(report, status='degraded', reason='Missing positive linked host launch timing.')
    if cuda_ms <= 0:
        return dict(report, reason='Missing positive ordinary CUDA event timing.')

    backends = sdpa['observed_backends']
    backend = backends[0] if len(backends) == 1 else None
    operators = sdpa['operators']
    attention_calls = operators.get('aten::scaled_dot_product_attention', 0)
    backend_calls = sum(count for name, count in operators.items() if SDPA_BACKENDS.get(name) == backend)
    linked_calls = sdpa['linked_backend_calls'].get(backend, 0)
    if backend not in hypotheses or not (attention_calls == backend_calls == linked_calls > 0):
        return dict(report, reason='SDPA calls lack evidence of one linked, supported backend.')

    issue_s = launches['sum'] * 1e-9 / launches['count']
    model = hypotheses[backend]
    total = _compare_phase(model['total'], dict(work=work, union_ns=device['busy_ns']), issue_s)
    observed_count_prediction = max(total['roofline_s'], launches['count'] * issue_s)
    total.update(
        estimate_window_minus_original_s=elapsed_s - total['original_predicted_s'],
        estimate_window_minus_calibrated_s=elapsed_s - total['calibrated_predicted_s'],
        measured_launch_count_predicted_s=observed_count_prediction,
        estimate_window_minus_measured_launch_count_prediction_s=elapsed_s - observed_count_prediction,
    )
    return dict(report, status='complete', reason=None, modeled_comparison=dict(
        attention=backend, host_issue_seconds_per_linked_launch=issue_s,
        original_seconds_per_launch=model['hardware']['launch_s'],
        phases={name: _compare_phase(phase, phases[name], issue_s) for name, phase in model['phases'].items()},
        total=total,
        launch_scope='Canonical linked CUDA launch API duration sum divided by unique linked calls. '
                     'Kineto affects the host issue duration. The predictions take the maximum of '
                     'the GPU floor and the modeled issue time.',
        floor_scope='Compute and device DRAM times use analytic FLOPs and logical bytes. GPU activity '
                    'and idle intervals leave the compute, DRAM, and causal idle breakdown unknown.',
    ))
