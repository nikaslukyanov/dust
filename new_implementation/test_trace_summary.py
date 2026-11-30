"""Known-answer Kineto rows and a tick-based oracle for GPU occupancy."""
from collections import Counter
from dataclasses import replace
from decimal import Decimal

import pytest

from new_implementation.trace_summary import read_kineto, reduce_trace


def event(cat, name, start, end, pid=100, tid=10, **args):
    return dict(ph='X', cat=cat, name=name, ts=start, dur=end - start,
                pid=pid, tid=tid, args=args)


def phase(name, start, end, **kwargs):
    return event('user_annotation', f'dust/{name}', start, end, **kwargs)


def api(start, end, correlation=None, *, name='cudaLaunchKernel', cat='cuda_runtime', **kwargs):
    return event(cat, name, start, end, correlation=correlation, **kwargs)


def gpu(start, end, correlation=None, *, device=0, stream=7, context=1,
        kind='kernel', name='fun', **args):
    return event(kind, name, start, end, pid=device, tid=stream, device=device, context=context,
                 stream=stream, correlation=correlation, **args)


def summary(events):
    return reduce_trace(*read_kineto(dict(schemaVersion=1, displayTimeUnit='ms', traceEvents=events)))


def timeline():
    activities = [
        gpu(2, 8, 1),
        gpu(6, 12, 2, stream=8),
        gpu(11, 14, 3, stream=8, kind='gpu_memcpy', name='Memcpy DtoH (Device -> Pinned)', bytes=16),
        gpu(16, 18, 4),
        gpu(20, 22, 5),
        gpu(6, 10, 1, device=1),
    ]
    return [
        phase('estimate', 0, 30), phase('clean', 0, 4), phase('direct', 4, 10),
        phase('head', 0, 30, tid=99),
        phase('capture_drain', 25, 30),
        api(0, 1, 1, name='cudaLaunchKernel_v7000'),
        api(5, 7, 2), api(Decimal('5.1'), Decimal('6.8'), 2, name='cuLaunchKernel', cat='cuda_driver'),
        api(8, 9, 3, name='cudaMemcpyAsync'), api(9, 10, 4, name='cuLaunchKernel', cat='cuda_driver'),
        api(0, 1, name='cudaStreamWaitEvent'),
        api(25, 30, name='cudaDeviceSynchronize'), api(7, 8, name='cudaDeviceSynchronize'),
        *activities,
        *(event('cpu_op', 'aten::mm', row['ts'], row['ts'] + row['dur'], **{'External id': 4})
          for row in activities for _ in range(2)),
        *(event('gpu_user_annotation', 'dust/head', row['ts'], row['ts'] + row['dur']) for row in activities),
    ]


def test_known_answer_timeline():
    result = summary(timeline())
    assert result['status'] == 'degraded'
    window, = result['windows']
    assert window['scope'] == 'estimate_window'
    device, peer = window['devices']
    assert window['duration_ns'] == 30_000
    assert device['device'] == 0
    assert device['work']['kernel'] == dict(count=4, raw_sum_ns=16_000, union_ns=14_000)
    assert device['work']['copy'] == dict(count=1, raw_sum_ns=3_000, union_ns=3_000)
    assert device['busy_ns'] == 16_000
    assert device['idle'] == dict(leading_ns=2_000, interior_ns=4_000, trailing_ns=8_000, total_ns=14_000)
    assert device['interior_gap_durations_ns'] == dict(count=2, sum=4_000, mean=2_000, median=2_000,
                                                       p90=2_000, max=2_000)
    assert device['work_partition_ns'] == dict(kernel_only=13_000, memory_only=2_000, overlap=1_000)
    assert device['phase_partition_ns'] == dict(clean=4_000, direct=8_000, overlap=2_000, unattributed=2_000)
    assert device['phases']['direct']['work']['kernel'] == dict(count=2, raw_sum_ns=8_000, union_ns=8_000)
    assert device['copy_bytes_by_direction'] == dict(DtoH=16)
    assert device['kernel_start_minus_api_return_ns']['min'] == -1_000
    assert device['attribution'] == dict(linked=4, missing_api=1, attributed=4)
    assert peer['device'] == 1 and peer['busy_ns'] == 4_000 and peer['idle']['total_ns'] == 26_000

    host = result['host_apis']
    assert host['linked_launches']['count'] == 3
    assert host['linked_launches']['sum'] == 4_000
    assert host['raw_by_domain']['cuda_driver']['sum'] == 2_700
    assert host['thread_union_by_class_ns'] == dict(launch=4_000, copy=1_000, capture_drain=5_000,
                                                  host_wait=1_000, other=1_000)
    assert host['functions']['cudaStreamWaitEvent']['other']['count'] == 1
    wait = host['functions']['cudaDeviceSynchronize']
    assert wait['host_wait']['sum'] == 1_000 and wait['capture_drain']['sum'] == 5_000


def test_integer_tick_oracle_checks_both_partitions():
    device = summary(timeline())['windows'][0]['devices'][0]
    workload = [(2, 8, 'kernel', 'clean'), (6, 12, 'kernel', 'direct'), (11, 14, 'memory', 'direct'),
                (16, 18, 'kernel', 'direct'), (20, 22, 'kernel', 'unattributed')]
    assert_tick_partitions(device, workload, 30, tick_ns=1_000)


def assert_tick_partitions(device, workload, duration, *, tick_ns=1):
    work_ticks, phase_ticks = Counter(), Counter()
    for instant in range(duration):
        kinds = {kind for start, end, kind, _ in workload if start <= instant < end}
        phases = {phase for start, end, _, phase in workload if start <= instant < end}
        if kinds:
            work_ticks[next(iter(kinds)) + '_only' if len(kinds) == 1 else 'overlap'] += tick_ns
            phase_ticks[next(iter(phases)) if len(phases) == 1 else 'overlap'] += tick_ns
    assert work_ticks == device['work_partition_ns']
    assert phase_ticks == device['phase_partition_ns']


def test_legacy_envelope_preserves_rows_and_lanes_without_window_idle():
    repeated = gpu(10, 12, 1, **{'External id': 5})
    result = summary([
        phase('direct', 0, 4), phase('clean', 1, 2), api(1, 2, 1),
        repeated, dict(repeated), gpu(10, 12, 1, context=2, **{'External id': 5}),
        gpu(12, 13, 1, stream=8), gpu(15, 17, kind='gpu_memset', bytes=32),
    ])
    window, = result['windows']
    assert window['scope'] == 'activity_envelope'
    assert window['duration_ns'] is None
    assert result['indistinguishable_activity_rows'] == 1
    device, = window['devices']
    assert device['activity_count'] == 5 and device['busy_ns'] == 5_000
    assert device['work']['kernel'] == dict(count=4, raw_sum_ns=7_000, union_ns=3_000)
    assert device['work']['memset'] == dict(count=1, raw_sum_ns=2_000, union_ns=2_000)
    assert device['memset_bytes'] == 32
    assert device['activity_envelope_ns'] == 7_000
    assert device['idle'] == dict(leading_ns=None, interior_ns=2_000, trailing_ns=None, total_ns=None)
    assert {(lane['context'], lane['stream'], lane['count']) for lane in device['lanes']} == {
        (1, 7, 3), (2, 7, 1), (1, 8, 1),
    }
    assert device['phases']['clean']['activity_count'] == 4
    assert result['host_apis']['linked_launches']['count'] == 1


def test_missing_and_ambiguous_links_remain_visible():
    events = [phase('clean', 0, 3), api(1, 2, 1), api(1, 2, 1, tid=99),
              api(3, 4, 2), api(1, 2, 3, tid=99), gpu(5, 6, 1), gpu(6, 7, 2), gpu(7, 8, 3), gpu(8, 9)]
    result = summary(events)
    device, = result['windows'][0]['devices']
    assert device['attribution'] == dict(ambiguous_api=1, linked=2, missing_phase=2, missing_correlation=1)
    assert device['phase_partition_ns'] == dict(unattributed=4000)
    assert summary([*events, api(1, 2, 4, pid=200)])['attribution'] == dict(ambiguous_process=3, missing_correlation=1)


def test_overlapping_phase_ranges_are_ambiguous():
    result = summary([phase('clean', 0, 4), phase('direct', 1, 5), api(2, 3, 1), gpu(8, 9, 1)])
    assert result['attribution'] == dict(linked=1, ambiguous_phase=1)


def test_two_estimate_windows_exclude_intervening_work_and_clip_boundary():
    result = summary([phase('estimate', 0, 10), phase('estimate', 100, 110),
                      gpu(8, 12), gpu(50, 60), gpu(103, 105)])
    first, second = result['windows']
    assert result['outside_estimate_activity_count'] == 1
    assert [row['duration_ns'] for row in result['windows']] == [10_000, 10_000]
    assert (first['devices'][0]['busy_ns'], second['devices'][0]['busy_ns']) == (2_000, 2_000)
    assert first['devices'][0]['boundary_crossing_activity_count'] == 1
    assert first['devices'][0]['outside_window_raw_sum_ns'] == 2_000
    assert first['devices'][0]['work']['kernel']['raw_sum_ns'] == 4_000
    assert first['devices'][0]['idle']['total_ns'] == 8_000


def test_estimate_with_contained_issuer_and_positive_kernel_is_complete():
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8, tid=99),
        api(1, 2, 1, tid=99), gpu(2, 5, 1),
    ])
    assert result['status'] == 'complete'
    window, = result['windows']
    assert (window['status'], window['reasons']) == ('complete', [])
    assert window['host_apis']['linked_launches']['count'] == 1
    device, = window['devices']
    assert device['idle']['total_ns'] == 7_000


def test_copy_only_estimate_cannot_borrow_kernel_evidence_from_another_window():
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8), api(1, 2, 1), gpu(2, 5, 1),
        phase('estimate', 20, 30), phase('readout', 20, 28),
        api(21, 22, 2, name='cudaMemcpyAsync'),
        gpu(22, 25, 2, kind='gpu_memcpy', name='Memcpy DtoH', bytes=16),
    ])
    assert result['status'] == 'degraded'
    assert result['reasons'] == ['no_kernel_activity']
    first, second = result['windows']
    assert first['status'] == 'complete'
    assert first['devices'][0]['idle']['total_ns'] == 7_000
    assert (second['status'], second['reasons']) == ('degraded', ['no_kernel_activity'])
    device, = second['devices']
    assert device['busy_ns'] == 3_000
    assert device['idle']['total_ns'] is None
    assert device['copy_bytes_by_direction'] == {'DtoH': 16}


def test_copy_only_device_cannot_borrow_kernel_evidence_from_a_peer():
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8), api(1, 2, 1), gpu(2, 5, 1),
        api(2, 3, 2, name='cudaMemcpyAsync'),
        gpu(4, 6, 2, device=1, kind='gpu_memcpy', name='Memcpy HtoD', bytes=32),
    ])
    window, = result['windows']
    kernel_device, copy_device = window['devices']
    assert copy_device['idle']['total_ns'] is None
    assert copy_device['reasons'] == ['no_kernel_activity']
    assert copy_device['copy_bytes_by_direction'] == {'HtoD': 32}
    assert kernel_device['idle']['total_ns'] == 7_000
    assert (window['status'], window['reasons']) == ('degraded', ['no_kernel_activity'])
    assert result['status'] == 'degraded'


def test_zero_duration_kernel_preserves_count_without_proving_a_complete_estimate():
    result = summary([phase('estimate', 0, 10), phase('direct', 0, 8), api(1, 2, 1), gpu(2, 2, 1)])
    assert result['status'] == 'degraded'
    assert result['reasons'] == ['no_kernel_activity']
    window, = result['windows']
    assert (window['status'], window['reasons']) == ('degraded', ['no_kernel_activity'])
    device, = window['devices']
    assert device['work']['kernel'] == dict(count=1, raw_sum_ns=0, union_ns=0)
    assert device['busy_ns'] == 0
    assert device['idle']['total_ns'] is None


def test_delayed_kernel_degrades_both_windows_and_retains_its_issuing_phase():
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8),
        api(1, 2, 1), api(2, 3, 2), gpu(3, 4, 1),
        phase('estimate', 20, 30), gpu(23, 25, 2),
    ])
    assert result['status'] == 'degraded'
    first, second = result['windows']
    assert (first['status'], first['reasons']) == ('degraded', ['issued_activity_outside_estimate_window'])
    assert set(result['reasons']) == {'issued_activity_outside_estimate_window', 'issuer_outside_estimate_window'}
    assert first['devices'][0]['idle'] == dict(leading_ns=3_000, interior_ns=0, trailing_ns=6_000, total_ns=None)
    assert (second['status'], second['reasons']) == ('degraded', ['issuer_outside_estimate_window'])
    assert second['host_apis']['linked_launches']['count'] == 0
    device, = second['devices']
    assert device['phase_partition_ns'] == {'direct': 2_000}
    assert device['work']['kernel'] == dict(count=1, raw_sum_ns=2_000, union_ns=2_000)
    assert device['idle'] == dict(leading_ns=3_000, interior_ns=0, trailing_ns=5_000, total_ns=None)


@pytest.mark.parametrize(('kind', 'start', 'end'), [
    ('kernel', 14, 15),
    ('gpu_memcpy', 10, 11),
    ('gpu_memset', -2, 0),
])
def test_estimate_degrades_when_issued_activity_is_disjoint(kind, start, end):
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8),
        api(1, 2, 1, name='cudaGraphLaunch'),
        gpu(3, 5, 1), gpu(4, 6, 1, device=1), gpu(start, end, 1, device=2, kind=kind),
        phase('capture_drain', 8, 10), api(8, 10, name='cudaDeviceSynchronize'),
        phase('estimate', 20, 30), phase('hubs', 20, 28),
        api(21, 22, 2), gpu(25, 27, 2),
    ])
    assert (result['activity_count'], result['outside_estimate_activity_count']) == (4, 1)
    first, second = result['windows']
    assert (first['status'], first['reasons']) == ('degraded', ['issued_activity_outside_estimate_window'])
    assert set(result['reasons']) == {'issued_activity_outside_estimate_window', 'activity_outside_estimate_windows'}
    assert first['host_apis']['linked_launches']['count'] == 1
    device, peer = first['devices']
    assert device['phase_partition_ns'] == {'direct': 2_000}
    assert device['work']['kernel'] == dict(count=1, raw_sum_ns=2_000, union_ns=2_000)
    assert device['idle'] == dict(leading_ns=3_000, interior_ns=0, trailing_ns=5_000, total_ns=None)
    assert peer['busy_ns'] == 2_000 and peer['idle']['total_ns'] is None
    assert (second['status'], second['reasons']) == ('complete', [])
    assert second['devices'][0]['idle']['total_ns'] == 8_000


@pytest.mark.parametrize(('span', 'reasons', 'total_idle'), [
    ((14, 14), [], 8_000),
    ((9, 12), ['window_boundary_crossing'], 7_000),
    ((-2, 1), ['window_boundary_crossing'], 7_000),
])
def test_estimate_keeps_idle_for_zero_duration_or_partly_overlapping_issued_activity(span, reasons, total_idle):
    result = summary([
        phase('estimate', 0, 10), phase('direct', 0, 8),
        api(1, 2, 1), gpu(3, 5, 1), gpu(*span, 1),
    ])
    window, = result['windows']
    assert window['reasons'] == reasons
    assert window['devices'][0]['idle']['total_ns'] == total_idle


def test_estimate_does_not_claim_another_process_activity_with_the_same_correlation():
    activities, apis, annotations = read_kineto(dict(traceEvents=[
        phase('estimate', 0, 10), phase('direct', 0, 8),
        api(1, 2, 1), api(2, 3, 2), gpu(3, 5, 1),
        phase('hubs', 0, 8, pid=200), api(2, 3, 2, pid=200), gpu(14, 15, 2),
    ]))
    activities = [replace(activity, process=pid) for activity, pid in zip(activities, (100, 200))]
    result = reduce_trace(activities, apis, annotations)
    assert result['attribution'] == dict(linked=2, attributed=2)
    assert result['reasons'] == ['activity_outside_estimate_windows']
    window, = result['windows']
    assert (window['status'], window['reasons']) == ('complete', [])
    assert window['devices'][0]['idle']['total_ns'] == 8_000


@pytest.mark.parametrize('issuer', [(-4, -2), (-1, 2)])
def test_warmup_issuer_must_be_contained_in_estimate(issuer):
    result = summary([
        phase('direct', -5, 4), api(*issuer, 1),
        phase('estimate', 0, 10), gpu(2, 5, 1),
    ])
    assert result['status'] == 'degraded'
    assert result['reasons'] == ['issuer_outside_estimate_window']
    window, = result['windows']
    assert (window['status'], window['reasons']) == ('degraded', ['issuer_outside_estimate_window'])
    device, = window['devices']
    assert device['phase_partition_ns'] == {'direct': 3_000}
    assert device['busy_ns'] == 3_000
    assert device['idle']['total_ns'] is None


def test_copy_only_and_cpu_only_evidence():
    copy_only = summary([gpu(1, 2, kind='gpu_memcpy')])
    assert copy_only['status'] == 'degraded'
    assert 'no_kernel_activity' in copy_only['reasons']
    device, = copy_only['windows'][0]['devices']
    assert device['work']['kernel']['count'] == 0
    assert device['copy_bytes_by_direction'] == {}
    assert device['copies_missing_byte_count'] == 1
    cpu_only = summary([phase('estimate', 0, 5), phase('direct', 0, 4), event('cpu_op', 'aten::mm', 2, 3)])
    assert cpu_only['status'] == 'unavailable' and cpu_only['windows'][0]['devices'] == []
    assert cpu_only['windows'][0]['duration_ns'] == 5_000


@pytest.mark.parametrize(('events', 'message'), [
    ([phase('estimate', 1, 1)], 'positive'),
    ([phase('estimate', 1, 3), phase('estimate', 2, 4)], 'overlap'),
    ([gpu(2, 1)], 'duration'),
    ([gpu(0, Decimal('0.0001'))], 'nanosecond'),
    ([{**gpu(0, 1), 'args': {}}], 'device'),
    ([{**gpu(0, 1), 'ts': 'bad'}], 'timestamp'),
    ([None], 'row 0'),
])
def test_malformed_trace(events, message):
    with pytest.raises(ValueError, match=message):
        summary(events)
