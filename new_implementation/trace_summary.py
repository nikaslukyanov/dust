"""Reduce GPU activity records without loading PyTorch."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from statistics import median
import re


GPU_KINDS = {'kernel': 'kernel', 'gpu_memcpy': 'copy', 'gpu_memset': 'memset'}
API_DOMAINS = {'cuda_runtime', 'cuda_driver'}
COPY_DIRECTION = re.compile(r'\b(?:HtoD|DtoH|DtoD|HtoH|PtoP)\b')
PHASES = {
    'clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars', 'readout',
    'apply', 'capture_drain', 'split_readout', 'allocation',
}
ANNOTATION_NAMES = {f'dust/{name}' for name in PHASES | {'estimate'}}
LAUNCH_APIS = {
    'cudaLaunch', 'cudaLaunchKernel', 'cudaLaunchKernelEx', 'cudaLaunchKernelExC',
    'cudaLaunchCooperativeKernel', 'cudaLaunchCooperativeKernelMultiDevice', 'cudaGraphLaunch',
    'cuLaunch', 'cuLaunchGrid', 'cuLaunchGridAsync', 'cuLaunchKernel', 'cuLaunchKernelEx',
    'cuLaunchCooperativeKernel', 'cuLaunchCooperativeKernelMultiDevice', 'cuGraphLaunch',
}
WAIT_APIS = {
    'cudaDeviceSynchronize', 'cudaThreadSynchronize', 'cudaStreamSynchronize', 'cudaEventSynchronize',
    'cuCtxSynchronize', 'cuStreamSynchronize', 'cuEventSynchronize',
}
API_SUFFIX = re.compile(r'(?:_v[0-9]+|_ptsz|_ptds)+$')
COPY_API = re.compile(r'(?:cuda|cu)Memcpy(?:2D|3D|HtoD|DtoH|DtoD|DtoA|AtoD|HtoA|AtoH|AtoA)?'
                      r'(?:ToArray|FromArray|ArrayToArray|Peer|ToSymbol|FromSymbol)?(?:Async)?')


@dataclass(frozen=True)
class Activity:
    row: int
    start: int
    end: int
    process: int | None
    device: int
    context: int
    stream: int
    kind: str
    correlation: int | None
    name: str
    copy_kind: str | None
    nbytes: int | None


@dataclass(frozen=True)
class Api:
    row: int
    start: int
    end: int
    process: int
    thread: int
    domain: str
    name: str
    correlation: int | None
    return_value: int | None = None


@dataclass(frozen=True)
class Annotation:
    row: int
    start: int
    end: int
    process: int
    thread: int
    name: str


def _nanoseconds(value, field):
    if type(value) not in (int, float, Decimal):
        raise ValueError(f'invalid {field}')
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f'non-finite {field}')
    numerator, denominator = number.as_integer_ratio()
    ns, fraction = divmod(numerator * 1000, denominator)
    if fraction:
        raise ValueError(f'{field} must resolve to integer nanoseconds')
    return ns


def _integer(data, field, optional=False):
    value = data.get(field)
    if value is None and optional:
        return None
    if type(value) is not int:
        raise ValueError(f'invalid {field}')
    return value


def read_kineto(trace):
    """Decode complete events in Chrome trace microseconds. displayTimeUnit is a UI preference."""
    if not isinstance(trace, dict) or not isinstance(trace.get('traceEvents'), list):
        raise ValueError('Kineto input requires a traceEvents array')
    if (trace.get('displayTimeUnit', 'ms') not in ('ns', 'us', 'ms', 's')
            or trace.get('timestampUnit', 'us') != 'us'):
        raise ValueError('unsupported Kineto time unit')

    activities, apis, annotations = [], [], []
    for row, event in enumerate(trace['traceEvents']):
        try:
            if not isinstance(event, dict):
                raise ValueError('expected an event object')
            category, name = event.get('cat'), event.get('name')
            if event.get('ph') != 'X':
                continue
            is_annotation = category == 'user_annotation' and name in ANNOTATION_NAMES
            if category not in GPU_KINDS and category not in API_DOMAINS and not is_annotation:
                continue
            if not isinstance(name, str) or not name:
                raise ValueError('invalid name')
            start = _nanoseconds(event.get('ts'), 'timestamp')
            duration = _nanoseconds(event.get('dur'), 'duration')
            if duration < 0:
                raise ValueError('negative duration')
            end = start + duration
            args = event.get('args', {})
            if not isinstance(args, dict):
                raise ValueError('invalid args')
            if category in GPU_KINDS:
                kind = GPU_KINDS[category]
                direction = COPY_DIRECTION.search(name) if kind == 'copy' else None
                nbytes = _integer(args, 'bytes', optional=True)
                if nbytes is not None and nbytes < 0:
                    raise ValueError('negative bytes')
                # Kineto uses pid/tid for GPU lanes. The host owner PID is absent.
                activities.append(Activity(
                    row, start, end, None, _integer(args, 'device'), _integer(args, 'context'),
                    _integer(args, 'stream'), kind, _integer(args, 'correlation', optional=True),
                    name, direction.group() if direction else None, nbytes,
                ))
            elif category in API_DOMAINS:
                apis.append(Api(row, start, end, _integer(event, 'pid'), _integer(event, 'tid'),
                                category, name, _integer(args, 'correlation', optional=True)))
            else:
                annotations.append(Annotation(row, start, end, _integer(event, 'pid'),
                                              _integer(event, 'tid'), name.removeprefix('dust/')))
        except (TypeError, ValueError) as error:
            raise ValueError(f'row {row}: {error}') from error
    return activities, apis, annotations


def _thread(record):
    return record.process, record.thread


def _contains(outer, inner):
    return outer.start <= inner.start and inner.end <= outer.end and inner.start < outer.end


def _canonical_api(candidates):
    if len(candidates) == 1:
        return candidates[0]
    runtime = [api for api in candidates if api.domain == 'cuda_runtime']
    if len(runtime) == 1:
        outer, = runtime
        if all(api == outer or (_thread(api) == _thread(outer) and _contains(outer, api))
               for api in candidates):
            return outer
    return None


def _api_phases(apis, annotations):
    per_thread = defaultdict(list)
    for annotation in annotations:
        if annotation.name in PHASES:
            per_thread[_thread(annotation)].append(annotation)
    phases = {}
    for api in apis:
        enclosing = [r for r in per_thread[_thread(api)] if _contains(r, api)]
        innermost = {r.name for r in enclosing if not any(
            _contains(r, other) and (r.start, r.end) != (other.start, other.end)
            for other in enclosing
        )}
        if len(innermost) == 1:
            phases[api.row] = (innermost.pop(), 'attributed')
        else:
            phases[api.row] = ('unattributed', 'ambiguous_phase' if innermost else 'missing_phase')
    return phases


def _link_activities(activities, apis, annotations):
    per_process = defaultdict(list)
    processes = {api.process for api in apis} | {r.process for r in annotations}
    for api in apis:
        if api.correlation is not None:
            per_process[api.process, api.correlation].append(api)
    links, problems = {}, {}
    for activity in activities:
        owner = activity.process
        if activity.correlation is None:
            problems[activity.row] = 'missing_correlation'
            continue
        if owner is None and len(processes) > 1:
            problems[activity.row] = 'ambiguous_process'
            continue
        if owner is None and processes:
            owner, = processes
        candidates = per_process.get((owner, activity.correlation), ())
        api = _canonical_api(candidates)
        if api is None:
            problems[activity.row] = 'ambiguous_api' if candidates else 'missing_api'
        else:
            links[activity.row] = api
    return links, problems


def _merged(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _union(intervals):
    return sum(end - start for start, end in _merged(intervals))


def _distribution(values):
    values = sorted(values)
    count = len(values)
    total = sum(values)
    return dict(count=count, sum=total, mean=total / count if count else None,
                median=median(values) if count else None, p90=values[(9 * count - 1) // 10] if count else None,
                max=values[-1] if count else None)


def _api_class(api, phase):
    name = API_SUFFIX.sub('', api.name)
    if name in LAUNCH_APIS:
        return 'launch'
    if name in WAIT_APIS:
        return 'capture_drain' if phase == 'capture_drain' else 'host_wait'
    if COPY_API.fullmatch(name):
        return 'copy'
    return 'other'


def _host_apis(apis, phases, links, scope):
    by_class, by_domain, by_thread = (defaultdict(list) for _ in range(3))
    by_function = defaultdict(lambda: defaultdict(list))
    linked_launches = []
    for api in apis:
        duration = api.end - api.start
        kind = _api_class(api, phases[api.row][0])
        by_class[kind].append(duration)
        by_domain[api.domain].append(duration)
        by_function[api.name][kind].append(duration)
        by_thread[_thread(api)].append((api.start, api.end, kind))
        if kind == 'launch' and api.row in links:
            linked_launches.append(duration)
    union_by_class = Counter()
    all_union = 0
    for intervals in by_thread.values():
        all_union += _union((start, end) for start, end, _ in intervals)
        for kind in {kind for _, _, kind in intervals}:
            union_by_class[kind] += _union((start, end) for start, end, label in intervals if label == kind)
    return dict(
        scope=scope, raw_by_class={kind: _distribution(durations) for kind, durations in by_class.items()},
        raw_by_domain={domain: _distribution(durations) for domain, durations in by_domain.items()},
        functions={name: {kind: _distribution(durations) for kind, durations in classes.items()}
                   for name, classes in by_function.items()},
        thread_union_ns=all_union, thread_union_by_class_ns=dict(union_by_class),
        linked_launches=_distribution(linked_launches),
    )


def _final_device_drain(window, annotations, apis, rows, issuers):
    submission_end = max((api.end for api in apis if api.row in issuers
                          or _api_class(api, None) in ('launch', 'copy')
                          or api.name.startswith(('cudaMemset', 'cuMemset'))), default=None)
    activity_end = max((activity.end for activity in rows), default=None)
    evidence = dict(last_submission_end_ns=submission_end, last_activity_end_ns=activity_end)
    markers = [marker for marker in annotations if marker.name == 'capture_drain'
               and _thread(marker) == _thread(window) and marker.start < marker.end and _contains(window, marker)]
    if not markers:
        return dict(evidence, reason='missing_positive_same_thread_drain_annotation')
    candidates = [(marker, api) for marker in markers for api in apis
                  if api.domain == 'cuda_runtime' and API_SUFFIX.sub('', api.name) == 'cudaDeviceSynchronize'
                  and _thread(api) == _thread(marker) and api.start < api.end and _contains(marker, api)]
    if not candidates:
        return dict(evidence, reason='missing_positive_device_sync_in_drain_annotation')

    def timing_reason(marker, api):
        if submission_end is not None and marker.start < submission_end:
            return 'drain_precedes_end_of_work_submission'
        if activity_end is not None and api.end < activity_end:
            return 'drain_precedes_end_of_device_activity'
        return None

    possible_drains = [(marker, api) for marker, api in candidates if api.return_value in (None, 0)]
    confirmed_drains = [(marker, api) for marker, api in possible_drains
                        if api.return_value == 0 and timing_reason(marker, api) is None]
    marker, api = max(confirmed_drains or possible_drains or candidates,
                      key=lambda pair: (pair[1].end, pair[0].start))
    reason = 'device_sync_failed' if api.return_value not in (None, 0) else timing_reason(marker, api)
    if api.return_value is not None:
        evidence['api_return_value'] = api.return_value
    return dict(evidence, reason=reason, host_process=api.process, host_thread=api.thread,
                annotation_row=marker.row, annotation_boundary_ns=[marker.start, marker.end],
                api_row=api.row, api_name=api.name, api_correlation=api.correlation,
                api_boundary_ns=[api.start, api.end])


def _partition(intervals):
    endpoints = defaultdict(Counter)
    for start, end, label in intervals:
        if start < end:
            endpoints[start][label] += 1
            endpoints[end][label] -= 1
    partition, active = Counter(), Counter()
    previous = None
    for point, changes in sorted(endpoints.items()):
        if active:
            label = next(iter(active)) if len(active) == 1 else 'overlap'
            partition[label] += point - previous
        active.update(changes)
        for label in changes:
            if active[label] == 0:
                del active[label]
        previous = point
    return dict(partition)


def _occupancy(rows):
    kinds = defaultdict(list)
    for activity, start, end in rows:
        kinds[activity.kind].append((activity, start, end))
    return {
        kind: dict(count=len(kinds[kind]), raw_sum_ns=sum(a.end - a.start for a, _, _ in kinds[kind]),
                   union_ns=_union((start, end) for _, start, end in kinds[kind]))
        for kind in GPU_KINDS.values()
    }


def _device_summary(device, rows, window, phases, links, problems):
    envelope = max(a.end for a in rows) - min(a.start for a in rows)
    start, end = (window.start, window.end) if window else (min(a.start for a in rows), max(a.end for a in rows))
    clipped = [(a, max(a.start, start), min(a.end, end)) for a in rows]
    work = _occupancy(clipped)
    merged = _merged((a, b) for _, a, b in clipped)
    busy = sum(b - a for a, b in merged)
    gaps = [next_start - prev_end for (_, prev_end), (next_start, _) in zip(merged, merged[1:])]
    idle = dict(leading_ns=None, interior_ns=sum(gaps), trailing_ns=None, total_ns=None)
    if window and merged:
        idle.update(leading_ns=merged[0][0] - start, trailing_ns=end - merged[-1][1])

    by_phase, lanes = defaultdict(list), Counter()
    attribution, copy_bytes, lag = Counter(), Counter(), []
    for activity, a, b in clipped:
        lanes[activity.context, activity.stream] += 1
        if activity.nbytes is not None and activity.kind == 'copy':
            copy_bytes[activity.copy_kind or 'unknown'] += activity.nbytes
        api = links.get(activity.row)
        if api is None:
            name = 'unattributed'
            attribution[problems[activity.row]] += 1
        else:
            name, status = phases[api.row]
            attribution.update(('linked', status))
            if activity.kind == 'kernel':
                lag.append(activity.start - api.end)
        by_phase[name].append((activity, a, b))

    boundary_crossings = sum((a.start, a.end) != (s, e) for a, s, e in clipped)
    reasons = []
    if not work['kernel']['union_ns']:
        reasons.append('no_kernel_activity')
    if attribution['attributed'] != len(rows):
        reasons.append('unattributed_activity')
    if boundary_crossings:
        reasons.append('window_boundary_crossing')

    return dict(
        device=device, activity_count=len(rows), activity_envelope_ns=envelope, busy_ns=busy, idle=idle,
        reasons=reasons, boundary_crossing_activity_count=boundary_crossings,
        outside_window_raw_sum_ns=sum((s - a.start) + (a.end - e) for a, s, e in clipped),
        raw_sum_ns=sum(a.end - a.start for a in rows), work=work,
        work_partition_ns={'kernel_only': 0, 'memory_only': 0, 'overlap': 0, **_partition(
            (s, e, 'kernel_only' if a.kind == 'kernel' else 'memory_only') for a, s, e in clipped)},
        phase_partition_ns=_partition((s, e, phase) for phase, records in by_phase.items() for _, s, e in records),
        phases={phase: dict(activity_count=len(records), work=_occupancy(records),
                            union_ns=_union((s, e) for _, s, e in records))
                for phase, records in by_phase.items()},
        attribution=dict(attribution),
        lanes=[dict(context=context, stream=stream, count=count) for (context, stream), count in sorted(lanes.items())],
        interior_gap_durations_ns=_distribution(gaps),
        kernel_durations_ns=_distribution(a.end - a.start for a in rows if a.kind == 'kernel'),
        kernel_start_minus_api_return_ns={**_distribution(lag), 'min': min(lag, default=None),
                                         'negative_count': sum(value < 0 for value in lag)},
        copy_bytes_by_direction=dict(copy_bytes),
        copies_missing_byte_count=sum(a.kind == 'copy' and a.nbytes is None for a in rows),
        memset_bytes=sum(a.nbytes or 0 for a in rows if a.kind == 'memset'),
        memsets_missing_byte_count=sum(a.kind == 'memset' and a.nbytes is None for a in rows),
        top_memory_activity_names=Counter(a.name for a in rows if a.kind != 'kernel').most_common(10),
    )


def _indistinguishable_count(activities):
    return len(activities) - len({replace(activity, row=0) for activity in activities})


def reduce_trace(activities, apis, annotations):
    """Produce per-device occupancy and issuing-phase evidence from parsed, half-open intervals.

    Counts and duration sums use full source records. Occupancy uses intervals clipped to each
    explicit window. Total idle requires positive kernel occupancy on the device. Every linked
    issuer of overlapping activity must belong to the window's process and be contained in the
    window. All positive-duration activity linked to those contained issuers must overlap the window.
    """
    windows = sorted((r for r in annotations if r.name == 'estimate'), key=lambda r: r.start)
    for window in windows:
        if window.start >= window.end:
            raise ValueError('estimate window must have positive duration')
    if any(a.end > b.start for a, b in zip(windows, windows[1:])):
        raise ValueError('estimate windows overlap')

    phases = _api_phases(apis, annotations)
    links, problems = _link_activities(activities, apis, annotations)
    activities_by_api = defaultdict(list)
    for activity in activities:
        api = links.get(activity.row)
        if api is not None:
            activities_by_api[api.row].append(activity)
    attribution = Counter(problems.values())
    if links:
        attribution['linked'] = len(links)
        attribution.update(phases[api.row][1] for api in links.values())
    reasons = []
    if not activities:
        reasons.append('no_gpu_activity')
    elif not any(a.kind == 'kernel' and a.start < a.end for a in activities):
        reasons.append('no_kernel_activity')
    if not windows:
        reasons.append('no_estimate_window')
    if problems or attribution.get('attributed', 0) != len(links):
        reasons.append('unattributed_activity')
    indistinguishable = _indistinguishable_count(activities)
    if indistinguishable:
        reasons.append('indistinguishable_activity_rows')

    summaries, selected = [], set()
    for window in windows or [None]:
        by_device = defaultdict(list)
        for activity in activities:
            if window is None or (activity.start < window.end and activity.end > window.start
                                  and activity.process in (None, window.process)):
                by_device[activity.device].append(activity)
                selected.add(activity.row)
        devices = [_device_summary(device, rows, window, phases, links, problems)
                   for device, rows in sorted(by_device.items())]
        result = dict(
            scope='estimate_window' if window else 'activity_envelope',
            duration_ns=window.end - window.start if window else None,
            boundary_ns=[window.start, window.end] if window else None, devices=devices,
        )
        window_reasons = [reason for device in devices for reason in device['reasons']]
        if window:
            result.update(host_process=window.process, host_thread=window.thread, annotation_row=window.row)
            rows = [activity for group in by_device.values() for activity in group]
            window_links = {links[a.row].row for a in rows if a.row in links}
            contained_apis = [api for api in apis if api.process == window.process and _contains(window, api)]
            overlapping_apis = [api for api in apis if api.process == window.process
                                and api.start < window.end and api.end > window.start]
            result['host_apis'] = _host_apis(contained_apis, phases, window_links, 'calls_contained_in_estimate_window')
            result['final_device_drain'] = _final_device_drain(
                window, annotations, overlapping_apis, rows, window_links,
            )
            issuer_outside = not window_links <= {api.row for api in contained_apis}
            issued_activity_outside = any(
                activity.start < activity.end and (activity.start >= window.end or activity.end <= window.start)
                for api in contained_apis for activity in activities_by_api.get(api.row, ())
            )
            if issuer_outside:
                window_reasons.append('issuer_outside_estimate_window')
            if issued_activity_outside:
                window_reasons.append('issued_activity_outside_estimate_window')
            if not (issuer_outside or issued_activity_outside):
                for device in devices:
                    if device['work']['kernel']['union_ns']:
                        device['idle']['total_ns'] = result['duration_ns'] - device['busy_ns']
            if not rows:
                window_reasons.append('empty_estimate_window')
            if indistinguishable and _indistinguishable_count(rows):
                window_reasons.append('indistinguishable_activity_rows')
        else:
            window_reasons.extend(reasons)
        result.update(
            status='unavailable' if not devices else 'degraded' if window_reasons else 'complete',
            reasons=list(dict.fromkeys(window_reasons)),
        )
        reasons.extend(result['reasons'])
        summaries.append(result)
    outside = len(activities) - len(selected) if windows else None
    if outside:
        reasons.append('activity_outside_estimate_windows')
    return dict(
        status='unavailable' if not activities else 'degraded' if reasons else 'complete',
        reasons=list(dict.fromkeys(reasons)), duration_unit='ns', activity_count=len(activities),
        attribution=dict(attribution),
        indistinguishable_activity_rows=indistinguishable, outside_estimate_activity_count=outside,
        host_apis=_host_apis(apis, phases, activities_by_api, 'capture'),
        windows=summaries,
    )
