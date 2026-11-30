from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from math import ceil
from statistics import median
from typing import NamedTuple


GPU_KINDS = {'kernel': 'kernel', 'gpu_memcpy': 'copy', 'gpu_memset': 'memset'}
API_DOMAINS = {'cuda_runtime', 'cuda_driver'}
PHASES = ('clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars', 'readout')
LAUNCHES = {'cudaLaunchKernel', 'cuLaunchKernel'}
WAITS = {'cudaStreamSynchronize', 'cudaDeviceSynchronize'}
SDPA_ROOT = 'aten::scaled_dot_product_attention'
SDPA_BACKEND = 'aten::_scaled_dot_product_efficient_attention'
SDPA_LEAF = 'aten::_efficient_attention_forward'


class Event(NamedTuple):
    row: int
    start: int
    end: int
    pid: int
    tid: int
    category: str
    name: str
    args: dict

    @property
    def duration(self):
        return self.end - self.start

    @property
    def thread(self):
        return self.pid, self.tid

    def encloses(self, event):
        return self.start <= event.start < self.end and event.end <= self.end


def require(condition, message):
    if not condition:
        raise ValueError(message)


def occupancy(rows):
    endpoints = [(time, label, change) for start, end, label in rows if start < end
                 for time, change in ((start, 1), (end, -1))]
    active, lengths, gaps = Counter(), Counter(), []
    previous = None
    for time, group in groupby(sorted(endpoints), key=lambda point: point[0]):
        if previous is not None:
            duration = time - previous
            if active:
                lengths[next(iter(active)) if len(active) == 1 else 'overlap'] += duration
            else:
                gaps.append(duration)
        for _, label, change in group:
            active[label] += change
            if not active[label]:
                del active[label]
        previous = time
    return sum(lengths.values()), dict(lengths), gaps


def owning_api(candidates):
    if len(candidates) == 1:
        return candidates[0]
    runtimes = [row for row in candidates if row.category == 'cuda_runtime']
    if len(runtimes) == 1:
        outer, = runtimes
        if all(row is outer or (outer.thread == row.thread and outer.encloses(row)) for row in candidates):
            return outer
    raise ValueError('ambiguous CUDA issuer')


def event_interval(row, event):
    start, duration = (event[field] * 1000 for field in ('ts', 'dur'))
    require(start == int(start) and duration == int(duration) and duration >= 0, 'invalid trace interval')
    return Event(row, int(start), int(start + duration), event['pid'], event['tid'], event['cat'],
                 event['name'], event.get('args', {}))


def distribution(durations):
    values = sorted(durations)
    count, total = len(values), sum(values)
    return dict(count=count, sum=total, mean=total / count if count else None,
                median=median(values) if count else None,
                p90=values[ceil(0.9 * count) - 1] if count else None, max=values[-1] if count else None)


def api_class(api, drain):
    if api.name in LAUNCHES:
        return 'launch'
    if api.name in WAITS:
        return 'capture_drain' if drain.encloses(api) else 'host_wait'
    return 'copy' if api.name == 'cudaMemcpyAsync' else 'other'


def audit_apis(apis, issuers, drain, scope):
    by_class, by_domain = defaultdict(list), defaultdict(list)
    functions = defaultdict(lambda: defaultdict(list))
    linked = []
    for api in apis:
        label = api_class(api, drain)
        by_class[label].append(api)
        by_domain[api.category].append(api.duration)
        functions[api.name][label].append(api.duration)
        if label == 'launch' and api.row in issuers:
            linked.append(api.duration)
    return dict(
        scope=scope,
        raw_by_class={name: distribution(event.duration for event in group) for name, group in by_class.items()},
        raw_by_domain={name: distribution(values) for name, values in by_domain.items()},
        functions={name: {label: distribution(values) for label, values in grouped.items()}
                   for name, grouped in functions.items()},
        thread_union_ns=occupancy((event.start, event.end, '') for event in apis)[0],
        thread_union_by_class_ns={name: occupancy((event.start, event.end, '') for event in group)[0]
                                  for name, group in by_class.items()},
        linked_launches=distribution(linked),
    )


def work_by_kind(events):
    grouped = defaultdict(list)
    for event in events:
        grouped[GPU_KINDS[event.category]].append(event)
    return {kind: dict(count=len(grouped[kind]), raw_sum_ns=sum(event.duration for event in grouped[kind]),
                       union_ns=occupancy((event.start, event.end, kind) for event in grouped[kind])[0])
            for kind in GPU_KINDS.values()}


def audit_device(window, device, events, links, groups):
    busy, work_partition, gaps = occupancy(
        (event.start, event.end, 'kernel_only' if event.category == 'kernel' else 'memory_only')
        for event in events)
    phase_busy, phase_partition, _ = occupancy((event.start, event.end, phase)
                                               for phase, group in groups.items() for event in group)
    require(phase_busy == busy, 'phase partition differs from device union')
    first, last = min(event.start for event in events), max(event.end for event in events)
    leading, interior, trailing = first - window.start, sum(gaps), window.end - last
    idle = leading + interior + trailing
    require(idle + busy == window.duration, 'device busy and idle differ from window')

    kernels = [event for event in events if event.category == 'kernel']
    lag = [event.start - links[event.row].end for event in kernels]
    copies = [event for event in events if event.category == 'gpu_memcpy']
    memsets = [event for event in events if event.category == 'gpu_memset']
    directions = Counter()
    for event in copies:
        direction, = set(event.name.split()) & {'HtoD', 'DtoH', 'DtoD', 'HtoH', 'PtoP'}
        if 'bytes' in event.args:
            directions[direction] += event.args['bytes']
    lanes = Counter((event.args['context'], event.args['stream']) for event in events)
    return dict(
        device=device, activity_count=len(events), activity_envelope_ns=last - first, busy_ns=busy,
        idle=dict(leading_ns=leading, interior_ns=interior, trailing_ns=trailing, total_ns=idle),
        reasons=[], boundary_crossing_activity_count=0, outside_window_raw_sum_ns=0,
        raw_sum_ns=sum(event.duration for event in events), work=work_by_kind(events),
        work_partition_ns={'kernel_only': 0, 'memory_only': 0, 'overlap': 0, **work_partition},
        phase_partition_ns=phase_partition,
        phases={phase: dict(activity_count=len(group), work=work_by_kind(group),
                            union_ns=occupancy((event.start, event.end, phase) for event in group)[0])
                for phase, group in groups.items()},
        attribution={'linked': len(links), 'attributed': sum(map(len, groups.values()))},
        lanes=[dict(context=context, stream=stream, count=count) for (context, stream), count in sorted(lanes.items())],
        interior_gap_durations_ns=distribution(gaps), kernel_durations_ns=distribution(event.duration for event in kernels),
        kernel_start_minus_api_return_ns=dict(**distribution(lag), min=min(lag),
                                             negative_count=sum(value < 0 for value in lag)),
        copy_bytes_by_direction=dict(directions), copies_missing_byte_count=sum('bytes' not in e.args for e in copies),
        memset_bytes=sum(e.args.get('bytes', 0) for e in memsets),
        memsets_missing_byte_count=sum('bytes' not in e.args for e in memsets),
        top_memory_activity_names=[list(row) for row in Counter(e.name for e in events
                                                                if e.category != 'kernel').most_common(10)],
    )


def audit_sdpa(operators, groups, links):
    by_name = defaultdict(list)
    for op in sorted(operators, key=lambda row: (row.start, -row.end)):
        group = by_name[op.name]
        if not group or not group[-1].encloses(op):
            group.append(op)
    require(set(by_name) == {SDPA_ROOT, SDPA_BACKEND, SDPA_LEAF}, 'unexpected SDPA operators')
    roots, backends, leaves = (by_name[name] for name in (SDPA_ROOT, SDPA_BACKEND, SDPA_LEAF))
    require(len(roots) == len(backends) == len(leaves) > 0, 'SDPA operator count mismatch')
    ids = {leaf.args['External id']: leaf for leaf in leaves}
    require(len(ids) == len(leaves), 'SDPA leaf external IDs are not unique')
    seen, names = set(), Counter()
    for root, backend, leaf in zip(roots, backends, leaves):
        require(root.encloses(backend) and backend.encloses(leaf), 'SDPA CPU nesting mismatch')
    phase_calls = Counter()
    for phase, events in groups.items():
        for kernel in events:
            if kernel.category != 'kernel' or not any(term in kernel.name.lower() for term in ('attention', 'fmha')):
                continue
            external = kernel.args['External id']
            leaf = ids[external]
            api = links[kernel.row]
            require(leaf.encloses(api) and api.args['External id'] == external and external not in seen
                    and kernel.duration > 0, 'SDPA device link mismatch')
            seen.add(external)
            names[kernel.name] += 1
            phase_calls[phase] += 1
    require(seen == ids.keys(), 'SDPA leaves lack linked device kernels')
    count = len(roots)
    evidence = dict(operators={name: len(group) for name, group in by_name.items()}, observed_backends=['efficient'],
                trace_kernel_name_matches=dict(names), trace_kernel_name_filter=['attention', 'fmha'],
                linked_backend_calls={'efficient': count}, linked_device_names={'efficient': dict(names)},
                root_coverage=dict(public_calls=count, by_backend={'efficient': count}, failures={},
                                   orphan_backend_calls=0))
    return evidence, dict(phase_calls)


def audit_trace(trace):
    require(trace['schemaVersion'] == 1 and trace.get('timestampUnit', 'us') == 'us', 'unsupported trace format')
    device, = trace['deviceProperties']
    require({key: device[key] for key in ('id', 'name', 'totalGlobalMem', 'computeMajor', 'computeMinor')}
            == dict(id=0, name='NVIDIA L40S', totalGlobalMem=47803596800, computeMajor=8, computeMinor=9)
            and trace['cuda_runtime_version'] == 12080 and trace['cuda_driver_version'] == 12040,
            'trace GPU or CUDA identity mismatch')

    gpu, apis, annotations, operators = [], [], {}, []
    for row, entry in enumerate(trace['traceEvents']):
        if entry['ph'] != 'X':
            continue
        category, name = entry.get('cat'), entry['name']
        if category in GPU_KINDS:
            gpu.append(event_interval(row, entry))
        elif category in API_DOMAINS:
            apis.append(event_interval(row, entry))
        elif category == 'user_annotation' and name.startswith('dust/'):
            phase = name.removeprefix('dust/')
            require(phase not in annotations, 'duplicate DUST annotation')
            annotations[phase] = event_interval(row, entry)
        elif category == 'cpu_op' and any(term in name for term in ('scaled_dot_product', '_efficient_attention',
                                                                    '_flash_attention')):
            operators.append(event_interval(row, entry))

    require(annotations.keys() == set(PHASES) | {'estimate', 'capture_drain'}, 'unexpected DUST capture markers')
    window, marker = annotations['estimate'], annotations['capture_drain']
    require(all(e.thread == window.thread for e in (*annotations.values(), *apis, *operators)),
            'unexpected host process or thread')
    require(all(window.encloses(e) and e.duration > 0 for key, e in annotations.items() if key != 'estimate'),
            'phase outside estimate window')
    require(gpu and all((e.pid, e.tid) == (device['id'], e.args['stream'])
                        and e.args['device'] == device['id'] and e.duration > 0 for e in gpu),
            'unexpected device activity')
    device_rows = {(e.start, e.end, e.pid, e.args['context'], e.tid, e.category, e.name,
                    e.args['correlation'], e.args.get('bytes')) for e in gpu}
    require(len(device_rows) == len(gpu), 'duplicate device activity rows')

    by_corr, links, groups = defaultdict(list), {}, defaultdict(list)
    for api in apis:
        by_corr[api.pid, api.args['correlation']].append(api)
    phases = sorted((annotations[name] for name in PHASES), key=lambda e: e.start)
    starts = [e.start for e in phases]
    require(all(left.end <= right.start for left, right in zip(phases, phases[1:])), 'overlapping phase markers')
    for event in gpu:
        require(window.encloses(event), 'device activity outside estimate window')
        api = owning_api(by_corr[window.pid, event.args['correlation']])
        idx = bisect_right(starts, api.start) - 1
        require(idx >= 0 and phases[idx].encloses(api), 'issuer outside a same-thread DUST phase')
        require(api.args['External id'] == event.args['External id'], 'device and API external IDs differ')
        links[event.row] = api
        groups[phases[idx].name.removeprefix('dust/')].append(event)
    require(groups.keys() == set(PHASES), 'missing phase device activity')

    issuers = {api.row for api in links.values()}
    window_apis = [api for api in apis if window.encloses(api)]
    drain, = [api for api in window_apis if api.category == 'cuda_runtime'
              and api.name == 'cudaDeviceSynchronize' and marker.encloses(api) and api.duration > 0]
    last_submit = max(api.end for api in apis if api.start < window.end and api.end > window.start
                      and (api.row in issuers or api.name in LAUNCHES
                           or api.name in ('cudaMemcpyAsync', 'cudaMemsetAsync')))
    last_work = max(event.end for event in gpu)
    require(marker.start >= last_submit and drain.end >= last_work, 'final device drain precedes work')
    drain_evidence = dict(reason=None, last_submission_end_ns=last_submit, last_activity_end_ns=last_work,
                          host_process=window.pid, host_thread=window.tid, annotation_row=marker.row,
                          annotation_boundary_ns=[marker.start, marker.end], api_row=drain.row, api_name=drain.name,
                          api_correlation=drain.args['correlation'], api_boundary_ns=[drain.start, drain.end])
    observed = audit_device(window, device['id'], gpu, links, groups)
    require(all(phase['work']['kernel']['union_ns'] > 0 for phase in observed['phases'].values()),
            'missing phase kernel activity')
    raw = dict(status='complete', reasons=[], duration_unit='ns', activity_count=len(gpu),
               attribution=observed['attribution'], indistinguishable_activity_rows=0,
               outside_estimate_activity_count=0, host_apis=audit_apis(apis, issuers, marker, 'capture'),
               windows=[dict(scope='estimate_window', duration_ns=window.duration, boundary_ns=[window.start, window.end],
                             devices=[observed], host_process=window.pid, host_thread=window.tid,
                             annotation_row=window.row, host_apis=audit_apis(window_apis, issuers, marker,
                                                                          'calls_contained_in_estimate_window'),
                             final_device_drain=drain_evidence, status='complete', reasons=[])])
    sdpa, phase_calls = audit_sdpa(operators, groups, links)
    cpu_us = {name: event.duration / 1000 for name, event in annotations.items()}
    return raw, sdpa, cpu_us, phase_calls
