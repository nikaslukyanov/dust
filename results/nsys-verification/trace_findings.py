"""Kernel and idle-gap evidence derived from the native SQLite export."""
from collections import Counter, defaultdict
from contextlib import closing
import sqlite3

from archive import require


def interval_evidence(activities, links, phases):
    kernels = {}
    gaps = Counter()
    largest = []
    previous = None
    for event in sorted(activities, key=lambda event: (event.start, event.end, event.row)):
        api = links[event.row]
        phase = phases[api.row][0]
        if event.kind == "kernel":
            kernels[event.row] = (phase, event.end - event.start)
        if event.end <= event.start:
            continue
        if previous is not None and previous.end < event.start:
            start, end = previous.end, event.start
            if api.end <= start:
                relation = "next_api_returned"
            elif api.start <= start:
                relation = "next_api_in_progress"
            else:
                relation = "next_api_not_started"
            gaps[relation] += end - start
            largest.append((end - start, start, previous, event, relation))
        if previous is None or event.end > previous.end:
            previous = event
    return kernels, gaps, sorted(largest, key=lambda row: (-row[0], row[1]))[:5]


def inspect_trace(sqlite, records, window, runtime):
    from new_implementation.trace_summary import _api_phases, _link_activities

    activities, apis, annotations = records
    links, problems = _link_activities(activities, apis, annotations)
    require(not problems, "cannot inspect trace without complete issuer links")
    phases = _api_phases(apis, annotations)
    kernels, gap_totals, largest = interval_evidence(activities, links, phases)
    device, = window["devices"]
    require(sum(gap_totals.values()) == device["idle"]["interior_ns"],
            "raw gap boundaries do not reconcile with reduced interior idle")

    # Accepted reader encodes the native SQLite rowid in the upper bits of each activity ID.
    from new_implementation.nsys_trace import ROW_ID_TABLE_BITS

    with closing(sqlite3.connect(sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        gpu = db.execute("SELECT id, name, totalMemory, computeMajor, computeMinor, uuid FROM TARGET_INFO_GPU").fetchall()
        expected = (device["device"], runtime["gpu"], runtime["gpu_memory_bytes"], *runtime["compute_capability"])
        require(len(gpu) == 1 and gpu[0][:-1] == expected, "SQLite GPU metadata differs from frozen runtime")
        short_names = {row << ROW_ID_TABLE_BITS: name for row, name in db.execute("""
            SELECT k.rowid, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        """)}
    require(kernels.keys() == short_names.keys(), "SQLite kernel short names do not cover recorded kernels")

    kernel_ns, kernel_count = Counter(), Counter()
    group_phases = defaultdict(Counter)
    for row, (phase, duration) in kernels.items():
        name = short_names[row]
        kernel_ns[name] += duration
        kernel_count[name] += 1
        group_phases[name][phase] += duration

    def neighbor(event):
        api = links[event.row]
        return dict(activity=short_names.get(event.row, event.name), gpu_interval_ns=[event.start, event.end],
                    issuing_phase=phases[api.row][0], issuing_api=api.name,
                    issuing_api_interval_ns=[api.start, api.end], correlation_id=event.correlation)

    def gap_summary(length, start, before, after, relation):
        end = start + length
        return dict(duration_ns=length, interval_ns=[start, end], at_gap_start=relation,
                    previous=neighbor(before), next=neighbor(after),
                    host_apis_overlapping_gap=[
                        dict(name=api.name, phase=phases[api.row][0], interval_ns=[api.start, api.end])
                        for api in apis if api.start < end and api.end > start
                    ])

    return dict(
        gpu_uuid=gpu[0][-1],
        top_kernel_groups=[
            dict(name=name, duration_sum_ns=duration, count=kernel_count[name],
                 duration_sum_by_issuing_phase_ns=dict(group_phases[name]))
            for name, duration in sorted(kernel_ns.items(), key=lambda item: (-item[1], item[0]))[:6]
        ],
        interior_gaps_by_next_api_at_gap_start_ns=dict(gap_totals),
        five_largest_interior_gaps=[
            gap_summary(*gap) for gap in largest
        ],
        all_observed_idle_removed_window_over_busy=window["duration_ns"] / device["busy_ns"],
    )
