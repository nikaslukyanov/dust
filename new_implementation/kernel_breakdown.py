"""Where one profiled DUST estimate spends its GPU time: by phase and by kind of kernel.

    python new_implementation/kernel_breakdown.py runs/profile/mean/cached-suffix/trace.json.gz
    python new_implementation/kernel_breakdown.py A/trace.json.gz B/trace.json.gz --json breakdown.json

Reads the Kineto trace that profile_step.py writes (plain or gzipped) and needs no torch. Each GPU
kernel is charged to the dust/<phase> span that was open on the host when the kernel was launched
(matched through the CUDA correlation id), and to one category by its name.

Per phase (Lecture 3: benchmark to report, profile to find where the time goes):

- host s     the phase's span on the host thread.
- busy s     the union of its kernels' intervals on the GPU.
- busy/host  near 1: the GPU is the limit, so less GPU work means less time. Well below 1: the host
             is the limit (launch-bound), and the fix is fewer, larger kernels, not fewer FLOPs.
- kernels    how many were launched, and their median length. Thousands of kernels a few microseconds
             long are the launch-bound signature.
- launch s   host time inside the CUDA launch calls themselves.

Per category: share of the estimate's GPU busy time. `fused` is a kernel Inductor compiled (the fast
path); `elementwise`, `copy`, `norm` and `reduction` are separate eager kernels, each one pass over
its tensors in GPU memory.

Then the same shares inside each phase, and with --kernel the way back from a kernel to the code:

    python new_implementation/kernel_breakdown.py TRACE --kernel bfloat16_copy --phase direct

lists the operator chains that launch the kernels whose name contains the text (outermost first, with
the outer operator's input shapes), so a hot kernel can be traced to the line that causes it.

The profiler slows the host, so take step times from training runs and shares from here.
"""
import argparse
import bisect
import gzip
import json
import statistics
import sys
from pathlib import Path

CATEGORIES = (  # first match wins; attention before matmul because its kernels are CUTLASS too
    ('attention', ('fmha', 'AttentionKernel', 'flash_fwd', 'flash_attn')),
    ('fused', ('triton_',)),
    ('matmul', ('gemm', 'gemv', 'cutlass', 'xmma', 'dot_kernel')),
    ('copy', ('copy_kernel', 'CatArrayBatchedCopy', 'Memcpy', 'Memset')),
    ('norm', ('layer_norm', 'rms_norm')),
    ('reduction', ('reduce_kernel', 'SoftMax', 'softmax')),
    ('index', ('gather', 'scatter', 'index', 'Embedding')),
    ('random', ('distribution', 'philox')),
    ('elementwise', ('elementwise_kernel',)),
)
GPU_EVENTS = ('kernel', 'gpu_memcpy', 'gpu_memset')
LAUNCH = ('LaunchKernel', 'cuLaunch', 'cudaLaunch', 'GraphLaunch')


def category(name):
    return next((label for label, marks in CATEGORIES if any(mark in name for mark in marks)), 'other')


def union(intervals):
    """Total length covered by (start, end) intervals."""
    total, edge = 0.0, float('-inf')
    for start, end in sorted(intervals):
        if end > edge:
            total += end - max(start, edge)
            edge = end
    return total


def parse(trace):
    """(complete events, dust/<phase> host spans, phase_at(host time), CUDA calls by correlation id)."""
    events = [e for e in trace['traceEvents'] if e.get('ph') == 'X']
    spans = sorted((e['ts'], e['ts'] + e['dur'], e['name'][5:]) for e in events
                   if e.get('cat') == 'user_annotation' and e['name'].startswith('dust/') and e['name'] != 'dust/estimate')
    starts = [span[0] for span in spans]

    def phase_at(time):  # the innermost dust/<phase> span open at this host time
        open_spans = [s for s in spans[:bisect.bisect_right(starts, time)] if s[1] > time]
        return min(open_spans, key=lambda s: s[1] - s[0])[2] if open_spans else 'outside'

    launches = {e['args']['correlation']: e for e in events
                if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in e.get('args', {})}
    return events, spans, phase_at, launches


def breakdown(trace):
    """{phases, categories, phase_categories, total} from a Kineto trace dict; times in seconds."""
    events, spans, phase_at, launches = parse(trace)
    phases, categories, everything, mix = {}, {}, [], {}
    for event in events:
        if event.get('cat') not in GPU_EVENTS:
            continue
        launch = launches.get(event['args'].get('correlation'))
        phase = phase_at(launch['ts']) if launch else 'outside'
        interval = (event['ts'], event['ts'] + event['dur'])
        phases.setdefault(phase, []).append((interval, event['dur']))
        kind = category(event['name'])
        categories.setdefault(kind, []).append(event['dur'])
        mix.setdefault(phase, {})[kind] = mix.setdefault(phase, {}).get(kind, 0.0) + event['dur'] / 1e6
        everything.append(interval)
    busy = union(everything)
    host = {}
    for start, end, name in spans:
        host[name] = host.get(name, 0.0) + end - start
    launch_time, launch_count = {}, {}
    for launch in launches.values():
        if any(mark in launch['name'] for mark in LAUNCH):
            phase = phase_at(launch['ts'])
            launch_time[phase] = launch_time.get(phase, 0.0) + launch['dur']
            launch_count[phase] = launch_count.get(phase, 0) + 1
    rows = {}
    for name, kernels in phases.items():
        phase_busy = union(interval for interval, _ in kernels)
        rows[name] = dict(host_s=host.get(name, 0.0) / 1e6, busy_s=phase_busy / 1e6,
                          busy_over_host=phase_busy / host[name] if host.get(name) else None,
                          kernels=len(kernels), median_kernel_us=statistics.median(d for _, d in kernels),
                          launches=launch_count.get(name, 0), launch_s=launch_time.get(name, 0.0) / 1e6)
    window = (max(s[1] for s in spans) - min(s[0] for s in spans)) if spans else 0.0
    total = dict(host_s=window / 1e6, busy_s=busy / 1e6, busy_over_host=busy / window if window else None,
                 kernels=len(everything), launches=sum(launch_count.values()),
                 launch_s=sum(launch_time.values()) / 1e6)
    kinds = {name: dict(share=sum(d) / sum(map(sum, categories.values())), gpu_s=sum(d) / 1e6, kernels=len(d),
                        median_kernel_us=statistics.median(d))
             for name, d in sorted(categories.items(), key=lambda item: -sum(item[1]))}
    rows = dict(sorted(rows.items(), key=lambda item: -item[1]['busy_s']))
    return dict(phases=rows, categories=kinds, phase_categories={name: mix[name] for name in rows}, total=total)


def callers(trace, match, phase=None, depth=4):
    """Who launches the kernels whose name contains `match`: rows of (operator chain, outer input shapes).

    Each kernel's launch call is placed inside the host operators (cpu_op events) open on its thread at
    that moment; the chain lists up to `depth` of them, outermost first. Rows are sorted by GPU time.
    """
    events, _, phase_at, launches = parse(trace)
    threads = {}
    for op in events:
        if op.get('cat') == 'cpu_op':
            threads.setdefault(op['tid'], []).append(op)
    trees = {}
    for thread, ops in threads.items():  # operators nest on a thread, so one sweep gives each its parent
        ops.sort(key=lambda op: (op['ts'], -op['dur']))
        parents, stack = [], []
        for index, op in enumerate(ops):
            while stack and ops[stack[-1]]['ts'] + ops[stack[-1]]['dur'] <= op['ts']:
                stack.pop()
            parents.append(stack[-1] if stack else None)
            stack.append(index)
        trees[thread] = ([op['ts'] for op in ops], ops, parents)
    rows = {}
    for event in events:
        launch = launches.get(event.get('args', {}).get('correlation'))
        if event.get('cat') not in GPU_EVENTS or match not in event['name'] or launch is None:
            continue
        if phase is not None and phase_at(launch['ts']) != phase:
            continue
        starts, ops, parents = trees.get(launch['tid'], ([], [], []))
        index, chain = bisect.bisect_right(starts, launch['ts']) - 1, []
        while index is not None and index >= 0:
            if launch['ts'] < ops[index]['ts'] + ops[index]['dur']:
                chain.append(ops[index])
            index = parents[index]
        chain.reverse()
        key = (' > '.join(op['name'].replace('aten::', '') for op in chain[:depth]) or '(no operator)',
               json.dumps(chain[0]['args'].get('Input Dims')) if chain else 'null')
        row = rows.setdefault(key, dict(chain=key[0], input_dims=json.loads(key[1]), kernels=0, gpu_s=0.0))
        row['kernels'] += 1
        row['gpu_s'] += event['dur'] / 1e6
    for row in rows.values():
        row['mean_kernel_us'] = 1e6 * row['gpu_s'] / row['kernels']
    return sorted(rows.values(), key=lambda row: -row['gpu_s'])


def load(path):
    opener = gzip.open if Path(path).suffix == '.gz' else open
    with opener(path, 'rt') as file:
        return json.load(file)


def format_report(report):
    ratio = lambda value: '     -' if value is None else f'{value:6.2f}'
    lines = [f'{"phase":<10}{"host s":>9}{"busy s":>9}{"busy/host":>10}{"kernels":>9}{"median us":>10}{"launch s":>9}']
    for name, row in report['phases'].items():
        lines.append(f'{name:<10}{row["host_s"]:>9.3f}{row["busy_s"]:>9.3f}{ratio(row["busy_over_host"]):>10}'
                     f'{row["kernels"]:>9}{row["median_kernel_us"]:>10.1f}{row["launch_s"]:>9.3f}')
    total = report['total']
    lines.append(f'{"estimate":<10}{total["host_s"]:>9.3f}{total["busy_s"]:>9.3f}{ratio(total["busy_over_host"]):>10}'
                 f'{total["kernels"]:>9}{"":>10}{total["launch_s"]:>9.3f}')
    lines.append('')
    lines.append(f'{"category":<12}{"share":>8}{"GPU s":>9}{"kernels":>9}{"median us":>10}')
    for name, row in report['categories'].items():
        lines.append(f'{name:<12}{100 * row["share"]:>7.1f}%{row["gpu_s"]:>9.3f}{row["kernels"]:>9}'
                     f'{row["median_kernel_us"]:>10.1f}')
    lines.append('')
    names = list(report['categories'])
    lines.append(f'{"share of phase":<16}' + ''.join(f'{name[:11]:>12}' for name in names))
    for phase, mix in report['phase_categories'].items():
        whole = sum(mix.values())
        if whole:
            lines.append(f'{phase:<16}' + ''.join(f'{100 * mix.get(name, 0.0) / whole:>11.0f}%' for name in names))
    return '\n'.join(lines)


def format_callers(rows, limit=12):
    lines = [f'{"GPU ms":>9}{"kernels":>9}{"mean us":>9}  launched by (outermost first), outer input shapes']
    for row in rows[:limit]:
        lines.append(f'{1e3 * row["gpu_s"]:>9.1f}{row["kernels"]:>9}{row["mean_kernel_us"]:>9.1f}  '
                     f'{row["chain"]}  {json.dumps(row["input_dims"])}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('traces', nargs='+', type=Path)
    parser.add_argument('--json', type=Path, help='Also write every report to this file.')
    parser.add_argument('--kernel', help='Instead of the breakdown: who launches kernels whose name contains this.')
    parser.add_argument('--phase', help='With --kernel: only kernels launched in this phase.')
    args = parser.parse_args()
    reports = {}
    for path in args.traces:
        trace = load(path)
        if args.kernel:
            reports[str(path)] = rows = callers(trace, args.kernel, args.phase)
            print(f'== {path}: kernels matching {args.kernel!r}' + (f' in {args.phase}' if args.phase else ''))
            print(format_callers(rows) + '\n')
            continue
        reports[str(path)] = report = breakdown(trace)
        print(f'== {path}\n{format_report(report)}\n')
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
