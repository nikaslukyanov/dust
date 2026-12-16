"""Draw the presentation's profiling and training figures from the archived run files.

    python presentation/make_figures.py
    python presentation/make_figures.py --eager-trace E.json.gz --fast-trace F.json.gz

The second form also draws gpu-snapshots.png. It needs two Kineto traces that are too large for the
repository: `eager/trace.json.gz` and `running/trace.json.gz` in the W&B artifact
`fast-profile-traces-b8cfcb2` (checksums: results/fast-profile/trace-sha256.txt).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'new_implementation'))
import kernel_breakdown as kb  # noqa: E402

RESULTS, OUT = ROOT / 'results', Path(__file__).resolve().parent / 'figures'
BLUE, ORANGE, AQUA, YELLOW, PINK = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
GRAY, INK, MUTED, GRID = '#b4b4b4', '#191919', '#666666', '#e4e4e4'
SEEDS = (42, 43, 44, 45, 46)
ARMS = (('upstream', "Public code's\nmethod"), ('base', 'Fast path'), ('relu2', '+ relu² in bf16'),
        ('head', '+ compiled head'), ('stack', '+ site resume'))
PEAK_FLOPS = 362e12  # L40S bf16

plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 13,
                     'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.axisbelow': True, 'savefig.dpi': 200, 'figure.facecolor': 'white'})


def records(path):
    return [json.loads(line) for line in (RESULTS / path / 'metrics.jsonl').read_text().splitlines() if line]


def finish(fig, name, title, note):
    fig.suptitle(title, x=0.02, y=0.98, ha='left', fontsize=20, fontweight='bold')
    fig.text(0.02, 0.015, note, fontsize=10, color=MUTED)
    fig.savefig(OUT / name)
    plt.close(fig)
    print('wrote', name)


def mean(arm, value):
    """Mean over seeds of one measure from scripts/fast_stack_compare.py's summary of the raw runs."""
    return statistics.mean(value(COMPARISON['runs'][f'seed{seed}/{arm}']) for seed in SEEDS)


def phase_figure():
    groups = (('Main noise trials', ('direct',), BLUE), ('Output head', ('head',), ORANGE),
              ('Attention internals', ('local',), AQUA), ('Attention outputs + embedding', ('hubs', 'embedding'), YELLOW),
              ('Scalars + clean pass', ('scalars', 'clean'), PINK))
    fig, ax = plt.subplots(figsize=(13, 6.2))
    fig.subplots_adjust(left=0.15, right=0.95, top=0.79, bottom=0.16)
    for y, (arm, label) in enumerate(ARMS):
        left = 0
        for name, phases, color in groups:
            width = mean(arm, lambda r: sum(r['phases'][p] for p in phases))
            ax.barh(y, width, left=left, color=color, height=0.6, edgecolor='white', linewidth=2,
                    label=name if y == 0 else None)
            if width > 0.45:
                ax.text(left + width / 2, y, f'{width:.2f}', ha='center', va='center', color='white' if color == BLUE else INK)
            left += width
        total = mean(arm, lambda r: r['step_ms'] / 1000)
        ax.text(max(left, total) + 0.1, y, f'{total:.2f} s', va='center', fontweight='bold', fontsize=15)
    ax.set_yticks(range(len(ARMS)), [label for _, label in ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel('Seconds per update')
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.tick_params(length=0)
    ax.spines['left'].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.012, 0.92), ncol=5, frameon=False,
               fontsize=11.5, handlelength=1, columnspacing=1.5)
    finish(fig, 'profile-phases.png', 'Each update went from 9.2 to 3.0 seconds',
           'Mean over 5 seeds of each run\'s median phase time; bold = median whole update. One L40S per seed. Each row adds to the row above.')


def utilization_figure():
    arms = [arm for arm, _ in ARMS]
    busy = [mean(arm, lambda r: r['gpu_utilisation']) for arm in arms]
    useful = [mean(arm, lambda r: 100 * r['flops_executed_per_step'] / PEAK_FLOPS / (r['step_ms'] / 1000)) for arm in arms]
    energy = [mean(arm, lambda r: r['train_energy_wh']) for arm in arms]
    print('busy', [round(v, 1) for v in busy], 'useful', [round(v, 1) for v in useful], 'Wh', [round(v, 2) for v in energy])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1.55, 1]})
    fig.subplots_adjust(left=0.15, right=0.96, top=0.76, bottom=0.17, wspace=0.1)
    y = np.arange(len(ARMS))
    ax = axes[0]
    for values, offset, color, label in ((busy, -0.19, GRAY, 'GPU is running something'),
                                         (useful, 0.19, BLUE, 'Share of peak compute rate reached')):
        ax.barh(y + offset, values, height=0.34, color=color, label=label)
        for at, value in zip(y, values):
            ax.text(value + 1.2, at + offset, f'{value:.0f}%', va='center', fontsize=12)
    ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel('Percent')
    ax.set_yticks(y, [label for _, label in ARMS])
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=11.5, handlelength=1)
    axes[1].barh(y, energy, height=0.5, color=BLUE)
    for at, value in zip(y, energy):
        axes[1].text(value + 0.8, at, f'{value:.1f}', va='center', fontsize=12)
    axes[1].set_xlim(0, 58); axes[1].set_xlabel('Watt-hours'); axes[1].set_yticks([])
    axes[1].set_title('GPU energy for one 61-update run', loc='left', fontsize=13)
    for ax in axes:
        ax.invert_yaxis(); ax.tick_params(length=0); ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.spines['left'].set_visible(False)
    finish(fig, 'profile-utilization.png', 'A busy GPU is not the same as a useful GPU',
           'Means over 5 seeds. Busy and power: nvidia-smi once a second. Compute rate: model FLOPs per update ÷ median update time ÷ 362 TFLOP/s (L40S, bf16).')


def kernel_figure():
    report = json.loads((RESULTS / 'fast-profile/breakdown.json').read_text())
    eager, fast = (report[f'{case}/cached-suffix/trace.json.gz']['categories'] for case in ('eager', 'running'))
    names = (('matmul', 'Matrix multiply'), ('fused', 'Fused kernels'), ('copy', 'Copies and casts'),
             ('elementwise', 'Small elementwise'), ('attention', 'Attention'), ('rest', 'Everything else'))
    def seconds(kinds, key):
        listed = [k for k, _ in names]
        return (sum(v['gpu_s'] for k, v in kinds.items() if k not in listed) if key == 'rest'
                else kinds.get(key, {'gpu_s': 0})['gpu_s'])
    fig, ax = plt.subplots(figsize=(13, 6.2))
    fig.subplots_adjust(left=0.17, right=0.95, top=0.80, bottom=0.16)
    y = np.arange(len(names))
    for kinds, offset, color, label in ((eager, -0.19, GRAY, "Before the fast path"), (fast, 0.19, BLUE, 'Fast path')):
        values = [seconds(kinds, key) for key, _ in names]
        ax.barh(y + offset, values, height=0.34, color=color, label=f'{label}: {sum(values):.1f} s of GPU work')
        for at, value in zip(y, values):
            ax.text(value + 0.03, at + offset, f'{value:.2f}' if value else 'none', va='center', fontsize=12)
    ax.set_yticks(y, [label for _, label in names]); ax.invert_yaxis()
    ax.set_xlim(0, 2.9); ax.set_xlabel('GPU seconds in one profiled update')
    ax.grid(axis='x', color=GRID, linewidth=0.8); ax.tick_params(length=0); ax.spines['left'].set_visible(False)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, handlelength=1)
    finish(fig, 'profile-kernels.png', 'The math stayed the same; the overhead around it shrank',
           'One Kineto profile per case on the same L40S (results/fast-profile). Measured before the last three speed fixes.')


def snapshot_figure(eager_path, fast_path):
    """The kernels on the GPU during three 2 ms windows, to scale."""
    colors = {'matmul': BLUE, 'elementwise': ORANGE, 'attention': AQUA, 'copy': YELLOW, 'fused': PINK}
    labels = {'matmul': 'Matrix multiply', 'elementwise': 'Small elementwise', 'attention': 'Attention',
              'copy': 'Copies and casts', 'fused': 'Fused kernels', 'other': 'Other'}
    panels = []
    for path, phase, label in ((eager_path, 'direct', 'Noise trials,\nbefore the fast path'), (fast_path, 'direct', 'Noise trials,\nfast path'),
                               (fast_path, 'head', 'Output head,\nbefore compiling it')):
        events, spans, phase_at, launches = kb.parse(kb.load(Path(path)))
        kernels = sorted((e['ts'], e['dur'], kb.category(e['name'])) for e in events if e.get('cat') in kb.GPU_EVENTS
                         and e['args'].get('correlation') in launches
                         and phase_at(launches[e['args']['correlation']]['ts']) == phase)
        starts = np.array([k[0] for k in kernels])
        length = 2000.0  # microseconds
        def busy(start):
            inside = kernels[np.searchsorted(starts, start - 5000):np.searchsorted(starts, start + length)]
            return kb.union((max(a, start), min(a + d, start + length)) for a, d, _ in inside if a + d > start) / length
        # The window whose busy share is the median of 200 evenly spaced ones, so it is not hand-picked.
        grid = np.linspace(starts[0], starts[-1] - length, 200)
        ranked = sorted(grid, key=busy)
        start = ranked[len(ranked) // 2]
        rows = [(a - start, d, c) for a, d, c in kernels if a + d > start and a < start + length]
        panels.append((label, rows, busy(start)))
        print(label.replace('\n', ' '), 'kernels', len(rows), 'busy', round(busy(start), 3))
    fig, axes = plt.subplots(3, 1, figsize=(13, 6.4), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.86, top=0.80, bottom=0.15, hspace=0.35)
    for ax, (label, rows, share) in zip(axes, panels):
        for kind in (*colors, 'other'):
            spans = [(max(a, 0), min(a + d, 2000) - max(a, 0)) for a, d, c in rows
                     if (c if c in colors else 'other') == kind]
            ax.broken_barh(spans, (0, 1), facecolors=colors.get(kind, GRAY), linewidth=0)
        ax.set_facecolor('#f4f4f4')
        ax.set_yticks([0.5], [label]); ax.set_ylim(0, 1); ax.set_xlim(0, 2000); ax.tick_params(length=0)
        ax.text(2030, 0.5, f'{len(rows)} kernels\nbusy {share:.0%}', va='center', fontsize=12.5)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[-1].set_xlabel('Microseconds')
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors.get(k, GRAY)) for k in (*colors, 'other')]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor='#f4f4f4', edgecolor=GRAY, linewidth=0.8))
    fig.legend(handles, [labels[k] for k in (*colors, 'other')] + ['GPU waiting'], loc='upper left',
               bbox_to_anchor=(0.012, 0.91), ncol=7, frameon=False, fontsize=11.5, handlelength=1, columnspacing=1.3)
    finish(fig, 'gpu-snapshots.png', 'What the GPU is doing, two milliseconds at a time',
           'Real kernels from Kineto traces (results/fast-profile), to scale. Each window is the one with median busy share for that phase.')


def curve(paths, x):
    """(x, mean, low, high) of validation loss over runs evaluated at the same steps."""
    runs = [[r for r in records(p) if 'val_loss' in r and r['step'] > 0] for p in paths]
    assert len({tuple(r['step'] for r in run) for run in runs}) == 1, paths
    losses = np.array([[r['val_loss'] for r in run] for run in runs])
    return np.mean([[x(r) for r in run] for run in runs], axis=0), losses.mean(0), losses.min(0), losses.max(0)


def training_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.17, wspace=0.08)
    minutes = lambda r: r['train_seconds'] / 60
    grids = [f'batchgrid-seed{s}' for s in (42, 43, 44)]
    panels = (
        (axes[0], 'Same data, less time', 'Training time (minutes)',
         (([f'fast-stack/seed{s}/upstream' for s in SEEDS], minutes, GRAY, "Public code's method"),
          ([f'fast-stack/seed{s}/stack' for s in SEEDS], minutes, BLUE, 'Ours: all speed fixes + running baseline'))),
        (axes[1], 'Same data and FLOPs, more updates', 'Training tokens (thousands)',
         (([f'{g}/b8' for g in grids], lambda r: r['step'] * 8 * 2048 / 1000, GRAY, 'Batch 8'),
          ([f'{g}/b4' for g in grids], lambda r: r['step'] * 4 * 2048 / 1000, BLUE, 'Batch 4'))))
    for ax, title, xlabel, lines in panels:
        for paths, x, color, label in lines:
            at, middle, low, high = curve(paths, x)
            ax.fill_between(at, low, high, color=color, alpha=0.2, linewidth=0)
            ax.plot(at, middle, color=color, linewidth=2.2, label=f'{label} ({middle[-1]:.2f})')
            ax.plot(at[-1], middle[-1], 'o', color=color, markersize=8, markeredgecolor='white', markeredgewidth=1.5)
        ax.set_title(title, loc='left', fontsize=14); ax.set_xlabel(xlabel); ax.set_xlim(0)
        ax.grid(axis='y', color=GRID, linewidth=0.8); ax.tick_params(length=0)
        ax.legend(frameon=False, loc='upper right', fontsize=12, title='Final validation loss in brackets', title_fontsize=10)
    axes[0].set_ylabel('Validation loss'); axes[0].set_ylim(5.8, 7.6)
    finish(fig, 'training-curves.png', 'Lower loss, sooner',
           'Lines: mean over 5 seeds (left) and 3 seeds (right); bands: range. The two panels are separate experiments, so the gains cannot be added.')


def test_loss(path):
    return json.loads((RESULTS / path / 'result.json').read_text())['test_at_best_val']


def paired(case, control, seeds=(42, 43, 44)):
    """(mean, SD, n) of case minus control test loss; paths contain {s} for the seed."""
    values = [test_loss(case.format(s=s)) - test_loss(control.format(s=s)) for s in seeds]
    return statistics.mean(values), statistics.stdev(values), len(values)


# Three-seed results whose runs predate this repository's run layout; values from the READMEs cited.
ADAPTIVE = {'Adaptive draws, after tuning': (0.0197, 0.0134, 3), 'Adaptive draws, stock settings': (0.0926, 0.0149, 3),
            'Adaptive draws by agreement': (0.2098, 0.0507, 3)}  # results/ab-three-seed, results/b-pilot


def all_results_figure():
    p3, p5, grid = 'p3-attention-credit/train/seed{s}-', 'p5-verify/seed{s}/', 'batchgrid-seed{s}/'
    per_step = [
        ('Batch 4 instead of 8', paired(grid + 'b4', grid + 'b8')),
        ('Batch 2 instead of 8', paired(grid + 'b2', grid + 'b8')),
        ('Reward baseline: clean pass', paired('p2-training/seed{s}/clean', 'p2-training/seed{s}/mean')),
        ('Reward baseline: running (P2)', paired('p2-training/seed{s}/running', 'p2-training/seed{s}/mean')),
        ('20 draws moved to embedding (P5)', paired(p5 + 'shift20', p5 + 'base', SEEDS)),
        ('10 draws moved to embedding (P5)', paired(p5 + 'shift10', p5 + 'base', SEEDS)),
        ('Learned reward baseline (P4, vs running)', (-0.0086, 0.0009, 4)),  # results/p4-learned-baseline
        ('Exact attention credit at 10M (P3)', paired('p3-attention-credit/train10m/seed{s}-exact',
                                                      'p3-attention-credit/train10m/seed{s}-gamma')),
        *((name, value) for name, value in ADAPTIVE.items()),
    ]
    ec, ec10 = 'exact-credit/train2-seed{s}/', 'exact-credit/train10m-seed{s}/'
    hybrid = [
        ('Exact credit in blocks (53% less time)', paired(ec + 'all', ec + 'base', SEEDS)),
        ('Pooling across depth', paired(ec + 'pool', ec + 'base', SEEDS)),
        ('Exact credit + pooling (half the time)', paired(ec + 'all-pool', ec + 'base', SEEDS)),
        ('Exact credit + pooling, batch 4 (half the time)', paired(ec + 'all-pool-b4', ec + 'base', SEEDS)),
        ('Batch 4 alone, 10M', paired(ec10 + 'b4', ec10 + 'base')),
        ('Exact credit + pooling, 10M (half the time)', paired(ec10 + 'all-pool', ec10 + 'base')),
        ('Exact credit + pooling, batch 4, 10M (half the time)', paired(ec10 + 'all-pool-b4', ec10 + 'base')),
    ]
    saving = [
        ('Cached suffix (13.5% less time)', paired('baseline-three-seed/seed-{s}/cached-suffix',
                                                   'baseline-three-seed/seed-{s}/full-replay')),
        ('Three later speed fixes (24% less time)', paired('fast-stack/seed{s}/stack', 'fast-stack/seed{s}/base', SEEDS)),
        ('Exact attention credit (P3, 5.7% less time)', paired(p3 + 'exact', p3 + 'gamma')),
        ('Attention internals frozen (6.0% less time)', paired(p3 + 'local0', p3 + 'gamma')),
        ('Half the main draws (fewer FLOPs)', paired(grid + 'b8-half', grid + 'b8')),
        ('Shared passes (34% less time)', paired('bc-gpu/seed{s}/chubs', 'bc-gpu/seed{s}/running')),
        ('Shared passes + block-0 sharing', paired('bc-gpu/seed{s}/cprime', 'bc-gpu/seed{s}/running')),
    ]
    for name, value in per_step + saving + hybrid:
        print(f'  {name}: {value[0]:+.4f} ± {value[1]:.4f} (n={value[2]})')
    groups = (per_step, saving, hybrid)
    fig, axes = plt.subplots(3, 1, figsize=(13, 14.5), sharex=True,
                             gridspec_kw={'height_ratios': [len(rows) for rows in groups]})
    fig.subplots_adjust(left=0.33, right=0.9, top=0.93, bottom=0.06, hspace=0.2)
    titles = ('Better loss per update, at the same compute', 'Less time or compute per update: loss should not rise',
              'Exact credit inside a block (hybrid, PR #22): less time and lower loss')
    for ax, rows, title in zip(axes, groups, titles):
        for y, (name, (mean, sd, n)) in enumerate(rows):
            color = BLUE if mean + 2 * sd / n ** 0.5 < 0 else ORANGE if mean - 2 * sd / n ** 0.5 > 0 else GRAY
            ax.errorbar(mean, y, xerr=sd, fmt='o', color=color, markersize=8, capsize=4, linewidth=2,
                        markeredgecolor='white', markeredgewidth=1.5)
            ax.text(0.345, y, f'{mean:+.3f}'.replace('-', '−'), va='center', ha='right', fontsize=12.5, fontweight='bold')
        ax.set_yticks(range(len(rows)), [name for name, _ in rows]); ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.axvline(0, color=INK, linewidth=1); ax.grid(axis='x', color=GRID, linewidth=0.8); ax.tick_params(length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(title, loc='left', fontsize=14.5, fontweight='bold', x=-0.47)
    axes[-1].set_xlim(-0.39, 0.35)
    axes[-1].set_xlabel('Change in test loss against each test\'s own control (left is better)')
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=c, markersize=9) for c in (BLUE, GRAY, ORANGE)]
    fig.legend(handles, ['Better: 2 standard errors below zero', 'No clear change', 'Worse: 2 standard errors above zero'],
               loc='upper left', bbox_to_anchor=(0.012, 0.997), ncol=3, frameon=False, fontsize=11.5)
    fig.text(0.02, 0.012, 'Bars: SD over seeds (3, or 5 for P5, the speed fixes and exact credit at 1M, 4 for P4). Each row has its own control, so rows cannot be added. '
             '1M tokens unless stated.', fontsize=10, color=MUTED)
    fig.savefig(OUT / 'all-loss-results.png')
    plt.close(fig)
    print('wrote all-loss-results.png')


def exact_credit_figure():
    arms = (('base', GRAY, 'Fast path + running baseline'), ('b4', YELLOW, 'Batch 4'),
            ('all-pool', AQUA, 'Exact credit + pooling'), ('all-pool-b4', BLUE, 'Exact credit + pooling, batch 4'))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.17, wspace=0.18)
    minutes = lambda r: r['train_seconds'] / 60
    for ax, folder, seeds, title, ylim in ((axes[0], 'train2', SEEDS, '1M tokens, 5 seeds', (5.6, 7.6)),
                                            (axes[1], 'train10m', (42, 43, 44), '10M tokens, 3 seeds', (5.05, 6.2))):
        for arm, color, label in arms:
            at, middle, low, high = curve([f'exact-credit/{folder}-seed{s}/{arm}' for s in seeds], minutes)
            ax.fill_between(at, low, high, color=color, alpha=0.2, linewidth=0)
            ax.plot(at, middle, color=color, linewidth=2.2, label=f'{label} ({middle[-1]:.2f})')
            ax.plot(at[-1], middle[-1], 'o', color=color, markersize=8, markeredgecolor='white', markeredgewidth=1.5)
        ax.set_title(title, loc='left', fontsize=14); ax.set_xlabel('Training time (minutes)'); ax.set_xlim(0)
        ax.set_ylim(*ylim); ax.grid(axis='y', color=GRID, linewidth=0.8); ax.tick_params(length=0)
        ax.legend(frameon=False, loc='upper right', fontsize=11.5, title='Final validation loss in brackets', title_fontsize=10)
    axes[0].set_ylabel('Validation loss')
    finish(fig, 'exact-credit.png', 'Exact credit inside a block: lower loss in half the time',
           'Lines: mean over seeds; bands: range. One L40S per seed. Hybrid: uses the transpose of c_proj inside each block, so it is not purely forward-only.')


def headline_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1, 1.1]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.17, wspace=0.75)
    times = [mean(arm, lambda r: r['step_ms'] / 1000) for arm in ('upstream', 'base', 'stack')]
    ax = axes[0]
    ax.bar(range(3), times, width=0.6, color=[GRAY, BLUE, BLUE])
    for x, value in enumerate(times):
        ax.text(x, value + 0.2, f'{value:.2f} s', ha='center', fontsize=13, fontweight='bold' if x == 2 else None)
    ax.set_xticks(range(3), ["Public\ncode", 'Fast\npath', 'All speed\nfixes'])
    ax.set_ylabel('Seconds per update'); ax.set_ylim(0, 10.5)
    ax.set_title(f'Saving time: {times[0] / times[2]:.2f}× faster', loc='left', fontsize=15, fontweight='bold')
    grid, p5 = 'batchgrid-seed{s}/', 'p5-verify/seed{s}/'
    rows = [('Batch 4 instead of 8', paired(grid + 'b4', grid + 'b8')),
            ('Running reward\nbaseline (P2)', paired('p2-training/seed{s}/running', 'p2-training/seed{s}/mean')),
            ('Draws moved to\nembedding (P5)', paired(p5 + 'shift20', p5 + 'base', SEEDS))]
    ax = axes[1]
    for y, (name, (value, sd, n)) in enumerate(rows):
        ax.barh(y, value, height=0.55, color=BLUE)
        ax.errorbar(value, y, xerr=sd, color=INK, capsize=4, linewidth=1.5)
        ax.text(value - sd - 0.006, y, f'{value:.3f}'.replace('-', '−') + f'\n{n}/{n} seeds', va='center', ha='right', fontsize=12)
    ax.set_yticks(range(3), [name for name, _ in rows]); ax.invert_yaxis(); ax.set_xlim(-0.24, 0.005)
    ax.axvline(0, color=INK, linewidth=1); ax.set_xlabel('Change in test loss at the same FLOPs')
    ax.set_title('Better loss per update', loc='left', fontsize=15, fontweight='bold')
    for ax in axes:
        ax.tick_params(length=0)
    axes[0].grid(axis='y', color=GRID, linewidth=0.8); axes[1].grid(axis='x', color=GRID, linewidth=0.8)
    axes[1].spines['left'].set_visible(False)
    finish(fig, 'headline.png', 'Two kinds of gain',
           'Left: 5 seeds, one L40S each. Right: SD bars; each change tested on its own against its own control, so the gains cannot be added.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--eager-trace')
    parser.add_argument('--fast-trace')
    args = parser.parse_args()
    COMPARISON = json.loads((RESULTS / 'fast-stack/comparison.json').read_text())
    phase_figure(); kernel_figure(); training_figure(); all_results_figure(); exact_credit_figure(); headline_figure()
    if args.eager_trace and args.fast_trace:
        snapshot_figure(args.eager_trace, args.fast_trace)
    utilization_figure()
