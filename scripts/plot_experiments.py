"""Rebuild DUST figures from the audited A/B campaign and frozen gradient ladders."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import platform
import runpy
import shutil
from statistics import mean, stdev
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
AB_ARCHIVE = ROOT / 'results/ab-three-seed'
QUALITY_ARCHIVE = ROOT / 'results/gradient-quality-verification'
QUALITY_SEEDS = (0, 1, 2)
METHODS = {
    'fixed': ('Stock A', '#334155'),
    'adaptive-variance': ('Adaptive variance', '#007984'),
    'adaptive-agreement': ('Adaptive agreement', '#bd4e0c'),
}
SEED_STYLES = {42: ('-', 'o'), 43: ('--', 's'), 44: (':', '^')}
COST_AXES = {
    'training_seconds': ('train_seconds', 'Training seconds', 1),
    'logged_elapsed_seconds': ('elapsed_seconds', 'Logged elapsed before validation (s)', 1),
    'training_gpu_hours': ('gpu_hours', 'Training GPU-hours', 1),
    'analytic_needed_flops': ('flops', 'Analytic needed FLOPs (PFLOP)', 1e15),
    'analytic_executed_flops': ('flops_executed', 'Analytic executed FLOPs (PFLOP)', 1e15),
}
PAIR_METRICS = {'test_at_best_val': 'Test loss at best validation (nats)',
                'training_seconds': 'Total training seconds'}
QUALITY_METRICS = ('mlp_cosine', 'host_seconds', 'cuda_event_seconds')
TRAINING_SCOPE = 'Training time and GPU-hours exclude validation, probes and checkpoint writes.'


def validation_rows(case, seed, records):
    return [
        dict(case=case, seed=seed, step=row['step'], validation_loss=row['val_loss'],
             **{key: row.get(field) for key, (field, _, _) in COST_AXES.items()})
        for row in records if 'val_loss' in row
    ]


def allocation_rows(case, seed, records, initial_recipe):
    recipe = initial_recipe
    rows = []
    for previous, row in zip(records, records[1:]):
        if 'allocation' in row:
            recipe = {**recipe, **row['allocation']}
        rows.append(dict(
            case=case, seed=seed, step=row['step'], applied_recipe=recipe,
            draws=row['draws'] - previous['draws'],
            analytic_needed_flops=row['flops'] - previous['flops'],
            analytic_executed_flops=row['flops_executed'] - previous['flops_executed'],
        ))
    return rows


def by_seed(rows, expected):
    indexed = {row['seed']: row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(expected):
        raise ValueError(f'Expected one row for each seed {list(expected)}')
    return indexed


def sample_summary(values):
    valid = [value for value in values if value is not None and isfinite(value)]
    return dict(n=len(valid), mean=mean(valid) if valid else None,
                sample_sd=stdev(valid) if len(valid) > 1 else None)


def paired_comparisons(seed_reports, controls, seeds):
    indexed = by_seed(seed_reports, seeds)
    rows = []
    for case, control in controls.items():
        if control is None:
            continue
        pairs = []
        for seed in seeds:
            cases = indexed[seed]['cases']
            delta = {key: cases[case]['metrics'][key] - cases[control]['metrics'][key]
                     for key in PAIR_METRICS}
            pairs.append(dict(seed=seed, delta=delta))
        summary = {key: sample_summary(pair['delta'][key] for pair in pairs) for key in PAIR_METRICS}
        kind = 'primary' if control == 'fixed' else 'measurement-only'
        rows.append(dict(case=case, control=control, kind=kind, pairs=pairs, summary=summary))
    return rows


def quality_rows(state, populations, seeds):
    samples, summaries = [], []
    for row in populations:
        metadata = dict(state=state, population=row['population'],
                        analytic_needed_flops=row['analytic_cost']['flops_total'],
                        analytic_executed_flops=row['analytic_cost']['flops_total_executed'])
        retained = []
        for seed, sample in sorted(by_seed(row['samples'], seeds).items()):
            values = (sample['per_layer_type']['mlp']['cosine'], sample['host_ms'], sample['cuda_event_ms'])
            cosine, host_ms, event_ms = (v if v is not None and isfinite(v) else None for v in values)
            retained.append(dict(
                **metadata, seed=seed, mlp_cosine=cosine,
                host_seconds=host_ms / 1000 if host_ms is not None else None,
                cuda_event_seconds=event_ms / 1000 if event_ms is not None else None,
            ))
        samples.extend(retained)
        summaries.append(dict(
            **metadata, **{key: sample_summary(sample[key] for sample in retained) for key in QUALITY_METRICS}
        ))
    return samples, summaries


def by_run(rows):
    runs = defaultdict(list)
    for row in rows:
        runs[row['case'], row['seed']].append(row)
    return runs


def target_rows(observations, target):
    rows = []
    for (case, seed), run in by_run(observations).items():
        first = min((row for row in run if row['validation_loss'] <= target),
                    key=lambda row: row['step'], default=None)
        rows.append(dict(
            case=case, seed=seed, target_loss=target, status='reached' if first else 'unmet',
            wall_seconds_to_observed_target=None,
            **{key: first[key] if first else None for key in ('step', 'validation_loss', *COST_AXES)},
        ))
    return rows


def load_ab(directory):
    verifier = AB_ARCHIVE / 'verify_records.py'
    audit = runpy.run_path(str(verifier))
    report = audit['verify_campaign'](directory)
    members = audit['read_inputs'](directory)
    manifest = json.loads(members['manifest.json'])
    cases = {case['name']: case for case in manifest['cases']}
    validation, allocation = [], []
    recipes = {}
    for case in METHODS:
        config = cases[case]
        for seed in manifest['seeds']:
            records = [json.loads(line) for line in members[f'seed-{seed}/{case}/metrics.jsonl'].splitlines()]
            validation.extend(validation_rows(case, seed, records))
            if config['allocation'] is not None:
                allocation.extend(allocation_rows(case, seed, records, config['initial_recipe']))
                recipes[case] = {key: config[key] for key in ('requested_recipe', 'initial_recipe')}
    data = dict(
        validation=validation, allocation=allocation, allocation_recipes=recipes,
        comparisons=paired_comparisons(report['summary']['seeds'], audit['CASES'], manifest['seeds']),
    )
    provenance = dict(
        audit={key: report[key] for key in ('status', 'completed_cases', 'updates', 'validation_evaluations',
                                           'verified_cluster_checkpoint_receipts')},
        sha256={'campaign-records.tar.gz': report['archive_sha256'],
                'checkpoints.json': report['checkpoint_audit_sha256'],
                'SHA256SUMS': audit['INVENTORY_SHA256'],
                'manifest.json': sha256(members['manifest.json']).hexdigest(),
                'verify_records.py': sha256(verifier.read_bytes()).hexdigest()},
        source=manifest['source'], data=manifest['data'], settings=manifest['settings'],
        runtime=report['summary']['runtime'], seeds=manifest['seeds'],
    )
    return data, provenance


def load_quality(directory):
    verifier = QUALITY_ARCHIVE / 'audit_saved_results.py'
    filenames = ('manifest.json', 'result.json.gz', 'launch.json')
    samples, summaries, provenance = [], [], {}
    with TemporaryDirectory() as temporary:
        for state in ('initialized', 'trained'):
            copy = Path(temporary) / state
            copy.mkdir()
            for name in filenames:
                shutil.copyfile(directory / state / name, copy / name)
            # The archived audit uses assertions and writes its report beside its inputs.
            check = subprocess.run([sys.executable, '-I', str(verifier), str(copy)], cwd=ROOT,
                                   capture_output=True, text=True)
            if check.returncode:
                raise ValueError(f'{state} gradient-quality audit failed: {check.stderr.strip()}')
            audit = json.loads(check.stdout)
            manifest = json.loads((copy / 'manifest.json').read_bytes())
            if audit['status'] != 'pass' or (manifest['model_state']['checkpoint'] is None) != (state == 'initialized'):
                raise ValueError(f'Expected the audited {state} gradient-quality ladder')
            with gzip.open(copy / 'result.json.gz', 'rb') as stream:
                quality = json.load(stream)['quality']
            seed_rows, population_rows = quality_rows(state, quality['populations'], QUALITY_SEEDS)
            samples.extend(seed_rows)
            summaries.extend(population_rows)
            provenance[state] = dict(
                audit=audit, sha256={name: sha256((copy / name).read_bytes()).hexdigest() for name in filenames},
                **{key: manifest[key] for key in ('data', 'source', 'model_state', 'runtime')},
                timing=quality['timing'], seeds=QUALITY_SEEDS,
            )
    provenance['audit_script_sha256'] = sha256(verifier.read_bytes()).hexdigest()
    return samples, summaries, provenance


def pyplot():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    return plt


def run_legend():
    from matplotlib.lines import Line2D

    return [
        *(Line2D([], [], color=color, label=label, linewidth=2) for label, color in METHODS.values()),
        *(Line2D([], [], color='#475569', linestyle=style, marker=marker, markersize=4, label=f'Seed {seed}')
          for seed, (style, marker) in SEED_STYLES.items()),
    ]


def validation_figure(observations):
    fig, axes = pyplot().subplots(2, 3, figsize=(13, 7), sharey=True, layout='constrained')
    fig.suptitle('Validation loss during A/B training', fontweight='bold')
    fig.supxlabel(f'{TRAINING_SCOPE} Markers show saved evaluations.', fontsize=9)
    runs = by_run(observations)
    for ax, (key, (_, label, scale)) in zip(axes.flat, COST_AXES.items()):
        for (case, seed), rows in runs.items():
            style, marker = SEED_STYLES[seed]
            points = [row for row in rows if row[key] is not None]
            ax.plot([row[key] / scale for row in points], [row['validation_loss'] for row in points],
                    color=METHODS[case][1], linestyle=style, marker=marker, markersize=2.8, linewidth=1.05)
        ax.set_xlabel(label)
    for ax in axes[:, 0]:
        ax.set_ylabel('Validation loss (nats)')
    key = axes[1, 2]
    key.set_axis_off()
    key.legend(handles=run_legend(), loc='center', ncol=2, fontsize=9)
    return fig


def comparison_figure(comparisons):
    from matplotlib.lines import Line2D

    fig, axes = pyplot().subplots(1, 2, figsize=(12, 5.6), sharey=True, layout='constrained')
    fig.suptitle('Paired A/B comparisons · case minus control', fontweight='bold')
    colors = {'primary': '#007984', 'measurement-only': '#984336'}
    positions = (3.6, 2.8, 1.45, .65)
    labels = []
    for row in comparisons:
        if row['kind'] == 'primary':
            labels.append(f"{METHODS[row['case']][0]}\nvs. stock A")
        else:
            policy = row['case'].removeprefix('measure-')
            labels.append(f'Measure {policy}\nvs. matched fixed {policy}')
    for ax, (metric, label) in zip(axes, PAIR_METRICS.items()):
        ax.axvline(0, linewidth=1, color='#64748b', zorder=1)
        ax.axhline(2.125, linewidth=.7, color='#cbd5e1')
        for position, row in zip(positions, comparisons):
            for offset, pair in zip((.13, .23, .33), row['pairs']):
                marker = SEED_STYLES[pair['seed']][1]
                ax.scatter(pair['delta'][metric], position + offset, s=32, marker=marker,
                           color=colors[row['kind']], zorder=3)
            summary = row['summary'][metric]
            ax.errorbar(summary['mean'], position - .1, xerr=summary['sample_sd'],
                        color='#0f172a', fmt='D', capsize=3, markersize=4, zorder=3)
        ax.set(xlabel=f'Δ {label.lower()}', yticks=positions, yticklabels=labels, ylim=(.2, 4.15))
        ax.tick_params(axis='y', length=0)
    handles = [
        *(Line2D([], [], color=color, marker='o', linestyle='none', label=kind.capitalize())
          for kind, color in colors.items()),
        *(Line2D([], [], color='#475569', marker=marker, linestyle='none', label=f'Seed {seed}')
          for seed, (_, marker) in SEED_STYLES.items()),
        Line2D([], [], color='#0f172a', marker='D', label='Mean ± sample SD (n=3)'),
    ]
    fig.legend(handles=handles, loc='outside lower center', ncols=6, fontsize=9)
    return fig


def allocation_figure(allocations):
    from matplotlib.colors import PowerNorm

    fig = pyplot().figure(figsize=(13, 15), layout='constrained')
    fig.suptitle('Applied adaptive allocations', fontweight='bold')
    fig.supxlabel('Heatmaps use a nonlinear color scale for adaptive groups. Analytic work includes all draw groups.',
                  fontsize=9)
    layout = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, .65))
    histories = by_run(allocations)
    first = allocations[0]['applied_recipe']
    groups = [(name, i) for name in ('writers', 'hidden', 'hubs') for i in range(len(first[name]))]
    labels = [f'{name.capitalize()} {i}' for name, i in groups] + ['Embedding']
    matrices = {}
    for run, rows in histories.items():
        recipes = [row['applied_recipe'] for row in rows]
        matrices[run] = [[recipe[name][i] for recipe in recipes] for name, i in groups]
        matrices[run].append([recipe['embedding'] for recipe in recipes])
    largest = max(max(counts) for matrix in matrices.values() for counts in matrix)
    norm = PowerNorm(gamma=.6, vmin=0, vmax=largest)
    axes = []
    cost = fig.add_subplot(layout[3, :])
    adaptive_cases = [case for case in METHODS if case != 'fixed']
    for row, (seed, (style, marker)) in enumerate(SEED_STYLES.items()):
        for col, case in enumerate(adaptive_cases):
            ax = fig.add_subplot(layout[row, col])
            axes.append(ax)
            history = histories[case, seed]
            steps = [point['step'] for point in history]
            label, color = METHODS[case]
            image = ax.imshow(matrices[case, seed], aspect='auto', interpolation='nearest',
                              extent=(steps[0] - .5, steps[-1] + .5, len(labels) - .5, -.5),
                              cmap='viridis', norm=norm)
            ax.set_title(f'{label} · seed {seed}', fontsize=11)
            ax.set_yticks(range(len(labels)) if col == 0 else [], labels if col == 0 else [], fontsize=7)
            ax.set_xticks([steps[0], 15, 30, 45, steps[-1]])
            ax.tick_params(length=0)
            ax.grid(False)
            for boundary in (len(first['writers']), len(first['writers']) + len(first['hidden']), len(groups)):
                ax.axhline(boundary - .5, color='white', linewidth=.5)
            cost.step(steps, [point['analytic_needed_flops'] / 1e12 for point in history], where='mid',
                      linestyle=style, color=color, linewidth=1.4, marker=marker,
                      markersize=3, markevery=(row * 2, 10))
    fig.colorbar(image, ax=axes, label='Draws per group per update', shrink=.73)
    draws = sorted({row['draws'] for row in allocations})
    draw_label = ', '.join(f'{count:,}' for count in draws)
    cost.set(title=f'Analytic needed work per update · draw count {draw_label}',
             xlabel='Update step', ylabel='Analytic needed FLOPs (TFLOP)')
    cost.legend(handles=[handle for handle in run_legend() if handle.get_label() != 'Stock A'],
                loc='center', bbox_to_anchor=(.5, .66), ncols=5, fontsize=8)
    return fig


def quality_figure(summaries):
    fig, axes = pyplot().subplots(2, 2, figsize=(11, 7.6), sharey=True, layout='constrained')
    fig.suptitle('Frozen-model MLP gradient quality', fontweight='bold')
    fig.supxlabel('Mean ± sample SD across three perturbation seeds on each frozen model and one batch.\n'
                  'Host estimate timing retains three estimates after one warm-up.', fontsize=9)
    scales = (
        ('population', 'Direct population K', 1),
        ('analytic_needed_flops', 'Analytic needed FLOPs per estimate (PFLOP)', 1e15),
        ('analytic_executed_flops', 'Analytic executed FLOPs per estimate (PFLOP)', 1e15),
        ('host_seconds', 'Measured host seconds per estimate', 1),
    )
    colors = {'initialized': '#007984', 'trained': '#bd4e0c'}
    for ax, (key, label, scale) in zip(axes.flat, scales):
        timed = key == 'host_seconds'
        unavailable = []
        for state, color in colors.items():
            rows = [row for row in summaries if row['state'] == state]
            values = [row[key]['mean'] if timed else row[key] for row in rows]
            cosine = [row['mlp_cosine'] for row in rows]
            x = [value / scale if value is not None else float('nan') for value in values]
            y = [stats['mean'] if stats['mean'] is not None else float('nan') for stats in cosine]
            err = [stats['sample_sd'] if stats['sample_sd'] is not None else float('nan') for stats in cosine]
            xerr = None
            if timed:
                xerr = [row[key]['sample_sd'] if row[key]['sample_sd'] is not None else float('nan') for row in rows]
            ax.errorbar(x, y, xerr=xerr, yerr=err, fmt='o-' if state == 'initialized' else 's--',
                        markersize=4, capsize=3, linewidth=1.4, color=color, label=state.capitalize())
            for row, value, stats in zip(rows, values, cosine):
                if value is None or stats['n'] < len(QUALITY_SEEDS) or (timed and row[key]['n'] < len(QUALITY_SEEDS)):
                    unavailable.append(f'{state.capitalize()} at K={row["population"]:,}')
        ax.set(xscale='log', xlabel=label)
        if key == 'population':
            ticks = sorted({row['population'] for row in summaries})
            ax.set_xticks(ticks, [f'{k:,}' for k in ticks])
        if unavailable:
            ax.text(.02, .98, 'Unavailable samples\n' + '\n'.join(unavailable),
                    transform=ax.transAxes, va='top', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('MLP cosine to FP32 backpropagation')
    axes[0, 1].legend(loc='lower right', frameon=False, fontsize=9)
    return fig


def target_figure(targets, counts):
    from matplotlib.lines import Line2D

    fig, axes = pyplot().subplots(2, 3, figsize=(13.5, 7), sharey=True, layout='constrained')
    target = targets[0]['target_loss']
    fig.suptitle(f'First observed validation loss at or below {target!s}', fontweight='bold')
    fig.supxlabel('Each point shows one seed at its first qualifying checkpoint. '
                  f'Wall time through validation is unavailable.\n{TRAINING_SCOPE}', fontsize=9)
    positions = {row['case']: i for i, row in enumerate(reversed(counts))}
    ticks = [positions[row['case']] for row in counts]
    labels = [f"{METHODS[row['case']][0]} ({row['reached']}/{row['total']})" for row in counts]
    offsets = {seed: offset for seed, offset in zip(SEED_STYLES, (.22, 0, -.22))}
    for ax, (key, (_, label, scale)) in zip(axes.flat, COST_AXES.items()):
        for row in targets:
            case, seed = row['case'], row['seed']
            y = positions[case] + offsets[seed]
            color = METHODS[case][1]
            if row[key] is None:
                status = 'unmet' if row['status'] == 'unmet' else 'unavailable'
                ax.text(.98, y, f'{seed} {status}', transform=ax.get_yaxis_transform(),
                        va='center', ha='right', fontsize=8, color=color)
            else:
                ax.scatter(row[key] / scale, y, color=color, marker=SEED_STYLES[seed][1], s=32, zorder=3)
        ax.set(xlabel=label, yticks=ticks, yticklabels=labels, ylim=(-.4, len(counts) - .6))
        if ax.has_data():
            _, xmax = ax.get_xlim()
            ax.set_xlim(-xmax * .02, xmax * 1.35)
        else:
            ax.set_xticks([])
    key = axes[1, 2]
    key.set_axis_off()
    handles = [Line2D([], [], color='#475569', marker=marker, linestyle='none', label=f'Seed {seed}')
               for seed, (_, marker) in SEED_STYLES.items()]
    key.legend(handles=handles, loc='center', title='Training seeds')
    return fig


def render(data, output):
    plt = pyplot()
    import numpy
    from matplotlib import ft2font

    figures = {
        'validation-trajectories': (validation_figure, 'validation'),
        'paired-comparisons': (comparison_figure, 'comparisons'),
        'allocation-history': (allocation_figure, 'allocation'),
        'gradient-quality': (quality_figure, 'quality_summary'),
    }
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .17, 'axes.axisbelow': True}):
        for name, (figure, table) in figures.items():
            save(figure(data[table]), output, name, plt)
        if 'targets' in data:
            save(target_figure(data['targets'], data['target_counts']), output, 'time-work-to-target', plt)
    return dict(backend=plt.get_backend(), matplotlib=plt.matplotlib.__version__, numpy=numpy.__version__,
                freetype=ft2font.__freetype_version__, python=platform.python_version())


def save(fig, output, name, plt):
    try:
        fig.savefig(output / f'{name}.png', dpi=180)
        fig.savefig(output / f'{name}.pdf')
    finally:
        plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ab-directory', type=Path, default=AB_ARCHIVE)
    parser.add_argument('--quality-directory', type=Path, default=QUALITY_ARCHIVE)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target-loss', type=float)
    args = parser.parse_args(argv)
    output = args.output
    if os.path.lexists(output):
        parser.error(f'output already exists: {output}')
    destination = output.resolve()
    if any(destination.is_relative_to(path.resolve())
           for path in (args.ab_directory, args.quality_directory, AB_ARCHIVE, QUALITY_ARCHIVE)):
        parser.error('output cannot be inside an input directory')
    target = args.target_loss
    if target is not None and (not isfinite(target) or target < 0):
        parser.error('--target-loss must be finite and nonnegative')
    try:
        data, ab_provenance = load_ab(args.ab_directory)
        data['quality_samples'], data['quality_summary'], quality_provenance = load_quality(args.quality_directory)
        if target is not None:
            targets = target_rows(data['validation'], target)
            data['targets'] = targets
            data['target_counts'] = []
            for case in METHODS:
                observations = [row for row in targets if row['case'] == case]
                data['target_counts'].append(dict(
                    case=case, reached=sum(row['status'] == 'reached' for row in observations), total=len(observations),
                ))
        pyplot()
        output.mkdir(parents=True)
        versions = render(data, output)
        write_json(output / 'plot-data.json', data)
        manifest = dict(
            status='complete',
            arguments={key: str(value.resolve()) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
            inputs=dict(ab=ab_provenance, quality=quality_provenance),
            rendering=versions,
            plot_script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            outputs={path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir())},
            conventions=dict(
                loss='Mean cross-entropy in nats.',
                training_time=TRAINING_SCOPE,
                elapsed='Saved run elapsed timestamp before validation. Step zero has no saved timestamp.',
                work='Analytic matmul FLOPs. Needed counts unmasked attention work. Executed counts dense masked work.',
                paired='Subtract control within training seed, then report the mean and sample SD.',
                quality='Mean and sample SD of finite perturbation seed samples on each frozen model and one batch.',
                target='First qualifying evaluation. Null costs for unmet runs. No aggregates across reaching subsets.',
                wall_seconds_to_observed_target='Unavailable. The clock was sampled before validation ran.',
                display_units=dict(PFLOP=10**15, TFLOP=10**12),
            ),
        )
        pending = output / 'manifest.json.tmp'
        write_json(pending, manifest)
        pending.replace(output / 'manifest.json')
    except ModuleNotFoundError as error:
        if error.name != 'matplotlib':
            raise
        parser.exit(1, 'Install Matplotlib with python -m pip install -r requirements-plots.txt\n')
    except (OSError, KeyError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f'Plot generation failed: {error}\n')
    print(f'Wrote audited figures to {output}')


if __name__ == '__main__':
    main()
