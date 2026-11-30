"""Rebuild the final training and 10M gradient-quality figures from verified archives."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from math import floor, log10
import os
from pathlib import Path
import platform
import subprocess
import sys

if __package__:
    from .plot_experiments import (
        SEED_STYLES as AB_SEED_STYLES,
        TRAINING_SCOPE, allocation_rows, by_run, pyplot, sample_summary,
        save, target_rows, validation_rows, write_json,
    )
else:
    from plot_experiments import (
        SEED_STYLES as AB_SEED_STYLES,
        TRAINING_SCOPE, allocation_rows, by_run, pyplot, sample_summary,
        save, target_rows, validation_rows, write_json,
    )


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIRECTORY = ROOT / 'results/final-training-verification'
QUALITY_DIRECTORY = ROOT / 'results/quality-10m-verification'
TRAINING_VERIFIER = TRAINING_DIRECTORY / 'verify_final_training.py'
QUALITY_VERIFIER = QUALITY_DIRECTORY / 'verify.py'

CAMPAIGNS = {
    'b-selected': ('Selected B', {
        'b128-tilted-lr0.25-m0.90': ('Fixed low budget', '#334155'),
        'variance-update-i4-lr0.25-m0.90': ('B · Adaptive variance', '#087a73'),
    }),
    'd-training': ('Bounded D', {
        'a-fixed': ('Custom A', '#334155'), 'b-agreement': ('B · Agreement', '#087a73'),
        'c-hadamard': ('C · Hadamard', '#93500a'), 'd-hadamard-agreement': ('D · Hadamard + agreement', '#6941a5'),
    }),
    'controls-10m': ('10M controls', {
        'backprop': ('Backprop', '#334155'), 'fixed': ('Stock A', '#005faa'),
    }),
}
SEED_STYLES = {
    **AB_SEED_STYLES,
    95: ('-.', 'P'),
    96: ((0, (7, 3)), 'X'),
    97: ((0, (2, 1, 2, 4)), 'v'),
}
D_CONTRAST_SCOPE = 'D vs B changes both coding and allocation constraints.'
LAYER_TYPES = {'mlp': 'MLP', 'q': 'Query', 'k': 'Key', 'v': 'Value', 'head': 'LM head'}
WORK = 'analytic_executed_flops'
TIME = 'training_seconds'
TFLOP, PFLOP = 10**12, 10**15


def applied_allocation(campaign, run):
    config = run['config']
    records = run['records']
    rows = allocation_rows(run['case'], run['seed'], records, config['initial_recipe'])
    for row, record in zip(rows, records[1:], strict=True):
        writers = row['applied_recipe']['writers']
        coded = writers if config['multiplex'] == 'hadamard' else [0] * len(writers)
        row.update(campaign=campaign, population=record['population'], direct_forwards=record['direct_forwards'],
                   coded_forward_rows=sum(coded), coded_forward_rows_per_block=coded)
    return rows


def compare_at_observed_cost(case_rows, control_rows, control_final_work, target):
    capped = {}
    for key, rows in (('case', case_rows), ('control', control_rows)):
        best = min((row for row in rows if row[WORK] <= control_final_work),
                   key=lambda row: (row['validation_loss'], row['step']))
        capped[key] = dict(best, unused_executed_flops=control_final_work - best[WORK])
    targets = {
        key: dict(target_rows(rows, target)[0], campaign=rows[0]['campaign'])
        for key, rows in (('case', case_rows), ('control', control_rows))
    }
    return capped, targets


def campaign_data(campaign, report):
    runs = {(run['case'], run['seed']): run for run in report['runs']}
    validation = [
        dict(row, campaign=campaign)
        for (case, seed), run in runs.items()
        for row in validation_rows(case, seed, run['records'])
    ]
    observed = by_run(validation)
    selected = [
        dict(next(row for row in observed[key] if row['step'] == run['result']['best_step']),
             test_at_best_val=run['result']['test_at_best_val'])
        for key, run in runs.items()
    ]
    allocation = [
        row for run in runs.values() if campaign in ('b-selected', 'd-training')
        for row in applied_allocation(campaign, run)
    ]
    comparisons = []
    for contrast in report['summary']['comparisons']:
        case, control = contrast['case'], contrast['control']
        pairs = []
        for seed in report['manifest']['seeds']:
            method_run, reference_run = runs[case, seed], runs[control, seed]
            cap = reference_run['records'][-1]['flops_executed']
            capped, targets = compare_at_observed_cost(
                observed[case, seed], observed[control, seed], cap, reference_run['result']['best_val'],
            )
            pairs.append(dict(
                seed=seed, cap_executed_flops=cap, at_cap=capped, targets=targets,
                capped_validation_delta=capped['case']['validation_loss'] - capped['control']['validation_loss'],
                selected_test_delta=method_run['result']['test_at_best_val'] - reference_run['result']['test_at_best_val'],
            ))
        comparisons.append(dict(
            campaign=campaign, case=case, control=control, match=contrast.get('match'),
            native_summary=contrast, pairs=pairs,
            target_counts={
                key: dict(reached=sum(pair['targets'][key]['status'] == 'reached' for pair in pairs), total=len(pairs))
                for key in ('case', 'control')
            },
            **{metric: sample_summary(pair[metric] for pair in pairs)
               for metric in ('selected_test_delta', 'capped_validation_delta')},
        ))
    return dict(settings=report['manifest'].get('settings', {}), validation=validation,
                selected_checkpoints=selected, comparisons=comparisons, allocation=allocation)


def quality_data(report):
    quality = report['result']['quality']
    costs, samples = {}, []
    for row in quality['populations']:
        population, cost = row['population'], row['analytic_cost']
        costs[population] = dict(analytic_needed_flops=cost['flops_total'], **{WORK: cost['flops_total_executed']})
        samples.extend(
            dict(population=population, layer_type=layer, seed=sample['seed'],
                 cosine=sample['per_layer_type'][layer]['cosine'], **costs[population])
            for sample in row['samples'] for layer in LAYER_TYPES
        )
    return dict(
        samples=samples, comparison_rows=[dict(row, **costs[row['population']]) for row in report['comparison_rows']],
        trends=report['trends'], limitations=report['limitations'], paper=report['paper'], timing=quality['timing'],
    )


def verify(verifier, directory):
    command = """
import json
from pathlib import Path
import runpy
import sys

verifier, directory = map(Path, sys.argv[1:])
sys.path.insert(0, str(verifier.parent))
report = runpy.run_path(str(verifier))['verify'](directory)
print(json.dumps(report, allow_nan=False))
"""
    checked = subprocess.run(
        [sys.executable, '-IB', '-c', command, str(verifier), str(directory.resolve())],
        cwd=ROOT, capture_output=True, text=True,
    )
    if checked.returncode:
        message = checked.stderr.strip().splitlines()
        raise ValueError(f'{directory} verification failed: {message[-1] if message else checked.returncode}')
    return json.loads(checked.stdout)


def file_hash(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_archives(training_directory, quality_directory):
    training = verify(TRAINING_VERIFIER, training_directory)['campaigns']
    quality = verify(QUALITY_VERIFIER, quality_directory)
    data = dict(campaigns={name: campaign_data(name, training[name]) for name in CAMPAIGNS},
                quality=quality_data(quality))
    inputs = dict(
        training=dict(
            verifier_sha256=file_hash(TRAINING_VERIFIER),
            campaigns={
                name: dict(inventory_sha256=file_hash(training_directory / 'archive' / name / 'SHA256SUMS'),
                           manifest=training[name]['manifest'], native_receipt=training[name]['receipt'])
                for name in CAMPAIGNS
            },
        ),
        quality=dict(
            verifier_sha256=file_hash(QUALITY_VERIFIER),
            inventory_sha256=file_hash(quality_directory / 'artifact-sha256.json'),
            artifact_sha256=quality['artifact_sha256'], manifest=quality['manifest'], paper=quality['paper'],
        ),
    )
    return data, inputs


def format_axis(ax, *, integer_x=False, integer_y=False):
    from matplotlib.ticker import MaxNLocator

    if ax.get_xscale() == 'linear':
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=integer_x))
    if integer_y:
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)


def contrast_name(contrast, cases):
    method = cases[contrast['case']][0].split(' · ')[0]
    control = cases[contrast['control']][0].split(' · ')[0]
    return f'{method} vs {control}'


def contrast_axis(ax, comparisons, cases, metric, label):
    for index, contrast in enumerate(comparisons):
        color = cases[contrast['case']][1]
        for offset, pair in enumerate(contrast['pairs']):
            marker = SEED_STYLES[pair['seed']][1]
            y = index + .13 * (offset - (len(contrast['pairs']) - 1) / 2)
            ax.scatter(pair[metric], y, color=color, marker=marker, s=24, zorder=3)
        stats = contrast[metric]
        ax.errorbar(stats['mean'], index + .28, xerr=stats['sample_sd'],
                    fmt='D', color='#1f2937', markersize=3, capsize=3, zorder=4)
    ax.axvline(0, color='#64748b', linewidth=.8)
    ax.set_yticks(range(len(comparisons)), [contrast_name(row, cases) for row in comparisons])
    ax.set_ylim(len(comparisons) - .45, -.45)
    ax.set_xlabel(label)
    format_axis(ax)


def seed_legend(fig, title, seeds):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color='#475569', linestyle=SEED_STYLES[seed][0],
                      marker=SEED_STYLES[seed][1], label=f'Seed {seed}') for seed in seeds]
    fig.legend(handles=handles, title=title, title_fontproperties={'size': 13, 'weight': 'bold'},
               loc='outside upper center', ncols=len(handles), frameon=False, fontsize=9, handlelength=4)


def training_figure(plt, campaigns):
    fig, axes = plt.subplots(len(campaigns), 3, squeeze=False, figsize=(15.5, 3.35 * len(campaigns)),
                             layout='constrained', gridspec_kw={'width_ratios': (1, 1, 1.1)})
    fig.supxlabel(f'{TRAINING_SCOPE} Test contrasts show method minus control at the selected checkpoints. '
                  f'Black bars show mean ± sample SD.\n{D_CONTRAST_SCOPE}', fontsize=9)
    for (campaign, data), panels in zip(campaigns.items(), axes):
        title, cases = CAMPAIGNS[campaign]
        for ax, key, scale, label in zip(panels, (TIME, WORK), (1, PFLOP),
                                         ('Training seconds', 'Dense-executed work (PFLOP)')):
            for (case, seed), rows in by_run(data['validation']).items():
                name, color = cases[case]
                style, marker = SEED_STYLES[seed]
                ax.plot([row[key] / scale for row in rows], [row['validation_loss'] for row in rows],
                        color=color, linestyle=style, marker=marker, markersize=2.6, linewidth=1.1,
                        label=name if seed == data['comparisons'][0]['pairs'][0]['seed'] else '_nolegend_')
            if campaign == 'controls-10m':
                first_positive = min(row[key] / scale for row in data['validation'] if row[key] > 0)
                first_decade = 10 ** floor(log10(first_positive))
                ax.set_xscale('symlog', linthresh=first_decade)
                label += ' · symlog'
            ax.set_xlabel(label)
            format_axis(ax)
        panels[0].set_title(f'{title} · {data["settings"]["steps"]} updates' if 'steps' in data['settings'] else title,
                            loc='left', fontweight='bold')
        panels[0].set_ylabel('Validation loss (nats)')
        panels[0].legend(frameon=False, fontsize=8)
        panels[1].sharey(panels[0])
        panels[1].tick_params(labelleft=False)
        contrast_axis(panels[2], data['comparisons'], cases, 'selected_test_delta', 'Test loss difference (nats)')
    seed_legend(fig, 'Final training campaigns', sorted({row['seed'] for data in campaigns.values() for row in data['validation']}))
    return fig


def target_axis(ax, comparisons, cases, metric, scale, label):
    labels = []
    for index, contrast in enumerate(comparisons):
        counts = contrast['target_counts']
        labels.append(f'{contrast_name(contrast, cases)}\n'
                      f'{counts["case"]["reached"]}/{counts["case"]["total"]}  •  '
                      f'{counts["control"]["reached"]}/{counts["control"]["total"]}')
        for side, center in (('case', -.15), ('control', .15)):
            color = cases[contrast[side]][1]
            for offset, pair in enumerate(contrast['pairs']):
                value = pair['targets'][side][metric]
                if value is not None:
                    y = index + center + .08 * (offset - (len(contrast['pairs']) - 1) / 2)
                    ax.scatter(value / scale, y, color=color, marker=SEED_STYLES[pair['seed']][1], s=26)
    ax.set_yticks(range(len(comparisons)), labels)
    ax.set_ylim(len(comparisons) - .5, -.5)
    max_target = ax.dataLim.xmax
    ax.set_xlim(left=0, right=1.05 * max_target if max_target > 0 else None)
    ax.set_xlabel(label)
    format_axis(ax)


def budgets_figure(plt, campaigns):
    fig, axes = plt.subplots(len(campaigns), 3, squeeze=False, figsize=(15.5, 3.25 * len(campaigns)),
                             layout='constrained')
    fig.supxlabel('The cap is the control’s final executed work for that seed. '
                  'Each run uses the first saved checkpoint with minimum validation loss at or below the cap.\n'
                  'Some work can remain unused. Differences are method minus control. '
                  f'Black bars show mean ± sample SD. {D_CONTRAST_SCOPE}\n'
                  'The target is the control’s minimum validation loss. Counts show method and control in that order.',
                  fontsize=9)
    for (campaign, data), panels in zip(campaigns.items(), axes):
        title, cases = CAMPAIGNS[campaign]
        comparisons = data['comparisons']
        panels[0].set_title(title, loc='left', fontweight='bold')
        contrast_axis(panels[0], comparisons, cases, 'capped_validation_delta',
                      'Best observed validation difference\nwithin cap (nats)')
        target_axis(panels[1], comparisons, cases, TIME, 1, 'Training seconds to first observed target')
        target_axis(panels[2], comparisons, cases, WORK, PFLOP, 'Dense-executed work to target (PFLOP)')
        panels[2].tick_params(labelleft=False)
    seed_legend(fig, 'Saved checkpoints at observed budgets and targets', sorted({row['seed'] for data in campaigns.values() for row in data['validation']}))
    return fig


def allocation_figure(plt, campaigns):
    active = [(name, data) for name, data in campaigns.items() if data['allocation']]
    fig, axes = plt.subplots(len(active), 3, figsize=(14, 3.5 * len(active)), squeeze=False, layout='constrained')
    fig.supxlabel('Hadamard forward rows share writer and MLP-input perturbations. '
                  f'The data export contains the recipe applied at every update.\n{D_CONTRAST_SCOPE}', fontsize=9)
    for (campaign, data), panels in zip(active, axes):
        title, cases = CAMPAIGNS[campaign]
        panels[0].set_title(title, loc='left', fontweight='bold')
        middle_label = 'Hadamard forward rows' if campaign == 'd-training' else 'Embedding draws'
        for (case, seed), rows in by_run(data['allocation']).items():
            name, color = cases[case]
            style, _ = SEED_STYLES[seed]
            steps = [row['step'] for row in rows]
            values = ([row['applied_recipe']['writers'][0] for row in rows],
                      [row['coded_forward_rows'] if campaign == 'd-training' else row['applied_recipe']['embedding']
                       for row in rows],
                      [row[WORK] / TFLOP for row in rows])
            for ax, y in zip(panels, values):
                ax.step(steps, y, where='post', color=color, linestyle=style, linewidth=1.2, label=name)
        for ax, label in zip(panels, ('Block 0 writer draws', middle_label, 'Dense-executed work (TFLOP)')):
            ax.set_xlabel('Update')
            ax.set_ylabel(label)
            format_axis(ax, integer_x=True, integer_y=ax is not panels[2])
        handles, labels = panels[0].get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        panels[0].legend(unique.values(), unique.keys(), frameon=False, fontsize=8)
    seed_legend(fig, 'Applied allocation and modeled work per update', sorted({row['seed'] for _, data in active for row in data['allocation']}))
    return fig


def quality_figure(plt, data):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), layout='constrained')
    precision = data['paper']['coordinate_precision']
    fig.supxlabel(f'One local checkpoint and batch. Bars show sample SD across 3 perturbation seeds. '
                  f'Published fitted values have SVG resolution ≈ {precision:.5f} cosine.\n'
                  'DUST uses BF16 and the reference uses FP32. The shipped recipe uses γ=0.99 at K=16,384 and γ=0.98 otherwise.',
                  fontsize=9)
    offset_axis = axes[1, 2]
    colors = ('#005faa', '#087a73', '#93500a', '#6941a5', '#ad3251')
    for (layer, title), ax, color in zip(LAYER_TYPES.items(), axes.flat, colors):
        rows = sorted((row for row in data['comparison_rows'] if row['layer_type'] == layer),
                      key=lambda row: row['population'])
        populations = [row['population'] for row in rows]
        raw = [row for row in data['samples'] if row['layer_type'] == layer and row['cosine'] is not None]
        ax.scatter([row['population'] for row in raw], [row['cosine'] for row in raw],
                   s=18, color=color, alpha=.5, label='Local seed')
        ax.errorbar(populations, [row['local_mean'] for row in rows], [row['local_sample_sd'] for row in rows],
                    fmt='o-', markersize=4, color=color, linewidth=1.25, capsize=3, label='Local mean ± sample SD')
        ax.plot(populations, [row['paper_fit'] for row in rows], ':D', color='#334155', markersize=3.5,
                linewidth=1.3, label='Digitized published fit')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_ylabel('Gradient cosine')
        work = [row[WORK] / TFLOP for row in rows]
        offset_axis.plot(work, [row['difference'] for row in rows], '-o',
                         markersize=4, color=color, label=title)
        ax.set_xscale('log', base=2)
        ax.set_xticks(populations, [f'{pop:,}' for pop in populations])
        ax.set_xlabel('Population K')
        format_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title='10M frozen gradient cosine and Dust Figure 5',
               title_fontproperties={'size': 13, 'weight': 'bold'},
               loc='outside upper center', ncols=3, frameon=False, fontsize=9)
    offset_axis.axhline(0, color='#64748b', linewidth=.8)
    offset_axis.set(xscale='log', xlabel='Dense-executed work per estimate (TFLOP)',
                    ylabel='Local mean minus published fit')
    offset_axis.set_xticks(work, [f'{value:,.3g}' for value in work])
    offset_axis.set_title('Signed cosine offsets', loc='left', fontweight='bold')
    offset_axis.legend(fontsize=8, frameon=False, ncols=2)
    format_axis(offset_axis)
    return fig


def render(plt, data, output):
    figures = (
        ('training-comparisons', training_figure, data['campaigns']),
        ('observed-budgets', budgets_figure, data['campaigns']),
        ('allocation-history', allocation_figure, data['campaigns']),
        ('gradient-quality-10m', quality_figure, data['quality']),
    )
    for name, draw, rows in figures:
        save(draw(plt, rows), output, name, plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-directory', type=Path, default=TRAINING_DIRECTORY)
    parser.add_argument('--quality-directory', type=Path, default=QUALITY_DIRECTORY)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output
    if os.path.lexists(output):
        parser.error(f'output already exists: {output}')
    inputs = (args.training_directory, args.quality_directory, TRAINING_DIRECTORY, QUALITY_DIRECTORY)
    if any(output.resolve().is_relative_to(path.resolve()) for path in inputs):
        parser.error('output cannot be inside an input directory')

    try:
        data, provenance = load_archives(args.training_directory, args.quality_directory)
        plt = pyplot()
        os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
        output.mkdir(parents=True)
        render(plt, data, output)
        write_json(output / 'plot-data.json', data)
        manifest = dict(
            status='complete', arguments={key: str(value.resolve()) for key, value in vars(args).items()},
            inputs=provenance,
            code_sha256={name: file_hash(ROOT / name) for name in (
                'scripts/plot_final_experiments.py', 'scripts/plot_experiments.py', 'requirements-plots.txt',
            )},
            rendering=dict(python=platform.python_version(), matplotlib=version('matplotlib'),
                           numpy=version('numpy'), source_date_epoch=os.environ['SOURCE_DATE_EPOCH']),
            outputs={path.name: file_hash(path) for path in sorted(output.iterdir())},
            conventions=dict(
                training_time=TRAINING_SCOPE, loss='Cross-entropy in nats.',
                work='Analytic matmul FLOPs. Needed counts unmasked attention. Dense-executed counts dense masked work.',
                paired='Method minus control within training seed. Black bars show mean and sample SD.',
                cohorts='Campaign recipes, seeds, and update horizons differ. Interpret contrasts within each row.',
                bounded_d=f'{D_CONTRAST_SCOPE} Any longer D run uses validation and cost.',
                caps='Cap is control final dense-executed FLOPs per seed. Select the first saved minimum within cap.',
                target='Target is the control’s selected validation loss per seed. Unmet runs have null costs.',
                wall_time='Validation completion timestamps are unavailable.',
                quality='Equal-weight matrix cosines by layer type. Local seed spread describes one checkpoint and batch.',
                paper='Published SVG ordinates are fitted values. The coordinate resolution describes digitization.',
            ),
        )
        pending = output / 'manifest.json.tmp'
        write_json(pending, manifest)
        pending.replace(output / 'manifest.json')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Plot generation failed: {error}\n')
    except ModuleNotFoundError as error:
        if error.name != 'matplotlib':
            raise
        parser.exit(1, 'Install Matplotlib with python -m pip install -r requirements-plots.txt\n')
    print(f'Wrote verified figures to {output}')


if __name__ == '__main__':
    main()
