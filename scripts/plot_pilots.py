"""Rebuild the audited B budget-pilot and C multiplexing-pilot figures."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import runpy
import tarfile

if __package__:
    from .plot_experiments import pyplot, save, write_json
else:
    from plot_experiments import pyplot, save, write_json


ROOT = Path(__file__).resolve().parents[1]
B_DIRECTORY = ROOT / 'results/b-pilot'
C_DIRECTORY = ROOT / 'results/multiplex-pilot-verification'
B_METRICS = (
    ('delta', 'best_val', 'Best validation loss Δ (nats)'),
    ('reduction_percent', 'training_seconds', 'Training time saved (%)'),
    ('reduction_percent', 'analytic_needed_flops', 'Needed FLOPs saved (%)'),
    ('reduction_percent', 'analytic_executed_flops', 'Dense-executed FLOPs saved (%)'),
)
C_STATES = {'initialized': 'Initialization', '1m-backprop': '1M backprop checkpoint'}
C_METHODS = {
    'separate': ('Separate', '#292d32', 'o'),
    'separate/2': ('Separate/2', '#00796c', 's'),
    'joint': ('Joint', '#8252a0', '^'),
    'hadamard': ('Hadamard', '#0072b2', 'D'),
    'rademacher': ('Rademacher', '#bc4815', 'v'),
}
BLOCKS = (0, 3, 6)
NREPS = (2, 8)
SIGMAS = (.1, .2, .4)
TFLOP = 10**12


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def summary_hash(report, *, sort_keys=False):
    text = json.dumps(report, indent=2, sort_keys=sort_keys, allow_nan=False) + '\n'
    return sha256(text.encode()).hexdigest()


def verify(verifier, directory, label):
    try:
        return runpy.run_path(str(verifier))['verify_archive'](directory)
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, tarfile.TarError) as error:
        raise ValueError(f'{label} archive verification failed: {error}') from error


def load_archives(b_directory, c_directory):
    b_verifier = B_DIRECTORY / 'verify_archive.py'
    c_verifier = C_DIRECTORY / 'verify_pilot.py'
    c_archive = c_directory / 'archive'
    b, _ = verify(b_verifier, b_directory, 'B')
    c = verify(c_verifier, c_archive, 'C')

    data = dict(b_comparisons=b['comparisons'], c_cells=c['cells'], c_contrasts=c['contrasts'])
    inputs = dict(
        b=dict(
            verifier_sha256=file_hash(b_verifier), summary_sha256=summary_hash(b, sort_keys=True),
            archive_sha256={name: file_hash(b_directory / name)
                            for name in ('SHA256SUMS', 'evidence.tar.gz', 'source.tar.gz')},
            roster={row['seed']: row['order'] for row in b['seeds']},
            **{key: value for key, value in b.items() if key not in ('seeds', 'comparisons')},
        ),
        c=dict(
            verifier_sha256=file_hash(c_verifier), summary_sha256=summary_hash(c),
            archive_sha256={name: file_hash(c_archive / name)
                            for name in ('inventory.sha256', 'source.tar.gz', 'diagnostics/manifest.json')},
            roster=dict(nrep=NREPS, blocks=BLOCKS, sigmas=SIGMAS, methods=list(C_METHODS), passes=16),
            **{key: value for key, value in c.items() if key not in ('cells', 'contrasts')},
        ),
    )
    return data, inputs


def figure_legend(fig, axis, title, columns):
    fig.legend(*axis.get_legend_handles_labels(), title=title, title_fontsize=17,
               loc='outside upper center', ncols=columns, frameon=False, labelspacing=.7)


def b_figure(plt, comparisons):
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(13.5, 8), layout='constrained')
    axes[2].sharex(axes[1])
    axes[3].sharex(axes[1])
    rows = list(range(len(comparisons)))
    for axis, (section, key, label) in zip(axes, B_METRICS, strict=True):
        for index, (offset, marker, color) in enumerate(((-.18, 'o', '#0072b2'), (.18, 's', '#bc4815'))):
            axis.scatter(
                [row['seeds'][index][section][key] for row in comparisons],
                [row + offset for row in rows], s=23, marker=marker, color=color,
                label=f"Seed {comparisons[0]['seeds'][index]['seed']}", zorder=3,
            )
        summary = [row[section][key] for row in comparisons]
        axis.errorbar([row['mean'] for row in summary], rows, xerr=[row['sample_std'] for row in summary],
                      fmt='D', markersize=3, capsize=3, color='#292d32', label='Mean ± sample SD')
        axis.axvline(0, color='.65', linewidth=1)
        axis.set_xlabel(label)
        axis.grid(axis='x', alpha=.22)
    axes[0].set_yticks(rows, [f"{row['case']} vs. {row['control']}\n{row['match']}" for row in comparisons],
                      fontsize=9)
    axes[0].set_ylim(len(rows) - .5, -.5)
    figure_legend(fig, axes[0], 'B budget pilot · Validation and cost by matched control', 3)
    fig.supxlabel(
        'Loss change = treatment − control. Positive savings mean lower cost.\n'
        'Each row pairs the same two training seeds. Training time includes allocator work.',
        fontsize=10,
    )
    return fig


def c_errorbars(axis, summaries, method):
    label, color, marker = C_METHODS[method]
    axis.errorbar(SIGMAS, [row['mean'] for row in summaries], yerr=[row['sample_sd'] for row in summaries],
                  fmt=f'-{marker}', color=color, markersize=4, linewidth=1.5, capsize=2.5, label=label)


def c_limits_figure(plt, cells, state, nrep):
    fig, axes = plt.subplots(3, 3, sharex=True, sharey='row', figsize=(11, 8.5), layout='constrained')
    indexed = {(row['layer'], row['sigma'], row['method']): row for row in cells
               if row['state'] == state and row['nrep'] == nrep}
    for layer, (quality, timing, work) in zip(BLOCKS, axes.T, strict=True):
        quality.set_title(f'Block {layer}')
        for method in C_METHODS:
            rows = [indexed[layer, sigma, method] for sigma in SIGMAS]
            c_errorbars(quality, [row['metrics']['layer_cosine'] for row in rows], method)
            c_errorbars(timing, [row['metrics']['cuda_event_ms'] for row in rows], method)
        # Draw Separate/2 last so its color represents the four exact overlaps.
        for method in reversed(C_METHODS):
            rows = [indexed[layer, sigma, method] for sigma in SIGMAS]
            _, color, _ = C_METHODS[method]
            for kind, linestyle in (('needed', '-'), ('dense_executed', '--')):
                values = [row['work']['suffix_flops'][kind] / TFLOP for row in rows]
                work.plot(SIGMAS, values, linestyle, color=color, linewidth=1.75)
    for row, label in zip(axes, ('Layer cosine', 'CUDA event (ms)', 'Suffix work (TFLOPs)'), strict=True):
        row[0].set_ylabel(label)
    for axis in axes.flat:
        axis.set_xticks(SIGMAS)
        axis.grid(alpha=.22)
    for axis in axes[-1]:
        axis.set_xlabel('Perturbation σ')
    figure_legend(fig, axes[0, 0], f'C multiplexing limits · {C_STATES[state]} · nrep {nrep}', 5)
    fig.supxlabel(
        'Layer cosine weights each matrix equally. Points and bars show mean ± sample SD over 16 perturbation seeds.\n'
        f'One frozen model and batch. nrep {nrep} groups {nrep} logical suffix rows per batched call.\n'
        'Solid work lines are needed FLOPs. Dashed lines count dense execution. Shared setup and reference are excluded.\n'
        'Separate/2 matches the 16 logical suffix rows of Joint, Hadamard, and Rademacher. Separate uses 32.',
        fontsize=9.5,
    )
    return fig


def c_paired_figure(plt, contrasts, state):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(11, 6.25), layout='constrained')
    indexed = {(row['nrep'], row['layer'], row['sigma'], row['method']): row['deltas']['layer_cosine']
               for row in contrasts if row['state'] == state and row['baseline'] == 'separate/2'}
    for layer, column in zip(BLOCKS, axes.T, strict=True):
        column[0].set_title(f'Block {layer}')
        for nrep, axis in zip(NREPS, column, strict=True):
            for method in ('hadamard', 'rademacher'):
                c_errorbars(axis, [indexed[nrep, layer, sigma, method] for sigma in SIGMAS], method)
            axis.axhline(0, color='.55', linewidth=1)
            axis.set_xticks(SIGMAS)
            axis.grid(alpha=.22)
        column[-1].set_xlabel('Perturbation σ')
    for nrep, row in zip(NREPS, axes, strict=True):
        row[0].set_ylabel(f'nrep {nrep}\nLayer cosine Δ')
    figure_legend(fig, axes[0, 0], f'C paired cosine differences vs. Separate/2 · {C_STATES[state]}', 2)
    fig.supxlabel(
        'Subtract Separate/2 within each seed at matched suffix work. Each point is the mean of 16 differences.\n'
        'Bars show one sample SD of the perturbation differences on a frozen model and batch.',
        fontsize=10,
    )
    return fig


def render(data, output, plt):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.axisbelow': True,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        save(b_figure(plt, data['b_comparisons']), output, 'b-paired-pilot', plt)
        for state in C_STATES:
            for nrep in NREPS:
                save(c_limits_figure(plt, data['c_cells'], state, nrep), output, f'c-limits-{state}-nrep-{nrep}', plt)
            save(c_paired_figure(plt, data['c_contrasts'], state), output, f'c-paired-{state}', plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b-directory', type=Path, default=B_DIRECTORY, help='directory with the B pilot archives')
    parser.add_argument('--c-directory', type=Path, default=C_DIRECTORY, help='directory with the C archive/ child')
    parser.add_argument('--output', required=True, type=Path, help='new directory for figures and manifests')
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        parser.error(f'output already exists: {args.output}')
    output, b_directory, c_directory = (path.resolve() for path in (args.output, args.b_directory, args.c_directory))
    archives = (b_directory, c_directory, c_directory / 'archive', B_DIRECTORY, C_DIRECTORY, C_DIRECTORY / 'archive')
    if any(output.is_relative_to(path.resolve()) for path in archives):
        parser.error('output cannot be inside an input directory')

    try:
        data, inputs = load_archives(b_directory, c_directory)
        plt = pyplot()
        from matplotlib import ft2font
        import numpy

        output.mkdir(parents=True)
        render(data, output, plt)
        write_json(output / 'plot-data.json', data)
        manifest = dict(
            status='complete', arguments=dict(output=str(output), b_directory=str(b_directory),
                                              c_directory=str(c_directory)),
            inputs=inputs,
            rendering=dict(python=platform.python_version(), matplotlib=plt.matplotlib.__version__,
                           backend=plt.get_backend(), numpy=numpy.__version__, freetype=ft2font.__freetype_version__),
            plot_script_sha256=file_hash(Path(__file__)),
            plot_helper_sha256=file_hash(Path(__file__).with_name('plot_experiments.py')),
            outputs={path.name: file_hash(path) for path in sorted(output.iterdir())},
            conventions=dict(
                b_loss='Best validation cross-entropy in nats. Treatment minus control within each training seed.',
                b_cost='100 × (1 − treatment / control) within each training seed. Positive means lower cost.',
                b_timing='Training seconds include allocator work and exclude validation and checkpointing.',
                b_uncertainty='Mean and sample SD over two paired training seeds per comparison.',
                c_cosine='Equal weight for each of the three selected matrices in a block.',
                c_timing='CUDA event milliseconds include reseeding, estimation, reassembly, and normalization.',
                c_work='Analytic suffix block and head matmul FLOPs. Shared setup and reference work are excluded.',
                c_suffix_tflop=TFLOP,
                c_uncertainty='Mean and sample SD over 16 perturbation seeds. Contrasts subtract within seed first.',
            ),
        )
        pending = output / 'manifest.json.tmp'
        write_json(pending, manifest)
        pending.replace(output / 'manifest.json')
    except ModuleNotFoundError as error:
        if error.name != 'matplotlib':
            raise
        parser.exit(1, 'Install Matplotlib with python -m pip install -r requirements-plots.txt\n')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Pilot plot generation failed: {error}\n')
    print(f'Wrote audited pilot figures to {output}')


if __name__ == '__main__':
    main()
