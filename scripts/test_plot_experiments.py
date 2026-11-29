import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
AB = ROOT / 'results/ab-three-seed'
QUALITY = ROOT / 'results/gradient-quality-verification'
COSTS = ('training_seconds', 'logged_elapsed_seconds', 'training_gpu_hours',
         'analytic_needed_flops', 'analytic_executed_flops')


@pytest.fixture
def plots():
    return importlib.import_module('scripts.plot_experiments')


def record(step, loss=None, *, seconds=0, needed=0, executed=0, draws=0, **fields):
    row = dict(step=step, train_seconds=seconds, gpu_hours=seconds / 3600,
               flops=needed, flops_executed=executed, draws=draws, **fields)
    return row if loss is None else dict(row, val_loss=loss)


def test_applied_allocation_uses_effective_recipe_and_update_deltas(plots):
    effective = dict(writers=[6], hidden=[4], hubs=[2], embedding=2,
                     head=8, local={'q': 2}, nrep=2)
    changed = dict(effective, writers=[4], embedding=4)
    records = [
        record(0, 9),
        record(1, 8, seconds=2, needed=30, executed=36, draws=25,
               allocation_noise={'writers.0': 2}),
        record(2, seconds=5, needed=60, executed=72, draws=50, allocation=changed),
        record(3, 7, seconds=8, needed=105, executed=122, draws=75),
    ]

    rows = plots.allocation_rows('adaptive-variance', 42, records, effective)
    assert [row['step'] for row in rows] == [1, 2, 3]
    assert [row['applied_recipe'] for row in rows] == [effective, changed, changed]
    assert [row['draws'] for row in rows] == [25, 25, 25]
    assert [row['analytic_needed_flops'] for row in rows] == [30, 30, 45]
    assert [row['analytic_executed_flops'] for row in rows] == [36, 36, 50]


def test_validation_and_first_target_observations(plots):
    histories = {
        42: [record(0, 6), record(1, 5, seconds=2, elapsed_seconds=3, needed=10, executed=14)],
        43: [record(0, 9), record(1, seconds=1, elapsed_seconds=2, needed=10, executed=14),
             record(2, 6, seconds=3, elapsed_seconds=5, needed=22, executed=30),
             record(3, 4, seconds=8, elapsed_seconds=11, needed=40, executed=52)],
        44: [record(0, 9), record(1, 7, seconds=1, elapsed_seconds=3, needed=9, executed=15)],
    }
    observations = [
        row
        for seed, history in histories.items()
        for row in plots.validation_rows('fixed', seed, history)
    ]
    observations.extend(plots.validation_rows('adaptive-variance', 44, [record(0, 6)]))
    assert [row['step'] for row in observations if row['seed'] == 43] == [0, 2, 3]
    assert [row['logged_elapsed_seconds'] for row in observations[:2]] == [None, 3]

    rows = plots.target_rows(observations, 6)
    stock = [row for row in rows if row['case'] == 'fixed']
    assert [(row['seed'], row['status'], row['step']) for row in stock] == [
        (42, 'reached', 0), (43, 'reached', 2), (44, 'unmet', None),
    ]
    assert [stock[0][key] for key in COSTS] == [0, None, 0, 0, 0]
    assert [stock[1][key] for key in COSTS] == [3, 5, 3 / 3600, 22, 30]
    assert [stock[2][key] for key in COSTS] == [None] * len(COSTS)
    assert all(row['wall_seconds_to_observed_target'] is None for row in rows)
    assert [(row['seed'], row['status']) for row in rows if row['case'] == 'adaptive-variance'] == [
        (44, 'reached')
    ]


def seed_report(seed, method, control):
    def metrics(values):
        return {'metrics': dict(test_at_best_val=values[0], training_seconds=values[1])}

    return dict(seed=seed, cases={'adaptive-variance': metrics(method), 'fixed': metrics(control)})


def test_training_comparisons_pair_by_seed_and_use_sample_sd(plots):
    reports = [
        seed_report(44, (5, 54), (6, 50)),
        seed_report(42, (5, 23), (4, 23)),
        seed_report(43, (1, 10), (3, 8)),
    ]
    rows = plots.paired_comparisons(reports, {'adaptive-variance': 'fixed'}, (42, 43, 44))
    comparison, = rows
    assert (comparison['case'], comparison['control'], comparison['kind']) == (
        'adaptive-variance', 'fixed', 'primary')
    assert [row['seed'] for row in comparison['pairs']] == [42, 43, 44]
    assert [row['delta']['test_at_best_val'] for row in comparison['pairs']] == [1, -2, -1]
    assert comparison['summary']['test_at_best_val'] == pytest.approx(
        dict(n=3, mean=-2 / 3, sample_sd=(7 / 3) ** .5))
    assert comparison['summary']['training_seconds'] == dict(n=3, mean=2, sample_sd=2)


@pytest.mark.parametrize('seeds', [(42, 43), (42, 43, 43, 44)])
def test_training_comparisons_reject_missing_or_duplicate_seeds(plots, seeds):
    reports = [seed_report(seed, (3, 30), (2, 20)) for seed in seeds]
    with pytest.raises(ValueError):
        plots.paired_comparisons(reports, {'adaptive-variance': 'fixed'}, (42, 43, 44))


def test_quality_counts_seed_samples_and_retains_unavailable_values(plots):
    def sample(seed, cosine, host_ms, cuda_event_ms):
        return dict(seed=seed, per_layer_type={'mlp': {'cosine': cosine}},
                    host_ms=host_ms, cuda_event_ms=cuda_event_ms)

    population = dict(population=256, analytic_cost={'flops_total': 300, 'flops_total_executed': 400},
                      samples=[sample(2, .5, 3000, None), sample(0, .25, 1000, None),
                               sample(1, None, 2000, None)])
    rows, summaries = plots.quality_rows('trained', [population], (0, 1, 2))
    assert [(row['seed'], row['mlp_cosine'], row['host_seconds']) for row in rows] == [
        (0, .25, 1), (1, None, 2), (2, .5, 3),
    ]
    summary, = summaries
    assert summary['population'] == 256
    assert summary['analytic_needed_flops'] == 300
    assert summary['analytic_executed_flops'] == 400
    assert summary['mlp_cosine'] == pytest.approx(dict(n=2, mean=.375, sample_sd=.125 * 2 ** .5))
    assert summary['host_seconds'] == dict(n=3, mean=2, sample_sd=1)
    assert summary['cuda_event_seconds'] == dict(n=0, mean=None, sample_sd=None)


def run_cli(output, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / 'scripts/plot_experiments.py'), '--output', str(output), *args],
        cwd=output.parent, capture_output=True, text=True,
    )


def test_cli_exports_actual_audited_data(tmp_path):
    pytest.importorskip('matplotlib')
    output = tmp_path / 'plots'
    run = run_cli(output, '--target-loss', '6.3')
    assert run.returncode == 0, run.stderr
    data = json.loads((output / 'plot-data.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['arguments']['target_loss'] == 6.3
    assert manifest['inputs']['ab']['audit']['completed_cases'] == 21
    assert all(manifest['inputs']['quality'][state]['audit']['arithmetic_checks'] == 3359
               for state in ('initialized', 'trained'))
    assert len(data['validation']) == 9 * 33
    assert len(data['allocation']) == 6 * 61
    assert len(data['quality_samples']) == 24
    assert [(row['case'], row['control']) for row in data['comparisons']] == [
        ('adaptive-variance', 'fixed'), ('adaptive-agreement', 'fixed'),
        ('measure-variance', 'fixed-variance'), ('measure-agreement', 'fixed-agreement'),
    ]
    assert [(row['case'], row['reached'], row['total']) for row in data['target_counts']] == [
        ('fixed', 3, 3), ('adaptive-variance', 3, 3), ('adaptive-agreement', 2, 3),
    ]
    target = next(row for row in data['targets'] if row['case'] == 'fixed' and row['seed'] == 42)
    assert (target['status'], target['step']) == ('reached', 44)
    target = next(row for row in data['targets'] if row['case'] == 'adaptive-agreement' and row['seed'] == 42)
    assert target['status'] == 'unmet'
    assert all(target[key] is None for key in COSTS)
    first = next(row for row in data['allocation'] if row['case'] == 'adaptive-variance' and row['seed'] == 42)
    assert first['applied_recipe']['writers'] == [36, 30, 16, 10, 6, 4, 4, 4]
    assert data['allocation_recipes']['adaptive-variance']['requested_recipe']['writers'][0] == 38
    quality = next(row for row in data['quality_summary']
                   if row['state'] == 'trained' and row['population'] == 256)
    assert quality['mlp_cosine']['mean'] == pytest.approx(.13365136155893007)
    for stem in ('validation-trajectories', 'paired-comparisons', 'allocation-history',
                 'gradient-quality', 'time-work-to-target'):
        assert (output / f'{stem}.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        assert (output / f'{stem}.pdf').read_bytes().startswith(b'%PDF')


@pytest.mark.parametrize(('threshold', 'step'), [
    ('8.318351745605469', 0), ('8.318351745605467', 1),
], ids=['at-step-zero-loss', 'adjacent-lower-threshold'])
def test_cli_target_pdf_preserves_threshold(tmp_path, threshold, step):
    pytest.importorskip('matplotlib')
    pdftotext = shutil.which('pdftotext')
    if pdftotext is None:
        pytest.skip('Poppler pdftotext is required to inspect exported PDF titles')
    output = tmp_path / 'plots'
    run = run_cli(output, '--target-loss', threshold)
    assert run.returncode == 0, run.stderr
    data = json.loads((output / 'plot-data.json').read_text())
    target = next(row for row in data['targets'] if row['case'] == 'fixed' and row['seed'] == 42)
    assert (target['target_loss'], target['status'], target['step']) == (float(threshold), 'reached', step)
    pdf_text = subprocess.check_output([pdftotext, str(output / 'time-work-to-target.pdf'), '-'], text=True)
    title = next(line for line in pdf_text.splitlines() if line.startswith('First observed validation loss'))
    assert title == f'First observed validation loss at or below {threshold}'


@pytest.mark.parametrize('source', [AB, QUALITY])
def test_cli_corrupt_inputs_do_not_create_output(tmp_path, source):
    copy = shutil.copytree(source, tmp_path / 'input')
    if source == AB:
        archive, flag = copy / 'campaign-records.tar.gz', '--ab-directory'
    else:
        archive, flag = copy / 'initialized/result.json.gz', '--quality-directory'
    archive.write_bytes(archive.read_bytes() + b'corrupt')
    output = tmp_path / 'output'
    run = run_cli(output, flag, str(copy))
    assert run.returncode != 0
    assert archive.name in run.stderr
    assert not output.exists()


def test_cli_preserves_existing_output_and_rejects_input_overlap(tmp_path):
    output = tmp_path / 'existing'
    output.mkdir()
    sentinel = output / 'manifest.json'
    sentinel.write_text('existing content')
    before = sentinel.stat().st_mtime_ns
    run = run_cli(output)
    assert run.returncode != 0
    assert 'already exists' in run.stderr
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_text() == 'existing content'
    assert sentinel.stat().st_mtime_ns == before

    overlap = output / 'plots'
    run = run_cli(overlap, '--ab-directory', str(output))
    assert run.returncode != 0
    assert 'inside an input directory' in run.stderr
    assert not overlap.exists()


@pytest.mark.parametrize('target', ['nan', 'inf', '-1'])
def test_cli_rejects_invalid_targets(tmp_path, target):
    output = tmp_path / 'plots'
    run = run_cli(output, f'--target-loss={target}')
    assert run.returncode != 0
    assert 'finite and nonnegative' in run.stderr
    assert not output.exists()


def test_validation_plot_labels_and_preserves_each_seed(plots):
    pytest.importorskip('matplotlib')
    records = [
        row
        for seed in (42, 43, 44)
        for row in plots.validation_rows('fixed', seed, [
            record(0, 9), record(1, 7, seconds=2, elapsed_seconds=3, needed=30, executed=50),
        ])
    ]
    figure = plots.validation_figure(records)
    axes = {ax.get_xlabel(): ax for ax in figure.axes if ax.get_xlabel()}
    assert set(axes) == {
        'Training seconds', 'Logged elapsed before validation (s)', 'Training GPU-hours',
        'Analytic needed FLOPs (PFLOP)', 'Analytic executed FLOPs (PFLOP)',
    }
    training = axes['Training seconds']
    assert [list(line.get_xdata()) for line in training.lines] == [[0, 2]] * 3
    assert [list(line.get_ydata()) for line in training.lines] == [[9, 7]] * 3
    elapsed = axes['Logged elapsed before validation (s)']
    assert [list(line.get_xdata()) for line in elapsed.lines] == [[3]] * 3


def test_render_failure_does_not_publish_completion(plots, tmp_path, monkeypatch):
    def fail_render(data, output):
        raise OSError('simulated render failure')

    monkeypatch.setattr(plots, 'render', fail_render)
    output = tmp_path / 'plots'
    with pytest.raises(SystemExit) as failed:
        plots.main(['--output', str(output)])
    assert failed.value.code != 0
    assert not (output / 'manifest.json').exists()
