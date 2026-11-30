from hashlib import sha256
import json

import pytest


FIXED = 'b128-tilted-lr0.25-m0.90'
ADAPTIVE = 'variance-update-i4-lr0.25-m0.90'
TFLOP = 10**12


def record(step, work, loss=None, **fields):
    costs = dict(step=step, flops_executed=work * TFLOP, flops=work * TFLOP / 2,
                 train_seconds=2 * step, gpu_hours=2 * step / 3600)
    return dict(costs, **fields) if loss is None else dict(costs, val_loss=loss, **fields)


def training_fixture(control=FIXED, case=ADAPTIVE, seeds=(42, 43)):
    seed1, seed2 = seeds
    histories = {
        (control, seed1): [record(0, 0, 9, draws=0), record(1, 3, 6, draws=4), record(2, 5, draws=8)],
        (case, seed1): [record(0, 0, 9, draws=0), record(1, 2, 5, draws=4),
                         record(2, 5, 5, draws=8), record(3, 9, 4, draws=12)],
        (control, seed2): [record(0, 0, 9, draws=0), record(1, 4, 4, draws=4),
                      record(2, 8, 7, draws=8)],
        (case, seed2): [record(0, 0, 9, draws=0), record(1, 4, 7, draws=4),
                         record(2, 8, 5, draws=8)],
    }
    selected = {(control, seed1): (1, 6, 6), (case, seed1): (3, 4, 4.5),
                (control, seed2): (1, 4, 4), (case, seed2): (2, 5, 5.5)}
    for records in histories.values():
        for row in records[1:]:
            row.update(population=4, direct_forwards=4)
    config = dict(initial_recipe=dict(writers=[1], hidden=[1], hubs=[1], embedding=1), multiplex=None)
    runs = [dict(case=name, seed=seed, records=records, config=config,
                 result=dict(zip(('best_step', 'best_val', 'test_at_best_val'), selected[name, seed])))
            for (name, seed), records in histories.items()]
    return dict(
        manifest=dict(seeds=list(seeds)),
        summary=dict(comparisons=[dict(case=case, control=control, match='identical-start')]),
        runs=runs,
    )


def quality_fixture():
    populations = []
    comparisons = []
    for population in (256, 1024, 4096, 16384):
        samples = [
            dict(seed=seed, per_group={'mlp': {'cosine': 0.99}},
                 per_layer_type={layer: {'cosine': value} for layer in ('mlp', 'q', 'k', 'v', 'head')})
            for seed, value in enumerate((0.125, 0.25, 0.375))
        ]
        populations.append(dict(population=population, samples=samples, analytic_cost=dict(
            flops_total=population * TFLOP, flops_total_executed=population * 2 * TFLOP)))
        comparisons.extend(dict(population=population, layer_type=layer, local_mean=.25,
                                local_sample_sd=.125, paper_fit=.5, difference=-.25)
                           for layer in ('mlp', 'q', 'k', 'v', 'head'))
    return dict(
        manifest={'model_state': {'seed': 43}},
        result=dict(quality=dict(populations=populations, timing=dict(warmup=1))),
        comparison_rows=comparisons, trends={}, limitations=['One checkpoint and one batch.'],
        paper=dict(coordinate_precision=.00053, svg_sha256='paper-svg-sha', url='https://example.com'),
    )


def test_caps_and_targets_use_observed_values_and_pair_only_by_seed():
    from scripts.plot_final_experiments import campaign_data

    data = campaign_data('b-selected', training_fixture())
    comparison, = data['comparisons']
    seed42, seed43 = comparison['pairs']
    assert [pair['seed'] for pair in comparison['pairs']] == [42, 43]
    assert [pair['cap_executed_flops'] for pair in comparison['pairs']] == [5 * TFLOP, 8 * TFLOP]
    assert [(pair['at_cap']['case']['step'], pair['at_cap']['control']['step'])
            for pair in comparison['pairs']] == [(1, 1), (2, 1)]
    assert seed42['at_cap']['case']['unused_executed_flops'] == 3 * TFLOP
    assert seed43['at_cap']['control']['unused_executed_flops'] == 4 * TFLOP
    assert all('test_at_best_val' not in row for pair in comparison['pairs']
               for row in pair['at_cap'].values())
    assert comparison['capped_validation_delta'] == pytest.approx(dict(n=2, mean=0, sample_sd=2**.5))
    assert comparison['selected_test_delta'] == pytest.approx(dict(n=2, mean=0, sample_sd=4.5**.5))
    assert [(pair['targets']['case']['step'], pair['targets']['case']['training_seconds'])
            for pair in comparison['pairs']] == [(1, 2), (None, None)]
    assert [pair['targets']['case']['target_loss'] for pair in comparison['pairs']] == [6, 4]
    assert seed43['targets']['case']['analytic_executed_flops'] is None
    assert seed42['targets']['case']['wall_seconds_to_observed_target'] is None
    assert comparison['target_counts'] == dict(case=dict(reached=1, total=2), control=dict(reached=2, total=2))
    adaptive42 = next(row for row in data['selected_checkpoints'] if row['case'] == ADAPTIVE and row['seed'] == 42)
    assert (adaptive42['step'], adaptive42['test_at_best_val']) == (3, 4.5)


def test_d_history_charges_applied_coded_rows_and_work():
    from scripts.plot_final_experiments import applied_allocation

    config = dict(initial_recipe=dict(writers=[4, 4], hidden=[4, 4], hubs=[8, 8], embedding=8),
                  multiplex='hadamard')
    records = [
        record(0, 0, 9, draws=0),
        record(1, 7, draws=40, population=40, direct_forwards=32, allocation_noise={'writers.0': 1}),
        record(2, 12, draws=80, population=40, direct_forwards=28,
               allocation={'writers': [8, 4], 'hidden': [8, 4], 'embedding': 0}),
        record(3, 17, draws=120, population=40, direct_forwards=28),
    ]
    rows = applied_allocation('d-training', dict(case='d-hadamard-agreement', seed=95,
                                                records=records, config=config))
    assert [row['coded_forward_rows_per_block'] for row in rows] == [[4, 4], [8, 4], [8, 4]]
    assert [row['coded_forward_rows'] for row in rows] == [8, 12, 12]
    assert [row['direct_forwards'] for row in rows] == [32, 28, 28]
    assert [row['analytic_executed_flops'] for row in rows] == [7 * TFLOP, 5 * TFLOP, 5 * TFLOP]
    assert [row['applied_recipe']['embedding'] for row in rows] == [8, 0, 0]


def test_quality_keeps_layer_type_seeds_fitted_ordinates_and_work():
    from scripts.plot_final_experiments import quality_data

    quality = quality_data(quality_fixture())
    assert len(quality['samples']) == 4 * 5 * 3
    values = [row['cosine'] for row in quality['samples']
              if row['layer_type'] == 'mlp' and row['population'] == 256]
    assert values == [.125, .25, .375]
    first = quality['comparison_rows'][0]
    assert first == dict(population=256, layer_type='mlp', local_mean=.25, local_sample_sd=.125,
                         paper_fit=.5, difference=-.25, analytic_needed_flops=256 * TFLOP,
                         analytic_executed_flops=512 * TFLOP)
    assert quality['paper']['coordinate_precision'] == .00053


def test_final_figure_legend_distinguishes_all_training_seeds():
    figure = pytest.importorskip('matplotlib.figure')
    from scripts.plot_final_experiments import seed_legend

    seeds = (42, 43, 44, 95, 96, 97)
    fig = figure.Figure()
    seed_legend(fig, 'Training seeds', seeds)
    legend, = fig.legends
    markers = {line.get_label(): line.get_marker() for line in legend.get_lines()}
    assert len(set(markers.values())) == len(seeds), markers


@pytest.mark.parametrize('panel', [0, 1], ids=['seconds', 'executed-work'])
def test_controls_training_tick_labels_clear_zero(panel):
    pytest.importorskip('matplotlib')
    from scripts.plot_final_experiments import campaign_data, pyplot, training_figure

    controls = training_fixture('backprop', 'fixed')
    for run in controls['runs']:
        for row in run['records']:
            step = row['step']
            row['train_seconds'] = (0, .32, 500, 4900)[step]
            row['flops_executed'] = (0, .0043, .043, 216)[step] * 10**15
    campaigns = {
        'b-selected': campaign_data('b-selected', training_fixture()),
        'd-training': campaign_data('d-training', training_fixture('b-agreement', 'd-hadamard-agreement')),
        'controls-10m': campaign_data('controls-10m', controls),
    }
    plt = pyplot()
    fig = training_figure(plt, campaigns)
    try:
        fig.canvas.draw()
        ax = fig.axes[6 + panel]
        assert all(line.get_xdata()[0] == 0 for line in ax.lines)
        assert ax.get_xticks()[0] == 0
        renderer = fig.canvas.get_renderer()
        labels = [tick.get_window_extent(renderer) for tick in ax.get_xticklabels() if tick.get_text()]
        assert len(labels) >= 3
        assert min(right.x0 - left.x1 for left, right in zip(labels, labels[1:])) >= 5
    finally:
        plt.close(fig)


def test_target_axis_contains_clustered_marker_extents():
    transforms = pytest.importorskip('matplotlib.transforms')
    from scripts.plot_final_experiments import CAMPAIGNS, TIME, pyplot, target_axis

    values = (256.54, 256.81, 256.95)
    contrast = dict(
        case=ADAPTIVE, control=FIXED,
        target_counts=dict(case=dict(reached=0, total=3), control=dict(reached=3, total=3)),
        pairs=[dict(seed=seed, targets={'case': {TIME: None}, 'control': {TIME: value}})
               for seed, value in zip((42, 43, 44), values)],
    )
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(4.2, 3.25), layout='constrained')
    try:
        target_axis(ax, [contrast], CAMPAIGNS['b-selected'][1], TIME, 1, 'Training seconds')
        fig.canvas.draw()
        assert ax.get_xlim()[0] == 0
        assert [mark.get_offsets()[0, 0] for mark in ax.collections] == list(values)
        renderer = fig.canvas.get_renderer()
        right_edges = []
        for mark in ax.collections:
            x = mark.get_offset_transform().transform(mark.get_offsets()[0])[0]
            marker = mark.get_paths()[0].transformed(transforms.Affine2D(mark.get_transforms()[0]))
            half_stroke = renderer.points_to_pixels(mark.get_linewidths()[0] / 2)
            right_edges.append(x + marker.get_extents().x1 + half_stroke)
        assert max(right_edges) <= ax.bbox.x1
    finally:
        plt.close(fig)


def test_load_archives_hashes_nested_training_inventories(tmp_path, monkeypatch):
    from scripts import plot_final_experiments as plots

    training = tmp_path / 'training'
    campaigns = {
        'b-selected': training_fixture(),
        'd-training': training_fixture('b-agreement', 'd-hadamard-agreement', (95, 96)),
        'controls-10m': training_fixture('backprop', 'fixed'),
    }
    expected = {}
    for name, report in campaigns.items():
        inventory = training / 'archive' / name / 'SHA256SUMS'
        inventory.parent.mkdir(parents=True)
        contents = f'{name} inventory\n'.encode()
        inventory.write_bytes(contents)
        expected[name] = sha256(contents).hexdigest()
        report['receipt'] = {'campaign': name}
    (training / 'report.json').write_text(json.dumps(dict(campaigns=campaigns)))

    quality = tmp_path / 'quality'
    quality.mkdir()
    (quality / 'artifact-sha256.json').write_text('{}')
    (quality / 'report.json').write_text(json.dumps(dict(quality_fixture(), artifact_sha256={})))
    verifier = tmp_path / 'verify.py'
    verifier.write_text('import json\n\ndef verify(directory):\n'
                        '    return json.loads((directory / "report.json").read_text())\n')
    monkeypatch.setattr(plots, 'TRAINING_VERIFIER', verifier)
    monkeypatch.setattr(plots, 'QUALITY_VERIFIER', verifier)

    _, inputs = plots.load_archives(training, quality)
    assert {name: entry['inventory_sha256']
            for name, entry in inputs['training']['campaigns'].items()} == expected


def test_verification_failure_creates_no_output(tmp_path, monkeypatch):
    from scripts import plot_final_experiments as plots

    verifier = tmp_path / 'trusted.py'
    verifier.write_text(
        'def verify(directory):\n'
        '    if (directory / "record").read_text() != "complete":\n'
        '        raise ValueError("archive record failed verification")\n'
        '    return {}\n'
    )
    archive = tmp_path / 'archive'
    archive.mkdir()
    (archive / 'record').write_text('tampered')
    monkeypatch.setattr(plots, 'TRAINING_VERIFIER', verifier)
    output = tmp_path / 'output'
    with pytest.raises(SystemExit, match='1'):
        plots.main(['--training-directory', str(archive), '--output', str(output)])
    assert not output.exists()
    assert (archive / 'record').read_text() == 'tampered'


def test_output_contains_figures_data_and_valid_hashes(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    from scripts import plot_final_experiments as plots

    reports = {
        'b-selected': training_fixture(),
        'd-training': training_fixture('b-agreement', 'd-hadamard-agreement', (95, 96)),
        'controls-10m': training_fixture('backprop', 'fixed'),
    }
    data = dict(campaigns={name: plots.campaign_data(name, report) for name, report in reports.items()},
                quality=plots.quality_data(quality_fixture()))
    monkeypatch.setattr(plots, 'load_archives', lambda *_: (data, {'fixture': True}))
    output = tmp_path / 'figures'
    args = ['--output', str(output)]
    plots.main(args)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['inputs'] == {'fixture': True}
    assert json.loads((output / 'plot-data.json').read_text()) == data
    for name in ('training-comparisons', 'observed-budgets', 'allocation-history', 'gradient-quality-10m'):
        assert (output / f'{name}.pdf').read_bytes().startswith(b'%PDF')
        assert (output / f'{name}.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert set(manifest['outputs']) == {path.name for path in output.iterdir()} - {'manifest.json'}
    assert all(sha256((output / name).read_bytes()).hexdigest() == digest
               for name, digest in manifest['outputs'].items())
    with pytest.raises(SystemExit, match='2'):
        plots.main(args)
    assert json.loads((output / 'manifest.json').read_text()) == manifest


def test_output_cannot_be_inside_input(tmp_path):
    from scripts import plot_final_experiments as plots

    output = tmp_path / 'figures'
    with pytest.raises(SystemExit, match='2'):
        plots.main(['--training-directory', str(tmp_path), '--output', str(output)])
    assert not output.exists()
