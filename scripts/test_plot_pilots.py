from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/plot_pilots.py'
B = ROOT / 'results/b-pilot'
C = ROOT / 'results/multiplex-pilot-verification'


def run_cli(output, *args, python_flags=()):
    return subprocess.run(
        [sys.executable, *python_flags, str(SCRIPT), '--output', str(output), *map(str, args)],
        cwd=output.parent, capture_output=True, text=True,
    )


def test_b_plot_uses_paired_training_seeds_and_sample_sd():
    from scripts.plot_pilots import b_figure, pyplot

    metrics = ('best_val', 'training_seconds', 'analytic_needed_flops', 'analytic_executed_flops')
    control = {81: dict(zip(metrics, (8, 10, 20, 40))),
               82: dict(zip(metrics, (7, 20, 40, 80)))}
    treatment = {81: dict(zip(metrics, (7.75, 5, 15, 50))),
                 82: dict(zip(metrics, (7.75, 30, 50, 60)))}
    compare = runpy.run_path(str(B / 'verify_archive.py'))['paired_comparison']
    row = dict(case='treatment', control='control', match='identical-start', **compare(treatment, control))
    plt = pyplot()
    figure = b_figure(plt, [row])
    try:
        assert figure.axes[0].get_yticklabels()[0].get_text() == 'treatment vs. control\nidentical-start'
        assert [axis.get_xlabel() for axis in figure.axes] == [
            'Best validation loss Δ (nats)', 'Training time saved (%)',
            'Needed FLOPs saved (%)', 'Dense-executed FLOPs saved (%)',
        ]
        for axis, (first, second, center, step) in zip(figure.axes, (
            (-.25, .75, .25, sqrt(.5)), (50, -50, 0, sqrt(5000)),
            (25, -25, 0, sqrt(1250)), (-25, 25, 0, sqrt(1250)),
        ), strict=True):
            assert [points.get_offsets()[0][0] for points in axis.collections[:2]] == pytest.approx([first, second])
            mean, _, bars = axis.containers[0].lines
            assert mean.get_xdata() == pytest.approx([center])
            assert bars[0].get_segments()[0][:, 0] == pytest.approx([center - step, center + step])
    finally:
        plt.close(figure)


def test_c_plot_subtracts_within_perturbation_seed_before_summarizing():
    from scripts.plot_pilots import c_paired_figure, pyplot

    compare = runpy.run_path(str(C / 'verify_pilot.py'))['paired_contrasts']
    cells = []
    for nrep in (2, 8):
        for layer in (0, 3, 6):
            for sigma in (.1, .2, .4):
                for method, sign in (('separate/2', 0), ('hadamard', 1), ('rademacher', -1)):
                    samples = [
                        dict(seed=seed, layer_cosine=(.25 if seed < 108 else .5)
                             + sign * (.125 if seed < 108 else .375))
                        for seed in range(100, 116)
                    ]
                    cells.append(dict(state='initialized', nrep=nrep, layer=layer, sigma=sigma, passes=16,
                                      method=method, samples=samples, metrics=['layer_cosine']))
    plt = pyplot()
    figure = c_paired_figure(plt, compare(cells), 'initialized')
    try:
        assert len(figure.axes) == 6
        assert [axis.get_title() for axis in figure.axes[:3]] == ['Block 0', 'Block 3', 'Block 6']
        for axis in figure.axes:
            for line, center in zip(axis.containers, (.25, -.25), strict=True):
                means, _, bars = line.lines
                assert means.get_xdata() == pytest.approx([.1, .2, .4])
                assert means.get_ydata() == pytest.approx([center] * 3)
                assert bars[0].get_segments()[0][:, 1] == pytest.approx(
                    [center - sqrt(1 / 60), center + sqrt(1 / 60)],
                )
    finally:
        plt.close(figure)


def test_cli_verifies_binary_archives_and_exports_full_rosters(tmp_path):
    b_copy, c_copy = tmp_path / 'b', tmp_path / 'c'
    b_copy.mkdir()
    for name in ('SHA256SUMS', 'evidence.tar.gz', 'source.tar.gz'):
        shutil.copyfile(B / name, b_copy / name)
    shutil.copytree(C / 'archive', c_copy / 'archive')
    (b_copy / 'paired-summary.json').write_text('untrusted summary')
    (c_copy / 'summary.json').write_text('untrusted summary')
    output = tmp_path / 'plots'
    result = run_cli(output, '--b-directory', b_copy, '--c-directory', c_copy)
    assert result.returncode == 0, result.stderr

    data = json.loads((output / 'plot-data.json').read_text())
    b_report = json.loads((B / 'paired-summary.json').read_text())
    c_report = json.loads((C / 'summary.json').read_text())
    assert data == dict(b_comparisons=b_report['comparisons'], c_cells=c_report['cells'],
                        c_contrasts=c_report['contrasts'])
    assert [len(data[key]) for key in ('b_comparisons', 'c_cells', 'c_contrasts')] == [13, 180, 360]
    assert all([sample['seed'] for sample in row['seeds']] == [81, 82] for row in data['b_comparisons'])
    assert all([sample['seed'] for sample in cell['samples']] == list(range(100, 116)) for cell in data['c_cells'])
    assert {row['match'] for row in data['b_comparisons']} == {'identical-start', 'direct-draws', 'direct-group-totals'}
    assert {(row['state'], row['nrep'], row['layer'], row['sigma'], row['method']) for row in data['c_cells']} == {
        (state, nrep, layer, sigma, method)
        for state in ('initialized', '1m-backprop') for nrep in (2, 8) for layer in (0, 3, 6)
        for sigma in (.1, .2, .4) for method in ('separate', 'separate/2', 'joint', 'hadamard', 'rademacher')
    }

    manifest = json.loads((output / 'manifest.json').read_text())
    files = {'plot-data.json'}
    for state in ('initialized', '1m-backprop'):
        for suffix in ('png', 'pdf'):
            files.update({f'c-paired-{state}.{suffix}', f'c-limits-{state}-nrep-2.{suffix}',
                          f'c-limits-{state}-nrep-8.{suffix}', f'b-paired-pilot.{suffix}'})
    assert manifest['status'] == 'complete'
    assert manifest['arguments'] == dict(b_directory=str(b_copy.resolve()), c_directory=str(c_copy.resolve()),
                                         output=str(output.resolve()))
    assert {'python', 'matplotlib', 'numpy', 'freetype'} <= manifest['rendering'].keys()
    assert manifest['conventions']['c_suffix_tflop'] == 10**12
    assert manifest['plot_script_sha256'] == sha256(SCRIPT.read_bytes()).hexdigest()
    assert manifest['plot_helper_sha256'] == sha256((SCRIPT.parent / 'plot_experiments.py').read_bytes()).hexdigest()
    for group, directory, verifier, summary in (
        ('b', B, 'verify_archive.py', 'paired-summary.json'),
        ('c', C, 'verify_pilot.py', 'summary.json'),
    ):
        provenance = manifest['inputs'][group]
        assert provenance['status'] == 'pass'
        assert provenance['verifier_sha256'] == sha256((directory / verifier).read_bytes()).hexdigest()
        assert provenance['summary_sha256'] == sha256((directory / summary).read_bytes()).hexdigest()
    assert {path.name for path in output.iterdir()} == files | {'manifest.json'}
    assert manifest['outputs'] == {name: sha256((output / name).read_bytes()).hexdigest() for name in files}
    for name in files - {'plot-data.json'}:
        signature = b'\x89PNG\r\n\x1a\n' if name.endswith('.png') else b'%PDF'
        assert (output / name).read_bytes().startswith(signature)


@pytest.mark.parametrize('archive, problem', [('b', 'missing'), ('b', 'tampered'),
                                              ('c', 'missing'), ('c', 'tampered')])
def test_unverified_archives_create_no_output(tmp_path, archive, problem):
    directory = tmp_path / 'input'
    if problem == 'tampered':
        shutil.copytree(B if archive == 'b' else C, directory)
        invalid = 'evidence.tar.gz' if archive == 'b' else 'archive/diagnostics/manifest.json'
        (directory / invalid).write_bytes(b'damaged')
    output = tmp_path / 'plots'
    result = run_cli(output, f'--{archive}-directory', directory)
    assert result.returncode == 1
    assert f'{archive.upper()} archive verification failed' in result.stderr
    assert not output.exists()


def test_output_refuses_existing_paths_and_archive_overlap(tmp_path):
    existing = tmp_path / 'existing'
    existing.mkdir()
    sentinel = existing / 'keep'
    sentinel.write_text('keep')
    dangling = tmp_path / 'dangling'
    dangling.symlink_to(tmp_path / 'missing')
    for path in (existing, dangling):
        result = run_cli(path)
        assert result.returncode == 2
        assert 'output already exists' in result.stderr
    assert sentinel.read_text() == 'keep'
    assert dangling.is_symlink()

    supplied = tmp_path / 'archive-copy'
    supplied.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(supplied, target_is_directory=True)
    c_archive = tmp_path / 'c-archive'
    shutil.copytree(C / 'archive', c_archive)
    (supplied / 'archive').symlink_to(c_archive, target_is_directory=True)
    for path, args in ((alias / 'invalid-plot-output', ('--b-directory', supplied)),
                       (c_archive / 'invalid-plot-output', ('--c-directory', supplied)),
                       (B / 'invalid-plot-output', ('--b-directory', supplied)),
                       (C / 'archive/invalid-plot-output', ('--c-directory', supplied))):
        result = run_cli(path, *args)
        assert result.returncode == 2
        assert 'output cannot be inside an input directory' in result.stderr
        assert not path.exists()


def test_missing_plot_dependency_creates_no_output(tmp_path):
    output = tmp_path / 'plots'
    result = run_cli(output, python_flags=('-S',))
    assert result.returncode == 1
    assert 'python -m pip install -r requirements-plots.txt' in result.stderr
    assert not output.exists()


def test_render_failure_leaves_no_completion_manifest(tmp_path, monkeypatch):
    from scripts import plot_pilots

    output = tmp_path / 'plots'
    save = plot_pilots.save

    def fail_after_first_figure(figure, directory, name, plt):
        save(figure, directory, name, plt)
        raise OSError('render stopped')

    monkeypatch.setattr(plot_pilots, 'save', fail_after_first_figure)
    with pytest.raises(SystemExit) as result:
        plot_pilots.main(['--output', str(output)])
    assert result.value.code == 1
    assert (output / 'b-paired-pilot.png').is_file()
    assert not (output / 'manifest.json').exists()
