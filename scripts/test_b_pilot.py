import json
import shlex
import signal
import subprocess
import sys

import pytest
import torch

from ab_experiment import DATA_FILES, ROOT, prepare_gpu, read_json, source_commit, validated_manifest
from ab_results import summarize_campaign, summarize_metrics, validate_result
from campaign_matrix import campaign_plan
from dust import data_hash
from test_b_pilot_recovery import checkpoint, files, untimed
from toy import toy_sequences
from verify_data import sha256

RUNNER = ROOT / 'scripts/ab_experiment.py'
CASE = 'variance-gradient-i1'
STOP_AFTER_SAVE = """
import os, runpy, signal, sys
import dust

save = dust.save_state
def save_until_target(path, **options):
    result = save(path, **options)
    if options['step'] == 1 and path.parent.name == 'variance-gradient-i1' and path.parent.parent.name == 'seed-81':
        os.kill(os.getpid(), signal.SIGTERM)
    return result

dust.save_state = save_until_target
sys.argv = sys.argv[1:]
sys.path.insert(0, str(os.path.dirname(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def cli(*args):
    return subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          timeout=360)


def check(result):
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize('toy', [(), ('--toy',)])
def test_plan_and_launcher_use_the_same_pilot_matrix(tmp_path, toy):
    out = tmp_path / "pilot space ' quoted"
    plan = json.loads(check(cli(RUNNER, 'plan', '--matrix', 'b-pilot', *toy)))
    assert plan == campaign_plan('b-pilot', toy=bool(toy))
    if toy:
        return
    dry = check(cli('scripts/launch_ab.py', '--dry-run', '--matrix', 'b-pilot', '--output', out))
    content, commands = dry.split('\nsbatch ', 1)
    assert json.loads(content) == plan
    setup, first, second = map(shlex.split, ('sbatch ' + commands).splitlines())
    assert setup == [
        'sbatch', '--parsable', f'--output={out}/setup-%j.log',
        str(out / 'source/scripts/setup_baseline_gpu.sbatch'), str(ROOT), str(out), 'ab-b-pilot',
    ]
    for seed, command in zip((81, 82), (first, second)):
        assert command == [
            'sbatch', '--parsable', f'--output={out}/seed-{seed}/job-%j.log', '--dependency=afterok:DRYRUN',
            str(out / 'source/scripts/ab_gpu.sbatch'), str(ROOT), str(out), str(seed),
        ]
    assert not out.exists()


@pytest.mark.parametrize('args', [
    (RUNNER, 'plan', '--toy', '--steps', 4),
    (RUNNER, 'plan', '--checkpoint-interval', 1),
    ('scripts/launch_ab.py', '--dry-run', '--seeds', 42),
])
def test_pilot_rejects_conflicting_overrides(args):
    rejected = cli(*args, '--matrix', 'b-pilot')
    assert rejected.returncode == 2
    assert 'b-pilot' in rejected.stderr


def test_prepare_validates_test_bytes_without_loading_test_tensor(tmp_path):
    output, data = tmp_path / 'batch', tmp_path / 'prepared'
    output.mkdir()
    data.mkdir()
    launch = dict(commit=source_commit(), seeds=[81, 82], matrix='b-pilot')
    (output / 'launch.json').write_text(json.dumps(launch))
    for name, count in zip(DATA_FILES[:2], (488, 544)):
        torch.save(torch.zeros((count, 2049), dtype=torch.long), data / name)
    (data / 'test.pt').write_bytes(b'this is checksum-verified, not a torch checkpoint')
    source = dict(tokenizer_sha256=sha256(ROOT / 'tokenizer/tokenizer.json'),
                  files={name: dict(sha256=sha256(data / name)) for name in DATA_FILES})
    (data / 'manifest.json').write_text(json.dumps(source))
    prepare_gpu(output, data)
    manifest = validated_manifest(output)
    assert manifest['data']['files']['test.pt'] == source['files']['test.pt']['sha256']
    assert manifest['loaded_data']['tensors']['train']['shape'] == [488, 2049]
    assert manifest['loaded_data']['tensors']['validation']['shape'] == [544, 2049]
    assert 'scripts/campaign_matrix.py' in manifest['source']['files']

    def reject_manifest(**changes):
        (output / 'manifest.json').write_text(json.dumps(dict(manifest, **changes)))
        with pytest.raises(ValueError, match='[Mm]anifest'):
            validated_manifest(output)

    reject_manifest(version=1)
    reject_manifest(version=2.0)
    reject_manifest(version=3)
    reject_manifest(matrix='unknown')
    reject_manifest(test_enabled=True)
    (output / 'manifest.json').write_text(json.dumps(manifest))
    for seeds in ([82, 81], [81.0, 82]):
        (output / 'launch.json').write_text(json.dumps(dict(launch, seeds=seeds)))
        with pytest.raises(ValueError, match='[Ll]aunch'):
            validated_manifest(output)
    (output / 'launch.json').write_text(json.dumps(launch))
    (data / 'test.pt').write_bytes(b'changed')
    before = (output / 'manifest.json').read_bytes()
    with pytest.raises(ValueError, match=r'Data checksum mismatch: test.pt'):
        prepare_gpu(output, data)
    assert (output / 'manifest.json').read_bytes() == before


def test_paired_summary_matches_independent_values():
    settings = dict(mode='cpu-toy', warmup_steps=3)
    cases = [dict(name='tilted', control=None), dict(name='uniform', control='tilted', match='direct-draws')]
    manifest = dict(settings=settings, cases=cases, source={}, data={}, matrix='b-pilot')
    seeds = [
        dict(seed=81, runtime={}, cases={
            'tilted': dict(metrics=dict(best_val=4.0, best_step=1, training_seconds=20)),
            'uniform': dict(metrics=dict(best_val=3.75, best_step=3, training_seconds=10)),
        }),
        dict(seed=82, runtime={}, cases={
            'tilted': dict(metrics=dict(best_val=3.0, best_step=2, training_seconds=10)),
            'uniform': dict(metrics=dict(best_val=3.25, best_step=2, training_seconds=15)),
        }),
    ]
    summary = summarize_campaign(manifest, seeds)
    assert summary['matrix'] == 'b-pilot'
    paired, = summary['comparisons']
    assert paired['match'] == 'direct-draws'
    assert paired['seeds'] == [
        dict(seed=81, delta=dict(best_val=-0.25, training_seconds=-10), reduction_percent=dict(training_seconds=50)),
        dict(seed=82, delta=dict(best_val=0.25, training_seconds=5), reduction_percent=dict(training_seconds=-50)),
    ]
    assert paired['delta']['best_val'] == dict(n=2, mean=0, sample_std=pytest.approx(0.3535533906),
                                              minimum=-0.25, maximum=0.25)
    records = [dict(step=0), *(dict(step=i, step_host_ms=ms) for i, ms in enumerate([100, 200, 300, 10, 30], 1))]
    records[-1].update(train_seconds=.64, draws=20, population=4, flops=40, flops_executed=50)
    result = dict(best_val=3.75, best_step=1, timing=dict(totals=dict(allocation_seconds=0)))
    measured = summarize_metrics(records, result, 3)
    assert (measured['host_median_ms'], measured['host_p10_ms'], measured['host_p90_ms']) == (20, 12, 28)
    assert 'test_at_best_val' not in measured


def test_pilot_cli_recovers_and_summarizes_both_seeds(tmp_path):
    output = tmp_path / 'pilot'
    run = (RUNNER, 'run', '--toy', '--matrix', 'b-pilot', '--output', output)
    interrupted = cli('-c', STOP_AFTER_SAVE, *run)
    assert interrupted.returncode == -signal.SIGTERM, interrupted.stderr
    folder = output / 'seed-81' / CASE
    first = checkpoint(folder)
    assert first['step'] == 1
    start = read_json(folder / 'config.json')['case']['initial_recipe']
    assert first['settings'] != start
    with (folder / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    unfinished = output / 'seed-81' / 'agreement-update-i8'
    unfinished.mkdir()
    (unfinished / 'config.json.tmp').write_text('partial')
    resumed = check(cli(*run))
    assert f'Resuming {folder} at step 1 of 5' in resumed
    archived, = unfinished.parent.glob('.interrupted-agreement-update-i8-*/case/config.json.tmp')
    assert archived.read_text() == 'partial'

    reference = tmp_path / 'reference'
    folder.rename(reference)
    check(cli(*run, '--seed', 81))
    expected, recovered = checkpoint(folder), checkpoint(reference)
    for key in ('model', 'optimizer', 'generator', 'torch_rng', 'allocator_state', 'settings'):
        torch.testing.assert_close(recovered[key], expected[key], rtol=0, atol=0)
    assert recovered['extra']['fingerprint'] == expected['extra']['fingerprint']
    assert untimed(reference) == untimed(folder)

    check(cli(RUNNER, 'summary', '--output', output))
    report = read_json(output / 'summary.json')
    assert report['matrix'] == 'b-pilot'
    assert [entry['seed'] for entry in report['seeds']] == [81, 82]
    pairs = {pair['case']: (pair['control'], pair['match']) for pair in report['comparisons']}
    assert pairs['toy-low-uniform'] == ('toy-low-tilted', 'direct-draws')
    assert pairs['toy-high-uniform'] == ('toy-high-tilted', 'direct-group-totals')
    assert len(pairs) == 13
    assert 'test_at_best_val' not in json.dumps(report)
    config = read_json(folder / 'config.json')
    for seed in (81, 82):
        seed_dir = output / f'seed-{seed}'
        identity = read_json(seed_dir / CASE / 'config.json')['data']
        order = torch.randperm(320, generator=torch.Generator().manual_seed(seed + 1))
        assert identity['order'] == dict(shape=[320], sha256=data_hash(order))
        assert identity['train'] == dict(shape=[320, 65], sha256=data_hash(toy_sequences(320, 0)))
        assert identity['validation'] == dict(shape=[32, 65], sha256=data_hash(toy_sequences(32, 1)))
        for case_dir in (path for path in seed_dir.iterdir() if path.is_dir() and not path.name.startswith('.')):
            result = read_json(case_dir / 'result.json')
            evaluated = [row for row in result['history'] if 'val_loss' in row]
            best = min(evaluated, key=lambda row: row['val_loss'])
            assert [row['step'] for row in evaluated] == [0, 1, 5]
            assert (result['best_step'], result['best_val']) == (best['step'], best['val_loss'])
            assert 'test_at_best_val' not in result
            draws = 1200 if case_dir.name.startswith('toy-high-') else 860
            assert result['history'][-1]['draws'] == draws

    before = files(folder)
    assert check(cli(*run)).count('Skipping verified') == 30
    assert files(folder) == before
    runtime_path = folder.parent / 'runtime.json'
    runtime_bytes = runtime_path.read_bytes()
    runtime = json.loads(runtime_bytes)
    assert runtime['matmul_precision'] == 'high'
    assert runtime['autocast'] is None
    assert type(runtime['deterministic_algorithms']) is bool
    runtime_path.write_text(json.dumps(dict(runtime, matmul_precision='highest')))
    rejected = cli(*run, '--seed', 81)
    assert rejected.returncode == 2 and 'incompatible runtime' in rejected.stderr
    assert files(folder) == before
    runtime_path.write_bytes(runtime_bytes)

    result_path = folder / 'result.json'
    result = read_json(result_path)
    with pytest.raises(KeyError, match='test_at_best_val'):
        validate_result(folder, config['case'], config['settings'])
    result['test_at_best_val'] = float('nan')
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='test_at_best_val'):
        validate_result(folder, config['case'], config['settings'])
    result['test_at_best_val'] = 5
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='validation-only'):
        validate_result(folder, config['case'], config['settings'], test_enabled=False)
    corrupted = files(folder)
    rejected = cli(*run, '--seed', 81)
    assert rejected.returncode == 2 and 'checksums' in rejected.stderr
    assert files(folder) == corrupted

    plateau_result = read_json(reference / 'result.json')
    plateau_history = plateau_result['history']
    for row in plateau_history:
        if 'val_loss' in row:
            row['val_loss'] = 4 if row['step'] else 8
    metrics_path = reference / 'metrics.jsonl'
    step_zero = dict(json.loads(metrics_path.read_text().splitlines()[0]), val_loss=8)
    metrics_path.write_text(''.join(json.dumps(row) + '\n' for row in (step_zero, *plateau_history[1:])))
    plateau_result.update(best_val=4, best_step=5)
    (reference / 'result.json').write_text(json.dumps(plateau_result))
    with pytest.raises(ValueError, match='first best'):
        validate_result(reference, config['case'], config['settings'], test_enabled=False)
    plateau_result['best_step'] = 1
    (reference / 'result.json').write_text(json.dumps(plateau_result))
    assert validate_result(reference, config['case'], config['settings'], test_enabled=False)['metrics']['best_step'] == 1
