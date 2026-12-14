import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

import dust
from ab_experiment import load_data, prepare_gpu, run_campaign, source_commit, validated_manifest, write_summary
from ab_results import read_records, summarize_campaign
from baselines import backprop
from campaign_matrix import campaign_plan
from test_b_pilot import RUNNER, ROOT, check, cli, file_snapshot, login_checkout
from test_b_pilot_recovery import checkpoint, untimed
from verify_data import sha256

SMOKE = 'controls-10m-smoke'
FINAL = 'controls-10m'


@pytest.mark.parametrize(('matrix', 'toy', 'steps', 'seeds', 'test_rows'), [
    (SMOKE, False, 8, [83], 0),
    (FINAL, False, 610, [42, 43, 44], 544),
    (SMOKE, True, 5, [83], 0),
    (FINAL, True, 5, [42, 43, 44], 32),
])
def test_fixed_roster(matrix, toy, steps, seeds, test_rows):
    plan = campaign_plan(matrix, toy=toy)
    assert (plan['version'], plan['matrix'], plan['tokens'], plan['test_enabled']) == (
        2, matrix, '10M', bool(test_rows),
    )
    settings = plan['settings']
    assert settings['steps'] == steps
    assert settings['train_sequences'] == (320 if toy else 4880)
    assert settings['test_sequences'] == test_rows
    assert settings['validation_sequences'] == (32 if toy else 544)
    assert settings['evaluation_interval'] == (5 if toy else 10)
    assert settings['training_tokens'] == (2560 if toy else 131072 if matrix == SMOKE else 9994240)
    assert settings['batch_size'] == 8
    assert settings['warmup_steps'] == 3
    assert (settings['model']['n_layer'], settings['model']['n_embd']) == ((4, 64) if toy else (8, 512))
    assert plan['seeds'] == seeds
    for index, (seed, run) in enumerate(zip(seeds, plan['runs'], strict=True)):
        names = ['fixed', 'backprop']
        assert run == dict(seed=seed, path=f'seed-{seed}', order=names[::1 if index % 2 == 0 else -1],
                           paths={name: f'seed-{seed}/{name}' for name in names})
    fixed, bp = plan['cases']
    assert (fixed['name'], fixed['method'], fixed['control'], fixed['match']) == (
        'fixed', 'dust', 'backprop', 'same-model-data-updates',
    )
    assert fixed['requested_recipe'] == fixed['initial_recipe']
    assert fixed['requested_recipe']['lr'] == 0.175
    assert fixed['requested_recipe']['momentum'] == 0.95
    if not toy:
        assert fixed['direct_k'] == 256
    assert bp == dict(name='backprop', method='backprop', control=None, allocation=None, multiplex=None,
                      requested_recipe=None, initial_recipe=None, optimizer=dict(lr=0.2, momentum=0.95))


@pytest.fixture(scope='module')
def finished_controls(tmp_path_factory):
    outputs = {}
    for matrix in (SMOKE, FINAL):
        output = tmp_path_factory.mktemp(matrix)
        print(check(cli(RUNNER, 'run', '--toy', '--matrix', matrix, '--output', output)), end='')
        print(check(cli(RUNNER, 'summary', '--output', output)), end='')
        outputs[matrix] = output
    return outputs


def read(path):
    return json.loads(path.read_text())


def store(path, contents):
    path.write_text(json.dumps(contents))


def test_actual_campaign_and_completed_skips(finished_controls):
    torch.set_float32_matmul_precision('high')
    for matrix, output in finished_controls.items():
        manifest = read(output / 'manifest.json')
        summary = read(output / 'summary.json')
        assert summary['matrix'] == matrix
        assert summary['steps'] == 5
        assert summary['test_enabled'] is (matrix == FINAL)
        assert 'baselines/backprop.py' in manifest['source']['files']
        assert manifest['source']['files']['baselines/backprop.py'] == sha256(ROOT / 'baselines/backprop.py')
        tensors = manifest['loaded_data']['tensors']
        assert set(tensors) == {'train', 'validation'} | ({'test'} if matrix == FINAL else set())
        for entry in manifest['runs']:
            fixed, bp = [output / entry['paths'][name] for name in ('fixed', 'backprop')]
            a_config, b_config = [read(path / 'config.json') for path in (fixed, bp)]
            assert a_config['data'] == b_config['data']
            assert a_config['runtime'] == b_config['runtime']
            assert bp.joinpath('state.pt').exists() is False
            assert set(read(fixed / 'complete.json')) - set(read(bp / 'complete.json')) == {'state.pt'}
            a_rows, b_rows = read_records(fixed), read_records(bp)
            assert a_rows[0]['val_loss'] == b_rows[0]['val_loss']
            assert [row['step'] for row in b_rows if 'val_loss' in row] == [0, 1, 5]
            assert b_rows[-1]['forward_equivalents'] == 15
            # Independently count 4 blocks of projections and MLP, and the vocabulary projection.
            # The toy attention windows are 32, 32, 32, and 64 with the diagonal included.
            linear = 8 * 64 * (4 * (8 + 16) * 64 ** 2 + 2 * 64 * 4096)
            attention = 8 * 4 * 64 * sum(min(t, window) + 1
                                         for window in (32, 32, 32, 64) for t in range(64))
            assert b_rows[-1]['flops'] == 5 * 3 * (linear + attention)
            assert b_rows[-1]['flops_executed'] == 5 * 3 * (linear + 8 * 4 * 64 * 4 * 64 ** 2)
            assert b_rows[-1]['population'] == b_rows[-1]['draws'] == 0
            assert all('direct_forwards' not in row and 'allocation' not in row for row in b_rows)
            assert b_config['parameter_groups'] == [
                dict(lr=0.2, momentum=0.95, parameters=983304),
                dict(lr=1000.0, momentum=0.95, parameters=262144),
            ]
            for path in fixed, bp:
                result = read(path / 'result.json')
                assert ('test_at_best_val' in result) is (matrix == FINAL)
                if matrix == FINAL:
                    settings = manifest['settings']
                    model = dust.make_model(dust.GPTConfig(**settings['model']), torch.device('cpu'), entry['seed'])
                    model.load_state_dict(torch.load(path / 'best.pt', weights_only=True))
                    _, validation, testing = load_data(manifest, None)[0]
                    assert dust.evaluate(model, validation, torch.device('cpu')) == result['best_val']
                    assert dust.evaluate(model, testing, torch.device('cpu')) == result['test_at_best_val']
        for seed in summary['seeds']:
            report = seed['cases']['backprop']
            assert report['allocation_history'] == []
            assert report['metrics']['peak_memory_gib'] == 0
            assert seed['cases']['fixed']['metrics']['peak_memory_gib'] == 0
        before = file_snapshot(output)
        skipped = check(cli(RUNNER, 'run', '--toy', '--matrix', matrix, '--output', output))
        assert skipped.count('Skipping verified') == 2 * len(manifest['seeds'])
        assert file_snapshot(output) == before


def test_backprop_cli_keeps_its_1m_test_path(tmp_path):
    output = tmp_path / 'backprop'
    check(cli('baselines/backprop.py', '--toy', '--steps', 1, '--output', output))
    config = read(output / 'config.json')
    assert (config['lr'], config['momentum'], config['test_sequences']) == (0.175, 0.98, 32)
    assert 'test_at_best_val' in read(output / 'result.json')


def test_backprop_trainer_supports_explicitly_absent_test_rows(tmp_path):
    config = dust.GPTConfig(sequence_len=64, n_layer=4, n_embd=64, n_head=4, n_kv_head=4)
    from toy import toy_sequences

    result = backprop.train(config, toy_sequences(8, 0), toy_sequences(32, 1), None, tmp_path,
                            steps=1, eval_interval=1, lr=0.2, momentum=0.95)
    assert 'test_at_best_val' not in result


def run(output, matrix, seed=None):
    run_campaign(SimpleNamespace(toy=True, seeds=None, steps=None, checkpoint_interval=None,
                                matrix=matrix, output=output, seed=seed))


def test_actual_recovery_preserves_backprop_and_resumes_dust(tmp_path, monkeypatch, finished_controls, capsys):
    output = tmp_path / 'recovered'
    fixed = output / 'seed-42/fixed'
    bp = output / 'seed-42/backprop'
    original = finished_controls[FINAL] / 'seed-42'
    save, train_step = dust.save_state, backprop.train_step
    make_model = dust.make_model
    starting_weights, first_batches = {}, {}

    def capture_initial_weights(method):
        def make(*args, **kwargs):
            model = make_model(*args, **kwargs)
            starting_weights[method] = dust.snapshot(model)
            return model
        return make

    step = dust.DUST.step

    def capture_dust_step(estimator, x, y, optimizer):
        if 'dust' not in first_batches:
            first_batches['dust'] = torch.cat((x, y[:, -1:]), dim=1)
        return step(estimator, x, y, optimizer)

    def interrupted_save(path, **options):
        save(path, **options)
        if options['step'] == 1:
            raise InterruptedError('DUST interruption')

    def interrupted_backprop(model, optimizer, x, y):
        if optimizer.state:
            raise InterruptedError('backprop interruption')
        first_batches['backprop'] = torch.cat((x, y[:, -1:]), dim=1)
        return train_step(model, optimizer, x, y)

    with monkeypatch.context() as patch:
        patch.setattr(dust, 'make_model', capture_initial_weights('dust'))
        patch.setattr(dust.DUST, 'step', capture_dust_step)
        patch.setattr(dust, 'save_state', interrupted_save)
        with pytest.raises(ValueError, match='DUST interruption'):
            run(output, FINAL, 42)
    assert checkpoint(fixed)['step'] == 1
    with (fixed / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    before = file_snapshot(output)
    with pytest.raises(ValueError):
        write_summary(output)
    assert file_snapshot(output) == before

    with monkeypatch.context() as patch:
        patch.setattr(backprop, 'make_model', capture_initial_weights('backprop'))
        patch.setattr(backprop, 'train_step', interrupted_backprop)
        with pytest.raises(ValueError, match='backprop interruption'):
            run(output, FINAL, 42)
    assert 'at step 1 of 5' in capsys.readouterr().out
    torch.testing.assert_close(starting_weights['dust'], starting_weights['backprop'], rtol=0, atol=0)
    manifest = read(output / 'manifest.json')
    training = load_data(manifest, None)[0][0]
    first_order = torch.randperm(320, generator=torch.Generator().manual_seed(43))[:8]
    for batch in first_batches.values():
        torch.testing.assert_close(batch, training[first_order], rtol=0, atol=0)
    assert first_batches.keys() == {'dust', 'backprop'}
    assert untimed(fixed) == untimed(original / 'fixed')
    torch.testing.assert_close(checkpoint(fixed)['model'], checkpoint(original / 'fixed')['model'], rtol=0, atol=0)
    saved_bp = file_snapshot(bp)
    assert [row['step'] for row in read_records(bp)] == [0, 1]
    saved_a = file_snapshot(fixed)
    run(output, FINAL, 42)
    assert 'Restarting' in capsys.readouterr().out
    archive, = [path for path in bp.parent.iterdir() if path.name.endswith('.interrupted')]
    assert file_snapshot(archive) == saved_bp
    assert file_snapshot(fixed) == saved_a
    assert untimed(bp) == untimed(original / 'backprop')
    torch.testing.assert_close(torch.load(bp / 'best.pt', weights_only=True),
                               torch.load(original / 'backprop/best.pt', weights_only=True), rtol=0, atol=0)

    (bp / 'complete.json').unlink()
    before = file_snapshot(bp)
    run(output, FINAL, 42)
    after = file_snapshot(bp)
    assert set(after) - set(before) == {Path('complete.json')}
    assert {path: after[path] for path in before} == before


@pytest.mark.parametrize('problem', ['tensor', 'optimizer', 'recipe'])
def test_test_enabled_dust_resume_rejects_corrupt_state_before_rewind(tmp_path, finished_controls, problem):
    output = shutil.copytree(finished_controls[FINAL], tmp_path / 'invalid-resume')
    folder = output / 'seed-42/fixed'
    (folder / 'complete.json').unlink()
    state = checkpoint(folder)
    if problem == 'tensor':
        state['model']['transformer.wte.weight'][0, 0] = float('nan')
    elif problem == 'optimizer':
        state['optimizer']['param_groups'][0]['lr'] = 123
    else:
        state['settings']['lr'] = 123
    torch.save(state, folder / 'state.pt')
    with (folder / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    before = file_snapshot(output)
    with pytest.raises(ValueError, match={'tensor': 'non-finite', 'optimizer': 'optimizer',
                                         'recipe': 'settings'}[problem]):
        run(output, FINAL, 42)
    assert file_snapshot(output) == before


@pytest.mark.parametrize(('problem', 'match'), [
    ('source', 'Source differs'), ('receipt', 'checksums'), ('optimizer', 'parameter groups'),
    ('config', 'configuration'), ('history', 'history differs'), ('test', 'test_at_best_val'),
    ('first-minimum', 'first best validation'), ('cost', 'inconsistent flops'), ('timer', 'timing'),
    ('weights', 'tensors'), ('foreign-file', 'unrecognized'),
])
def test_invalid_artifacts_fail_without_writes(tmp_path, finished_controls, problem, match):
    output = shutil.copytree(finished_controls[SMOKE], tmp_path / 'invalid')
    folder = output / 'seed-83/backprop'
    receipt_path = folder / 'complete.json'
    receipt = read(receipt_path)

    def edit(filename, change):
        path = folder / filename
        document = read(path)
        change(document)
        store(path, document)
        receipt[filename] = sha256(path)

    def edit_row(step, **changes):
        rows = read_records(folder)
        rows[step].update(changes)
        path = folder / 'metrics.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        receipt[path.name] = sha256(path)
        edit('result.json', lambda result: result['history'][step].update(changes))

    if problem == 'source':
        path = output / 'manifest.json'
        manifest = read(path)
        manifest['source']['files']['baselines/backprop.py'] = 'stale'
        store(path, manifest)
    elif problem == 'receipt':
        receipt['best.pt'] = 'stale'
    elif problem == 'optimizer':
        edit('config.json', lambda config: config['parameter_groups'][0].update(lr=0.175))
    elif problem == 'config':
        edit('config.json', lambda config: config.update(seed=42))
    elif problem == 'history':
        edit('result.json', lambda result: result['history'].pop(2))
    elif problem == 'test':
        edit('result.json', lambda result: result.update(test_at_best_val=0.0))
    elif problem == 'first-minimum':
        edit_row(1, val_loss=0.5)
        edit_row(5, val_loss=0.5)
        edit('result.json', lambda result: result.update(best_val=0.5, best_step=5))
    elif problem == 'cost':
        edit_row(3, flops=100)
    elif problem == 'timer':
        edit('result.json', lambda result: result['timing'].update(host_p10_ms=0.0))
    elif problem == 'weights':
        torch.save({'foreign': torch.zeros(1)}, folder / 'best.pt')
        receipt['best.pt'] = sha256(folder / 'best.pt')
    store(receipt_path, receipt)
    if problem == 'foreign-file':
        receipt_path.unlink()
        (folder / 'result.json').unlink()
        (folder / 'other.pt').touch()
    before = file_snapshot(output)
    with pytest.raises(ValueError, match=match):
        (run(output, SMOKE) if problem == 'foreign-file' else write_summary(output))
    assert file_snapshot(output) == before


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    data = tmp_path_factory.mktemp('prepared-10m')
    counts = {'train_10M.pt': 4880, 'val.pt': 544, 'test.pt': 544}
    for name, count in counts.items():
        rows = torch.arange(count, dtype=torch.int16).clamp(max=4095)
        torch.save(rows[:, None].expand(count, 2049).contiguous(), data / name)
    store(data / 'manifest.json', dict(tokenizer_sha256=sha256(ROOT / 'tokenizer/tokenizer.json'),
                                      files={name: dict(sha256=sha256(data / name)) for name in counts}))
    return data


@pytest.mark.parametrize('matrix', [SMOKE, FINAL])
def test_native_data_identity_and_full_subset_permutation(tmp_path, prepared, matrix):
    output = tmp_path / 'batch'
    output.mkdir()
    seeds = [83] if matrix == SMOKE else [42, 43, 44]
    store(output / 'launch.json', dict(commit=source_commit(), seeds=seeds, matrix=matrix, tokens='1M'))
    prepare_gpu(output, prepared)
    manifest = validated_manifest(output)
    loaded = manifest['loaded_data']
    assert set(manifest['data']['files']) == {'train_10M.pt', 'val.pt', 'test.pt'}
    assert loaded['tensors']['train']['shape'] == [4880, 2049]
    assert loaded['tensors']['validation']['shape'] == [544, 2049]
    assert ('test' in loaded['tensors']) is (matrix == FINAL)
    for seed in seeds:
        order = torch.randperm(4880, generator=torch.Generator().manual_seed(seed + 1))
        assert order[:64].max() > 64
        assert loaded['orders'][str(seed)] == dict(
            shape=[4880], sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        )
    before = file_snapshot(output)
    path = prepared / 'test.pt'
    with path.open('ab') as stream:
        stream.write(b'stale')
    try:
        with pytest.raises(ValueError, match='checksum mismatch: test.pt'):
            prepare_gpu(output, prepared)
    finally:
        with path.open('r+b') as stream:
            stream.truncate(path.stat().st_size - len(b'stale'))
    assert file_snapshot(output) == before


def test_backprop_comparison_known_answers():
    manifest = campaign_plan(FINAL, toy=True)
    manifest.update(source={}, data={})
    seeds = [
        dict(seed=seed, runtime={}, cases={
            'fixed': {'metrics': dict(training_seconds=actual, best_val=3.5, draws=500)},
            'backprop': {'metrics': dict(training_seconds=base, best_val=3.0, draws=0)},
        })
        for seed, actual, base in ((42, 8, 10), (43, 10, 20), (44, 32, 40))
    ]
    paired, = summarize_campaign(manifest, seeds)['comparisons']
    assert (paired['case'], paired['control'], paired['match']) == ('fixed', 'backprop', 'same-model-data-updates')
    assert [entry['delta']['training_seconds'] for entry in paired['seeds']] == [-2, -10, -8]
    assert paired['delta']['best_val']['mean'] == 0.5
    assert paired['delta']['draws']['mean'] == 500
    assert paired['reduction_percent'] == dict(training_seconds=dict(
        n=3, mean=pytest.approx(30), sample_std=pytest.approx(300 ** 0.5),
        minimum=pytest.approx(20), maximum=50,
    ))


def test_native_launch_dry_run_and_system_python_submission(tmp_path, login_checkout):
    checkout, calls, submissions = login_checkout
    output = tmp_path / "controls space ' quoted"
    dry = check(cli('scripts/launch_ab.py', '--dry-run', '--matrix', FINAL, '--output', output))
    payload, commands = dry.split('\nsbatch ', 1)
    assert json.loads(payload) == campaign_plan(FINAL)
    setup, *jobs = map(shlex.split, ('sbatch ' + commands).splitlines())
    assert setup[-1] == 'ab-controls-10m'
    assert [job[-1] for job in jobs] == ['42', '43', '44']
    assert not output.exists()

    command = ('-E', '-S', checkout / 'scripts/launch_ab.py', '--matrix', SMOKE, '--output', output)
    missing = cli(*command)
    assert missing.returncode == 2
    assert 'Missing data/train_10M.pt' in missing.stderr
    assert not output.exists()
    assert not submissions.exists()
    (checkout / 'data/train_10M.pt').touch()
    (checkout / 'data/train_1M.pt').unlink()
    check(cli(*command))
    assert not calls.exists()
    setup, job = [command.splitlines() for command in submissions.read_text().strip().split('\n\n')]
    assert setup[-1] == 'ab-controls-10m-smoke'
    assert job[-1] == '83'
    assert '--dependency=afterok:12345' in job


def test_slurm_stages_10m_from_the_frozen_matrix(tmp_path, monkeypatch):
    repo, batch = tmp_path / 'repo', tmp_path / 'batch'
    (repo / 'data').mkdir(parents=True)
    for name in ('train_10M.pt', 'val.pt', 'test.pt', 'manifest.json'):
        (repo / 'data' / name).touch()
    scripts = batch / 'source/scripts'
    scripts.mkdir(parents=True)
    shutil.copyfile(ROOT / 'scripts/campaign_matrix.py', scripts / 'campaign_matrix.py')
    (batch / 'source/new_implementation').mkdir()
    shutil.copyfile(ROOT / 'new_implementation/native_gpu.py', batch / 'source/new_implementation/native_gpu.py')
    (batch / 'seed-83').mkdir()
    (batch / 'environment.ready').touch()
    store(batch / 'launch.json', dict(matrix=SMOKE, seeds=[83], tokens='1M', training_file='foreign.pt'))
    python = repo / '.venv/baseline-cu128/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nls -1 "${@: -1}"\n')
    python.chmod(0o755)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '1')
    monkeypatch.setenv('SLURM_JOB_ID', '10m-fixture')
    result = subprocess.run(
        ['bash', '-c', 'module() { :; }; nvidia-smi() { :; }; export -f module nvidia-smi; bash "$@"',
         'slurm', ROOT / 'scripts/ab_gpu.sbatch', repo, batch, '83'],
        capture_output=True, text=True, timeout=30,
    )
    assert check(result).splitlines() == ['manifest.json', 'test.pt', 'train_10M.pt', 'val.pt']
