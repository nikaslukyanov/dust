import json
import shlex
import shutil
import signal

import pytest
import torch

from ab_experiment import load_data, read_json, result_hashes
from ab_results import read_records, summarize_campaign
from campaign_matrix import campaign_plan
import dust
from test_b_pilot import ROOT, RUNNER, check, cli, file_snapshot
from test_b_pilot_recovery import checkpoint, untimed

MATRIX = 'b-selected'
FIXED = 'b128-tilted-lr0.25-m0.90'
TOY_FIXED = 'toy-low-tilted-lr0.25-m0.90'
ADAPTIVE = 'variance-update-i4-lr0.25-m0.90'
STOP_AFTER_SAVE = """
import os, runpy, signal, sys
import dust

name, runner, *args = sys.argv[1:]
save = dust.save_state
def stop_after_save(path, **options):
    save(path, **options)
    if path.parent.name == name and options['step'] == 4:
        os.kill(os.getpid(), signal.SIGTERM)

dust.save_state = stop_after_save
sys.argv = [runner, *args]
sys.path.insert(0, os.path.dirname(runner))
runpy.run_path(runner, run_name='__main__')
"""


@pytest.mark.parametrize('toy', [False, True])
def test_sealed_roster(toy):
    plan = campaign_plan(MATRIX, toy=toy)
    assert (plan['version'], plan['matrix'], plan['tokens'], plan['test_enabled']) == (2, MATRIX, '1M', True)
    assert plan['seeds'] == [42, 43, 44]
    settings = plan['settings']
    assert settings['steps'] == (5 if toy else 61)
    assert settings['train_sequences'] == (320 if toy else 488)
    assert settings['training_tokens'] == (2560 if toy else 999424)
    assert settings['batch_size'] == 8
    assert settings['validation_sequences'] == settings['test_sequences'] == (32 if toy else 544)
    assert settings['evaluation_interval'] == (5 if toy else 2)
    assert settings['checkpoint_interval'] == (1 if toy else 10)
    assert settings['warmup_steps'] == 3
    assert (settings['model']['n_layer'], settings['model']['n_embd']) == ((4, 64) if toy else (8, 512))
    fixed, adaptive = plan['cases']
    assert (fixed['name'], adaptive['name']) == (TOY_FIXED if toy else FIXED, ADAPTIVE)
    assert fixed['allocation'] is fixed['control'] is None
    assert (adaptive['control'], adaptive['match']) == (fixed['name'], 'identical-start')
    assert adaptive['allocation'] == dict(policy='variance', objective='update', interval=4,
                                          budget='draws', minimum=4, ema=0.7, rate=0.5)
    for case in plan['cases']:
        assert case['method'] == 'dust'
        assert case['multiplex'] is None
        assert (case['direct_k'], case['total_draws']) == ((68, 172) if toy else (128, 1488))
        assert case['requested_recipe'] == case['initial_recipe'] == fixed['initial_recipe']
    recipe = fixed['initial_recipe']
    assert (recipe['lr'], recipe['momentum']) == (0.25, 0.90)
    assert recipe['writers'] == recipe['hidden'] == ([12, 4, 4, 4] if toy else [12, 8, 4, 4, 4, 4, 4, 4])
    assert recipe['hubs'] == [4] * settings['model']['n_layer']
    assert recipe['embedding'] == (4 if toy else 8)
    names = [fixed['name'], adaptive['name']]
    assert [entry['order'] for entry in plan['runs']] == [names, names[::-1], names]
    assert plan['selection_evidence'] == dict(
        pilot_commit='d67a1a2211524c459c9eced14ca971986ae688b1',
        manifest_sha256='bd756ca8a78c5f57d2fb3c50216d33abc83ae80cbd7b24d286814bb8ec6a21b9',
        summary_sha256='75c7344c27d34f5320b6e53f208ec111c5aa1389be28cc80f06159dac2a9d144',
        selection_sha256='ea34ee57fa647f7263971bd4e3f60b7eea51adb9ac703f8f65e343e7f9bf3f7a',
        audit_sha256='d1e7f61ed1d26e4ad454f1ddafe1f803833e9a1836993156e3b2d0c19cd16e61',
        selected=dict(fixed=FIXED, adaptive=ADAPTIVE),
    )


def run_args(output):
    return 'run', '--toy', '--matrix', MATRIX, '--output', output


@pytest.fixture(scope='module')
def finished(tmp_path_factory):
    output = tmp_path_factory.mktemp(MATRIX)
    check(cli(RUNNER, *run_args(output)))
    check(cli(RUNNER, 'summary', '--output', output))
    return output


def test_actual_toy_pair_and_selected_test(finished):
    torch.set_float32_matmul_precision('high')
    manifest = read_json(finished / 'manifest.json')
    summary = read_json(finished / 'summary.json')
    training, validation, testing = load_data(manifest, None)[0]
    assert manifest['loaded_data']['tensors']['test']['sha256'] == dust.data_hash(testing)
    cpu = torch.device('cpu')
    for entry in manifest['runs']:
        seed = entry['seed']
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(seed + 1))
        data_sha256 = dust.data_hash(training[order], validation)
        assert manifest['loaded_data']['training_validation_sha256'][str(seed)] == data_sha256
        fixed, adaptive = [finished / entry['paths'][name] for name in (TOY_FIXED, ADAPTIVE)]
        fixed_rows, adaptive_rows = map(read_records, (fixed, adaptive))
        assert untimed(fixed)[:4] == untimed(adaptive)[:4]
        assert fixed_rows[4]['train_loss'] == adaptive_rows[4]['train_loss']
        assert 'allocation_noise' in adaptive_rows[4]
        assert 'allocation' in adaptive_rows[5]
        assert fixed_rows[-1]['draws'] == adaptive_rows[-1]['draws'] == 860
        model = dust.make_model(dust.GPTConfig(**manifest['settings']['model']), cpu, seed)
        for folder in (fixed, adaptive):
            rows = read_records(folder)
            result = read_json(folder / 'result.json')
            assert read_json(folder / 'complete.json') == result_hashes(folder)
            assert read_json(folder / 'config.json')['data']['training_validation_sha256'] == data_sha256
            assert checkpoint(folder)['extra']['fingerprint']['data_sha256'] == data_sha256
            best = min((row for row in rows if 'val_loss' in row), key=lambda row: row['val_loss'])
            assert (result['best_step'], result['best_val']) == (best['step'], best['val_loss'])
            assert all('test_at_best_val' not in row for row in rows)
            model.load_state_dict(torch.load(folder / 'best.pt', weights_only=True))
            assert dust.evaluate(model, validation, cpu) == result['best_val']
            assert dust.evaluate(model, testing, cpu) == result['test_at_best_val']
    comparison, = summary['comparisons']
    assert comparison['delta']['draws']['mean'] == 0
    assert [pair['seed'] for pair in comparison['seeds']] == [42, 43, 44]
    before = file_snapshot(finished)
    assert check(cli(RUNNER, *run_args(finished))).count('Skipping verified') == 6
    assert file_snapshot(finished) == before


def test_summary_pairs_by_seed():
    manifest = dict(campaign_plan(MATRIX, toy=True), source={}, data={})
    seeds = [
        dict(seed=seed, runtime={}, cases={
            TOY_FIXED: {'metrics': dict(best_val=6.0, test_at_best_val=5.0, training_seconds=fixed, draws=860)},
            ADAPTIVE: {'metrics': dict(best_val=5.0, test_at_best_val=test, training_seconds=adaptive, draws=860)},
        })
        for seed, fixed, adaptive, test in ((42, 10, 9, 4.0), (43, 80, 40, 6.0), (44, 40, 28, 4.5))
    ]
    comparison, = summarize_campaign(manifest, seeds)['comparisons']
    assert (comparison['case'], comparison['control'], comparison['match']) == (ADAPTIVE, TOY_FIXED, 'identical-start')
    assert [row['delta']['test_at_best_val'] for row in comparison['seeds']] == [-1, 1, -0.5]
    assert comparison['delta']['best_val']['mean'] == -1
    assert comparison['delta']['test_at_best_val']['mean'] == pytest.approx(-1 / 6)
    assert comparison['reduction_percent']['training_seconds']['mean'] == pytest.approx(30)


def test_resume_after_allocation_decision(tmp_path, finished):
    output = tmp_path / 'recovered'
    args = (*run_args(output), '--seed', 42)
    interrupted = cli('-c', STOP_AFTER_SAVE, ADAPTIVE, RUNNER, *args)
    assert interrupted.returncode == -signal.SIGTERM, interrupted.stderr
    fixed, adaptive = [output / 'seed-42' / name for name in (TOY_FIXED, ADAPTIVE)]
    assert checkpoint(adaptive)['step'] == 4
    assert 'allocation_noise' in read_records(adaptive)[-1]
    assert not (adaptive / 'complete.json').exists()
    with (adaptive / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    before = file_snapshot(fixed)
    resumed = check(cli(RUNNER, *args))
    assert f'Skipping verified {fixed}' in resumed
    assert f'Resuming {adaptive} at step 4 of 5' in resumed
    assert file_snapshot(fixed) == before
    reference = finished / 'seed-42' / ADAPTIVE
    assert untimed(adaptive) == untimed(reference)
    assert read_json(adaptive / 'result.json')['test_at_best_val'] == read_json(reference / 'result.json')['test_at_best_val']
    actual, expected = map(checkpoint, (adaptive, reference))
    for key in ('model', 'optimizer', 'allocator_state', 'settings', 'generator'):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize(('problem', 'message'), [
    ('provenance', 'Manifest case matrix or training configuration differs'),
    ('configuration', 'checkpoint configuration or data differs'),
    ('test-data', 'checkpoint configuration or data differs'),
    ('timing', 'timing disagrees'),
    ('weights', 'best weights disagree'),
])
def test_resealed_artifacts_fail_without_writes(tmp_path, finished, problem, message):
    output = shutil.copytree(finished, tmp_path / 'altered')
    folder = output / 'seed-42' / TOY_FIXED
    if problem == 'provenance':
        path = output / 'manifest.json'
        manifest = read_json(path)
        manifest['selection_evidence']['audit_sha256'] = '0' * 64
        path.write_text(json.dumps(manifest))
    elif problem in ('configuration', 'test-data'):
        state = checkpoint(folder)
        fingerprint = state['extra']['fingerprint']
        if problem == 'configuration':
            fingerprint['recipe']['momentum'] = 0.95
        else:
            fingerprint['test_sha256'] = '0' * 64
        torch.save(state, folder / 'state.pt')
    elif problem == 'timing':
        path = folder / 'result.json'
        result = read_json(path)
        result['timing']['host_median_ms'] += 1
        path.write_text(json.dumps(result))
    elif problem == 'weights':
        path = folder / 'best.pt'
        weights = torch.load(path, weights_only=True)
        weights['transformer.wte.weight'][0, 0] += 1
        torch.save(weights, path)
    (folder / 'complete.json').write_text(json.dumps(result_hashes(folder)))
    before = file_snapshot(output)
    failure = cli(RUNNER, 'summary', '--output', output)
    assert failure.returncode == 2, failure.stdout
    assert message in failure.stderr
    assert file_snapshot(output) == before


@pytest.mark.parametrize(('field', 'replacement', 'message'), [
    ('data_sha256', '0' * 64, 'checkpoint configuration or data differs'),
    ('lr', 0.125, 'checkpoint has invalid settings for the next step'),
    ('allocator_state', None, 'invalid allocation state'),
    ('model', {}, 'invalid checkpoint model tensors'),
    ('final-model', 1, 'Completed model weights disagree with the final best weights'),
    ('optimizer', {}, 'invalid checkpoint optimizer parameter groups'),
    ('generator', torch.zeros(1, dtype=torch.uint8), 'checkpoint perturbation RNG state'),
    ('torch_rng', torch.zeros(1, dtype=torch.uint8), 'checkpoint CPU RNG state'),
    ('cuda_rng', [torch.zeros(1, dtype=torch.uint8)], 'checkpoint CUDA RNG state'),
    ('history', {'step': 6}, 'Completed result history disagrees with its checkpoint'),
])
def test_resealed_checkpoint_fails_summary_and_skip(tmp_path, finished, field, replacement, message):
    output = shutil.copytree(finished, tmp_path / 'altered')
    folder = output / 'seed-42' / ADAPTIVE
    state = checkpoint(folder)
    if field == 'data_sha256':
        state['extra']['fingerprint'][field] = replacement
    elif field == 'lr':
        state['settings'][field] = replacement
    elif field == 'history':
        state['extra'][field].append(replacement)
    elif field == 'final-model':
        assert state['extra']['best_step'] == state['step']
        state['model']['transformer.wte.weight'][0, 0] += replacement
    else:
        state[field] = replacement
    torch.save(state, folder / 'state.pt')
    (folder / 'complete.json').write_text(json.dumps(result_hashes(folder)))

    before = file_snapshot(output)
    summary = cli(RUNNER, 'summary', '--output', output)
    skip = cli(RUNNER, *run_args(output), '--seed', 42)
    assert (summary.returncode, skip.returncode) == (2, 2), (summary.stdout, skip.stdout)
    assert message in summary.stderr and message in skip.stderr, (summary.stderr, skip.stderr)
    assert file_snapshot(output) == before


def test_native_dry_run_and_data_filename(tmp_path):
    output = tmp_path / "selected space ' quote"
    dry = check(cli('scripts/launch_ab.py', '--dry-run', '--matrix', MATRIX, '--output', output))
    payload, commands = dry.split('\nsbatch ', 1)
    assert json.loads(payload) == campaign_plan(MATRIX)
    setup, *jobs = map(shlex.split, ('sbatch ' + commands).splitlines())
    assert setup[-4:] == [str(output / 'source/scripts/setup_baseline_gpu.sbatch'), str(ROOT), str(output),
                          'ab-b-selected']
    assert [job[-1] for job in jobs] == ['42', '43', '44']
    assert all('--dependency=afterok:DRYRUN' in job for job in jobs)
    assert not output.exists()
    launch = tmp_path / 'launch.json'
    launch.write_text(json.dumps(dict(matrix=MATRIX, seeds=[42, 43, 44])))
    assert check(cli('-E', '-S', 'scripts/campaign_matrix.py', launch)).strip() == 'train_1M.pt'
