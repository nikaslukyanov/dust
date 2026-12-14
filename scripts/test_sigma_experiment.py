from pathlib import Path

import pytest
import torch

from ab_experiment import write_json
from ab_results import fingerprint
from accounting import RunMeters
from dust import DUST, make_model
from gpu_diagnostics import quality_sample
from sigma_experiment import attempt, main, rotated_cases
from toy import TOY_CONFIG, toy_recipe, toy_sequences


DRAFT = Path(__file__).resolve().parents[1] / 'tasks/p1-protocol-draft.json'


def test_slurm_dry_run_only_prints_commands(tmp_path, capsys):
    output = tmp_path / 'untouched'
    assert main(['all', '--slurm', '--dry-run', '--draft', str(DRAFT), '--output', str(output),
                 '--data-dir', str(tmp_path / 'data'), '--calibration-checkpoint', str(tmp_path / 'dev.pt'),
                 '--evaluation-checkpoint', str(tmp_path / 'eval.pt')]) == 0
    stdout = capsys.readouterr().out
    assert 'sbatch --parsable' in stdout and 'sigma_experiment.py' in stdout
    assert '--draft-sha256' in stdout and ' "$scratch"' in stdout
    assert not output.exists()


def test_ironman_direct_dry_run_only_declares_hardware(tmp_path, capsys):
    import json

    ironman_draft = DRAFT.with_name('p1-protocol-ironman.json')
    stock = json.loads(DRAFT.read_text())
    ironman = json.loads(ironman_draft.read_text())
    gpu = 'NVIDIA GeForce RTX 3090'
    assert ironman == dict(stock, expected_gpu=gpu)
    output = tmp_path / 'untouched'
    args = ['all', '--dry-run', '--draft', str(ironman_draft), '--output', str(output),
            '--data-dir', str(tmp_path / 'data'), '--calibration-checkpoint', str(tmp_path / 'dev.pt'),
            '--evaluation-checkpoint', str(tmp_path / 'eval.pt')]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan['mode'], plan['expected_gpu']) == ('cuda', gpu)
    assert main([*args, '--slurm']) == 1
    assert 'L40S' in capsys.readouterr().err
    assert not output.exists()


def test_rotation_is_within_each_seed():
    cases = {'stock': {}, 'fixed': {}, 'adaptive': {}}
    order = rotated_cases(cases, [40, 41, 42], 1)
    assert [row['seed'] for row in order] == [40] * 3 + [41] * 3 + [42] * 3
    assert [row['case'] for row in order] == [
        'fixed', 'adaptive', 'stock', 'adaptive', 'stock', 'fixed', 'stock', 'fixed', 'adaptive',
    ]


def test_interrupted_group_retries_together_and_rejects_corrupt_completion(tmp_path):
    point = dict(checkpoint='init', cases=['stock', 'fixed', 'adaptive'])
    members = tuple(f'{label}.json' for label in point['cases'])
    with pytest.raises(KeyboardInterrupt):
        with attempt(tmp_path, point, members) as (path, fresh):
            assert fresh
            write_json(path / members[0], {'host_ms': 10})
            write_json(path / 'progress.json', [{'case': 'stock'}])
            raise KeyboardInterrupt

    with attempt(tmp_path, point, members) as (path, fresh):
        assert fresh and path.name == 'attempt-0001'
        for name in members:
            write_json(path / name, {'host_ms': 11})
    assert (tmp_path / 'attempt-0000' / 'failed.json').is_file()
    with attempt(tmp_path, point, members) as (path, fresh):
        assert not fresh and path.name == 'attempt-0001'
    write_json(path / members[1], {'host_ms': 12})
    with pytest.raises(ValueError, match='receipt'):
        with attempt(tmp_path, point, members):
            pytest.fail('Accepted corrupt completion')


def test_timing_sample_binds_actual_restored_history():
    treatment = dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1, minimum_valid_observations=1)
    model = make_model(TOY_CONFIG, torch.device('cpu'), 42)
    estimator = DUST(model, toy_recipe(), sigma=treatment)
    initial = estimator.sigma_state_dict()
    rows = toy_sequences(1, 0)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    estimator.estimate(x, y)
    estimator.commit_sigma()
    sealed = estimator.sigma_state_dict()
    meters = RunMeters(warmup=0)
    with pytest.raises(ValueError, match='sealed hash'):
        quality_sample(estimator, x, y, 1, meters, history_state=initial, history_sha256=fingerprint(sealed))
    assert meters.step_host_ms == []
    for seed in (1, 2):
        quality_sample(estimator, x, y, seed, meters, history_state=sealed, history_sha256=fingerprint(sealed))
        assert estimator.sigma_state_dict() == sealed
        assert estimator.pending_sigma_record is None


@pytest.mark.parametrize(('section', 'field', 'value'), [
    ('frozen_gate', 'confidence', 0.90),
    (None, 'training_token_budget', '10M'),
    (None, 'training_seeds', [41, 43, 44]),
    (None, 'expected_gpu', None),
    (None, 'expected_gpu', 'unrecognized GPU'),
    ('development_rule_grid', 'initial_ema', 0.4),
    ('development_rule_grid', 'tie_priority', [0, 1, 2]),
])
def test_unimplemented_draft_choices_fail_before_creating_output(tmp_path, section, field, value):
    from compare_quality import read_json

    draft, _ = read_json(DRAFT)
    (draft[section] if section else draft)[field] = value
    path = tmp_path / 'draft.json'
    write_json(path, draft)
    output = tmp_path / 'absent'
    assert main(['all', '--toy', '--dry-run', '--draft', str(path), '--output', str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize('with_progress', [False, True])
def test_discarded_attempt_does_not_replace_protocol_digest(tmp_path, monkeypatch, with_progress):
    from sigma_experiment import verified_frozen_summary
    from verify_data import sha256

    monkeypatch.setattr('sigma_experiment.compare_quality', lambda protocol, runs: dict(decision='inconclusive'))
    write_json(tmp_path / 'experiment.json', {})
    write_json(tmp_path / 'selection.json', dict(cases={}, artifacts=[], development_histories=[]))
    protocol = dict(cases={}, checkpoints={}, common=dict(mode='cpu-toy'), stock_reproduction=[],
                    selection_sha256=sha256(tmp_path / 'selection.json'),
                    experiment_sha256=sha256(tmp_path / 'experiment.json'))
    write_json(tmp_path / 'protocol.json', protocol)
    digest = sha256(tmp_path / 'protocol.json')
    write_json(tmp_path / 'protocol-lock.json', dict(protocol_sha256=digest))
    write_json(tmp_path / 'roster.json', [])
    with pytest.raises(KeyboardInterrupt):
        with attempt(tmp_path / 'cases', {}, ()) as (path, _):
            if with_progress:
                write_json(path / 'progress.json', [dict(case='stock')])
            raise KeyboardInterrupt
    summary = verified_frozen_summary(tmp_path)
    assert summary['protocol_sha256'] == digest
    assert bool(summary['discarded_attempts'][0]['completed_work']) == with_progress


def test_frozen_startup_runtime_rejects_numeric_aliases(tmp_path, monkeypatch):
    from sigma_experiment import verified_frozen_summary
    from verify_data import sha256

    runtime = dict(gpu='NVIDIA GeForce RTX 3090', device='cuda:0', gpus=1, bf16_supported=True,
                   torch='2.10.0+cu128', cuda='12.8')
    common = dict(mode='cuda', expected_gpu=runtime['gpu'], runtime=runtime)
    write_json(tmp_path / 'experiment.json', dict(common, runtime=dict(runtime, gpus=True)))
    write_json(tmp_path / 'selection.json', dict(cases={}, artifacts=[], development_histories=[]))
    protocol = dict(cases={}, checkpoints={}, common=common, stock_reproduction=[],
                    selection_sha256=sha256(tmp_path / 'selection.json'),
                    experiment_sha256=sha256(tmp_path / 'experiment.json'))
    write_json(tmp_path / 'protocol.json', protocol)
    write_json(tmp_path / 'protocol-lock.json', dict(protocol_sha256=sha256(tmp_path / 'protocol.json')))
    write_json(tmp_path / 'roster.json', [])
    monkeypatch.setattr('sigma_experiment.compare_quality', lambda *_: dict(decision='pass'))
    with pytest.raises(ValueError, match='runtime differs from calibration'):
        verified_frozen_summary(tmp_path)


@pytest.mark.parametrize('missing', ['start.json', 'fixed/result.json', 'complete.json'])
def test_bound_development_attempt_requires_all_members(tmp_path, missing):
    from sigma_experiment import verify_attempt
    from verify_data import sha256

    with attempt(tmp_path / 'development', {}, ('fixed/result.json',)) as (path, _):
        (path / 'fixed').mkdir()
        write_json(path / 'fixed/result.json', {'status': 'complete'})
    entry = dict(path=str(path.relative_to(tmp_path)), sha256=sha256(path / 'complete.json'))
    verify_attempt(tmp_path, entry)
    (path / missing).unlink()
    with pytest.raises(FileNotFoundError):
        verify_attempt(tmp_path, entry)
