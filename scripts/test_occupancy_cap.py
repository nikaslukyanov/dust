import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'new_implementation')]
import hillclimb_campaign as campaign
import occupancy_experiment as runner
from completion_clock import OccupancyClock
from occupancy_checkpoint import OccupancyArtifacts
from occupancy_ledger import AttemptLedger


@pytest.fixture
def deadline_case(tmp_path, monkeypatch):
    now = [100.0]
    protocol = campaign.make_protocol(runner.toy_configuration(), rows=16)
    config = campaign.case_configurations(protocol, dict(batch_size=4, local_credit='exact'))['C']
    output = tmp_path / 'case'
    frozen = campaign.bind_case(output, config)
    settings = dict(event='timeout', checkpoints=[(0, 1, 8.0)], pending=False, exited=None, reaped=-9, now=now)

    class KnownClockLedger(AttemptLedger):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, monotonic=lambda: now[0], **kwargs)

    class DeadlineProcess:
        pid = 99999999

        def __init__(self, command, *, env, **kwargs):
            self.command, self.killed = command, False
            spec = json.loads(env['DUST_OCCUPANCY_SPEC'])
            output.mkdir()
            torch.save({'weight': torch.tensor([1.])}, output / 'state.pt')
            clock = OccupancyClock(cap_seconds=60, configuration_sha256=spec['configuration_sha256'],
                scope='cpu-wall', process_start=spec['start'], prior_occupancy_seconds=spec['prior'],
                monotonic=lambda: now[0])
            metrics = []
            for step, seconds, loss in settings['checkpoints']:
                now[0] = spec['start'] + seconds
                metrics.append(dict(step=step, val_loss=loss, draws=step * 100))
                (output / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in metrics))
                OccupancyArtifacts(output, clock).publish(step, loss, {'weight': torch.tensor([step])},
                    output / 'state.pt', output / 'metrics.jsonl')
            if settings['pending']:
                folder = output / 'completed' / '.pending-incomplete'
                folder.mkdir()
                (folder / 'weights.pt').write_bytes(b'partial')

        def wait(self, timeout=None):
            if timeout is not None:
                now[0] += timeout + 1
                if settings['event'] == 'interrupt':
                    raise KeyboardInterrupt
                raise subprocess.TimeoutExpired(self.command, timeout)
            self.killed = True
            return settings['exited'] if settings['exited'] is not None else settings['reaped']

        def poll(self):
            return -9 if self.killed else settings['exited']

    monkeypatch.setattr(runner, 'identity', lambda configuration: frozen)
    monkeypatch.setattr(runner, 'AttemptLedger', KnownClockLedger)
    monkeypatch.setattr(runner.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(runner.subprocess, 'Popen', DeadlineProcess)
    monkeypatch.setattr(runner.os, 'killpg', lambda *args: None)
    return config, output, tmp_path / 'attempts.jsonl', settings, KnownClockLedger


def test_expected_cap_scores_earlier_receipt_and_retry_is_immutable(deadline_case):
    config, output, path, settings, ledger_type = deadline_case
    result = runner.supervise(config, output, path, preparation_start=100)
    assert result['status'] == 'capped'
    assert result['charged_seconds'] == 61
    with ledger_type(path, scope='cpu-wall') as ledger:
        assert list(ledger.attempts.values())[-1]['returncode'] == -9
        verified = campaign.verify_case(config, output, ledger, 'development')
    assert verified['status'] == 'capped'
    assert verified['selected']['step'] == 0
    assert verified['selected']['completed_seconds'] == 1
    assert verified['truncated'] is True
    summary = campaign.paired_summary([dict(arm=arm, seed=1201, **verified) for arm in 'PBEC'],
                                      [1201], ['P', 'B', 'E'])
    assert summary['metric'] == 0
    derived = json.loads((output / 'result.json').read_text())
    assert derived['selected'] == verified['selected']
    assert derived['telemetry_scope'] == 'completed-checkpoint-prefix-only'
    before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    ledger_before = path.read_bytes()
    retry = runner.supervise(config, output, path, preparation_start=100)
    assert retry['status'] == 'capped' and retry['skipped']
    assert before == {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    assert ledger_before == path.read_bytes()


def test_cap_excludes_late_receipt_and_incomplete_publication(deadline_case):
    config, output, path, settings, ledger_type = deadline_case
    settings.update(checkpoints=[(0, 1, 8.0), (2, 61, 1.0)], pending=True)
    assert runner.supervise(config, output, path, preparation_start=100)['status'] == 'capped'
    with ledger_type(path, scope='cpu-wall') as ledger:
        verified = campaign.verify_case(config, output, ledger, 'development')
    assert verified['selected']['step'] == 0
    assert verified['eligible_count'] == 1
    assert verified['completed_rows'] == [0, 8]


@pytest.mark.parametrize('event,checkpoints,budget,exited,status', [
    ('interrupt', [(0, 1, 8.)], {}, None, 'interrupted'),
    ('timeout', [(0, 1, 8.)], dict(total_seconds=40, reserved_seconds=10), None, 'interrupted'),
    ('timeout', [(0, 61, 8.)], {}, None, 'failed'),
    ('timeout', [], {}, None, 'failed'),
    ('timeout', [(0, 1, 8.)], {}, -9, 'failed'),
])
def test_other_terminations_do_not_score(deadline_case, event, checkpoints, budget, exited, status):
    config, output, path, settings, ledger_type = deadline_case
    settings.update(event=event, checkpoints=checkpoints, exited=exited)
    result = runner.supervise(config, output, path, preparation_start=100, **budget)
    assert result['status'] == status
    assert not (output / 'case-completed.json').exists()
    with ledger_type(path, scope='cpu-wall', **budget) as ledger:
        verified = campaign.verify_case(config, output, ledger, 'development')
    assert campaign.paired_summary([dict(arm=arm, seed=1201, **verified) for arm in 'PBEC'],
                                  [1201], ['P', 'B', 'E'])['metric'] is None


def test_capped_artifacts_cannot_be_changed_or_restarted(deadline_case):
    config, output, path, settings, ledger_type = deadline_case
    runner.supervise(config, output, path, preparation_start=100)
    result_file = output / 'result.json'
    result = json.loads(result_file.read_text())
    result['selected']['validation_loss'] = 0
    result_file.write_text(json.dumps(result))
    with ledger_type(path, scope='cpu-wall') as ledger:
        with pytest.raises(ValueError, match='Capped result differs'):
            campaign.verify_case(config, output, ledger, 'development')
    with pytest.raises(ValueError, match='Capped result differs'):
        runner.supervise(config, output, path)
    (output / 'case-completed.json').unlink()
    with pytest.raises(ValueError, match='automatic restart'):
        runner.supervise(config, output, path)


def test_corrupt_completed_publication_fails_cap(deadline_case, monkeypatch):
    config, output, path, settings, ledger_type = deadline_case
    original = runner.completed_records
    calls = [0]
    def corrupt_after_child(*args):
        calls[0] += 1
        if calls[0] == 2:
            (output / 'completed' / '00000000' / 'weights.pt').write_bytes(b'corrupt')
        return original(*args)
    monkeypatch.setattr(runner, 'completed_records', corrupt_after_child)
    with pytest.raises(ValueError, match='corrupt completed checkpoint'):
        runner.supervise(config, output, path)
    with ledger_type(path, scope='cpu-wall') as ledger:
        assert list(ledger.attempts.values())[-1]['status'] == 'failed'
    assert not (output / 'case-completed.json').exists()


def test_real_cpu_training_cap_has_valid_checkpoint_and_successful_cli(tmp_path):
    config = runner.toy_configuration(steps=1000, cap_seconds=5)
    config['eval_interval'] = 50
    config['options'] = dict(local_credit='gamma', first_eval_step=1)
    output, path = tmp_path / 'case', tmp_path / 'attempts.jsonl'
    campaign.bind_case(output, config)
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps(config))
    command = [sys.executable, '-B', str(ROOT / 'scripts/occupancy_experiment.py'), 'run',
               '--config', str(config_file), '--output', str(output), '--ledger', str(path)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert process.returncode == 0, process.stdout + process.stderr
    outcome = json.loads(process.stdout)
    assert outcome['status'] == 'capped'
    assert outcome['charged_seconds'] >= 5
    with AttemptLedger(path, scope='cpu-wall') as ledger:
        assert list(ledger.attempts.values())[-1]['returncode'] == -9
        verified = campaign.verify_case(config, output, ledger, 'development')
    assert verified['status'] == 'capped'
    assert verified['selected']['completed_seconds'] <= 5
    weights = output / 'completed' / f"{verified['selected']['step']:08d}" / 'weights.pt'
    assert torch.load(weights, weights_only=True)


@pytest.mark.parametrize('status,selected,finite', [
    ('capped', dict(validation_loss=8.), True),
    ('completed', dict(validation_loss=8.), True),
    ('interrupted', dict(validation_loss=8.), False),
    ('failed', dict(validation_loss=8.), False),
    ('no-eligible-checkpoint', None, False),
    ('capped', None, False),
])
def test_paired_score_requires_every_valid_outcome(status, selected, finite):
    cases = [dict(arm=arm, seed=seed, status='completed', selected=dict(validation_loss=9.))
             for arm in 'PBEC' for seed in [1201, 1202]]
    cases[-1].update(status=status, selected=selected)
    summary = campaign.paired_summary(cases, [1201, 1202], ['P', 'B', 'E'])
    assert (summary['metric'] is not None) == finite


def test_child_failure_during_timeout_cleanup_is_not_capped(deadline_case):
    config, output, path, settings, ledger_type = deadline_case
    settings['reaped'] = 1
    assert runner.supervise(config, output, path)['status'] == 'failed'
    with ledger_type(path, scope='cpu-wall') as ledger:
        assert list(ledger.attempts.values())[-1]['returncode'] == 1
    assert not (output / 'case-completed.json').exists()


def test_explicit_infrastructure_resume_can_finish_at_remaining_case_cap(deadline_case):
    config, output, path, settings, ledger_type = deadline_case
    key = runner.json_hash(runner.identity(config))
    with ledger_type(path, scope='cpu-wall') as ledger:
        attempt = ledger.start(str(output.resolve()), key, 'development', 60)
        settings['now'][0] = 110.
        ledger.finish(attempt['attempt_id'], 'interrupted', -9)
    evidence = output.parent / f'{output.name}.infrastructure-resume.json'
    evidence.write_text(json.dumps(dict(prior_attempt_id=attempt['attempt_id'], reason='operator verified release')))
    result = runner.supervise(config, output, path, preparation_start=110)
    assert result['status'] == 'capped'
    assert result['charged_seconds'] == 51
    with ledger_type(path, scope='cpu-wall') as ledger:
        verified = campaign.verify_case(config, output, ledger, 'development')
    assert verified['selected']['completed_seconds'] == 11
    assert verified['occupied_attempt_seconds'] == 61
    assert verified['status'] == 'capped'


@pytest.mark.parametrize('status,success', [('completed', True), ('capped', True),
    ('interrupted', False), ('failed', False), ('budget-exhausted', False)])
def test_campaign_run_cli_exit_agrees_with_case_outcome(tmp_path, monkeypatch, capsys, status, success):
    protocol = campaign.make_protocol(runner.toy_configuration(), rows=16)
    candidate = tmp_path / 'candidate.json'
    candidate.write_text(json.dumps(dict(batch_size=4, local_credit='exact')))
    monkeypatch.setattr(campaign, 'read_protocol', lambda *args, **kwargs: protocol)
    monkeypatch.setattr(campaign, 'execute_case', lambda *args, **kwargs: dict(status=status))
    monkeypatch.setattr(sys, 'argv', ['hillclimb_campaign.py', 'run', '--case', 'C:1201',
        '--protocol', str(tmp_path / 'protocol.json'), '--candidate', str(candidate),
        '--protocol-sha256', runner.json_hash(protocol)])
    if success:
        campaign.main()
    else:
        with pytest.raises(SystemExit) as error:
            campaign.main()
        assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)['status'] == status
