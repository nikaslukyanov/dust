import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'new_implementation')]
import hillclimb_campaign as campaign
import occupancy_experiment as experiment


def test_fixed_rows_and_common_evaluation_positions():
    protocol = campaign.make_protocol(experiment.toy_configuration(), rows=24)
    cases = campaign.case_configurations(protocol, {'batch_size': 4, 'local_credit': 'exact'})
    assert {arm: (c['steps'], c['batch_size']) for arm, c in cases.items()} == {
        'P': (3, 8), 'B': (6, 4), 'E': (3, 8), 'C': (6, 4)}
    for config in cases.values():
        assert campaign.evaluation_rows(config) == [0, 8, 16, 24]
        assert config['options']['suffix'] is True
    assert cases['C']['options']['local_credit'] == 'exact'
    assert protocol['seeds'] == [1201, 1202]


def test_paired_summary_uses_seeds_then_student_t():
    rows = [dict(arm=a, seed=s, status='completed', selected=dict(validation_loss=v))
            for s, losses in [(1201, [8, 9, 6, 7]), (1202, [9, 6, 7, 6])]
            for a, v in zip('PBEC', losses)]
    result = campaign.paired_summary(rows, [1201, 1202], ['P', 'B', 'E'])
    assert result['metric'] == 0
    assert result['comparisons']['P']['differences'] == [-1, -3]
    assert result['comparisons']['P']['mean'] == -2
    assert result['comparisons']['P']['sample_sd'] == pytest.approx(2 ** .5)
    assert result['comparisons']['P']['ci95'] == pytest.approx([-14.706, 10.706])
    rows[-1]['status'] = 'failed'
    result = campaign.paired_summary(rows, [1201, 1202], ['P', 'B', 'E'])
    assert result['metric'] is None
    assert result['comparisons']['P']['n'] == 1


@pytest.mark.parametrize('candidate', [dict(batch_size=2, local_credit='exact'),
    dict(batch_size=True, local_credit='gamma'), dict(batch_size=4, local_credit='uniform'),
    dict(batch_size=4, local_credit='exact', lr=.2)])
def test_candidate_scope_rejects_other_edits(candidate):
    with pytest.raises(ValueError, match='candidate'):
        campaign.validate_candidate(candidate)


def test_sealed_protocol_and_source_guard(tmp_path):
    protocol = campaign.make_protocol(experiment.toy_configuration(), rows=16)
    path = tmp_path / 'protocol.json'
    campaign.write_seal(path, protocol)
    assert campaign.read_protocol(path) == protocol
    changed = json.loads(path.read_text())
    changed['protocol']['seeds'] = [1, 2]
    path.chmod(0o644)
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='seal'):
        campaign.read_protocol(path)


def test_archive_identity_never_inherits_enclosing_git(tmp_path, monkeypatch):
    archive = tmp_path / 'source'
    archive.mkdir()
    monkeypatch.setattr(experiment, 'ROOT', archive)
    with pytest.raises(ValueError, match='pinned git worktree'):
        experiment.identity(experiment.toy_configuration())


def test_actual_exact_training_matches_token_cadence(tmp_path):
    import dust
    from toy import TOY_CONFIG, toy_recipe, toy_sequences
    dust.train(TOY_CONFIG, toy_recipe(), toy_sequences(16, 0), toy_sequences(8, 1), None,
               tmp_path, steps=4, eval_interval=4, first_eval_step=2, batch_size=4,
               local_credit='exact', echo=lambda *args: None)
    metrics = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] * 4 for row in metrics if 'val_loss' in row] == [0, 8, 16]
    assert json.loads((tmp_path / 'result.json').read_text())['local_credit'] == 'exact'


def test_source_edits_and_recomputed_seal_rejected(tmp_path, monkeypatch):
    protocol = campaign.make_protocol(experiment.toy_configuration(), rows=16)
    path = tmp_path / 'protocol.json'
    campaign.write_seal(path, protocol)
    locked = experiment.json_hash(protocol)
    monkeypatch.setattr(campaign, 'source_identity', lambda: dict(commit='changed'))
    with pytest.raises(ValueError, match='Frozen source/scorer'):
        campaign.read_protocol(path, locked)
    changed = copy.deepcopy(protocol)
    changed['template']['cap_seconds'] = 1
    path.chmod(0o644)
    path.write_text(json.dumps(dict(protocol=changed, sha256=experiment.json_hash(changed))))
    with pytest.raises(ValueError, match='seal'):
        campaign.read_protocol(path, locked)


def test_dry_run_is_read_only_and_commands_bind_protocol(tmp_path):
    protocol = campaign.make_protocol(experiment.toy_configuration(), rows=16)
    candidate = dict(batch_size=4, local_credit='exact')
    results = campaign.run_campaign(protocol, candidate, tmp_path, dry_run=True)
    assert not list(tmp_path.iterdir())
    assert [(row['arm'], row['seed']) for row in results] == [
        ('P',1201), ('B',1201), ('E',1201), ('C',1201),
        ('B',1202), ('E',1202), ('C',1202), ('P',1202)]
    assert all(experiment.json_hash(protocol) in row['command'] for row in results)
    assert all('--case' in row['command'] for row in results)


@pytest.fixture
def verified_fixture(tmp_path):
    import torch
    from completion_clock import OccupancyClock
    from occupancy_checkpoint import OccupancyArtifacts
    from occupancy_ledger import AttemptLedger
    config = experiment.toy_configuration(steps=2, cap_seconds=60)
    config['options'] = dict(local_credit='exact', first_eval_step=1, suffix=True)
    output = tmp_path / 'case'
    frozen = campaign.bind_case(output, config)
    key = experiment.json_hash(frozen)
    output.mkdir()
    times = iter([100, 162])
    ledger = AttemptLedger(tmp_path / 'attempts.jsonl', scope='cpu-wall', monotonic=lambda: next(times))
    with ledger:
        attempt = ledger.start(str(output.resolve()), key, 'development', 60)
        now = [100.0]
        clock = OccupancyClock(cap_seconds=60, configuration_sha256=key, scope='cpu-wall',
                               process_start=100, monotonic=lambda: now[0])
        artifacts = OccupancyArtifacts(output, clock)
        torch.save({'weights': torch.tensor([1.])}, output / 'state.pt')
        metrics = []
        for step, seconds, loss in [(0, 1, 8.0), (1, 2, 8.0), (2, 61, 1.0)]:
            now[0] = 100 + seconds
            metrics.append(dict(step=step, val_loss=loss, draws=step * 100,
                                flops=step * 1000, flops_executed=step * 2000,
                                train_seconds=step * .5, peak_memory_gib=.25))
            (output / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in metrics))
            artifacts.publish(step, loss, {'weight': torch.tensor([step])},
                              output / 'state.pt', output / 'metrics.jsonl')
        ledger.finish(attempt['attempt_id'], 'completed', 0)
        records = experiment.completed_records(output, key, config)
        experiment.seal(output, key, config, records)
        (output / 'result.json').write_text(json.dumps(dict(local_credit='exact', occupancy=dict(completed=records))))
    return config, output, ledger


def test_verified_fixture_selects_earliest_minimum_and_excludes_late(verified_fixture):
    config, output, ledger = verified_fixture
    result = campaign.verify_case(config, output, ledger, 'development')
    assert result['selected']['step'] == 0
    assert result['selected']['validation_loss'] == 8
    assert result['selected']['completed_seconds'] == 1
    assert result['eligible_count'] == 2
    assert result['completed_rows'] == [0, 8, 16]
    assert result['occupied_attempt_seconds'] == 62
    assert result['completed_prefix_metrics']['draws'] == 200
    assert result['completed_prefix_metrics']['flops_executed'] == 4000


def test_missing_partial_wrong_phase_and_corrupt_receipts(verified_fixture, tmp_path):
    config, output, ledger = verified_fixture
    assert campaign.verify_case(config, tmp_path / 'absent', ledger, 'development')['status'] == 'missing'
    with pytest.raises(ValueError, match='phase'):
        campaign.verify_case(config, output, ledger, 'confirmation')
    (output / 'case-completed.json').unlink()
    with pytest.raises(ValueError, match='durable case seal'):
        campaign.verify_case(config, output, ledger, 'development')
    weights = output / 'completed' / '00000000' / 'weights.pt'
    weights.write_bytes(b'bad')
    with pytest.raises(ValueError, match='corrupt completed checkpoint'):
        campaign.verify_case(config, output, ledger, 'development')


def test_external_candidate_commits_leave_scorer_and_baselines_fixed(tmp_path):
    import subprocess
    external = tmp_path / 'experiment'
    external.mkdir()
    subprocess.run(['git', 'init', '-q', str(external)], check=True)
    candidate = external / 'candidate.json'
    protocol = tmp_path / 'sealed' / 'protocol.json'
    base = [sys.executable, '-B', str(ROOT / 'scripts/hillclimb_campaign.py')]
    prepared = subprocess.run(base + ['prepare', '--toy', '--rows', '16', '--cap-seconds', '60',
        '--protocol', str(protocol), '--candidate', str(candidate)], capture_output=True, text=True, check=True)
    seal = json.loads(prepared.stdout)['protocol_sha256']
    command = base + ['run', '--dry-run', '--protocol', str(protocol), '--protocol-sha256', seal,
                     '--candidate', str(candidate)]
    before = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    scorer_head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True)
    candidate.write_text(json.dumps(dict(batch_size=8, local_credit='gamma')))
    subprocess.run(['git', '-C', str(external), 'add', 'candidate.json'], check=True)
    subprocess.run(['git', '-C', str(external), '-c', 'user.name=Campaign fixture',
                    '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'candidate config'], check=True)
    after = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    assert subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True) == scorer_head
    assert [row for row in before if row['arm'] != 'C'] == [row for row in after if row['arm'] != 'C']
    assert [row['output'] for row in before if row['arm'] == 'C'] != [row['output'] for row in after if row['arm'] == 'C']
    assert all(row['config']['batch_size'] == 8 for row in after if row['arm'] == 'C')
    invalid = subprocess.run(command + ['--phase', 'confirmation'], capture_output=True, text=True)
    assert invalid.returncode == 1
    assert not invalid.stdout
    assert 'Requested phase differs' in invalid.stderr


def test_native_full_recipe_and_shared_rows_without_loading_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'require_committed_source', lambda source, commit: None)
    from dataclasses import asdict
    from dust import GPTConfig, recipe
    template = dict(experiment.toy_configuration(steps=61), toy=False, device='cuda:0',
        fast=True, precision='bf16-autocast', model=asdict(GPTConfig()), recipe=asdict(recipe('1M', 256)),
        training=dict(path=str(tmp_path / 'train_1M.pt'), sha256=campaign.TRAINING_SHA256, offset=0, count=488),
        validation=dict(path=str(tmp_path / 'val.pt'), sha256=campaign.DEVELOPMENT_SHA256, offset=0, count=544), gpu={})
    protocol = campaign.make_protocol(template)
    configs = campaign.case_configurations(protocol, dict(batch_size=4, local_credit='exact'))
    for config in configs.values():
        assert config['fast'] is True
        assert config['training'] == template['training']
        assert config['recipe'] == template['recipe']
        assert config['steps'] * config['batch_size'] == 488
        assert campaign.evaluation_rows(config) == [0, 8] + list(range(16, 481, 16)) + [488]
    template['validation']['sha256'] = campaign.CONFIRMATION_SHA256
    with pytest.raises(ValueError, match='Unapproved development validation'):
        campaign.make_protocol(template)
    template['validation']['count'] = 543
    with pytest.raises(ValueError, match='Unapproved confirmation validation'):
        campaign.make_protocol(template, phase='confirmation')
    template['validation']['count'] = 544
    assert campaign.make_protocol(template, phase='confirmation')['seeds'] == [2201, 2202, 2203]
    template['fast'] = False
    with pytest.raises(ValueError, match='full fixed 1M'):
        campaign.make_protocol(template)


def test_native_dirty_source_rejected():
    with pytest.raises(ValueError, match='requires committed source'):
        experiment.require_committed_source({'dust.py': '0' * 64},
            campaign.source_identity()['commit'])


def test_failed_case_is_not_automatically_retried(tmp_path, monkeypatch):
    from occupancy_ledger import AttemptLedger
    protocol = campaign.make_protocol(experiment.toy_configuration(), rows=16)
    config = campaign.case_configurations(protocol, dict(batch_size=4, local_credit='exact'))['C']
    output = tmp_path / 'failed'
    key = experiment.json_hash(campaign.bind_case(output, config))
    with AttemptLedger(tmp_path / 'attempts.jsonl', scope='cpu-wall') as ledger:
        attempt = ledger.start(str(output.resolve()), key, 'development', 60)
        ledger.finish(attempt['attempt_id'], 'failed', 1)
    monkeypatch.setattr(experiment, 'supervise', lambda *args, **kwargs: pytest.fail('unexpected retry'))
    with pytest.raises(ValueError, match='automatic retries are forbidden'):
        campaign.execute_case(protocol, config, output, tmp_path)


def test_native_bulk_uses_fresh_case_cli_and_drops_allocation_start(tmp_path, monkeypatch):
    from dataclasses import asdict
    from dust import GPTConfig, recipe
    import time
    monkeypatch.setattr(experiment, 'require_committed_source', lambda source, commit: None)
    template = dict(experiment.toy_configuration(steps=61), toy=False, device='cuda:0',
        fast=True, precision='bf16-autocast', model=asdict(GPTConfig()), recipe=asdict(recipe('1M', 256)),
        training=dict(path='renamed-training.pt', sha256=campaign.TRAINING_SHA256, offset=0, count=488),
        validation=dict(path='renamed-validation.pt', sha256=campaign.DEVELOPMENT_SHA256, offset=0, count=544), gpu={})
    wrong = copy.deepcopy(template)
    wrong['validation']['sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='Unapproved development validation'):
        campaign.make_protocol(wrong)
    protocol = campaign.make_protocol(template)
    assert protocol['source']['files']['tokenizer/tokenizer.json'] == campaign.TOKENIZER_SHA256
    captured = []
    def child(command, **kwargs):
        captured.append((command, kwargs['env']))
        return type('Child', (), dict(stdout='{"status":"completed"}', stderr='', returncode=0))()
    monkeypatch.setenv('DUST_ALLOCATION_START_MONOTONIC', '1')
    monkeypatch.setenv('DUST_CASE_START_MONOTONIC', '2')
    monkeypatch.setattr(campaign.subprocess, 'run', child)
    before = time.monotonic()
    results = campaign.run_campaign(protocol, dict(batch_size=4, local_credit='exact'), tmp_path)
    assert len(results) == len(captured) == 8
    for command, environment in captured:
        assert '--case' in command
        assert 'DUST_ALLOCATION_START_MONOTONIC' not in environment
        assert before <= float(environment['DUST_CASE_START_MONOTONIC']) <= time.monotonic()
