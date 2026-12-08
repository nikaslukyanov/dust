"""Frozen sweep receipts, recovery, and restored-state checks."""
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
