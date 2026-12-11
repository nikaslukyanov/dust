import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation')]
import dust
from completion_clock import OccupancyClock
from toy import TOY_CONFIG, toy_data, toy_recipe


def test_initial_completion_charges_setup_and_stops_at_cap(tmp_path, monkeypatch):
    now = [12.0]
    clock = OccupancyClock(cap_seconds=10, configuration_sha256='a' * 64,
                           scope='cpu-wall', process_start=0, monotonic=lambda: now[0])
    training, validation, _ = toy_data(steps=2)
    result = dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'run',
                        steps=2, eval_interval=1, checkpoint_interval=1,
                        occupancy_clock=clock, echo=lambda _: None)
    assert result['occupancy']['selected'] is None
    assert result['occupancy']['completed'][0]['completed_seconds'] == 12
    assert len(result['history']) == 1
    assert 'test_at_best_val' not in result
    assert (tmp_path / 'run' / 'completed' / '00000000' / 'state.pt').is_file()


def test_late_evaluation_cannot_replace_immutable_eligible_weights(tmp_path, monkeypatch):
    now = [0.0]
    clock = OccupancyClock(cap_seconds=10, configuration_sha256='a' * 64,
                           scope='cpu-wall', process_start=0, monotonic=lambda: now[0])
    values = iter([(1., 2.), (.5, 12.)])
    def evaluate(*args):
        value, now[0] = next(values)
        return value
    monkeypatch.setattr(dust, 'evaluate', evaluate)
    training, validation, _ = toy_data(steps=2)
    result = dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'run',
                        steps=2, eval_interval=1, checkpoint_interval=1,
                        occupancy_clock=clock, echo=lambda _: None)
    assert result['occupancy']['selected']['step'] == 0
    assert [r['completed_seconds'] for r in result['occupancy']['completed']] == [2., 12.]
    assert len(result['history']) == 2
    assert torch.load(tmp_path / 'run' / 'completed' / '00000000' / 'state.pt',
                      weights_only=False)['step'] == 0


def test_completion_includes_durable_publication_and_rejects_replacement(tmp_path, monkeypatch):
    from occupancy_checkpoint import OccupancyArtifacts
    now = [2.]
    clock = OccupancyClock(cap_seconds=10, configuration_sha256='a' * 64,
                           scope='cpu-wall', process_start=0, monotonic=lambda: now[0])
    original = torch.save
    def slow_save(value, path, *args, **kwargs):
        result = original(value, path, *args, **kwargs)
        if Path(path).name == 'weights.pt':
            now[0] = 12.
        return result
    monkeypatch.setattr(torch, 'save', slow_save)
    training, validation, _ = toy_data(steps=1)
    output = tmp_path / 'run'
    result = dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, output,
                        steps=1, eval_interval=1, occupancy_clock=clock, echo=lambda _: None)
    assert result['occupancy']['selected'] is None
    assert result['occupancy']['completed'][0]['completed_seconds'] == 12.
    weights = output / 'completed' / '00000000' / 'weights.pt'
    saved = weights.read_bytes()
    with pytest.raises(FileExistsError):
        OccupancyArtifacts(output, clock).publish(0, 0, {}, output / 'state.pt', output / 'metrics.jsonl')
    assert weights.read_bytes() == saved


@pytest.mark.parametrize('option', ['testing', 'probe_interval', 'gpu_time_cap_seconds'])
def test_occupancy_rejects_test_or_probe_execution_before_output(tmp_path, option):
    clock = OccupancyClock(cap_seconds=10, configuration_sha256='a' * 64, scope='cpu-wall')
    training, validation, testing = toy_data(steps=1)
    kwargs = {option: testing if option == 'testing' else 1}
    with pytest.raises(ValueError):
        dust.train(TOY_CONFIG, toy_recipe(), training, validation, kwargs.pop('testing', None), tmp_path / 'run',
                   steps=1, eval_interval=1, occupancy_clock=clock, **kwargs)
    assert not (tmp_path / 'run').exists()


def test_publication_syncs_new_ancestor_entries_before_completion(tmp_path, monkeypatch):
    import occupancy_checkpoint as artifacts
    events, now = [], [2.]
    def sample():
        events.append('clock')
        return now[0]
    clock = OccupancyClock(cap_seconds=10, configuration_sha256='a' * 64,
                           scope='cpu-wall', process_start=0, monotonic=sample)
    events.clear()
    output = tmp_path / 'new-parent' / 'run'
    publication = artifacts.OccupancyArtifacts(output, clock)
    output.mkdir(parents=True)
    state, metrics = tmp_path / 'state.pt', tmp_path / 'metrics.jsonl'
    state.write_bytes(b'known state')
    metrics.write_text('{}\n')
    original = artifacts.sync_directory
    def sync(path):
        original(path)
        events.append(Path(path))
        now[0] += 1
    monkeypatch.setattr(artifacts, 'sync_directory', sync)
    record = publication.publish(0, 1., {'weight': torch.tensor([3.])}, state, metrics)
    before_completion = events[:events.index('clock')]
    assert before_completion[0].name.startswith('.pending-')
    assert before_completion[1:] == [output / 'completed', output, output.parent, tmp_path]
    assert record.completed_seconds == 7.
