from dataclasses import FrozenInstanceError, replace
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from completion_clock import CompletedCheckpoint, OccupancyClock, select_checkpoint


CONFIG = 'a' * 64
DIGEST = 'b' * 64


class Time:
    def __init__(self, now=100):
        self.now = now

    def __call__(self):
        return self.now


def record(step=1, loss=4.0, seconds=10.0, **changes):
    return replace(CompletedCheckpoint(step, loss, seconds, DIGEST, CONFIG, 'cpu-wall'), **changes)


def clock(time, **kwargs):
    return OccupancyClock(cap_seconds=30, configuration_sha256=CONFIG,
                          scope='cpu-wall', monotonic=time, **kwargs)


def test_startup_training_evaluation_and_publication_all_count(tmp_path):
    time = Time()
    run = clock(time)
    time.now += 5
    assert run.elapsed_seconds() == 5
    time.now += 8
    time.now += 4
    assert run.completed == ()
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'published weights')
    time.now += 3
    completed = run.complete_checkpoint(step=1, validation_loss=4.0, weights_path=weights)
    assert completed.completed_seconds == 20
    assert completed.weights_sha256 == hashlib.sha256(b'published weights').hexdigest()
    assert completed.scope == 'cpu-wall'
    assert run.completed == (completed,)
    assert run.best_checkpoint() == completed
    with pytest.raises(FrozenInstanceError):
        completed.validation_loss = 0


def test_incomplete_and_late_checkpoints_cannot_replace_selection(tmp_path):
    time = Time()
    run = clock(time)
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'first')
    time.now = 110
    first = run.complete_checkpoint(step=1, validation_loss=4, weights_path=weights)
    time.now = 125
    with pytest.raises(FileNotFoundError):
        run.complete_checkpoint(step=2, validation_loss=1, weights_path=tmp_path / 'missing')
    assert run.completed == (first,)
    time.now = 131
    late = run.complete_checkpoint(step=2, validation_loss=1, weights_path=weights)
    assert late.completed_seconds == 31
    assert run.completed == (first, late)
    assert run.best_checkpoint() == first


def test_selection_uses_completed_loss_first_minimum_and_inclusive_cap():
    records = (record(1, 5, 5), record(2, 3, 20), record(3, 3, 30), record(4, 1, 31))
    assert select(records) == records[1]
    assert select((records[2],)) == records[2]
    assert select((records[3],)) is None
    assert select(()) is None


def select(records, **kwargs):
    options = dict(cap_seconds=30, configuration_sha256=CONFIG, scope='cpu-wall')
    return select_checkpoint(records, **(options | kwargs))


def test_resume_counts_prior_occupancy_and_new_setup_but_not_idle(tmp_path):
    time = Time(1000)
    run = clock(time, prior_occupancy_seconds=12, completed=(record(seconds=9),))
    time.now = 1007
    assert run.elapsed_seconds() == 19
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'resumed')
    time.now = 1018
    resumed = run.complete_checkpoint(step=2, validation_loss=3, weights_path=weights)
    assert resumed.completed_seconds == 30
    assert run.best_checkpoint() == resumed


def test_launcher_can_supply_start_before_clock_construction():
    time = Time(107)
    assert clock(time, process_start=100, prior_occupancy_seconds=2).elapsed_seconds() == 9


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf'), True, '1'])
def test_invalid_prior_occupancy_rejected(value):
    with pytest.raises(ValueError):
        clock(Time(), prior_occupancy_seconds=value)


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True, '1'])
def test_invalid_cap_rejected(value):
    with pytest.raises(ValueError):
        select((), cap_seconds=value)
    with pytest.raises(ValueError):
        OccupancyClock(cap_seconds=value, configuration_sha256=CONFIG, scope='cpu-wall', monotonic=Time())


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf'), True, '1'])
def test_invalid_start_rejected(value):
    with pytest.raises(ValueError):
        clock(Time(), process_start=value)


@pytest.mark.parametrize('value', [99, float('nan'), float('inf'), True, '101'])
def test_invalid_or_backwards_clock_rejected(value):
    time = Time()
    run = clock(time)
    time.now = 105
    assert run.elapsed_seconds() == 5
    time.now = value
    with pytest.raises(ValueError):
        run.elapsed_seconds()


@pytest.mark.parametrize('changes', [
    dict(step=-1), dict(step=True), dict(step=1.5),
    dict(validation_loss=float('nan')), dict(validation_loss=float('inf')), dict(validation_loss=True),
    dict(completed_seconds=-1), dict(completed_seconds=float('nan')),
    dict(completed_seconds=float('inf')), dict(completed_seconds=True),
    dict(weights_sha256='partial'), dict(weights_sha256='A' * 64),
    dict(configuration_sha256='c' * 64), dict(scope='gpu-occupancy'),
])
def test_invalid_records_rejected_even_after_cap(changes):
    with pytest.raises(ValueError):
        select((record(1, 4, 5), replace(record(2, 3, 40), **changes)))


@pytest.mark.parametrize('records', [
    (record(1, 4, 10), record(2, 3, 9)),
    (record(2, 4, 10), record(1, 3, 11)),
    (record(1, 4, 10), record(1, 3, 11)),
    ({'step': 1, 'validation_loss': 0},),
])
def test_nonmonotonic_or_incomplete_records_rejected(records):
    with pytest.raises(ValueError):
        select(records)


@pytest.mark.parametrize('kwargs', [
    dict(configuration_sha256='bad'), dict(configuration_sha256=True), dict(scope='cuda-step'),
])
def test_invalid_configuration_or_scope_rejected(kwargs):
    with pytest.raises(ValueError):
        select((), **kwargs)


def test_resume_rejects_configuration_scope_and_unaccounted_completion():
    for completed in [(record(configuration_sha256='c' * 64),),
                      (record(scope='gpu-occupancy'),), (record(seconds=13),)]:
        with pytest.raises(ValueError):
            clock(Time(), prior_occupancy_seconds=12, completed=completed)


def test_gpu_scope_is_explicit_and_not_inferred_from_cpu():
    run = OccupancyClock(cap_seconds=30, configuration_sha256=CONFIG,
                         scope='gpu-occupancy', monotonic=Time())
    assert run.scope == 'gpu-occupancy'
    assert select((record(scope='gpu-occupancy'),), scope='gpu-occupancy').scope == 'gpu-occupancy'


def test_invalid_completion_does_not_publish_record(tmp_path):
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'weights')
    run = clock(Time())
    with pytest.raises(ValueError):
        run.complete_checkpoint(step=1, validation_loss=float('nan'), weights_path=weights)
    assert run.completed == ()
