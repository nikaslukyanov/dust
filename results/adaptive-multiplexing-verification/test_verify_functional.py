import subprocess
import sys

import pytest
import torch

from verify_functional import compare_exact, expect_exit


@pytest.mark.parametrize('field, before, after', [
    ('gradient', torch.tensor([1.0]), torch.tensor([1.25])),
    ('model', torch.tensor([0.0]), torch.tensor([-0.0])),
    ('momentum', torch.tensor([1.0]), torch.tensor([2.0])),
    ('rng', torch.tensor([1], dtype=torch.uint8), torch.tensor([2], dtype=torch.uint8)),
    ('best_step', 0, 1),
    ('history', [{'flops': 1.0}], [{'flops': 2.0}]),
    ('allocator', {'variance': {'coded.0': 1.0}}, {'variance': {'coded.0': 2.0}}),
])
def test_exact_comparison_rejects_changed_evidence(field, before, after):
    original = {'state': {field: before}}
    compare_exact(original, original, 'run')
    with pytest.raises(AssertionError, match=rf'run\.state\.{field}'):
        compare_exact(original, {'state': {field: after}}, 'run')


def test_early_exit_cannot_count_as_an_interruption(tmp_path):
    command = [sys.executable, '-c', 'print("ended before checkpoint")']
    with pytest.raises(AssertionError, match='exited before the checkpoint marker'):
        expect_exit(command, tmp_path / 'worker.log', marker=tmp_path / 'ready')


def test_an_unrelated_failure_cannot_count_as_expected_rejection(tmp_path):
    command = [sys.executable, '-c', 'raise ValueError("different failure")']
    with pytest.raises(AssertionError, match='expected checkpoint error'):
        expect_exit(command, tmp_path / 'worker.log', error='the checkpoint has a wrong recipe')


def test_a_checkpoint_marker_and_termination_are_both_required(tmp_path):
    marker = tmp_path / 'ready'
    command = [sys.executable, '-c', 'from pathlib import Path; import signal, sys; '
               'Path(sys.argv[1]).touch(); signal.pause()', str(marker)]
    result = expect_exit(command, tmp_path / 'worker.log', marker=marker)
    assert marker.is_file() and result['exit_code'] == -15
    with pytest.raises(subprocess.TimeoutExpired):
        expect_exit([sys.executable, '-c', 'import time; time.sleep(2)'],
                    tmp_path / 'hung.log', timeout=0.2)


@pytest.mark.parametrize('missing', ['file', 'rademacher'])
def test_incomplete_frozen_evidence_cannot_pass(tmp_path, missing):
    from verify_functional import frozen_result

    path = tmp_path / 'frozen.json'
    if missing == 'rademacher':
        path.write_text('{"codes": {"hadamard": {}}}')
    with pytest.raises(AssertionError, match='frozen'):
        frozen_result(path)
