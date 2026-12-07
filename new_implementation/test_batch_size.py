"""--batch-size B: the same training sequences in smaller, more frequent updates.

The independent truths are counting identities. Halving the batch doubles the steps and the evaluation
interval, so the token budget, the sequences seen (in the same order) and the number of validation
checks are unchanged. Every part of DUST's cost is linear in the tokens of an update, so the run's
total FLOPs are unchanged too.

Run: python -m pytest new_implementation/test_batch_size.py
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'new_implementation'))

import dust  # noqa: E402
from run_metrics import dust_update_cost  # noqa: E402
from toy import TOY_CONFIG, toy_recipe  # noqa: E402


def cli(*args):
    return subprocess.run([sys.executable, 'dust.py', '--toy', '--device', 'cpu', *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def records(output):
    return [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]


def test_update_cost_is_linear_in_batch():
    recipe = toy_recipe()
    eight, four = (dust_update_cost(recipe, TOY_CONFIG, batch=b) for b in (8, 4))
    for key in ('flops', 'flops_executed'):
        assert four[key] == pytest.approx(eight[key] / 2, rel=1e-12)
    assert four['draws'] == eight['draws']  # draws are per update, independent of the batch


def test_half_batch_keeps_tokens_flops_and_evaluations(tmp_path):
    full, half = tmp_path / 'b8', tmp_path / 'b4'
    for output, extra in ((full, ['--steps', '10']), (half, ['--batch-size', '4', '--steps', '20'])):
        result = cli('--output', str(output), *extra)
        assert result.returncode == 0, result.stderr[-2000:]
    a, b = json.loads((full / 'config.json').read_text()), json.loads((half / 'config.json').read_text())
    assert (a['batch_size'], a['steps'], b['batch_size'], b['steps']) == (8, 10, 4, 20)
    assert a['training_tokens'] == b['training_tokens']
    ra, rb = records(full), records(half)
    assert ra[-1]['flops'] == pytest.approx(rb[-1]['flops'], rel=1e-9)
    evaluated = lambda rs: [r['step'] for r in rs if 'val_loss' in r and r.get('step', 0) > 0]
    # Toy eval interval 5 at batch 8 -> 10 at batch 4: checks at the same token positions.
    assert evaluated(ra) == [1, 5, 10] and evaluated(rb) == [1, 10, 20]


def test_batches_cover_the_same_sequences_in_order(monkeypatch, tmp_path):
    """train() slices batch_size rows per step from the same shuffled rows: B=4 at steps 2k-1, 2k
    sees exactly B=8's step k."""
    seen = {}

    def capture(batch_size, steps):
        rows = []

        class Stop(Exception):
            pass

        def fake_step(self, x, y, optimizer):
            rows.append(torch.cat([x, y[:, -1:]], 1).clone())
            if len(rows) == steps:
                raise Stop
            return 0.0

        monkeypatch.setattr(dust.DUST, 'step', fake_step)
        from toy import toy_data
        training, validation, testing = toy_data(4, 8)
        try:
            dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / f'b{batch_size}',
                       steps=steps, eval_interval=10 ** 6, batch_size=batch_size, echo=lambda _: None)
        except Stop:
            pass
        seen[batch_size] = torch.cat(rows)

    capture(8, 4)
    capture(4, 8)
    assert torch.equal(seen[8], seen[4])


def test_batch_size_must_divide_the_recipe_batch(tmp_path):
    result = cli('--output', str(tmp_path / 'bad'), '--batch-size', '3')
    assert result.returncode != 0 and 'must divide' in result.stderr


def backprop_cli(*args):
    return subprocess.run([sys.executable, 'baselines/backprop.py', '--toy', '--device', 'cpu', *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def test_backprop_half_batch_keeps_tokens_flops_and_evaluations(tmp_path):
    """The backprop control for approach 1: the same counting identities as DUST's --batch-size."""
    full, half = tmp_path / 'bp8', tmp_path / 'bp4'
    for output, extra in ((full, ['--steps', '10']), (half, ['--batch-size', '4', '--steps', '20'])):
        result = backprop_cli('--output', str(output), *extra)
        assert result.returncode == 0, result.stderr[-2000:]
    a, b = json.loads((full / 'config.json').read_text()), json.loads((half / 'config.json').read_text())
    assert (a['batch_size'], a['steps'], b['batch_size'], b['steps']) == (8, 10, 4, 20)
    assert a['training_tokens'] == b['training_tokens'] == 10 * 8 * TOY_CONFIG.sequence_len
    ra, rb = records(full), records(half)
    assert ra[-1]['flops'] == pytest.approx(rb[-1]['flops'], rel=1e-9)
    evaluated = lambda rs: [r['step'] for r in rs if 'val_loss' in r and r.get('step', 0) > 0]
    assert evaluated(ra) == [1, 5, 10] and evaluated(rb) == [1, 10, 20]


def test_backprop_batch_size_must_divide_the_recipe_batch(tmp_path):
    result = backprop_cli('--output', str(tmp_path / 'bad'), '--batch-size', '3')
    assert result.returncode != 0 and 'must divide' in result.stderr
