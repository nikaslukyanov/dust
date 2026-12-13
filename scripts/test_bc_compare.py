"""bc_compare.py on synthetic runs: the protocol's rules and its consistency checks.

Run: python -m pytest scripts/test_bc_compare.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_compare  # noqa: E402

STEPS = 12


def write(root, seed, arm, *, step_ms, final, extra=None):
    """A run whose validation loss falls linearly from 8 to ``final`` and whose steps all take step_ms."""
    folder = root / f'seed{seed}' / arm
    folder.mkdir(parents=True)
    config = dict(dict(seed=seed, steps=STEPS, tokens='1M', fast=True, multiplex=None, multiplex_hubs=False,
                       multiplex_match_lr=False), **bc_compare.EXPECTED[arm], **(extra or {}))
    records = [dict(step=0, val_loss=8.0, train_seconds=0.0, flops=0.0)]
    for step in range(1, STEPS + 1):
        record = dict(step=step, train_seconds=step * step_ms / 1000, step_host_ms=step_ms, flops=step * 1e12)
        if step % 2 == 0:
            record['val_loss'] = 8.0 + (final - 8.0) * step / STEPS + seed * 1e-4
        records.append(record)
    best = min(r['val_loss'] for r in records if 'val_loss' in r)
    (folder / 'config.json').write_text(json.dumps(config))
    (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    (folder / 'result.json').write_text(json.dumps(dict(best_val=best, best_step=STEPS, test_at_best_val=best - 0.01)))


def campaign(root, **changes):
    arms = dict(mean=(4000, 6.08), running=(4000, 6.02), chubs=(2600, 6.10), cprime=(2100, 6.10))
    arms['running-site'] = (3800, 6.02)
    arms.update(changes)
    for seed in bc_compare.SEEDS:
        for arm, (step_ms, final) in arms.items():
            write(root, seed, arm, step_ms=step_ms + seed, final=final)
    return bc_compare.compare(root)


def test_passes_when_the_changes_save_time_at_the_same_loss(tmp_path):
    report = campaign(tmp_path)
    assert report['decisions']['F2'].startswith('pass')
    assert report['decisions']['C1'].startswith('pass')
    saving = report['paired']['running-site - running']['step_time_relative']
    assert saving['lower'] == 3 and saving['mean'] == pytest.approx(-0.05, abs=0.001)
    # cprime ends at 6.10, above the mean arm's 6.08: it never reaches the target
    assert report['runs']['seed42/cprime']['seconds_to_target'] is None
    assert report['decisions']['C vs running'].startswith('negative')
    assert 'decisions' in bc_compare.text(report)


def test_target_time_decides_c_against_the_control(tmp_path):
    # Every curve is linear, so an arm that ends below the target first reaches it at its last evaluation.
    report = campaign(tmp_path, chubs=(2600, 6.025), cprime=(2100, 6.025))
    assert report['runs']['seed42/cprime']['seconds_to_target'] == pytest.approx(12 * (2100 + 42) / 1000)
    assert report['runs']['seed42/running']['seconds_to_target'] == pytest.approx(12 * (4000 + 42) / 1000)
    assert report['decisions']['C vs running'].startswith('advance')
    slow = campaign(tmp_path / 'slow', chubs=(5200, 6.025), cprime=(5000, 6.025))
    assert slow['decisions']['C vs running'].startswith('negative: not faster')
    trade = campaign(tmp_path / 'trade', chubs=(2600, 6.05), cprime=(1000, 6.05))
    assert trade['decisions']['C vs running'].startswith('trade')


def test_flags_a_site_resume_that_moves_the_loss(tmp_path):
    arms = {'running-site': (3800, 6.06)}
    assert campaign(tmp_path, **arms)['decisions']['F2'].startswith('fail')
    slow = {'running-site': (4100, 6.02)}
    assert campaign(tmp_path / 'slow', **slow)['decisions']['F2'] == 'inconclusive'
    worse = dict(cprime=(2100, 6.13))
    assert campaign(tmp_path / 'worse', **worse)['decisions']['C1'].startswith('fail')


def test_rejects_arms_that_differ_in_anything_else(tmp_path):
    campaign(tmp_path)
    folder = tmp_path / 'seed43' / 'cprime'
    config = json.loads((folder / 'config.json').read_text())
    (folder / 'config.json').write_text(json.dumps(dict(config, fast=False)))
    with pytest.raises(ValueError, match='fast'):
        bc_compare.compare(tmp_path)
    (folder / 'config.json').write_text(json.dumps(dict(config, site_resume=False)))
    with pytest.raises(ValueError, match='site_resume'):
        bc_compare.compare(tmp_path)
    (folder / 'config.json').write_text(json.dumps(config))
    lines = (folder / 'metrics.jsonl').read_text().splitlines()
    (folder / 'metrics.jsonl').write_text('\n'.join(lines[:-1]) + '\n')
    with pytest.raises(ValueError, match='incomplete'):
        bc_compare.compare(tmp_path)
