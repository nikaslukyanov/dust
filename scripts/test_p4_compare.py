"""p4_compare.py on synthetic results: the protocol's stage 0, stage 2 and stage 3 rules.

Run: python -m pytest scripts/test_p4_compare.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4_compare  # noqa: E402

CHECKPOINTS, ROWS, SEEDS = ('s43-u10', 's43-u61', 's44-u30'), (80, 88, 96), (1000, 1001, 1002, 1003, 1004)


def spreads(oracle):
    rows = []
    for group in ('writers', 'hidden', 'embedding'):
        for arm, variance in dict(clean=1.22, running=1.26, oracle=oracle).items():
            rows += [dict(group=group, arm=arm, variance=variance * (1 + 0.01 * r), checkpoint='s42-u61', rows=r)
                     for r in range(3)]
    return dict(spreads=rows)


def test_headroom_gate():
    report = p4_compare.headroom(spreads(1.0))
    assert report['proceed'] and report['groups']['writers']['best_control'] == 'clean'
    assert report['groups']['writers']['ratio'] == pytest.approx(1 / 1.22)
    assert 'proceed' in p4_compare.headroom_text(report)
    assert not p4_compare.headroom(spreads(1.15))['proceed']


def score(errors, seconds=None):
    """errors: {arm: relative squared error}; each sample jitters it by seed, checkpoint and batch."""
    samples = []
    for c, checkpoint in enumerate(CHECKPOINTS):
        for r, rows in enumerate(ROWS):
            for s, seed in enumerate(SEEDS):
                shared = 1 + 0.02 * s + 0.01 * c + 0.005 * r          # common to the arms: it cancels in pairs
                for arm, error in errors.items():
                    own = 1 + 0.002 * ((s * 7 + c * 3 + r + len(arm)) % 5 - 2)  # a little unpaired noise
                    samples.append(dict(checkpoint=checkpoint, rows=rows, seed=seed, arm=arm,
                                        primary=error * shared * own, seconds=(seconds or {}).get(arm, 4.0) + 0.001 * s))
    return dict(samples=samples, arms=list(errors))


def test_heldout_passes_a_treatment_that_beats_both_controls(tmp_path):
    report = p4_compare.heldout(score(dict(clean=10.0, running=10.4, const=9.6, token=9.0)))
    assert report['arms'] == ['clean', 'running', 'const', 'token'] and report['proceed']
    pooled = report['comparisons']['token vs clean']['pooled']
    assert pooled['mean'] == pytest.approx(0.10, abs=0.01) and pooled['low'] > 0
    assert set(report['comparisons']['token vs clean']['checkpoints']) == set(CHECKPOINTS)
    assert 'training arms clean running const token' in p4_compare.heldout_text(report)


def test_heldout_stops_learning_that_does_not_beat_the_fixed_rule():
    report = p4_compare.heldout(score(dict(clean=10.0, running=10.4, const=9.0, token=9.0)))
    assert report['arms'] == ['clean', 'running', 'const']
    assert report['decisions']['token'].startswith('stop')


def test_heldout_fails_on_quality_or_cost():
    worse = p4_compare.heldout(score(dict(clean=10.0, running=9.5, const=9.8, token=10.5)))
    assert worse['arms'] == ['clean', 'running'] and not worse['proceed']
    assert worse['decisions']['const'].startswith('fail: not better')  # beats clean but not running
    slow = p4_compare.heldout(score(dict(clean=10.0, running=10.4, token=9.0), seconds=dict(token=4.2)))
    assert slow['decisions']['token'].startswith('fail: estimate time') and not slow['proceed']


def test_commands_write_files_and_signal_stop(tmp_path):
    (tmp_path / 'score.json').write_text(json.dumps(score(dict(clean=10.0, running=10.4, const=9.6))))
    code = p4_compare.main(['heldout', str(tmp_path / 'score.json'), '--arms-file', str(tmp_path / 'arms.txt'),
                            '--json', str(tmp_path / 'out.json')])
    assert code == 0 and (tmp_path / 'arms.txt').read_text() == 'clean running const\n'
    assert json.loads((tmp_path / 'out.json').read_text())['proceed']
    (tmp_path / 'stage0.json').write_text(json.dumps(spreads(1.2)))
    assert p4_compare.main(['headroom', str(tmp_path / 'stage0.json')]) == p4_compare.STOP


def write_run(root, seed, arm, final, step_ms=4000, steps=12):
    folder = root / f'seed{seed}' / arm
    folder.mkdir(parents=True)
    baseline = dict(running='running', clean='clean').get(arm, 'prior')
    config = dict(seed=seed, steps=steps, reward_baseline=baseline, fast=True)
    if baseline == 'prior':
        config['baseline_model'] = dict(sha256=arm)
    records = [dict(step=0, val_loss=8.0, train_seconds=0.0, flops=0.0)]
    for step in range(1, steps + 1):
        record = dict(step=step, train_seconds=step * step_ms / 1000, step_host_ms=step_ms, flops=step * 1e12)
        if step % 2 == 0:
            record['val_loss'] = 8.0 + (final - 8.0) * step / steps
        records.append(record)
    best = min(r['val_loss'] for r in records if 'val_loss' in r)
    (folder / 'config.json').write_text(json.dumps(config))
    (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    (folder / 'result.json').write_text(json.dumps(dict(best_val=best, best_step=steps, test_at_best_val=best - 0.01)))


def campaign(root, token, const=6.02, token_ms=4000):
    for seed in (42, 43, 44, 45, 46):
        jitter = 0.002 * (seed - 44)
        write_run(root, seed, 'running', 6.02 + jitter)
        write_run(root, seed, 'clean', 6.015 + jitter)
        write_run(root, seed, 'const', const + jitter + 0.001 * (seed % 2))
        write_run(root, seed, 'token', token + jitter + 0.001 * (seed % 3), step_ms=token_ms)
    return p4_compare.training(root, ['running', 'clean', 'const', 'token'], [42, 43, 44, 45, 46])


def test_training_decisions(tmp_path):
    report = campaign(tmp_path / 'good', token=5.99)
    assert report['decision_seeds'] == [43, 44, 45, 46]
    assert report['decisions']['token'].startswith('pass')
    assert report['decisions']['const'].startswith('negative')
    assert report['paired']['token - running']['capped_val']['n'] == 4
    assert 'seed42/token' in report['runs'] and 'pass' in p4_compare.training_text(report)
    flat = campaign(tmp_path / 'flat', token=6.015)
    assert flat['decisions']['token'].startswith('negative')
    slow = campaign(tmp_path / 'slow', token=5.99, token_ms=4400)  # the last evaluation falls outside the cap
    assert slow['runs']['seed43/token']['capped_val'] > slow['runs']['seed43/token']['best_val']


def test_training_rejects_other_differences(tmp_path):
    campaign(tmp_path, token=5.99)
    folder = tmp_path / 'seed44' / 'token'
    config = json.loads((folder / 'config.json').read_text())
    (folder / 'config.json').write_text(json.dumps(dict(config, fast=False)))
    with pytest.raises(ValueError, match='fast'):
        p4_compare.training(tmp_path, ['running', 'token'], [43, 44])
    (folder / 'config.json').write_text(json.dumps(dict(config, reward_baseline='clean')))
    with pytest.raises(ValueError, match='does not match'):
        p4_compare.training(tmp_path, ['running', 'token'], [43, 44])
