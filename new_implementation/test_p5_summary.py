"""P5 verification summary (p5_summary.py) on hand-made run folders with hand-computed statistics.

Run: python -m pytest new_implementation/test_p5_summary.py
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p5_summary  # noqa: E402


def fake_run(folder, test, flops=1e12, steps=4, step_ms=1000.0):
    folder.mkdir(parents=True)
    records = [dict(step=0, val_loss=8.0)] + [
        dict(step=s, train_loss=7.0, forward_equivalents=10.0 * s, flops=flops * s, step_host_ms=step_ms,
             train_seconds=s, peak_memory_gib=1.0) for s in range(1, steps + 1)]
    (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    (folder / 'config.json').write_text('{}')
    (folder / 'result.json').write_text(json.dumps(dict(best_val=test + 0.01, test_at_best_val=test)))


def make_root(tmp_path, shift10, shift20, base=6.0, **kwargs):
    for seed, (d10, d20) in enumerate(zip(shift10, shift20), start=42):
        fake_run(tmp_path / f'seed{seed}' / 'base', base)
        fake_run(tmp_path / f'seed{seed}' / 'shift10', base + d10)
        fake_run(tmp_path / f'seed{seed}' / 'shift20', base + d20, **kwargs)
    return tmp_path


def test_paired_statistics_and_verdict(tmp_path):
    root = make_root(tmp_path, shift10=[-0.02, 0.01, -0.05], shift20=[-0.02, -0.03, -0.04])
    stats = p5_summary.main([str(root)])
    s20, s10 = stats['shift20'], stats['shift10']
    # shift20: mean -0.03, SD 0.01, t = -0.03 / (0.01 / sqrt 3) = -5.196 <= -4.303 (df 2)
    assert s20['mean_delta'] == pytest.approx(-0.03)
    assert s20['sd'] == pytest.approx(0.01)
    assert s20['t'] == pytest.approx(-0.03 / (0.01 / math.sqrt(3)))
    assert s20['better'] == 3 and s20['confirmed']
    # shift10: mean -0.02, SD 0.03, t = -1.155: negative but not significant, one seed worse
    assert s10['mean_delta'] == pytest.approx(-0.02)
    assert s10['sd'] == pytest.approx(0.03)
    assert s10['better'] == 2 and not s10['confirmed']
    saved = json.loads((root / 'summary.json').read_text())
    assert saved['test_loss']['43']['shift10'] == pytest.approx(6.01)


def test_two_seeds_never_confirm(tmp_path):
    root = make_root(tmp_path, shift10=[-0.05, -0.05001], shift20=[-0.05, -0.05001])
    assert not p5_summary.main([str(root)])['shift20']['confirmed']


def test_unmatched_flops_refused(tmp_path):
    root = make_root(tmp_path, shift10=[-0.02] * 3, shift20=[-0.02] * 3, flops=1.01e12)
    with pytest.raises(ValueError, match='FLOPs'):
        p5_summary.main([str(root)])
