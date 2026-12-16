"""stream_structure.py: the two filters on synthetic errors with a known answer, and the toy code path."""
from pathlib import Path
import json
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stream_structure as ss  # noqa: E402

SITES = ['a', 'b', 'c', 'd']


def noisy(signal, generator, scale=3.0):
    return {site: value + scale * torch.randn(value.shape, generator=generator) for site, value in signal.items()}


def test_pooling_recovers_a_signal_shared_across_sites():
    """Four sites with the same true error and independent noise: pooling must beat each site alone,
    and the forward-only weights must be close to the ones fitted against the truth."""
    g = torch.Generator().manual_seed(0)
    shared = torch.randn(2, 16, 32, generator=g)
    truth = {site: shared.clone() for site in SITES}
    first, second, fresh = noisy(truth, g), noisy(truth, g), noisy(truth, g)
    plain = [ss.cosine(truth[s], fresh[s]) for s in SITES]
    wiener = ss.pool(fresh, ss.wiener_weights(first, second, SITES), SITES)
    fitted = ss.pool(fresh, ss.truth_weights(truth, first, SITES), SITES)
    after = [ss.cosine(truth[s], wiener[s]) for s in SITES]
    bound = [ss.cosine(truth[s], fitted[s]) for s in SITES]
    assert min(after) > max(plain) + 0.1
    assert ss.signal_gain(plain, after) > 2.5  # four independent copies: close to 4x the signal fraction
    assert abs(sum(after) - sum(bound)) / len(SITES) < 0.05


def test_pooling_leaves_unrelated_sites_alone():
    """Independent true errors: nothing to pool, so the filter must not help by more than noise."""
    g = torch.Generator().manual_seed(1)
    truth = {site: torch.randn(2, 16, 32, generator=g) for site in SITES}
    first, second, fresh = noisy(truth, g), noisy(truth, g), noisy(truth, g)
    plain = [ss.cosine(truth[s], fresh[s]) for s in SITES]
    pooled = ss.pool(fresh, ss.wiener_weights(first, second, SITES), SITES)
    after = [ss.cosine(truth[s], pooled[s]) for s in SITES]
    assert ss.signal_gain(plain, after) < 1.2


def test_low_rank_projection_keeps_the_signal_and_drops_noise():
    g = torch.Generator().manual_seed(2)
    basis = torch.linalg.qr(torch.randn(32, 4, generator=g, dtype=torch.float64)).Q
    truth = (torch.randn(4096, 4, generator=g, dtype=torch.float64) @ basis.T).reshape(2, 2048, 32)
    assert abs(ss.captured(truth, ss.top_directions(ss.second_moment(truth), 4)) - 1) < 1e-9
    estimate = truth + torch.randn(truth.shape, generator=g, dtype=torch.float64)  # 8x the signal's energy
    found = ss.top_directions(ss.second_moment(estimate), 4)  # directions from the noisy estimate alone
    assert ss.captured(truth, found) > 0.9
    assert ss.cosine(truth, ss.project(estimate, found)) > ss.cosine(truth, estimate) + 0.2


def test_toy_run_writes_both_states(tmp_path):
    results = ss.main(['--toy', '--device', 'cpu', '--output', str(tmp_path)])
    saved = json.loads((tmp_path / 'stream_structure.json').read_text())
    assert set(saved) == set(results) == {'init'}
    result = saved['init']
    assert len(result['sites']) == 9 and len(result['plain_cosine']) == 9
    assert all(-1 <= c <= 1 for c in result['plain_cosine'])
    assert set(result['pooling']) == {'wiener', 'truth_fit'} and set(result['low_rank']) == {'8', '16', '32'}
    assert (tmp_path / 'stream_structure.txt').read_text().startswith('== init')
