"""Direct-draw reward baselines (DUST(reward_baseline=...), --reward-baseline) on CPU.

The independent truth is autograd, as in test_local_horizon.py: with one token per sequence no token
can affect another, so a direct draw's expected estimate is (1 - 1/n) times the backprop gradient at
the perturbed site for every baseline (stock 'mean' by its centering shrink, 'clean' and 'running' by
their explicit rescale).

Run: python -m pytest new_implementation/test_reward_baseline.py
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, REWARD_BASELINES, make_model  # noqa: E402
from test_local_horizon import CONFIG, NREP, backprop_errors, batch, cosine, tiny_recipe  # noqa: E402

SITE = 'transformer.h.0.mlp.c_fc'


def direct(model, x, y, baseline, draws, seed=3, site=SITE, sigma=0.05, nrep=NREP):
    prior = None
    if baseline == 'prior':  # a deliberately wrong level: the estimate must stay unbiased (Priority 4)
        from learned_baseline import BaselineModel
        prior = BaselineModel(('bias',), [0.0], [1.0], {'hidden.0': dict(weights=[2.0], kappa=6.0)})
    estimator = DUST(model, tiny_recipe(nrep), seed=seed, reward_baseline=baseline, baseline_model=prior)
    try:
        with torch.no_grad():
            estimator.capture(x, y)
            return estimator.direct_errors([site], draws, sigma, start=0)[site]
    finally:
        estimator.close()


@pytest.mark.parametrize('baseline', REWARD_BASELINES)
def test_baseline_recovers_backprop(baseline):
    """One token per sequence: every baseline converges to (1 - 1/n) times backprop, scale included."""
    torch.manual_seed(0)
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch(size=64, length=1)
    site_error, _ = backprop_errors(model, x, y, SITE, 1)
    error = direct(model, x, y, baseline, 16000)
    assert cosine(error, site_error) > 0.95
    ratio = (error * site_error).sum() / site_error.square().sum()
    assert abs(ratio.item() - (1 - 1 / NREP)) < 0.05, ratio.item()


def test_running_first_chunk_is_clean():
    """With one chunk there are no earlier chunks, so 'running' falls back to 'clean' exactly."""
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch()
    assert torch.equal(direct(model, x, y, 'running', NREP), direct(model, x, y, 'clean', NREP))


def test_baselines_share_noise():
    """Same seed, same noise: 'clean' minus 'mean' is only the subtracted chunk mean, not a different draw."""
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch()
    clean = direct(model, x, y, 'clean', 8 * NREP)
    running = direct(model, x, y, 'running', 8 * NREP)
    stock = direct(model, x, y, 'mean', 8 * NREP)
    assert not torch.equal(clean, stock) and not torch.equal(clean, running)
    assert cosine(clean, stock) > 0.3 and cosine(running, stock) > 0.3


def test_default_is_stock():
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch()
    estimator = DUST(model, tiny_recipe(), seed=3)
    try:
        assert estimator.reward_baseline == 'mean'
        with torch.no_grad():
            estimator.capture(x, y)
            default = estimator.direct_errors([SITE], 4 * NREP, 0.05, start=0)[SITE]
    finally:
        estimator.close()
    assert torch.equal(default, direct(model, x, y, 'mean', 4 * NREP))


@pytest.mark.parametrize('options', [dict(antithetic=True), dict(multiplex='hadamard'), dict(local_horizon=2)])
def test_rejects_other_estimators(options):
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    with pytest.raises(ValueError):
        DUST(model, tiny_recipe(), reward_baseline='running', **options)


def test_rejects_unknown_baseline():
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    with pytest.raises(ValueError):
        DUST(model, tiny_recipe(), reward_baseline='ema')
