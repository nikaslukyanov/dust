"""Local-horizon rewards (DUST(local_horizon=k), --local-horizon K) on CPU.

A writer or hidden draw at block l reruns blocks l..l+k-1 and scores each token's stream change against
the estimated error of the stream entering block l+k. The independent truth is autograd: with one token
per sequence no token can affect another, so the gradient at the perturbed layer is exactly J^T g, with
g the backprop gradient of the stream. Given that g as the target, the estimate must converge to the
backprop gradient at the perturbed layer, including its scale.

Run: python -m pytest new_implementation/test_local_horizon.py
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from accounting import analytic_cost, block_flops, window_sizes  # noqa: E402
from dust import DUST, Recipe, make_model  # noqa: E402
from model import GPTConfig  # noqa: E402

CONFIG = GPTConfig(sequence_len=64, n_layer=4, n_head=4, n_kv_head=4, n_embd=64)
NREP = 2


def tiny_recipe(nrep=NREP):
    return Recipe(
        writers=[6, 4, 2, 2], hidden=[4, 4, 2, 2], hubs=[2, 2, 2, 4], embedding=2, head=32,
        local=dict(q=2, v=2, gate=2, k=2, ve=2), nrep=nrep, lr=0.1, momentum=0.9,
    )


def batch(seed=0, size=2, length=CONFIG.sequence_len):
    tokens = torch.randint(0, CONFIG.vocab_size, (size, length + 1), generator=torch.Generator().manual_seed(seed))
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def backprop_errors(model, x, y, site, stream):
    """Autograd truth: d(sum of token losses)/d(site output) and d(...)/d(stream entering block `stream`)."""
    captured = {}

    def hook(module, args, output):
        output = output.detach().requires_grad_()
        captured['site'] = output
        return output

    handle = dict(model.named_modules())[site].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            loss = model(x, y, loss_reduction='none').sum()
            site_error, = torch.autograd.grad(loss, captured['site'])
    finally:
        handle.remove()
    streams = []
    with torch.no_grad():
        model(x, y, loss_reduction='none', streams=streams)
    with torch.enable_grad():
        s = streams[stream].detach().requires_grad_()
        loss = model.forward_from(stream, s, streams[0], x, y, loss_reduction='none').sum()
        stream_error, = torch.autograd.grad(loss, s)
    return site_error, stream_error


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


@pytest.mark.parametrize('antithetic', [False, True])
@pytest.mark.parametrize('site', ['transformer.h.0.mlp.c_fc', 'transformer.h.0.attn.c_proj'])
def test_oracle_target_recovers_backprop(site, antithetic):
    """Exact target, one token per sequence: the estimate converges to backprop, scale included."""
    torch.manual_seed(0)
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch(size=64, length=1)
    start, stop = 0, 2
    site_error, stream_error = backprop_errors(model, x, y, site, stop)
    estimator = DUST(model, tiny_recipe(), seed=3, antithetic=antithetic, local_horizon=2)
    try:
        with torch.no_grad():
            estimator.capture(x, y)
            # The pipeline's targets carry the (1 - 1/n) centering shrink of a DUST estimate; mimic it.
            shrink = 1 - 1 / NREP
            error = estimator.local_direct_errors([site], 16000, 0.05, start, stop, shrink * stream_error)[site]
    finally:
        estimator.close()
    assert cosine(error, site_error) > 0.975  # Monte Carlo: 0.82, 0.94, 0.985 at 1k, 4k, 16k draws
    # Same scale as a full-suffix estimate: (1 - 1/n) times the backprop gradient.
    ratio = (error * site_error).sum() / site_error.square().sum()
    assert abs(ratio.item() - shrink) < 0.03, ratio.item()


def test_streams_match_blocks_from():
    """blocks_from(l, m) from the cached stream reproduces the cached stream entering block m."""
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    x, y = batch()
    streams = []
    with torch.no_grad():
        model(x, y, loss_reduction='none', streams=streams)
        for start in range(CONFIG.n_layer):
            for stop in range(start + 1, CONFIG.n_layer):
                assert torch.equal(model.blocks_from(start, stop, streams[start], streams[0], x), streams[stop])


class Recording(DUST):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls, self.returned = [], {}

    def local_direct_errors(self, sites, draws, sigma, start, stop, target):
        self.calls.append((start, stop, target.clone()))
        return super().local_direct_errors(sites, draws, sigma, start, stop, target)

    def direct_errors(self, sites, draws, sigma, start=None, split=False):
        errors = super().direct_errors(sites, draws, sigma, start, split)
        self.returned.update({(start, s): e.clone() for s, e in errors.items()})
        return errors


def test_targets_are_the_deeper_mlp_estimates():
    """Each local block l is scored against block l+k-1's mlp.c_proj estimate, computed first."""
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    estimator = Recording(model, tiny_recipe(), seed=5, local_horizon=2)
    original = estimator.local_direct_errors

    def recording_local(sites, draws, sigma, start, stop, target):
        errors = original(sites, draws, sigma, start, stop, target)
        estimator.returned.update({(start, s): e.clone() for s, e in errors.items()})
        return errors

    estimator.local_direct_errors = recording_local
    try:
        gradients, _, _ = estimator.estimate(*batch())
    finally:
        estimator.close()
    assert gradients.keys() == {n for n, _ in model.named_parameters()}
    # n_layer 4, k 2: blocks 1 and 0 are local (1 + 2 < 4), blocks 3 and 2 use the full suffix.
    assert [(start, stop) for start, stop, _ in estimator.calls] == [(1, 3), (1, 3), (0, 2), (0, 2)]
    for start, stop, target in estimator.calls:
        source = estimator.returned[(stop - 1, f'transformer.h.{stop - 1}.mlp.c_proj')]
        assert torch.equal(target, source)


def test_off_is_unchanged_and_bad_horizons_raise():
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    a = DUST(model, tiny_recipe(), seed=7)
    b = DUST(model, tiny_recipe(), seed=7, local_horizon=0)
    try:
        ga, _, _ = a.estimate(*batch())
        gb, _, _ = b.estimate(*batch())
    finally:
        a.close(), b.close()
    assert all(torch.equal(ga[n], gb[n]) for n in ga)
    for bad in (dict(local_horizon=1), dict(local_horizon=2, suffix=False),
                dict(local_horizon=2, multiplex='hadamard')):
        with pytest.raises(ValueError):
            DUST(model, tiny_recipe(), **bad).close()


def test_cost_counts_only_the_rerun_blocks():
    recipe, k = tiny_recipe(), 2
    full = analytic_cost(recipe, CONFIG)
    local = analytic_cost(recipe, CONFIG, local_horizon=k)
    tokens = 8 * CONFIG.sequence_len
    blocks = [block_flops(tokens, w, CONFIG, 'needed') for w in window_sizes(CONFIG)]
    for group in ('writers', 'hidden'):
        counts = getattr(recipe, group)
        expected = full.flops_per_group[group]
        for layer in range(CONFIG.n_layer - k):  # the local blocks: drop their full suffix, add k blocks
            expected += counts[layer] * (sum(blocks[layer:layer + k]) - sum(blocks[layer:]) - (
                full.flops_clean_forward - sum(blocks)))
        assert local.flops_per_group[group] == pytest.approx(expected)
    assert local.flops_per_group['hubs'] == full.flops_per_group['hubs']
    assert local.flops_total < full.flops_total and local.flops_total_executed < full.flops_total_executed
