"""Per-group noise streams (DUST.noise_streams), the common-random-numbers switch for allocation probes.

The Priority 5 probe changes one group's draw count and measures the effect of that alone. That needs
(1) every other group to see exactly the same noise, and (2) the changed group's first K draws to be
the same when it gets K + n. With the stock single generator neither holds: one extra chunk shifts
the noise of every group estimated after it. These tests check both properties directly, on a tiny
fp32 model, plus the off switch.

Run: python -m pytest new_implementation/test_noise_streams.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dust import DUST, make_model  # noqa: E402
from test_suffix import CONFIG, batch, tiny_recipe  # noqa: E402


def run(recipe, streams, seed=7, log=None):
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    estimator = DUST(model, recipe, seed=seed)
    estimator.noise_streams = streams
    if log is not None:  # record every noise tensor under the group that drew it
        reseed, noise, current = estimator.reseed, estimator.noise, ['start']

        def tagged_reseed(group):
            current[0] = group
            reseed(group)

        def logged_noise(*shape, dtype=None):
            sample = noise(*shape, dtype=dtype)
            log.setdefault(current[0], []).append(sample.clone())
            return sample

        estimator.reseed, estimator.noise = tagged_reseed, logged_noise
    try:
        gradients, _, _ = estimator.estimate(*batch())
    finally:
        estimator.close()
    return gradients


def more_hidden(recipe, layer, extra):
    hidden = list(recipe.hidden)
    hidden[layer] += extra
    return replace(recipe, hidden=hidden)


def test_other_groups_see_identical_noise_when_one_count_changes():
    base, changed = tiny_recipe(), more_hidden(tiny_recipe(), 1, 2)
    a, b = run(base, 5), run(changed, 5)
    target = 'transformer.h.1.mlp.c_fc.weight'
    assert not torch.equal(a[target], b[target])
    for name in a:
        if name != target:
            assert torch.equal(a[name], b[name]), f'{name} changed when only hidden.1 got more draws'


def test_stock_generator_does_not_isolate_groups():
    """The control: without streams, the same change moves later groups' estimates."""
    a, b = run(tiny_recipe(), None), run(more_hidden(tiny_recipe(), 1, 2), None)
    assert not torch.equal(a['transformer.h.2.mlp.c_fc.weight'], b['transformer.h.2.mlp.c_fc.weight'])


def test_extra_draws_extend_the_same_stream():
    small, large = {}, {}
    run(tiny_recipe(), 5, log=small)
    run(more_hidden(tiny_recipe(), 1, 4), 5, log=large)
    key = 'transformer.h.1.mlp.c_fc'
    chunks = tiny_recipe().hidden[1] // tiny_recipe().nrep
    assert len(small[key]) == chunks and len(large[key]) == chunks + 2
    for i in range(chunks):
        assert torch.equal(small[key][i], large[key][i]), f'chunk {i} differs'


def test_groups_get_independent_streams():
    log = {}
    run(tiny_recipe(), 5, log=log)
    # groups with the same noise shape must not share a stream
    assert log['transformer.h.0.mlp.c_proj'][0].shape == log['transformer.h.1.mlp.c_proj'][0].shape
    assert not torch.equal(log['transformer.h.0.mlp.c_proj'][0], log['transformer.h.1.mlp.c_proj'][0])
    assert not torch.equal(log['o@0'][0], log['o@1'][0])


def test_same_value_repeats_and_a_new_value_changes_the_noise():
    a, b, c = run(tiny_recipe(), 5), run(tiny_recipe(), 5), run(tiny_recipe(), 6)
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert not torch.equal(a['transformer.h.0.mlp.c_fc.weight'], c['transformer.h.0.mlp.c_fc.weight'])


def test_streams_ignore_the_constructor_seed_but_off_does_not():
    assert all(torch.equal(x, y) for x, y in zip(run(tiny_recipe(), 5, seed=1).values(),
                                                 run(tiny_recipe(), 5, seed=2).values()))
    off1, off2 = run(tiny_recipe(), None, seed=1), run(tiny_recipe(), None, seed=2)
    assert not torch.equal(off1['lm_head.weight'], off2['lm_head.weight'])


def test_off_leaves_the_stock_generator_untouched():
    """noise_streams=None must not reseed: the stock estimate equals one where reseed does nothing at all."""
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    stock = DUST(model, tiny_recipe(), seed=7)
    stripped = DUST(make_model(CONFIG, torch.device('cpu'), seed=0), tiny_recipe(), seed=7)
    stripped.reseed = lambda group: None
    try:
        a, _, _ = stock.estimate(*batch())
        b, _, _ = stripped.estimate(*batch())
    finally:
        stock.close()
        stripped.close()
    assert all(torch.equal(a[n], b[n]) for n in a)


@pytest.mark.parametrize('kwargs', [dict(multiplex='hadamard'), dict(local_horizon=2)])
def test_unsupported_modes_refuse(kwargs):
    model = make_model(CONFIG, torch.device('cpu'), seed=0)
    recipe = tiny_recipe()
    estimator = DUST(model, replace(recipe, hidden=list(recipe.writers)), seed=7, **kwargs)
    estimator.noise_streams = 5
    try:
        with pytest.raises(ValueError, match='noise_streams'):
            estimator.estimate(*batch())
    finally:
        estimator.close()
