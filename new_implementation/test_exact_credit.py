"""Exact credit inside a block (--exact) and the oracle / freeze diagnostic, on the CPU toy model.

Independent truth: autograd. Each closed-form map, fed the exact writer error, must reproduce the
backprop gradient of the weights it replaces draws for; fed another block's error it must not.
"""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, make_model, make_optimizer  # noqa: E402
import gradient_check as gc  # noqa: E402
from groups import param_group  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402


def site_errors(estimator, sites):
    """Exact d(summed loss) / d(site output) by autograd, through the estimator's own jitter hooks."""
    b, t = estimator.batch, estimator.length
    width = lambda s: estimator.model.config.n_embd if s.startswith('o@') else estimator.outputs[s].shape[-1]
    leaves = {s: torch.zeros(b, t, width(s), requires_grad=True) for s in sites}
    estimator.jitter = leaves
    try:
        with torch.enable_grad():
            loss = estimator.losses(estimator.x, estimator.y).sum()
            found = torch.autograd.grad(loss, list(leaves.values()))
    finally:
        estimator.jitter = {}
    return dict(zip(sites, found))


@pytest.fixture(scope='module')
def setup():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    reference, _ = gc.reference_gradients(model, x, y)
    valid = (y != -1).sum()
    reference = {name: g * valid for name, g in reference.items()}  # gradient of the summed loss
    estimator = DUST(model, toy_recipe(), seed=0)
    with torch.no_grad():
        estimator.capture(x, y)
    layers = range(model.config.n_layer)
    writers = site_errors(estimator, [f'transformer.h.{i}.{half}.c_proj' for i in layers for half in ('attn', 'mlp')])
    yield model, estimator, reference, writers
    estimator.close()


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def test_exact_head_error_is_backprop_at_the_stock_estimates_size(setup):
    """Backprop's direction exactly, scaled by 1 - 1 / batch like the expectation of head_error."""
    model, estimator, reference, _ = setup
    found = estimator.reassemble('lm_head', estimator.exact_head_error())
    torch.testing.assert_close(found, reference['lm_head.weight'] * (1 - 1 / estimator.batch), rtol=1e-4, atol=1e-5)


def test_stock_head_estimate_has_that_size_on_average(setup):
    """The reason for the factor: the mean of many stock head estimates projects on backprop's gradient
    with coefficient 1 - 1 / batch (0.875 at batch 8), not 1."""
    model, estimator, reference, _ = setup
    state = estimator.generator.get_state()
    with torch.no_grad():
        mean = sum(estimator.reassemble('lm_head', estimator.head_error(estimator.settings.head))
                   for _ in range(30)) / 30
    estimator.generator.set_state(state)
    truth = reference['lm_head.weight'].double()
    size = (mean.double() * truth).sum() / truth.pow(2).sum()
    assert abs(size.item() - (1 - 1 / estimator.batch)) < 0.04


def test_exact_head_error_ignores_masked_targets(setup):
    model, estimator, _, _ = setup
    kept = estimator.y
    try:
        estimator.y = kept.clone()
        estimator.y[0, :3] = -1
        error = estimator.exact_head_error()
    finally:
        estimator.y = kept
    assert error[0, :3].abs().max() == 0 and error[0, 3:].abs().max() > 0


def test_hidden_from_exact_writer_error_is_backprop(setup):
    model, estimator, reference, writers = setup
    for layer in range(model.config.n_layer):
        site = f'transformer.h.{layer}.mlp.c_fc'
        error = estimator.hidden_from_writer(layer, writers[f'transformer.h.{layer}.mlp.c_proj'])
        torch.testing.assert_close(estimator.reassemble(site, error), reference[site + '.weight'],
                                   rtol=1e-4, atol=1e-5, msg=site)


def test_hidden_from_another_blocks_writer_error_is_not_backprop(setup):
    """Negative control: the next block's writer error must not reproduce this block's gradient."""
    model, estimator, reference, writers = setup
    n = model.config.n_layer
    worst = 0.0
    for layer in range(n):
        site = f'transformer.h.{layer}.mlp.c_fc'
        error = estimator.hidden_from_writer(layer, writers[f'transformer.h.{(layer + 1) % n}.mlp.c_proj'])
        worst = max(worst, cosine(estimator.reassemble(site, error), reference[site + '.weight']))
    assert worst < 0.9


def test_hub_from_exact_writer_error_is_the_attention_output_error(setup):
    model, estimator, _, writers = setup
    hubs = site_errors(estimator, [f'o@{layer}' for layer in range(model.config.n_layer)])
    for layer in range(model.config.n_layer):
        found = estimator.hub_from_writer(layer, writers[f'transformer.h.{layer}.attn.c_proj'])
        torch.testing.assert_close(found, hubs[f'o@{layer}'], rtol=1e-4, atol=1e-6, msg=f'o@{layer}')


def test_exact_parts_take_no_draws_and_fill_every_gradient():
    """With all three parts exact the estimate has every parameter, and noise is drawn only for the
    writers, the embedding and the scalars (the attention internals use exact local credit)."""
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    estimator = DUST(model, toy_recipe(), seed=0, local_credit='exact', exact=('head', 'hidden', 'hubs'))
    shapes, draw = [], estimator.noise
    estimator.noise = lambda *shape, **kwargs: shapes.append(shape) or draw(*shape, **kwargs)
    with torch.no_grad():
        gradients, _, _ = estimator.estimate(x, y)
    estimator.close()
    assert set(gradients) == {name for name, _ in model.named_parameters()}
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in gradients.values())
    widths = {shape[-1] for shape in shapes}
    assert 4 * model.config.n_embd not in widths and 256 not in widths  # no hidden draws, no head slabs
    assert all(targets.abs().max() > 0 for targets in estimator.targets.values())


def test_exact_parts_are_validated():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    with pytest.raises(ValueError):
        DUST(model, toy_recipe(), exact=('writers',))
    with pytest.raises(ValueError):
        DUST(model, toy_recipe(), exact=('hidden',), multiplex='hadamard')
    with pytest.raises(ValueError):
        DUST(model, toy_recipe(), oracle=('head',), frozen=('head',))


def test_oracle_and_frozen_groups_override_only_their_gradients():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    reference, _ = gc.reference_gradients(model, x, y)
    plain = DUST(model, toy_recipe(), seed=0)
    with torch.no_grad():
        expected, valid, _ = plain.estimate(x, y)
    plain.close()
    estimator = DUST(model, toy_recipe(), seed=0, oracle=('hidden',), frozen=('q', 'k'))
    with torch.no_grad():
        gradients, valid, _ = estimator.estimate(x, y)
        estimator.override(gradients, valid, x, y)
    estimator.close()
    for name, gradient in gradients.items():
        group = param_group(name)
        if group == 'hidden':  # scaled to the direct draws' expected size, 1 - 1 / nrep
            torch.testing.assert_close(gradient / valid, reference[name] * 0.5, rtol=1e-5, atol=1e-7, msg=name)
        elif group in ('q', 'k'):
            assert gradient.abs().max() == 0, name
        else:
            torch.testing.assert_close(gradient, expected[name], msg=name)


def test_frozen_group_does_not_move_in_a_step():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    settings = toy_recipe()
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    before = {name: p.clone() for name, p in model.named_parameters()}
    estimator = DUST(model, settings, seed=0, frozen=('hidden', 'head'))
    estimator.step(x, y, make_optimizer(model, settings))
    estimator.close()
    for name, parameter in model.named_parameters():
        moved = not torch.equal(parameter, before[name])
        assert moved == (param_group(name) not in ('hidden', 'head')), name


def pooled_setup(warm=0, **options):
    from toy import toy_data as data
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    settings = toy_recipe()
    training, validation, _ = data(8, 8)
    estimator = DUST(model, settings, seed=0, reward_baseline='running', **options)
    optimizer = make_optimizer(model, settings)
    for i in range(warm):
        rows = training[i * 8:(i + 1) * 8]
        estimator.step(rows[:, :-1].contiguous(), rows[:, 1:].contiguous(), optimizer)
    return model, estimator, validation[:8, :-1].contiguous(), validation[:8, 1:].contiguous()


def test_half_estimates_average_to_the_error():
    """direct_errors(parts=...) returns the same kind of error, and its two halves average to it."""
    model, estimator, x, y = pooled_setup()
    sites = ['transformer.h.0.attn.c_proj', 'transformer.h.0.mlp.c_proj']
    parts = {}
    with torch.no_grad():
        estimator.capture(x, y)
        errors = estimator.direct_errors(sites, 4, 0.2, 0, parts=parts)
    estimator.close()
    for site in sites:
        first, second = parts[site]
        torch.testing.assert_close((first + second) / 2, errors[site], rtol=1e-5, atol=1e-6)
        assert not torch.equal(first, second)


def test_pooling_raises_the_cosine_of_the_stream_gradients():
    """On the same weights, over 8 noise seeds: pooled writer gradients are closer to backprop than
    the plain ones, and with exact hidden / hubs the hidden and attention ones follow.
    The pooling weights are fitted on two training batches first, without moving the model."""
    from toy import toy_data as data
    training = data(8, 8)[0]

    def cosines(**options):
        model, estimator, x, y = pooled_setup(**options)
        if estimator.pool:
            with torch.no_grad():
                for rows in (training[:8], training[8:16]):
                    estimator.estimate(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())
        reference, _ = gc.reference_gradients(model, x, y)
        found = {}
        for seed in range(8):
            with estimator.preserve_estimation_state():
                estimate, _ = gc.estimate_gradients(estimator, x, y, seed=seed)
            for group, values in gc.compare(reference, estimate)['per_group'].items():
                found[group] = found.get(group, 0) + values['cosine'] / 8
        estimator.close()
        return found
    exact = dict(exact=('head', 'hidden', 'hubs'), local_credit='exact')
    plain, pooled = cosines(**exact), cosines(pool=True, **exact)
    for group in ('writers', 'hidden', 'q', 'v'):
        assert pooled[group] > plain[group] + 0.05, (group, plain[group], pooled[group])
    assert pooled['embedding'] > plain['embedding'] - 0.03  # the toy's embedding gains little; it must not lose


def test_probe_does_not_change_the_pooling_statistics():
    model, estimator, x, y = pooled_setup(warm=2, pool=True)
    before = tuple(t.clone() for t in estimator.pool_state)
    with estimator.preserve_estimation_state():
        gc.estimate_gradients(estimator, x, y, seed=0)
    estimator.close()
    assert all(torch.equal(a, b) for a, b in zip(before, estimator.pool_state))


def test_pooled_estimate_has_every_gradient_and_keeps_usable_sites():
    model, estimator, x, y = pooled_setup(pool=True)
    with torch.no_grad():
        gradients, _, _ = estimator.estimate(x, y)
    estimator.close()
    assert set(gradients) == {name for name, _ in model.named_parameters()}
    assert all(torch.isfinite(g).all() for g in gradients.values())
    assert 0 < estimator.pool_usable <= 2 * model.config.n_layer + 1


def test_pooling_needs_independent_draws():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    with pytest.raises(ValueError):
        DUST(model, toy_recipe(), pool=True)  # the chunk-mean baseline ties a chunk's draws together
    with pytest.raises(ValueError):
        DUST(model, toy_recipe(), pool=True, reward_baseline='running', antithetic=True)
