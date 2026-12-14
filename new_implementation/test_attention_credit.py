"""Priority 3 (attention-aware credit) on the CPU toy model.

Independent truths: autograd (the exact backprop gradient and attention-output error) and the closed-form
expectation of each draw-based credit rule for v. Negative controls: a mismatched target and the A² rule.
"""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, make_model  # noqa: E402
import attention_credit as ac  # noqa: E402
import gradient_check as gc  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402


@pytest.fixture(scope='module')
def setup():
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    reference, _ = gc.reference_gradients(model, x, y)
    valid = (y != -1).sum()
    reference = {name: g * valid for name, g in reference.items()}  # gradient of the summed loss
    targets = ac.exact_targets(model, x, y)
    estimator = DUST(model, toy_recipe(), seed=0)
    with torch.no_grad():
        estimator.capture(x, y)
    yield model, estimator, reference, targets
    estimator.close()


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def test_exact_credit_with_exact_target_is_backprop(setup):
    model, estimator, reference, targets = setup
    found = ac.internal_errors(estimator, 'exact', targets, draws={})
    assert set(found) == set(ac.internal_sites(model.config))
    for name, gradient in found.items():
        torch.testing.assert_close(gradient, reference[name], rtol=1e-4, atol=1e-5, msg=name)


def test_exact_credit_with_wrong_target_is_not_backprop(setup):
    """Negative control: scoring each block against the next block's target must not match."""
    model, estimator, reference, targets = setup
    n = model.config.n_layer
    shifted = {i: targets[(i + 1) % n] for i in range(n)}
    found = ac.internal_errors(estimator, 'exact', shifted, draws={})
    assert max(cosine(found[name], reference[name]) for name in found) < 0.9


def test_uniform_value_expectation_is_the_exact_value_error(setup):
    """E[uniform credit for v] = Aᵀĝ, which is exactly what the closed-form VJP gives for v."""
    model, estimator, _, targets = setup
    exact = estimator.exact_local_errors(['v'], targets)
    for i in range(model.config.n_layer):
        expected = ac.analytic_value_expectations(estimator, targets, i, gamma=0.98)
        torch.testing.assert_close(expected['uniform'], exact[f'transformer.h.{i}.attn.c_v'],
                                   rtol=1e-4, atol=1e-6)
        # The A-weighted rule's expectation is a different vector (A² bias), and gamma's is shrunk.
        assert cosine(expected['attention'], expected['uniform']) < 0.99
        assert expected['gamma'].norm() < expected['uniform'].norm()


@pytest.mark.parametrize('credit', ['gamma', 'uniform', 'attention'])
def test_value_draws_converge_to_their_expectation(setup, credit):
    """Monte Carlo v errors approach the closed-form expectation of their own rule, not the others'."""
    model, estimator, _, targets = setup
    layer, draws = 0, 4096
    torch.manual_seed(0)
    estimator.generator.manual_seed(1)
    found = estimator.local_errors('v', draws, targets, credit=credit)[f'transformer.h.{layer}.attn.c_v']
    expected = ac.analytic_value_expectations(estimator, targets, layer, model_gamma(estimator))
    own = cosine(found, expected[credit])
    assert own > 0.9, (credit, own)
    others = [cosine(found, expected[r]) for r in expected if r != credit]
    assert own > max(others), (credit, own, others)


def model_gamma(estimator):
    return estimator.settings.gamma


def test_exact_training_step_runs_and_matches_estimate_shapes(setup):
    """DUST(local_credit='exact').estimate returns every parameter, with the internals from the VJP."""
    model, _, _, _ = setup
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    stock = DUST(model, toy_recipe(), seed=0)
    exact = DUST(model, toy_recipe(), seed=0, local_credit='exact')
    try:
        with torch.no_grad():
            g_stock, _, _ = stock.estimate(x, y)
            g_exact, _, _ = exact.estimate(x, y)
            # Same noise up to the local phase, so the direct estimates and hub targets agree exactly.
            for layer in range(model.config.n_layer):
                torch.testing.assert_close(exact.targets[layer], stock.targets[layer])
            replay = exact.exact_local_errors(list(toy_recipe().local), exact.targets)
    finally:
        stock.close()
        exact.close()
    assert set(g_stock) == set(g_exact)
    for site, error in replay.items():
        torch.testing.assert_close(g_exact[site + '.weight'], exact.reassemble(site, error))


def test_exact_credit_cost_matches_the_flop_counter(setup):
    """analytic_cost's local_exact charge equals the FLOPs PyTorch executes in exact_local_errors."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode
    from accounting import analytic_cost

    model, estimator, _, targets = setup
    # The default CPU SDPA backend does not report FLOPs; the math backend runs the same matmuls visibly.
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        estimator.exact_local_errors(list(toy_recipe().local), targets)
    cost = analytic_cost(toy_recipe(), model.config, batch=estimator.batch, count='executed', local_credit='exact')
    assert cost.flops_per_group['local_exact'] == counter.get_total_flops()
    assert all(cost.draws[g] == 0 and cost.flops_per_group[g] == 0 for g in ('q', 'v', 'gate', 'k', 've'))
    stock = analytic_cost(toy_recipe(), model.config, batch=estimator.batch, count='executed')
    assert 'local_exact' not in stock.flops_per_group and stock.draws['v'] > 0


def test_zero_local_draws_freeze_the_attention_internals(setup):
    """--local-scale 0: the internals get an exact zero estimate; everything before the local phase is unchanged."""
    from dataclasses import replace
    from accounting import analytic_cost

    model, _, _, _ = setup
    training, _, _ = toy_data(4, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    zero_recipe = replace(toy_recipe(), local={kind: 0 for kind in toy_recipe().local})
    stock = DUST(model, toy_recipe(), seed=0)
    zero = DUST(model, zero_recipe, seed=0)
    try:
        with torch.no_grad():
            g_stock, _, _ = stock.estimate(x, y)
            g_zero, _, _ = zero.estimate(x, y)
            for layer in range(model.config.n_layer):
                torch.testing.assert_close(zero.targets[layer], stock.targets[layer])
    finally:
        stock.close()
        zero.close()
    internal = [name for name in g_stock if any(s in name for s in ('attn.c_q', 'attn.c_k', 'attn.c_v',
                                                                     'attn.ve_gate', 'value_embeds'))]
    assert internal and set(g_stock) == set(g_zero)
    for name in internal:
        assert torch.count_nonzero(g_zero[name]) == 0
        assert torch.count_nonzero(g_stock[name]) > 0  # negative control: stock draws do move them
    assert torch.count_nonzero(g_zero['lm_head.weight']) > 0

    cost_stock = analytic_cost(toy_recipe(), model.config, batch=8)
    cost_zero = analytic_cost(zero_recipe, model.config, batch=8)
    local = ('q', 'v', 'gate', 'k', 've')
    assert all(cost_zero.draws[g] == 0 and cost_zero.flops_per_group[g] == 0 for g in local)
    saved = sum(cost_stock.flops_per_group[g] for g in local)
    assert saved > 0
    assert cost_zero.flops_total == pytest.approx(cost_stock.flops_total - saved)
