"""Compatible P3 local attention credit, isolated from full-model references."""
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dust
from accounting import analytic_cost, attention_flops, window_sizes
from model import apply_rotary_emb, has_ve, norm
from run_metrics import dust_update_cost
from toy import TOY_CONFIG, toy_data, toy_recipe

CPU = torch.device('cpu')


def test_exact_local_vjp_matches_independent_masked_attention():
    model = dust.make_model(TOY_CONFIG, CPU, seed=7)
    estimator = dust.DUST(model, toy_recipe(), local_credit='exact')
    rows = toy_data(steps=1, batch=2)[0]
    try:
        with torch.no_grad():
            estimator.capture(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())
        b, t, h, d = 2, TOY_CONFIG.sequence_len, TOY_CONFIG.n_head, TOY_CONFIG.n_embd // TOY_CONFIG.n_head
        targets = {i: torch.randn(b, t, h * d, requires_grad=True) for i in range(TOY_CONFIG.n_layer)}
        found = estimator.exact_local_errors(list(toy_recipe().local), targets)
        for i in range(TOY_CONFIG.n_layer):
            prefix = f'transformer.h.{i}.attn.'
            leaves = {kind: estimator.outputs[prefix + 'c_' + kind].detach().clone()
                      .reshape(b, t, h, d).requires_grad_() for kind in ('q', 'k', 'v')}
            values = leaves['v']
            if has_ve(i, TOY_CONFIG.n_layer):
                leaves['gate'] = estimator.outputs[prefix + 've_gate'].detach().clone().requires_grad_()
                leaves['ve'] = estimator.outputs[f'value_embeds.{i}'].detach().clone().reshape(b, t, h, d).requires_grad_()
                values = values + 2 * leaves['gate'].sigmoid().unsqueeze(-1) * leaves['ve']
            q, k = [norm(apply_rotary_emb(leaves[kind], model.cos[:, :t], model.sin[:, :t])) for kind in ('q', 'k')]
            positions = torch.arange(t)
            lag = positions[:, None] - positions[None, :]
            mask = (lag >= 0) & (lag <= model.window_sizes[i][0])
            scores = torch.einsum('bshd,bthd->bhst', q, k) / d ** 0.5
            out = torch.einsum('bhst,bthd->bshd', scores.masked_fill(~mask, -torch.inf).softmax(-1), values)
            expected = torch.autograd.grad(out, list(leaves.values()), targets[i].detach().reshape(b, t, h, d))
            for kind, error in zip(leaves, expected):
                site = f'value_embeds.{i}' if kind == 've' else prefix + {'q': 'c_q', 'k': 'c_k', 'v': 'c_v', 'gate': 've_gate'}[kind]
                torch.testing.assert_close(found[site], error.reshape(b, t, -1), rtol=2e-5, atol=2e-6)
        assert all(p.grad is None for p in model.parameters())
        assert all(target.grad is None for target in targets.values())
        assert all(not error.requires_grad and error.grad_fn is None for error in found.values())
    finally:
        estimator.close()


def test_exact_estimate_uses_only_hub_errors_without_local_draws(monkeypatch):
    model = dust.make_model(TOY_CONFIG, CPU, seed=2)
    estimator = dust.DUST(model, toy_recipe(), local_credit='exact')
    hubs = {}
    direct, exact = estimator.direct_errors, estimator.exact_local_errors

    def recording_direct(sites, *args, **kwargs):
        errors = direct(sites, *args, **kwargs)
        hubs.update({int(site[2:]): error for site, error in errors.items() if site.startswith('o@')})
        return errors

    def checked_exact(kinds, targets):
        assert targets.keys() == hubs.keys()
        assert all(torch.equal(targets[i], hubs[i]) for i in hubs)
        errors = exact(kinds, targets)
        assert all(p.grad is None for p in model.parameters())
        return errors

    def forbidden(*args, **kwargs):
        raise AssertionError('local stochastic draws or reference helper called')

    monkeypatch.setattr(estimator, 'direct_errors', recording_direct)
    monkeypatch.setattr(estimator, 'exact_local_errors', checked_exact)
    monkeypatch.setattr(estimator, 'local_errors', forbidden)
    monkeypatch.setattr(dust, 'gradient_probe', forbidden)
    rows = toy_data(steps=1, batch=2)[0]
    try:
        gradients, valid, loss = estimator.estimate(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())
        assert gradients.keys() == dict(model.named_parameters()).keys()
        assert valid == 2 * TOY_CONFIG.sequence_len and loss > 0
        assert all(p.grad is None for p in model.parameters())
    finally:
        estimator.close()


def test_exact_cost_zeroes_local_draws_and_charges_vjp():
    settings = toy_recipe()
    gamma = analytic_cost(settings, TOY_CONFIG)
    assert gamma == analytic_cost(settings, TOY_CONFIG, local_credit='gamma')
    for count in ('needed', 'executed'):
        exact = analytic_cost(settings, TOY_CONFIG, local_credit='exact', count=count)
        for kind in settings.local:
            assert exact.draws[kind] == exact.flops_per_group[kind] == 0
        expected = 3 * sum(attention_flops(8 * TOY_CONFIG.sequence_len, w, TOY_CONFIG, count)
                           for w in window_sizes(TOY_CONFIG))
        assert exact.flops_per_group['local_exact'] == expected
        assert exact.population_K == gamma.population_K
    cost = dust_update_cost(settings, TOY_CONFIG, local_credit='exact')
    assert cost['draws'] == analytic_cost(settings, TOY_CONFIG, local_credit='exact').total_draws
    assert cost['flops_executed'] == analytic_cost(settings, TOY_CONFIG, local_credit='exact', count='executed').flops_total


def test_gamma_default_is_unchanged():
    rows = toy_data(steps=1, batch=2)[0]
    estimates = []
    for options in ({}, {'local_credit': 'gamma'}):
        model = dust.make_model(TOY_CONFIG, CPU, seed=5)
        estimator = dust.DUST(model, toy_recipe(), seed=5, **options)
        try:
            estimates.append(estimator.estimate(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())[0])
        finally:
            estimator.close()
    assert all(torch.equal(estimates[0][name], estimates[1][name]) for name in estimates[0])


@pytest.mark.parametrize('mode', ['uniform', 'attention'])
def test_diagnostic_credit_modes_cost_the_same_as_gamma(mode):
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    dust.DUST(model, toy_recipe(), local_credit=mode).close()
    assert (analytic_cost(toy_recipe(), TOY_CONFIG, local_credit=mode)
            == analytic_cost(toy_recipe(), TOY_CONFIG, local_credit='gamma'))


def test_unknown_credit_mode_is_rejected():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    with pytest.raises(ValueError, match='local_credit'):
        dust.DUST(model, toy_recipe(), local_credit='typo')
    with pytest.raises(ValueError, match='local_credit'):
        analytic_cost(toy_recipe(), TOY_CONFIG, local_credit='typo')


def test_exact_real_cpu_training_has_no_reference_or_test_oracle(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('full-model reference helper called')

    for name in ('attention_credit', 'attention_credit_diagnostic', 'gradient_check'):
        poison = ModuleType(name)
        poison.__getattr__ = lambda attr: forbidden()
        monkeypatch.setitem(sys.modules, name, poison)
    monkeypatch.setattr(dust, 'gradient_probe', forbidden)
    training, validation, _ = toy_data(steps=6, held_out=8)
    options = dict(steps=6, eval_interval=3, checkpoint_interval=3, seed=42, device=CPU,
                   probe_interval=0, local_credit='exact', echo=lambda _: None)
    result = dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'run', **options)
    assert result['best_val'] < result['history'][0]['val_loss']
    assert 'test_at_best_val' not in result
    assert result['local_credit'] == 'exact'
    assert json.loads((tmp_path / 'run' / 'config.json').read_text())['local_credit'] == 'exact'
    checkpoint = torch.load(tmp_path / 'run' / 'state.pt', weights_only=False)
    assert checkpoint['extra']['fingerprint']['local_credit'] == 'exact'
    rows = [json.loads(line) for line in (tmp_path / 'run' / 'metrics.jsonl').read_text().splitlines()]
    assert rows[-1]['draws'] == 6 * dust_update_cost(toy_recipe(), TOY_CONFIG, local_credit='exact')['draws']
    options.update(resume=True, local_credit='gamma')
    with pytest.raises(ValueError, match='local_credit'):
        dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'run', **options)


def test_exact_resume_preserves_update_sequence(tmp_path):
    training, validation, _ = toy_data(steps=4, held_out=4)
    options = dict(eval_interval=2, checkpoint_interval=2, device=CPU, local_credit='exact',
                   probe_interval=0, echo=lambda _: None)
    dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'full', steps=4, **options)
    dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'split', steps=2, **options)
    dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'split', steps=4, resume=True, **options)
    full = torch.load(tmp_path / 'full' / 'state.pt', weights_only=False)
    split = torch.load(tmp_path / 'split' / 'state.pt', weights_only=False)
    assert all(torch.equal(full['model'][name], split['model'][name]) for name in full['model'])


def test_default_gamma_is_not_recorded(tmp_path):
    training, validation, _ = toy_data(steps=1, held_out=4)
    result = dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path / 'gamma',
                        steps=1, eval_interval=1, checkpoint_interval=1, echo=lambda _: None)
    assert 'local_credit' not in result
    assert 'local_credit' not in json.loads((tmp_path / 'gamma' / 'config.json').read_text())
    state = torch.load(tmp_path / 'gamma' / 'state.pt', weights_only=False)
    assert 'local_credit' not in state['extra']['fingerprint']
