from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from dust import DUST, make_model, make_optimizer
from toy import TOY_CONFIG, toy_recipe, toy_sequences


EMA = dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1, minimum_valid_observations=1)
HIDDEN = 'transformer.h.0.mlp.c_fc'


def estimator(sigma=None, *, settings=None, **kwargs):
    model = make_model(TOY_CONFIG, torch.device('cpu'), 42)
    return DUST(model, settings or toy_recipe(), seed=91, sigma=sigma, **kwargs)


@pytest.fixture
def data():
    rows = toy_sequences(1, seed=3)
    return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def test_fixed_stock_equivalence_and_work(data):
    stock = estimator()
    fixed = estimator(dict(kind='fixed', scales=[0.2] * 4))
    gradients = []
    for run in (stock, fixed):
        with patch.object(run, 'losses', wraps=run.losses) as calls:
            gradient, _, loss = run.estimate(*data)
            gradients.append((gradient, loss, calls.call_count))
    baseline, explicit = gradients
    assert baseline[1:] == explicit[1:]
    assert baseline[0].keys() == explicit[0].keys()
    assert all(torch.equal(value, explicit[0][name]) for name, value in baseline[0].items())
    assert torch.equal(stock.generator.get_state(), fixed.generator.get_state())
    stock_optimizer, fixed_optimizer = [make_optimizer(run.model, run.settings) for run in (stock, fixed)]
    stock.step(*data, stock_optimizer)
    fixed.step(*data, fixed_optimizer)
    assert all(torch.equal(value, fixed.model.state_dict()[name]) for name, value in stock.model.state_dict().items())
    assert stock.sigma_record is None
    assert [block['zero_count'] for block in fixed.sigma_record] == [None] * 4


def test_adaptive_initial_estimate_uses_stock_draws(data):
    stock, adaptive = estimator(), estimator(EMA)
    work = []
    gradients = []
    for run in (stock, adaptive):
        with patch.object(run, 'losses', wraps=run.losses) as calls:
            gradients.append(run.estimate(*data)[0])
            work.append(calls.call_count)
    assert work[0] == work[1]
    assert all(torch.equal(value, gradients[1][name]) for name, value in gradients[0].items())
    assert torch.equal(stock.generator.get_state(), adaptive.generator.get_state())
    assert [block['draws'] for block in adaptive.pending_sigma_record] == adaptive.settings.hidden


def supply_hidden_rewards(run, rewards):
    losses, noise = run.losses, run.noise
    captured = []

    def record_noise(*args, **kwargs):
        nonlocal drawn
        drawn = noise(*args, **kwargs)
        return drawn

    def use_rewards(x, y, resume=None, streams=None):
        if HIDDEN not in run.jitter:
            return losses(x, y, resume, streams)
        reward = next(rewards).to(run.clean_loss)
        captured.append((drawn.clone(), run.jitter[HIDDEN].clone()))
        return run.clean_loss.repeat(run.settings.nrep, 1) - reward

    drawn = None
    return patch.multiple(run, noise=record_noise, losses=use_rewards), captured


def test_fixed_hidden_injection_and_normalization(data):
    run = estimator(dict(kind='fixed', scales=[0.4, 0.2, 0.1, 0.2]))
    reward = torch.tensor([[2.0], [0.0]]).expand(2, data[0].shape[1])
    intervention, captures = supply_hidden_rewards(run, iter([reward, reward]))
    with intervention:
        gradient, _, _ = run.estimate(*data)
    assert len(captures) == 2
    assert all(torch.equal(jitter, 0.4 * noise) for noise, jitter in captures)
    first, second = (noise for noise, _ in captures)
    centered_reward = torch.tensor([1.0, -1.0])[:, None, None]
    error = -(centered_reward * (first + second)).sum(0) / (4 * 0.4)
    expected = error.T @ run.inputs[HIDDEN][0]
    torch.testing.assert_close(gradient[HIDDEN + '.weight'], expected)


def test_controller_counts_before_centering_and_updates_only_next_estimate(data):
    run = estimator(EMA)
    x, y = data
    y = y.clone()
    y[:, 3:] = -1
    zero = torch.zeros(2, x.shape[1])
    mixed = zero.clone()
    mixed[:, :3] = torch.tensor([[0., 0., 4.], [0., 2., 4.]])
    nonzero = torch.ones_like(zero)
    intervention, captures = supply_hidden_rewards(run, iter([mixed, nonzero, zero, zero, zero, zero]))
    with intervention:
        run.estimate(x, y)
        first = run.commit_sigma()[0]
        assert (first['zero_count'], first['valid_count'], first['ema']) == (3, 12, 0.25)
        assert (first['used_sigma'], first['next_sigma'], first['prior_ema']) == (0.2, 0.1, None)
        run.estimate(x, y)
        second = run.commit_sigma()[0]
        assert (second['ema'], second['used_sigma'], second['next_sigma']) == (0.625, 0.1, 0.1)
        run.estimate(x, y)
        third = run.commit_sigma()[0]
    assert (third['ema'], third['used_sigma'], third['next_sigma']) == (0.8125, 0.1, 0.2)
    assert [torch.equal(jitter, scale * noise) for (noise, jitter), scale in
            zip(captures, (0.2, 0.2, 0.1, 0.1, 0.1, 0.1), strict=True)] == [True] * 6


def test_bounds_empty_observations_and_failed_update(data):
    run = estimator(EMA)
    optimizer = make_optimizer(run.model, run.settings)
    zeros = torch.zeros(2, data[0].shape[1])
    intervention, _ = supply_hidden_rewards(run, iter([zeros] * 12))
    before = run.sigma.state_dict()
    with intervention, patch.object(optimizer, 'step', side_effect=RuntimeError('failed update')):
        with pytest.raises(RuntimeError, match='failed update'):
            run.step(*data, optimizer)
        assert run.sigma.state_dict() == before
        assert run.pending_sigma_record is None
    with intervention:
        used = []
        for _ in range(3):
            run.estimate(*data)
            used.append(run.commit_sigma()[0])
        x, y = data
        run.estimate(x, torch.full_like(y, -1))
        empty = run.commit_sigma()[0]
    assert [row['used_sigma'] for row in used] == [0.2, 0.4, 0.4]
    assert (empty['valid_count'], empty['zero_count'], empty['ema'], empty['next_sigma']) == (0, 0, 1., 0.4)


def test_rejects_nonfinite_valid_rewards_and_discards_pending(data):
    run = estimator(EMA)
    zeros = torch.zeros(2, data[0].shape[1])
    with supply_hidden_rewards(run, iter([zeros, zeros]))[0]:
        run.estimate(*data)
    assert run.pending_sigma_record is not None
    invalid = zeros.clone()
    invalid[0, 0] = float('nan')
    with supply_hidden_rewards(run, iter([invalid, zeros]))[0], pytest.raises(FloatingPointError):
        run.estimate(*data)
    assert run.pending_sigma_record is None
    assert run.sigma.state_dict()['position'] == 0


@pytest.mark.parametrize('sigma, options', [
    (dict(kind='fixed', scales=[0.2] * 3), {}),
    (dict(kind='fixed', scales=[0.3] * 4), {}),
    (dict(EMA, low=0.8), {}),
    (EMA, dict(multiplex='hadamard')),
    (EMA, dict(local_horizon=2)),
    (EMA, dict(world=2)),
    (EMA, dict(settings=replace(toy_recipe(), hidden=[0] * 4))),
])
def test_invalid_or_unsupported_settings(sigma, options):
    with pytest.raises(ValueError, match='sigma'):
        estimator(sigma, **options)


def test_probe_context_cannot_advance_committed_history(data):
    run = estimator(EMA)
    before = run.sigma_state_dict()
    with run.preserve_estimation_state():
        run.estimate(*data)
        run.commit_sigma()
        assert run.sigma.state_dict()['position'] == 1
    assert run.sigma_state_dict() == before


def test_changed_chunk_size_cannot_silently_drop_hidden_draws(data):
    run = estimator(EMA)
    run.settings = replace(run.settings, nrep=3)
    with pytest.raises(ValueError, match='sigma'):
        run.estimate(*data)


@pytest.mark.parametrize('field, bad', [('block', False), ('draws', 4.0), ('ema', False)])
def test_state_rejects_boolean_and_float_substitutions(data, field, bad):
    run = estimator(EMA)
    zeros = torch.zeros(2, data[0].shape[1])
    with supply_hidden_rewards(run, iter([zeros + 1, zeros + 1]))[0]:
        run.estimate(*data)
        run.commit_sigma()
    state = run.sigma_state_dict()
    state['controller']['blocks'][0][field] = bad
    with pytest.raises(ValueError, match='sigma'):
        run.load_sigma_state_dict(state)
