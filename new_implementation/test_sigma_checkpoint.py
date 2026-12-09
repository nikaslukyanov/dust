import pytest
import torch

from dust import make_optimizer

from test_sigma_control import EMA, data, estimator
from toy import TOY_CONFIG, toy_recipe


def test_training_resume_restores_controller_rng_optimizer_and_logs(tmp_path):
    from dust import train
    from toy import toy_data

    training, validation, _ = toy_data(3, batch=1, held_out=2)
    opts = dict(eval_interval=1, batch_size=1, checkpoint_interval=1, sigma=EMA, echo=lambda _: None)
    straight, resumed = tmp_path / 'straight', tmp_path / 'resumed'
    uninterrupted = train(TOY_CONFIG, toy_recipe(), training, validation, None, straight, steps=3, **opts)
    train(TOY_CONFIG, toy_recipe(), training, validation, None, resumed, steps=1, **opts)
    continued = train(TOY_CONFIG, toy_recipe(), training, validation, None, resumed, steps=3,
                      resume=True, probe_interval=1, **opts)
    states = [torch.load(folder / 'state.pt', weights_only=False) for folder in (straight, resumed)]

    def assert_equal(actual, expected):
        if isinstance(actual, torch.Tensor):
            assert torch.equal(actual, expected)
        elif isinstance(actual, dict):
            assert actual.keys() == expected.keys()
            for key in actual:
                assert_equal(actual[key], expected[key])
        elif isinstance(actual, list):
            for left, right in zip(actual, expected, strict=True):
                assert_equal(left, right)
        else:
            assert actual == expected

    for key in ('model', 'optimizer', 'generator', 'torch_rng', 'sigma'):
        assert_equal(states[0][key], states[1][key])
    assert states[0]['sigma']['controller']['position'] == 3
    for original, recovered in zip(uninterrupted['history'][1:], continued['history'][1:], strict=True):
        for key in ('train_loss', 'val_loss', 'sigma', 'draws', 'flops_executed'):
            assert original[key] == recovered[key]


@pytest.mark.parametrize('source, target', [(EMA, None), (None, EMA), (EMA, dict(EMA, low=0.2))])
def test_checkpoint_rejects_incompatible_sigma_before_mutating_model(tmp_path, data, source, target):
    from checkpoint import load_state, save_state

    run = estimator(source)
    optimizer = make_optimizer(run.model, run.settings)
    run.step(*data, optimizer)
    path = tmp_path / 'state.pt'
    save_state(path, model=run.model, optimizer=optimizer, estimator=run, step=1)
    other = estimator(target)
    prior = next(other.model.parameters()).clone()
    with pytest.raises(ValueError, match='sigma'):
        load_state(path, model=other.model, optimizer=make_optimizer(other.model, other.settings), estimator=other)
    assert torch.equal(next(other.model.parameters()), prior)


def test_probe_preserves_an_estimate_waiting_for_apply(data):
    from run_metrics import gradient_probe

    run = estimator(EMA)
    run.estimate(*data)
    before, pending = run.sigma.state_dict(), run.pending_sigma_record
    rng = run.generator.get_state().clone()
    gradient_probe(run, *data, seeds=(1, 2))
    assert run.sigma.state_dict() == before
    assert run.pending_sigma_record == pending
    assert torch.equal(run.generator.get_state(), rng)


def test_checkpoint_rejects_pending_transition_and_wrong_position(tmp_path, data):
    from checkpoint import load_state, save_state

    run = estimator(EMA)
    optimizer = make_optimizer(run.model, run.settings)
    arguments = dict(model=run.model, optimizer=optimizer, estimator=run)
    path = tmp_path / 'state.pt'

    gradients, valid, _ = run.estimate(*data)
    with pytest.raises(ValueError, match='pending sigma'):
        save_state(path, step=0, **arguments)
    assert not path.exists()
    run.apply(gradients, valid, optimizer)
    with pytest.raises(ValueError, match='sigma.*position'):
        save_state(path, step=0, **arguments)
    save_state(path, step=1, **arguments)
    corrupt = torch.load(path, weights_only=False)
    corrupt['sigma']['controller']['position'] = 2
    with pytest.raises(ValueError, match='sigma'):
        load_state(path, state=corrupt, **arguments)


@pytest.mark.parametrize('changed', ['antithetic', 'fast'])
def test_sigma_resume_rejects_omitted_execution_setting(tmp_path, changed):
    import model as model_module
    from dust import train
    from toy import toy_data

    training, validation, _ = toy_data(2, batch=1)
    options = dict(eval_interval=1, batch_size=1, checkpoint_interval=1, sigma=EMA, echo=lambda _: None)
    initial = dict(antithetic=changed == 'antithetic')
    if changed == 'fast':
        model_module.set_fast(True)
    try:
        train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=1, **options, **initial)
    finally:
        if changed == 'fast':
            model_module.set_fast(False)
    with pytest.raises(ValueError, match=changed):
        train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=2, resume=True, **options)


def test_training_resume_binds_controller_to_committed_log(tmp_path):
    from dust import train
    from toy import toy_data

    training, validation, _ = toy_data(2, batch=1)
    opts = dict(eval_interval=1, batch_size=1, checkpoint_interval=1, sigma=EMA, echo=lambda _: None)
    train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=1, **opts)
    path = tmp_path / 'state.pt'
    state = torch.load(path, weights_only=False)
    block = state['sigma']['controller']['blocks'][0]
    block.update(zero_count=block['valid_count'], ema=1.0, next_sigma=0.4)
    torch.save(state, path)
    with pytest.raises(ValueError, match='sigma.*history'):
        train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=2, resume=True, **opts)
