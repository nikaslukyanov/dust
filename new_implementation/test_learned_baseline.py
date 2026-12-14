"""CPU checks of the learned baseline prior (Priority 4): --reward-baseline prior, the fit and the tools.

- The estimator: pseudo-count 0 is P2's running baseline bit for bit, a huge pseudo-count with a zero
  prior is the clean baseline, the estimate stays unbiased for a right and for a wrong prior, and a
  right prior lowers its variance.
- The features and the ridge fit from sufficient statistics.
- reward_tape.py end to end on the toy model, and training with a prior (fingerprint, resume).

Run: python -m pytest new_implementation/test_learned_baseline.py
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dust  # noqa: E402  (imports after the sys.path shim above)
import reward_tape  # noqa: E402
from learned_baseline import (  # noqa: E402
    CONSTANT, FEATURES, TOKEN, BaselineModel, OracleBaseline, fit, group_key, token_features,
)
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402

CPU = torch.device('cpu')
DATA = toy_data(steps=8)
SITE = 'transformer.h.0.mlp.c_fc'


def batch(rows=4):
    tokens = DATA[1][:rows]
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def flat_model(kappa, weight=0.0, features=TOKEN):
    """A prior with the same weights for every toy group."""
    keys = [f'{kind}.{layer}' for kind in ('writers', 'hidden', 'hub') for layer in range(TOY_CONFIG.n_layer)]
    groups = {key: dict(weights=[weight] * len(features), kappa=kappa) for key in keys + ['embedding']}
    return BaselineModel(features, [0.0] * len(features), [1.0] * len(features), groups)


def estimate(reward_baseline, baseline_model=None, seed=3):
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, toy_recipe(scale=2), seed=seed, reward_baseline=reward_baseline,
                          baseline_model=baseline_model)
    try:
        return estimator.estimate(*batch())[0]
    finally:
        estimator.close()


def test_group_keys():
    assert group_key(['transformer.h.3.attn.c_proj', 'transformer.h.3.mlp.c_proj']) == 'writers.3'
    assert group_key(['transformer.h.0.mlp.c_fc']) == 'hidden.0'
    assert group_key(['o@5']) == 'hub.5'
    assert group_key(['transformer.wte']) == 'embedding'


def test_zero_pseudo_count_is_the_running_baseline():
    running = estimate('running')
    for model in (flat_model(0.0, weight=0.7), BaselineModel(TOKEN, [0.0] * 9, [1.0] * 9, {})):
        found = estimate('prior', model)
        assert all(torch.equal(found[name], value) for name, value in running.items())
    assert not torch.equal(estimate('prior', flat_model(4.0, weight=0.7))[SITE + '.weight'], running[SITE + '.weight'])


def test_heavy_zero_prior_is_the_clean_baseline():
    clean, found = estimate('clean'), estimate('prior', flat_model(1e12))
    for name, value in clean.items():
        assert torch.allclose(found[name], value, rtol=1e-4, atol=1e-7), name


def test_prior_needs_a_model_and_plain_draws():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    with pytest.raises(ValueError, match='baseline_model'):
        dust.DUST(model, toy_recipe(), reward_baseline='prior')
    with pytest.raises(ValueError, match='baseline_model'):
        dust.DUST(model, toy_recipe(), reward_baseline='running', baseline_model=flat_model(1.0))
    with pytest.raises(ValueError, match='plain independent'):
        dust.DUST(model, toy_recipe(scale=2), reward_baseline='prior', baseline_model=flat_model(1.0),
                  multiplex='hadamard')


def test_tape_does_not_change_the_estimate():
    plain = estimate('running')
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, toy_recipe(scale=2), seed=3, reward_baseline='running')
    seen = []
    estimator.reward_tape = lambda key, sigma, reward: seen.append((key, sigma, tuple(reward.shape)))
    try:
        taped = estimator.estimate(*batch())[0]
    finally:
        estimator.close()
    assert all(torch.equal(taped[name], value) for name, value in plain.items())
    assert {key for key, _, _ in seen} >= {'writers.0', 'hidden.3', 'hub.1', 'embedding'}
    assert all(shape[0] == 2 for _, _, shape in seen)


# ---- unbiasedness and variance on a loss with a known gradient ------------------------------------------

class Stub:
    """A prior that returns a fixed per-token level."""

    def __init__(self, level, kappa):
        self.level, self.kappa = level, kappa

    def predict(self, key, sigma, features):
        return self.level, self.kappa


def synthetic(reward_baseline, prior=None, *, seed=0, width=6, length=3, curvature=4.0):
    """Per token, loss = clean + <g_t, jitter_t> + curvature |jitter_t|^2: mean reward -curvature sigma^2 d."""
    settings = dust.Recipe(writers=[8] * 4, hidden=[8] * 4, hubs=[8] * 4, embedding=8, head=128,
                           local=dict(q=8, v=8, gate=8, k=8, ve=8), nrep=2, lr=0.1, momentum=0.9)
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, settings, seed=seed, suffix=False, reward_baseline=reward_baseline,
                          baseline_model=prior)
    estimator.close()
    estimator.batch, estimator.length = 1, length
    estimator.x = estimator.y = torch.zeros(1, length, dtype=torch.long)
    estimator.clean_loss = torch.zeros(1, length)
    estimator.outputs[SITE] = torch.zeros(1, length, width)
    gradient = torch.randn(length, width, generator=torch.Generator().manual_seed(2))

    def losses(x, y, resume):
        jitter = estimator.jitter[SITE]
        return (jitter * gradient).sum(-1) + curvature * jitter.square().sum(-1)

    estimator.losses = losses
    return estimator, gradient


def test_prior_is_unbiased_and_a_right_prior_cuts_variance():
    draws, sigma, reps, width, curvature = 8, 0.2, 600, 6, 4.0
    level = torch.full((1, 3), -curvature * sigma ** 2 * width)  # the true mean reward
    arms = dict(clean=('clean', None), running=('running', None), right=('prior', Stub(level, 64.0)),
                wrong=('prior', Stub(-3 * level, 2.0)))
    samples = {}
    for name, (baseline, prior) in arms.items():
        estimator, gradient = synthetic(baseline, prior, seed=11)
        samples[name] = torch.stack([estimator.direct_errors([SITE], draws, sigma)[SITE][0]
                                     for _ in range(reps)]).double()
    target = 0.5 * gradient.double()  # (1 - 1/nrep) g: the expectation of every arm
    spread = {name: (values - target).square().sum((1, 2)).mean().item() for name, values in samples.items()}
    for name, values in samples.items():
        error = (values.mean(0) - target).norm().item()
        assert error < 4 * (spread[name] / reps) ** 0.5, f'{name}: mean off by {error:.3f}'
    assert spread['right'] < 0.8 * spread['clean']
    assert spread['right'] < spread['running']


def test_prior_baseline_by_hand():
    """Chunk k is centered on (kappa * prior + rewards of chunks before k) / (kappa + their count)."""
    draws, sigma, kappa, nrep = 8, 0.2, 3.0, 2
    level = torch.tensor([[0.1, -0.2, 0.05]])
    estimator, _ = synthetic('prior', Stub(level, kappa), seed=5)
    noise, fields, rewards = estimator.noise, [], []

    def draw(*shape, dtype=None):
        fields.append(noise(*shape, dtype=dtype))
        return fields[-1]

    estimator.noise = draw
    estimator.reward_tape = lambda key, sigma, reward: rewards.append(reward.clone())
    found = estimator.direct_errors([SITE], draws, sigma)[SITE].double()
    total, seen = torch.zeros(1, 3, 6, dtype=torch.float64), torch.zeros(1, 3, dtype=torch.float64)
    for chunk, (a, r) in enumerate(zip(fields, rewards)):
        a, r = a.double().view(nrep, 1, 3, 6), r.double()
        baseline = (kappa * level.double() + seen) / (kappa + chunk * nrep)
        total -= torch.einsum('nbt,nbtd->btd', r - baseline, a) / sigma
        seen += r.sum(0)
    assert torch.allclose(found, total * (1 - 1 / nrep) / draws, rtol=1e-5, atol=1e-7)


# ---- features and fit ------------------------------------------------------------------------------------

def test_token_features():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, 12, generator=generator)
    y = torch.randint(0, 8, (2, 5), generator=generator)
    y[0, 0] = -1
    capped = 15 * torch.tanh(logits[..., :8] / 15)
    loss = torch.nn.functional.cross_entropy(capped.view(-1, 8), y.view(-1), ignore_index=-1, reduction='none').view(2, 5)
    features = token_features(loss, logits, y, vocab=8)
    column = {name: features[..., i] for i, name in enumerate(FEATURES)}
    assert features.shape == (2, 5, len(FEATURES)) and torch.all(column['bias'] == 1)
    p = capped.softmax(-1)
    assert torch.allclose(column['gini'], 1 - p.square().sum(-1), atol=1e-6)
    assert torch.allclose(column['entropy'], -(p * p.log()).sum(-1), atol=1e-5)
    assert torch.allclose(column['p_target'][y != -1], p.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)[y != -1], atol=1e-5)
    assert column['loss'][0, 0] == 0 and column['p_target'][0, 0] == 1
    assert column['position'][0, 0] == 0 and column['position'][0, -1] == pytest.approx(1.0)
    assert torch.allclose(column['mean_loss'], loss[y != -1].mean().expand(2, 5))
    assert torch.allclose(column['mean_loss_x_gini'], column['mean_loss'] * column['gini'])


def planted_units(units=3, tokens=400, draws=64, sigma=0.2, noise=0.02, seed=0):
    """Tape statistics whose mean rewards are a known linear function of the features."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.tensor([-2.0, 1.5, 0.0, -0.5, 0.0, 0.8, 0.3, 0.0, 0.0])
    result, truth = {}, {}
    for unit in range(units):
        features = torch.randn(1, tokens, len(FEATURES), generator=generator)
        features[..., 0] = 1
        features[..., 6] = 0.5 * unit  # the batch-level feature is constant within a unit
        mean = sigma ** 2 * (features @ weights)
        rewards = mean + noise * torch.randn(draws, 1, tokens, generator=generator)
        stats, measured = reward_tape.tape_statistics(rewards, features, torch.ones(1, tokens, dtype=torch.bool), sigma)
        result[f'unit{unit}'] = {'hidden.0': stats}
        truth[f'unit{unit}'] = features, mean, measured
    return result, truth, noise


def test_fit_recovers_a_planted_prior():
    units, truth, noise = planted_units()
    model, report = fit(units, TOKEN)
    features, mean, _ = truth['unit1']
    prior, kappa = model.predict('hidden.0', 0.2, features)
    assert torch.allclose(prior, mean, atol=2e-3)
    assert report['hidden.0']['explained'] > 0.95 and kappa > 20
    assert report['hidden.0']['reward_variance'] == pytest.approx(noise ** 2, rel=0.1)
    assert model.predict('writers.0', 0.2, features) == (None, 0.0)
    constant, constant_report = fit(units, CONSTANT)
    assert constant_report['hidden.0']['explained'] < report['hidden.0']['explained']
    assert constant.groups['hidden.0']['kappa'] < kappa


def test_model_file_round_trip(tmp_path):
    units, truth, _ = planted_units()
    model, _ = fit(units, TOKEN)
    model.save(tmp_path / 'prior.json')
    loaded = BaselineModel.load(tmp_path / 'prior.json')
    assert loaded.sha256() == model.sha256() and loaded.features == TOKEN
    features = truth['unit0'][0]
    assert torch.equal(loaded.predict('hidden.0', 0.2, features)[0], model.predict('hidden.0', 0.2, features)[0])
    other, _ = fit(units, CONSTANT)
    assert other.sha256() != model.sha256()
    with pytest.raises(ValueError, match='bias'):
        BaselineModel(('gini',), [0.0], [1.0], {})
    with pytest.raises(ValueError, match='Bad baseline group'):
        BaselineModel(CONSTANT, [0.0, 0.0], [1.0, 1.0], {'embedding': dict(weights=[1.0], kappa=1.0)})
    with pytest.raises(ValueError, match='Not a baseline prior'):
        BaselineModel.from_json(dict(kind='other'))


def test_far_out_features_move_the_prediction_by_a_bounded_amount():
    """Standardized features are clamped, so a batch unlike the fitted ones cannot blow the prior up."""
    model = BaselineModel(CONSTANT, [0.0, 2.0], [1.0, 0.01], {'embedding': dict(weights=[0.5, 0.25], kappa=8.0)})
    features = torch.zeros(1, 2, len(FEATURES))
    features[..., 0] = 1
    features[0, 0, FEATURES.index('mean_loss')] = 2.02   # two scales above the center
    features[0, 1, FEATURES.index('mean_loss')] = -50.0  # thousands of scales below it
    prior, _ = model.predict('embedding', 1.0, features)
    assert prior[0, 0].item() == pytest.approx(0.5 + 0.25 * 2.0)
    assert prior[0, 1].item() == pytest.approx(0.5 - 0.25 * model.clip)
    loose = BaselineModel(CONSTANT, [0.0, 2.0], [1.0, 0.01], model.groups, clip=1e9)
    assert loose.predict('embedding', 1.0, features)[0][0, 1].item() < -1000
    assert loose.sha256() != model.sha256()


def test_oracle_uses_the_measured_means():
    means = {'hidden.0': torch.full((1, 3), 0.25)}
    oracle = OracleBaseline(means, 64)
    prior, kappa = oracle.predict('hidden.0', 0.2, None)
    assert torch.equal(prior, means['hidden.0']) and kappa == 64.0
    assert oracle.predict('embedding', 0.2, None) == (None, 0.0)


# ---- the tools end to end, and training -------------------------------------------------------------------

def test_tape_fit_score_on_the_toy_model(tmp_path):
    common = ['--toy', '--device', 'cpu', '--checkpoints', 'init', '--batch', '4']
    reward_tape.main(['tape', *common, '--rows', '0', '4', '--draws', '8', '--output', str(tmp_path / 'tape.pt')])
    tape = torch.load(tmp_path / 'tape.pt', weights_only=False)
    assert set(tape['units']) == {'init/rows0', 'init/rows4'}
    assert len(tape['units']['init/rows0']) == 3 * TOY_CONFIG.n_layer + 1
    assert tape['means']['init/rows0']['writers.0'].shape == (4, TOY_CONFIG.sequence_len)
    for name in ('constant', 'token'):
        reward_tape.main(['fit', '--tape', str(tmp_path / 'tape.pt'), '--features', name,
                          '--output', str(tmp_path / f'{name}.json'), '--report', str(tmp_path / f'{name}-fit.json')])
    report = json.loads((tmp_path / 'token-fit.json').read_text())
    assert set(report['headroom']) == set(report['groups']) and report['fit_seconds'] >= 0
    assert all(group['x'] > -1 and group['reward_variance'] > 0 for group in report['headroom'].values())
    arms = ['clean', 'running', 'oracle', f'const={tmp_path / "constant.json"}', f'token={tmp_path / "token.json"}']
    reward_tape.main(['score', *common, '--rows', '0', '4', '--seeds', '0', '1', '2', '--arms', *arms,
                      '--tape', str(tmp_path / 'tape.pt'), '--output', str(tmp_path / 'score.json')])
    score = json.loads((tmp_path / 'score.json').read_text())
    assert score['arms'] == ['clean', 'running', 'oracle', 'const', 'token']
    assert len(score['samples']) == 2 * 5 * 3 and set(score['models']) == {'const', 'token'}
    assert all(sample['primary'] > 0 and 'writers' in sample['error'] for sample in score['samples'])
    assert {row['group'] for row in score['spreads']} >= {'writers', 'hidden', 'embedding'}
    with pytest.raises(ValueError, match='no units'):
        reward_tape.main(['score', '--toy', '--device', 'cpu', '--checkpoints', 'other=init', '--batch', '4',
                          '--rows', '0', '--seeds', '0', '1', '--arms', 'oracle', '--tape', str(tmp_path / 'tape.pt'),
                          '--output', str(tmp_path / 'bad.json')])


def test_training_with_a_prior_resumes_bit_for_bit(tmp_path):
    training, validation, testing = DATA
    model = flat_model(4.0, weight=0.05)
    common = dict(eval_interval=2, seed=42, device=CPU, echo=lambda _: None, checkpoint_interval=2,
                  reward_baseline='prior', baseline_model=model)
    settings = toy_recipe(scale=2)
    dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'straight', steps=6, **common)
    dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'resumed', steps=4, **common)
    dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'resumed', steps=6, resume=True, **common)
    a, b = [torch.load(tmp_path / name / 'state.pt', weights_only=False) for name in ('straight', 'resumed')]
    assert a['step'] == b['step'] == 6
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
    assert a['extra']['fingerprint']['baseline_model'] == model.sha256()
    with pytest.raises(ValueError, match='differs'):
        dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'resumed', steps=8, resume=True,
                   **dict(common, baseline_model=flat_model(4.0, weight=0.06)))
