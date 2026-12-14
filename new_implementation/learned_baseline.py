"""A learned prior for the direct-draw reward baseline (Priority 4, --reward-baseline prior).

P2's 'running' baseline subtracts, per token, the mean reward of the earlier chunks of the same call.
It has nothing to subtract on the first chunk and a noisy mean on the next few. Here the baseline
starts from a prediction f made from the clean pass alone and lets the running mean take over:

    b_t = (kappa * f_t + sum of earlier rewards at token t) / (kappa + earlier draws)

f and kappa never see the current chunk's noise, so the estimate's expectation is unchanged (the same
argument as 'clean' and 'running'). kappa is a pseudo-count: the reward variance over the prior's
residual variance, i.e. how many draws the prediction is worth.

What is predicted. A draw's reward at a token is clean loss - perturbed loss. Its mean m_t over draws
is the curvature term: jittering a layer raises the loss on average, by about sigma^2 / 2 times the
trace of the loss curvature along the jitter. Through the softmax that trace is 1 - sum_v p_v^2 (the
Gini impurity of the clean prediction) times a factor that depends on the layer and grows with
position (later tokens see more jittered tokens). So f is a ridge regression of m_t / sigma^2 on a few
clean-pass features, one weight vector per group and block (about 9 x 25 numbers).

Two feature sets share this code:
- CONSTANT: bias and the batch-mean loss only: one level per group that follows training progress,
  with no token information. This is the fixed rule the learned rule has to beat.
- TOKEN: the full list below.

Fitting uses sufficient statistics (X'X, X'm, ...) collected by reward_tape.py, so no reward tape is
kept on disk. See results/p4-learned-baseline/PROTOCOL.md.
"""
import hashlib
import json
import math
from pathlib import Path

import torch

FEATURES = ('bias', 'gini', 'entropy', 'loss', 'p_target', 'position', 'mean_loss', 'mean_loss_x_gini',
            'mean_loss_x_position')
CONSTANT = ('bias', 'mean_loss')
TOKEN = FEATURES
KAPPA_RANGE = (0.25, 256.0)
# Standardized features are clamped to +-CLIP before the dot product. A feature far outside the range the
# prior was fitted on (a later stage of training, say) then moves the prediction by a bounded amount
# instead of extrapolating. The clamp is part of f, so it does not touch unbiasedness.
CLIP = 4.0


def group_key(sites):
    """The baseline group of a direct_errors call: 'writers.3', 'hidden.0', 'hub.5' or 'embedding'."""
    site = sites[0]
    if site == 'transformer.wte':
        return 'embedding'
    if site.startswith('o@'):
        return f'hub.{site[2:]}'
    layer = site.split('.')[2]
    return f'hidden.{layer}' if site.endswith('mlp.c_fc') else f'writers.{layer}'


@torch.no_grad()
def token_features(clean_loss, logits, y, vocab):
    """Clean-pass features of every token, [b, t, len(FEATURES)] in fp32, in FEATURES order.

    ``logits`` are the head's raw outputs (the soft cap is applied here, as in the model's loss).
    Tokens without a target (y == -1) get loss 0 and p_target 1; their rewards are zero as well.
    """
    capped = 15 * torch.tanh(logits[..., :vocab].float() / 15)
    log_p = torch.log_softmax(capped, dim=-1)
    p = log_p.exp()
    gini = 1 - p.square().sum(-1)
    entropy = -(p * log_p).sum(-1)
    del capped, log_p, p
    valid = y != -1
    loss = torch.where(valid, clean_loss.float(), torch.zeros_like(gini))
    p_target = torch.exp(-loss)
    length = loss.shape[1]
    steps = torch.arange(length, device=loss.device, dtype=torch.float32)
    position = (torch.log1p(steps) / math.log1p(max(length - 1, 1))).expand_as(loss)
    mean_loss = (loss.sum() / valid.sum().clamp(min=1)).expand_as(loss)
    columns = dict(bias=torch.ones_like(loss), gini=gini, entropy=entropy, loss=loss, p_target=p_target,
                   position=position, mean_loss=mean_loss, mean_loss_x_gini=mean_loss * gini,
                   mean_loss_x_position=mean_loss * position)
    return torch.stack([columns[name] for name in FEATURES], dim=-1)


class BaselineModel:
    """Per-group ridge weights on standardized features, and a pseudo-count per group.

    ``groups``: {key: dict(weights=[...], kappa=float)} with weights in ``features`` order.
    ``center`` / ``scale``: standardization of each feature (the bias has center 0, scale 1).
    A group without an entry falls back to the plain running baseline (kappa 0).
    """

    def __init__(self, features, center, scale, groups, meta=None, clip=CLIP):
        unknown = [name for name in features if name not in FEATURES]
        if unknown or not features or features[0] != 'bias':
            raise ValueError(f'Features must start with bias and come from {FEATURES}: {features}')
        if not len(features) == len(center) == len(scale):
            raise ValueError('center and scale need one entry per feature')
        for key, group in groups.items():
            if len(group['weights']) != len(features) or not math.isfinite(group['kappa']) or group['kappa'] < 0:
                raise ValueError(f'Bad baseline group {key!r}')
        self.features, self.center, self.scale = tuple(features), list(center), list(scale)
        self.groups, self.meta, self.clip = groups, dict(meta or {}), float(clip)
        self._index = [FEATURES.index(name) for name in self.features]
        self._tensors = {}

    def to_json(self):
        return dict(kind='dust-baseline-prior', version=1, features=list(self.features), center=self.center,
                    scale=self.scale, clip=self.clip, groups=self.groups, meta=self.meta)

    @classmethod
    def from_json(cls, payload):
        if payload.get('kind') != 'dust-baseline-prior' or payload.get('version') != 1:
            raise ValueError('Not a baseline prior file')
        return cls(payload['features'], payload['center'], payload['scale'], payload['groups'], payload.get('meta'),
                   payload['clip'])

    def sha256(self):
        """Hash of everything that changes a prediction (not of ``meta``)."""
        payload = dict(features=list(self.features), center=self.center, scale=self.scale, clip=self.clip,
                       groups=self.groups)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=2) + '\n')

    @classmethod
    def load(cls, path):
        return cls.from_json(json.loads(Path(path).read_text()))

    @torch.no_grad()
    def predict(self, key, sigma, features):
        """(prior [b, t] in reward units, kappa) for ``key``; (None, 0.0) when the group was not fitted."""
        group = self.groups.get(key)
        if group is None:
            return None, 0.0
        cache = (key, features.device)
        if cache not in self._tensors:
            make = lambda values: torch.tensor(values, dtype=torch.float32, device=features.device)
            self._tensors[cache] = make(self.center), make(self.scale), make(group['weights'])
        center, scale, weights = self._tensors[cache]
        z = ((features[..., self._index] - center) / scale).clamp(-self.clip, self.clip)
        return sigma ** 2 * (z @ weights), float(group['kappa'])


class OracleBaseline:
    """Diagnostic only: a per-token mean reward measured from ``draws`` separate draws as the prior.

    It behaves like a running baseline that has already seen ``draws`` draws, which is the ceiling a
    learned prior can approach. It costs those extra forward passes, so it is never a training arm.
    """

    def __init__(self, means, draws):
        self.means, self.draws = means, float(draws)

    def sha256(self):
        return 'oracle'

    def predict(self, key, sigma, features):
        mean = self.means.get(key)
        return (None, 0.0) if mean is None else (mean, self.draws)


# ---- fitting from sufficient statistics --------------------------------------------------------------

def empty_statistics(count=len(FEATURES)):
    """Accumulators for one group in one unit (a checkpoint and batch); all fp64 on the CPU."""
    zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64)
    return dict(tokens=0.0, xtx=zeros(count, count), xtm=zeros(count), mm=0.0, m=0.0, variance=0.0,
                noise=0.0, fourth=0.0, top_share=0.0, units=0, sigma=0.0)


def add_statistics(total, part):
    for name, value in part.items():
        total[name] = value if name == 'sigma' else total[name] + value
    return total


def standardization(statistics, features):
    """Center and scale of each feature over all tokens of ``statistics`` (pooled over groups)."""
    index = [FEATURES.index(name) for name in features]
    pooled = empty_statistics()
    for stats in statistics.values():
        add_statistics(pooled, stats)
    mean = pooled['xtx'][0, index] / pooled['tokens']  # the bias column makes X'X's first row the sums
    second = pooled['xtx'][index, index] / pooled['tokens']
    scale = (second - mean.square()).clamp(min=0).sqrt()
    center, scale = mean.tolist(), [s if s > 1e-8 else 1.0 for s in scale.tolist()]
    center[0], scale[0] = 0.0, 1.0
    return center, scale


def _standardized(stats, features, center, scale):
    """X'X and X'm of the standardized features, from the raw ones."""
    index = [FEATURES.index(name) for name in features]
    c = torch.tensor(center, dtype=torch.float64)
    s = torch.tensor(scale, dtype=torch.float64)
    xtx, xtm = stats['xtx'][index][:, index], stats['xtm'][index]
    sums, total_m, n = stats['xtx'][0, index], stats['m'], stats['tokens']
    xtx = xtx - torch.outer(c, sums) - torch.outer(sums, c) + n * torch.outer(c, c)
    xtm = xtm - c * total_m
    return xtx / torch.outer(s, s), xtm / s


def ridge(stats, features, center, scale, penalty=1e-3):
    """Ridge weights for one group: targets are m_t / sigma^2 (already in ``stats``)."""
    xtx, xtm = _standardized(stats, features, center, scale)
    strength = penalty * stats['tokens'] * torch.eye(len(features), dtype=torch.float64)
    strength[0, 0] = 0.0  # the level is not shrunk
    return torch.linalg.solve(xtx + strength, xtm)


def residual(stats, weights, features, center, scale):
    """Mean squared error of the prediction against the measured means m_hat (per token, raw)."""
    xtx, xtm = _standardized(stats, features, center, scale)
    sse = stats['mm'] - 2 * weights.dot(xtm) + weights @ xtx @ weights
    return (sse / stats['tokens']).item()


def pseudo_count(variance, error, noise, sigma):
    """kappa = reward variance / the prior's true residual variance, in reward units.

    ``error`` is the squared error against measured means in units of sigma^4; the means' own sampling
    noise (``noise`` = mean of V_t / K, in reward units) is removed first.
    """
    true_error = error * sigma ** 4 - noise
    low, high = KAPPA_RANGE
    return high if true_error <= variance / high else max(low, min(high, variance / true_error))


def fit(units, features, penalty=1e-3, meta=None):
    """Fit a BaselineModel from ``units``: {unit: {group key: statistics}}.

    kappa uses leave-one-unit-out residuals when there are at least two units, so a prior that does
    not transfer between units gets a small pseudo-count instead of an optimistic one.
    """
    pooled = {}
    for groups in units.values():
        for key, stats in groups.items():
            add_statistics(pooled.setdefault(key, empty_statistics()), stats)
    center, scale = standardization(pooled, features)
    groups, report = {}, {}
    for key, stats in pooled.items():
        weights = ridge(stats, features, center, scale, penalty)
        sigma = stats['sigma']
        in_sample = residual(stats, weights, features, center, scale)
        held = []
        if len(units) > 1:
            for name, left_out in units.items():
                if key not in left_out:
                    continue
                rest = empty_statistics()
                for other, others in units.items():
                    if other != name and key in others:
                        add_statistics(rest, others[key])
                if rest['tokens']:
                    w = ridge(rest, features, center, scale, penalty)
                    held.append((residual(left_out[key], w, features, center, scale), left_out[key]['tokens']))
        cross = sum(e * n for e, n in held) / sum(n for _, n in held) if held else in_sample
        variance, noise = stats['variance'] / stats['tokens'], stats['noise'] / stats['tokens']
        groups[key] = dict(weights=weights.tolist(), kappa=pseudo_count(variance, cross, noise, sigma))
        second = stats['mm'] / stats['tokens'] * sigma ** 4 - noise  # E[m^2], reward units
        report[key] = dict(
            sigma=sigma, reward_variance=variance, mean_square=second, x=second / variance,
            constant_share=(stats['m'] / stats['tokens'] * sigma ** 2) ** 2 / second if second > 0 else None,
            residual_in_sample=in_sample * sigma ** 4 - noise, residual_held_out=cross * sigma ** 4 - noise,
            # share of E[m^2] the prediction removes on left-out units; the noise correction can push the
            # residual slightly below zero, so it is floored there
            explained=1 - max(cross * sigma ** 4 - noise, 0.0) / second if second > 0 else None,
            kappa=groups[key]['kappa'], tokens=stats['tokens'],
        )
    return BaselineModel(features, center, scale, groups, dict(meta or {}, penalty=penalty)), report
