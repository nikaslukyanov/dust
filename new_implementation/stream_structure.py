"""Structure of the residual-stream errors on frozen weights: is there signal to pool or to filter?

DUST estimates one error per token at 2L + 1 sites that all write into the same residual stream: the
token embedding and each block's attn.c_proj and mlp.c_proj outputs. Each estimate is noisy on its
own. Two post-processing filters could reduce that noise at no extra forward pass, and this
diagnostic measures whether either has anything to work with, against the autograd truth:

- pooling: replace each site's estimate by a weighted sum of all sites' estimates. Works only if the
  true errors at different depths are correlated. The weights are fitted forward-only (a Wiener
  filter from two independent estimates: their cross-products estimate the signal covariance, the
  rest of each estimate's energy is noise) and, as an upper bound, by least squares against the truth.
- low rank: project each site's estimate on the top-k directions of earlier estimates' second
  moment. Works only if the true errors concentrate in a few directions that persist across batches.

Fitting uses batches A and C, every score is on batch B. Reported per site: the cosine of the plain
estimate with the true error, and the same after each filter. A filter is worth building when it
raises the mean squared cosine (the signal fraction) by the protocol's margin.

Use: python new_implementation/stream_structure.py --checkpoint RUN/best.pt --data-dir data --output OUT
     python new_implementation/stream_structure.py --toy --output OUT      # CPU check of the code path
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, load_sequences, make_model, recipe  # noqa: E402
from model import GPTConfig  # noqa: E402

RANKS = (8, 16, 32, 64, 128)


def stream_sites(config):
    return ['transformer.wte'] + [f'transformer.h.{layer}.{half}.c_proj'
                                  for layer in range(config.n_layer) for half in ('attn', 'mlp')]


def true_errors(estimator, x, y, sites, chunk=1):
    """Exact d(summed loss) / d(site output) per token, [rows, T, d] per site, ``chunk`` rows at a time."""
    found = {site: [] for site in sites}
    for xs, ys in zip(x.split(chunk), y.split(chunk)):
        with torch.no_grad():
            estimator.capture(xs, ys)
        leaves = {site: torch.zeros(*xs.shape, estimator.outputs[site].shape[-1], device=xs.device,
                                    requires_grad=True) for site in sites}
        estimator.jitter = leaves
        try:
            with torch.enable_grad():
                gradients = torch.autograd.grad(estimator.losses(xs, ys).sum(), list(leaves.values()))
        finally:
            estimator.jitter = {}
        for site, gradient in zip(sites, gradients):
            found[site].append(gradient.float())
    return {site: torch.cat(parts) for site, parts in found.items()}


@torch.no_grad()
def estimated_errors(estimator, x, y):
    """DUST's own estimate of the same errors, with the recipe's writer and embedding draws."""
    r, found = estimator.settings, {}
    estimator.capture(x, y)
    for layer in range(estimator.model.config.n_layer):
        prefix = f'transformer.h.{layer}.'
        found.update(estimator.direct_errors([prefix + 'attn.c_proj', prefix + 'mlp.c_proj'], r.writers[layer],
                                             0.2, layer))
    found.update(estimator.direct_errors(['transformer.wte'], r.embedding, 0.2))
    return found


def cosine(a, b):
    return (torch.dot(a.flatten().double(), b.flatten().double())
            / (a.double().norm() * b.double().norm()).clamp_min(1e-300)).item()


def gram(left, right, sites):
    """[sites, sites] inner products <left[i], right[j]> over all tokens and coordinates."""
    return torch.stack([torch.stack([torch.dot(left[i].flatten().double(), right[j].flatten().double())
                                     for j in sites]) for i in sites])


def second_moment(errors):
    flat = errors.reshape(-1, errors.shape[-1]).double()
    return flat.T @ flat


def top_directions(moment, k):
    """The k leading eigenvectors of a [d, d] second moment, as columns."""
    return torch.linalg.eigh(moment).eigenvectors[:, -k:]


def captured(errors, basis):
    """Share of the errors' energy inside the span of ``basis``."""
    flat = errors.reshape(-1, errors.shape[-1]).double()
    return ((flat @ basis).pow(2).sum() / flat.pow(2).sum().clamp_min(1e-300)).item()


def project(errors, basis):
    flat = errors.reshape(-1, errors.shape[-1]).double()
    return ((flat @ basis) @ basis.T).reshape(errors.shape)


def wiener_weights(first, second, sites, ridge=1e-6):
    """Forward-only pooling weights from two independent estimates of the same errors.

    The noise of the two is independent, so <first[i], second[j]> estimates the signal's inner
    product S[i, j] without noise, and the mean energy of an estimate, E[i, j] = S[i, j] plus noise on
    the diagonal, is measured directly. The pooled estimate of site i that is closest to the true
    error in expectation is sum_j W[i, j] estimate[j] with W = S E^-1.
    """
    signal = (gram(first, second, sites) + gram(second, first, sites)) / 2
    energy = (gram(first, first, sites) + gram(second, second, sites)) / 2
    energy = energy + ridge * torch.eye(len(sites), dtype=energy.dtype, device=energy.device) * energy.diagonal().mean()
    return torch.linalg.solve(energy.T, signal.T).T


def truth_weights(truth, estimate, sites, ridge=1e-6):
    """Upper bound: the least-squares weights against the true errors (not available forward-only)."""
    energy = gram(estimate, estimate, sites)
    energy = energy + ridge * torch.eye(len(sites), dtype=energy.dtype, device=energy.device) * energy.diagonal().mean()
    return torch.linalg.solve(energy.T, gram(truth, estimate, sites).T).T


def pool(estimate, weights, sites):
    stacked = torch.stack([estimate[site].double() for site in sites])
    return dict(zip(sites, torch.einsum('ij,j...->i...', weights.to(stacked.device), stacked)))


def signal_gain(before, after):
    """Ratio of mean squared cosines: how much more of the estimate is signal after the filter."""
    return sum(c * abs(c) for c in after) / max(sum(c * c for c in before), 1e-300)


def analyse(estimator, batches, chunk=1, ranks=RANKS):
    """All measurements for one set of weights. ``batches``: three (x, y) pairs A, B, C."""
    sites = stream_sites(estimator.model.config)
    truth = [true_errors(estimator, x, y, sites, chunk) for x, y in batches[:2]]            # A, B
    estimates = [estimated_errors(estimator, x, y) for x, y in batches]                      # A, B, C
    again = estimated_errors(estimator, *batches[0])                                         # A, new noise
    a, b = 0, 1
    plain = [cosine(truth[b][site], estimates[b][site]) for site in sites]
    result = dict(sites=sites, plain_cosine=plain)

    # How correlated are the true errors across sites (the room for pooling)?
    products = gram(truth[b], truth[b], sites)
    norms = products.diagonal().sqrt()
    correlation = products / (norms[:, None] * norms[None, :])
    result['true_site_cosine'] = correlation.tolist()
    result['mean_adjacent_true_cosine'] = correlation.diagonal(1).mean().item()

    pooled = {}
    for name, weights in (('wiener', wiener_weights(estimates[a], again, sites)),
                          ('truth_fit', truth_weights(truth[a], estimates[a], sites))):
        filtered = pool(estimates[b], weights, sites)
        after = [cosine(truth[b][site], filtered[site]) for site in sites]
        pooled[name] = dict(cosine=after, signal_gain=signal_gain(plain, after))
    result['pooling'] = pooled

    # How low-rank are the true errors, and can noisy estimates of other batches find the directions?
    ranks = [k for k in ranks if k < truth[b][sites[0]].shape[-1]]
    low_rank = {}
    for k in ranks:
        own, transfer, noisy, after = [], [], [], []
        for site in sites:
            own.append(captured(truth[b][site], top_directions(second_moment(truth[b][site]), k)))
            transfer.append(captured(truth[b][site], top_directions(second_moment(truth[a][site]), k)))
            moment = sum(second_moment(e[site]) for e in (estimates[a], again, estimates[2]))
            basis = top_directions(moment, k)
            noisy.append(captured(truth[b][site], basis))
            after.append(cosine(truth[b][site], project(estimates[b][site], basis)))
        low_rank[str(k)] = dict(energy_in_own_top_k=own, energy_in_other_batch_top_k=transfer,
                                energy_in_noisy_top_k=noisy, cosine=after, signal_gain=signal_gain(plain, after))
    result['low_rank'] = low_rank
    return result


def table(name, result):
    sites, lines = result['sites'], [f'== {name}']
    best = max(result['low_rank'], key=lambda k: result['low_rank'][k]['signal_gain'])
    lines.append(f"mean adjacent-site cosine of the true errors: {result['mean_adjacent_true_cosine']:.3f}")
    lines.append(f"{'site':34s} {'plain':>7s} {'wiener':>7s} {'truthfit':>8s} {'rank' + best:>8s}")
    for i, site in enumerate(sites):
        lines.append(f"{site:34s} {result['plain_cosine'][i]:7.3f} {result['pooling']['wiener']['cosine'][i]:7.3f} "
                     f"{result['pooling']['truth_fit']['cosine'][i]:8.3f} {result['low_rank'][best]['cosine'][i]:8.3f}")
    lines.append('signal gain (mean squared cosine, filter / plain): '
                 f"pooling wiener {result['pooling']['wiener']['signal_gain']:.2f}, "
                 f"pooling truth fit {result['pooling']['truth_fit']['signal_gain']:.2f}, "
                 + ', '.join(f"rank {k} {v['signal_gain']:.2f}" for k, v in result['low_rank'].items()))
    lines.append('true error energy in the top-k directions found from noisy estimates of other batches: '
                 + ', '.join(f"k={k} {sum(v['energy_in_noisy_top_k']) / len(sites):.2f}"
                             for k, v in result['low_rank'].items()))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', type=Path, help='Trained weights (a run\'s best.pt). The init is always measured.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device')
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--wandb', metavar='PROJECT')
    parser.add_argument('--wandb-entity')
    parser.add_argument('--wandb-group')
    parser.add_argument('--wandb-name')
    args = parser.parse_args(argv)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if args.toy:
        from toy import TOY_CONFIG, toy_data, toy_recipe
        config, settings, rows = TOY_CONFIG, toy_recipe(), toy_data(4, 8)[1][:24]
    else:
        config, settings = GPTConfig(), recipe('1M', 256)
        rows = load_sequences(args.data_dir / 'val.pt', 24)
    rows = rows.to(device)
    batches = [(part[:, :-1].contiguous(), part[:, 1:].contiguous()) for part in rows.split(8)]
    states = {'init': None}
    if args.checkpoint is not None:
        states['trained'] = torch.load(args.checkpoint, map_location=device, weights_only=True)
    results, text = {}, []
    for name, state in states.items():
        model = make_model(config, device, args.seed)
        if state is not None:
            model.load_state_dict(state)
        estimator = DUST(model, replace(settings), seed=args.seed, reward_baseline='running', site_resume=True)
        try:
            results[name] = analyse(estimator, batches)
        finally:
            estimator.close()
        text.append(table(name, results[name]))
        print(text[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'stream_structure.json').write_text(json.dumps(results, indent=1))
    (args.output / 'stream_structure.txt').write_text('\n\n'.join(text) + '\n')
    if args.wandb:
        import wandb  # optional dependency
        run = wandb.init(project=args.wandb, entity=args.wandb_entity, group=args.wandb_group, name=args.wandb_name,
                         job_type='diagnostic', dir=str(args.output), config=dict(seed=args.seed, ranks=list(RANKS)))
        for name, result in results.items():
            run.summary[f'{name}/mean_plain_cosine'] = sum(result['plain_cosine']) / len(result['plain_cosine'])
            run.summary[f'{name}/mean_adjacent_true_cosine'] = result['mean_adjacent_true_cosine']
            for kind, values in result['pooling'].items():
                run.summary[f'{name}/pooling_{kind}_signal_gain'] = values['signal_gain']
            for k, values in result['low_rank'].items():
                run.summary[f'{name}/rank{k}_signal_gain'] = values['signal_gain']
        run.save(str(args.output / 'stream_structure.txt'), base_path=str(args.output))
        run.finish()
    return results


if __name__ == '__main__':
    main()
