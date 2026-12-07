"""Why local-horizon rewards fail: per-parameter cosine to backprop on the CPU toy model.

Compares three estimators on one toy batch at the initial weights:
- full:   stock DUST (cached suffix), whose writers and hidden layers use the direct loss reward;
- local:  DUST(local_horizon=K), scored against DUST's own deeper mlp.c_proj estimate;
- oracle: DUST(local_horizon=K), scored against the exact backprop stream gradient, scaled by the
          (1 - 1/n) centering shrink a DUST target carries.
It also reports the paper's attention internals (q, k, v, value embeddings) under stock DUST,
which use the same kind of target (the estimated attention-output error).

Run: python new_implementation/local_horizon_diagnostic.py --scale 1 16 --output results/local-horizon-cpu
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, make_model  # noqa: E402
import gradient_check as gc  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402

DIRECT = ('attn.c_proj', 'mlp.c_proj', 'mlp.c_fc')
INTERNAL = ('attn.c_q', 'attn.c_k', 'attn.c_v')


def stream_gradients(model, x, y):
    """Exact d(sum of token losses)/d(stream entering block m), m = 1..n_layer-1."""
    streams = []
    with torch.no_grad():
        model(x, y, loss_reduction='none', streams=streams)
    result = {}
    for m in range(1, TOY_CONFIG.n_layer):
        with torch.enable_grad():
            s = streams[m].detach().requires_grad_()
            loss = model.forward_from(m, s, streams[0], x, y, loss_reduction='none').sum()
            result[m], = torch.autograd.grad(loss, s)
    return result


def compare(model, x, y, reference, scale, seeds, horizon=0, override=None):
    names = [f'transformer.h.{b}.{s}.weight' for b in range(TOY_CONFIG.n_layer) for s in DIRECT + INTERNAL]
    names += [n for n, _ in model.named_parameters() if n.startswith('value_embeds')]
    rows = {n: [] for n in names}
    valid = (y != -1).sum()
    for seed in seeds:
        estimator = DUST(model, toy_recipe(scale=scale), seed=seed, local_horizon=horizon)
        estimator.stream_targets_override = override
        try:
            gradients, _, _ = estimator.estimate(x, y)
        finally:
            estimator.close()
        for n in names:
            a, b = gradients[n].flatten().float(), (reference[n] * valid).flatten().float()
            rows[n].append((torch.nn.functional.cosine_similarity(a, b, dim=0).item(), (a.norm() / b.norm()).item()))
    return {n: dict(cosine=sum(c for c, _ in v) / len(v), norm_ratio=sum(r for _, r in v) / len(v))
            for n, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scale', type=int, nargs='+', default=[1, 16], help='toy_recipe draw multipliers')
    parser.add_argument('--seeds', type=int, default=4, help='perturbation seeds per estimator')
    parser.add_argument('--horizon', type=int, default=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    training, _, _ = toy_data(40, 8)
    x, y = training[:8, :-1].contiguous(), training[:8, 1:].contiguous()
    reference, _ = gc.reference_gradients(model, x, y)
    nrep = toy_recipe().nrep
    oracle = {m: (1 - 1 / nrep) * g for m, g in stream_gradients(model, x, y).items()}

    report = dict(horizon=args.horizon, seeds=args.seeds, config=str(TOY_CONFIG), results={})
    lines = []
    for scale in args.scale:
        seeds = range(args.seeds)
        result = dict(
            writers_per_block=toy_recipe(scale=scale).writers,
            full=compare(model, x, y, reference, scale, seeds),
            local=compare(model, x, y, reference, scale, seeds, args.horizon),
            oracle=compare(model, x, y, reference, scale, seeds, args.horizon, oracle),
        )
        report['results'][scale] = result
        lines.append(f'draw scale {scale} (writers per block {result["writers_per_block"]}), '
                     f'horizon {args.horizon}, mean of {args.seeds} seeds: cosine to backprop | norm / backprop')
        lines.append(f'{"parameter":34s}{"full":>20s}{"local":>20s}{"oracle":>20s}')
        for name in result['full']:
            cells = ''.join(f'{result[k][name]["cosine"]:+9.2f} |x{result[k][name]["norm_ratio"]:7.2f}'
                            for k in ('full', 'local', 'oracle'))
            lines.append(f'{name.removesuffix(".weight"):34s}{cells}')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'diagnostic.txt').write_text(text + '\n')
        (args.output / 'diagnostic.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
