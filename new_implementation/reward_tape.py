"""Frozen-weight tools for the learned baseline prior (Priority 4): tape, fit and score.

    tape    For each checkpoint and batch, draw K rewards per direct-draw group and keep per-token
            moments, the regression's sufficient statistics and the measured mean rewards.
    fit     Ridge-fit a prior (learned_baseline.BaselineModel) from a tape file.
    score   Estimate the gradient with each baseline arm at the recipe's draw counts, with the same
            perturbation seeds in every arm, and compare with a strict FP32 backprop reference.

Arms for ``score``: clean, running, mean, NAME=MODEL.json (a fitted prior) and oracle (the tape's
measured per-token means as the prior: the ceiling, which costs the tape's extra draws).

Nothing here trains. Checkpoints are ``state.pt`` files written by dust.py (or 'init'). The protocol
that uses these commands is results/p4-learned-baseline/PROTOCOL.md.

    python new_implementation/reward_tape.py tape --toy --checkpoints init --rows 0 --output tape.pt
    python new_implementation/reward_tape.py fit --tape tape.pt --features token --output prior.json
    python new_implementation/reward_tape.py score --toy --checkpoints init --rows 8 --seeds 0 1 2 \
        --arms clean running token=prior.json --output score.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dust  # noqa: E402
import model as model_module  # noqa: E402
from gradient_check import estimate_gradients, group_vectors, reference_gradients  # noqa: E402
from groups import param_group  # noqa: E402
from learned_baseline import (  # noqa: E402
    CONSTANT, FEATURES, TOKEN, BaselineModel, OracleBaseline, empty_statistics, fit,
)

FEATURE_SETS = dict(constant=CONSTANT, token=TOKEN)
PRIMARY_GROUPS = ('writers', 'hidden')  # the matrices of the primary metric


def baseline_groups(config):
    """Every direct_errors call of DUST.estimate as (sites, sigma, start block)."""
    groups = []
    for layer in range(config.n_layer):
        prefix = f'transformer.h.{layer}.'
        groups.append(([prefix + 'attn.c_proj', prefix + 'mlp.c_proj'], 0.2, layer))
        groups.append(([prefix + 'mlp.c_fc'], 0.2, layer))
        groups.append(([f'o@{layer}'], 0.2 if layer < config.n_layer // 2 else 0.4, layer))
    groups.append((['transformer.wte'], 0.2, None))
    return groups


class Recorder:
    """Collects the raw rewards of one direct_errors call (DUST.reward_tape)."""

    def __init__(self):
        self.rewards = []

    def __call__(self, key, sigma, reward):
        self.rewards.append(reward.float())

    def take(self):
        rewards, self.rewards = torch.cat(self.rewards), []
        return rewards  # [draws, b, t]


@torch.no_grad()
def tape_statistics(rewards, features, valid, sigma):
    """Sufficient statistics of one group in one unit, and its measured per-token means [b, t]."""
    draws = rewards.shape[0]
    mean = rewards.mean(0)
    centered = rewards - mean
    variance = centered.square().sum(0) / (draws - 1)
    fourth = centered.pow(4).mean(0)
    second = centered.square().mean(0)
    m = mean[valid].double()
    x = features[valid].double()
    target = m / sigma ** 2
    stats = empty_statistics()
    spread = second[valid].double()
    kurtosis = fourth[valid].double() / spread.square().clamp(min=1e-30)
    squares = centered[:, valid].square().flatten()
    top = squares.topk(max(1, squares.numel() // 100)).values.sum()
    stats.update(
        tokens=float(m.numel()), xtx=(x.T @ x).cpu(), xtm=(x.T @ target).cpu(), mm=target.square().sum().item(),
        m=target.sum().item(), variance=variance[valid].double().sum().item(),
        noise=(variance[valid].double().sum() / draws).item(),
        fourth=kurtosis[spread > 0].sum().item(), top_share=(top / squares.sum().clamp(min=1e-30)).item(),
        units=1, sigma=sigma,
    )
    return stats, mean


def load_model(config, device, seed, checkpoint):
    """A seeded model, or one loaded from a dust.py state.pt / a plain state dict."""
    model = dust.make_model(config, device, seed)
    if checkpoint != 'init':
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'] if 'model' in state else state, strict=True)
    return model


def parse_checkpoints(items):
    """['init', 'name=path', ...] -> {name: path or 'init'}; a bare path is named by its stem."""
    checkpoints = {}
    for item in items:
        name, _, path = item.partition('=')
        if not path:
            name, path = ('init', 'init') if item == 'init' else (Path(item).stem, item)
        if name in checkpoints:
            raise ValueError(f'Duplicate checkpoint name {name!r}')
        checkpoints[name] = path
    return checkpoints


def setup(args):
    """(config, settings, rows, device) for the toy model or the real one."""
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    if args.toy:
        from toy import TOY_CONFIG, toy_data, toy_recipe
        config, settings = TOY_CONFIG, toy_recipe(scale=args.toy_scale)
        rows = toy_data(8)[1]
    else:
        config, settings = dust.GPTConfig(), dust.recipe(args.tokens, args.population)
        rows = dust.load_sequences(args.data_dir / 'val.pt', 544)
    if args.fast:
        model_module.set_fast(True)
    return config, settings, rows, device


def batch_at(rows, offset, size, device):
    batch = rows[offset:offset + size].to(device)
    if len(batch) != size:
        raise ValueError(f'Rows {offset}..{offset + size} are not in the validation split')
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


def run_tape(args):
    config, settings, rows, device = setup(args)
    if args.draws % settings.nrep or args.draws < 2 * settings.nrep:
        raise ValueError('--draws must be a multiple of nrep and at least two chunks')
    units, means = {}, {}
    started = time.monotonic()
    for name, path in parse_checkpoints(args.checkpoints).items():
        model = load_model(config, device, args.seed, path)
        estimator = dust.DUST(model, settings, seed=args.noise_seed, reward_baseline='clean')
        recorder = estimator.reward_tape = Recorder()
        try:
            for offset in args.rows:
                x, y = batch_at(rows, offset, args.batch, device)
                unit = f'{name}/rows{offset}'
                estimator.generator.manual_seed(args.noise_seed + offset)
                estimator.capture(x, y)
                valid = y != -1
                units[unit], means[unit] = {}, {}
                for sites, sigma, start in baseline_groups(config):
                    estimator.direct_errors(sites, args.draws, sigma, start)
                    key = dust.group_key(sites)
                    stats, mean = tape_statistics(recorder.take(), estimator.features, valid, sigma)
                    units[unit][key], means[unit][key] = stats, mean.cpu()
                print(f'{unit}: {len(units[unit])} groups, {time.monotonic() - started:.0f}s', flush=True)
        finally:
            estimator.close()
    payload = dict(units=units, means=means, draws=args.draws, features=list(FEATURES), seed=args.seed,
                   noise_seed=args.noise_seed, rows=list(args.rows), batch=args.batch,
                   checkpoints=parse_checkpoints(args.checkpoints), seconds=time.monotonic() - started,
                   device=str(device))
    torch.save(payload, args.output)
    print(f'TAPE_OK {args.output}: {len(units)} units, {payload["seconds"]:.0f}s')


def headroom_report(units):
    """Per group, pooled over units: x = E[m^2] / E[V], its constant share and the reward tails."""
    pooled = {}
    for groups in units.values():
        for key, stats in groups.items():
            total = pooled.setdefault(key, empty_statistics())
            for field, value in stats.items():
                total[field] = value if field == 'sigma' else total[field] + value
    report = {}
    for key, stats in pooled.items():
        n, sigma = stats['tokens'], stats['sigma']
        variance, noise = stats['variance'] / n, stats['noise'] / n
        second = stats['mm'] / n * sigma ** 4 - noise
        level = (stats['m'] / n * sigma ** 2) ** 2
        report[key] = dict(
            reward_variance=variance, mean_square=second, x=second / variance,
            constant_share=level / second if second > 0 else None,
            excess_kurtosis=stats['fourth'] / n - 3, top_percent_share=stats['top_share'] / stats['units'],
            clean_over_ideal=1 + second / variance,
        )
    return report


def run_fit(args):
    started = time.monotonic()
    tape = torch.load(args.tape, map_location='cpu', weights_only=False)
    units = tape['units']
    if args.units:
        units = {name: groups for name, groups in units.items() if any(name.startswith(u) for u in args.units)}
    if not units:
        raise ValueError('No tape units selected')
    model, report = fit(units, FEATURE_SETS[args.features], penalty=args.penalty,
                        meta=dict(feature_set=args.features, units=sorted(units), tape_draws=tape['draws']))
    model.save(args.output)
    summary = dict(model_sha256=model.sha256(), features=args.features, units=sorted(units),
                   fit_seconds=time.monotonic() - started, tape_seconds=tape['seconds'], groups=report,
                   headroom=headroom_report(units))
    if args.report:
        args.report.write_text(json.dumps(summary, indent=2) + '\n')
    for key in sorted(report):
        r = report[key]
        explained = 'n/a' if r['explained'] is None else f'{r["explained"]:.2f}'
        print(f'{key:<12} x={r["x"]:.3f} explained={explained} kappa={r["kappa"]:.1f}')
    print(f'FIT_OK {args.output} {model.sha256()[:12]}')


def parse_arms(items, tape, checkpoint_names):
    """[(name, reward_baseline, model factory(unit) or None)]."""
    arms = []
    for item in items:
        name, _, path = item.partition('=')
        if path:
            fitted = BaselineModel.load(path)
            arms.append((name, 'prior', lambda unit, fitted=fitted: fitted))
        elif name == 'oracle':
            if tape is None:
                raise ValueError('The oracle arm needs --tape')
            missing = [c for c in checkpoint_names if not any(u.startswith(c + '/') for u in tape['means'])]
            if missing:
                raise ValueError(f'The tape has no units for {missing}')
            arms.append((name, 'prior', lambda unit: tape['means'][unit]))
        elif name in ('clean', 'running', 'mean'):
            arms.append((name, name, None))
        else:
            raise ValueError(f'Unknown arm {item!r}')
    if len({name for name, _, _ in arms}) != len(arms):
        raise ValueError('Duplicate arm names')
    return arms


def sample_metrics(reference, estimate, shrink):
    """Per parameter group: relative squared error (mean over its matrices) and cosine to the reference.

    The estimate's expectation is ``shrink`` times the gradient in every arm, so it is divided by
    ``shrink`` first: the error is then noise plus any bias, on the reference's scale.
    """
    errors, cosines = {}, {}
    for name, target in reference.items():
        if name not in estimate:
            continue
        r, e = target.double().flatten(), estimate[name].double().flatten() / shrink
        norm = r.square().sum().item()
        if norm > 0:
            errors.setdefault(param_group(name), []).append((e - r).square().sum().item() / norm)
    ref_groups, est_groups = group_vectors(reference), group_vectors(estimate)
    for group, r in ref_groups.items():
        if group in est_groups:
            cosines[group] = torch.nn.functional.cosine_similarity(
                r.double(), est_groups[group].double(), dim=0, eps=1e-20).item()
    by_group = {group: sum(values) / len(values) for group, values in errors.items()}
    primary = [value for group in PRIMARY_GROUPS for value in errors.get(group, [])]
    return dict(error=by_group, cosine=cosines, primary=sum(primary) / len(primary))


def run_score(args):
    config, settings, rows, device = setup(args)
    checkpoints = parse_checkpoints(args.checkpoints)
    tape = torch.load(args.tape, map_location='cpu', weights_only=False) if args.tape else None
    arms = parse_arms(args.arms, tape, checkpoints)
    shrink = 1 - 1 / settings.nrep if settings.nrep > 1 else 1.0
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    samples, spreads = [], []
    started = time.monotonic()
    for name, path in checkpoints.items():
        model = load_model(config, device, args.seed, path)
        for offset in args.rows:
            x, y = batch_at(rows, offset, args.batch, device)
            unit = f'{name}/rows{offset}'
            fast, model_module.FAST = model_module.FAST, False  # the reference is plain eager autograd
            try:
                reference, loss = reference_gradients(model, x, y, precision='fp32', chunk=args.reference_chunk)
            finally:
                model_module.FAST = fast
            for arm, baseline, factory in arms:
                prior = None
                if factory is not None:
                    prior = factory(unit)
                    if isinstance(prior, dict):  # the tape's measured means: the oracle
                        prior = OracleBaseline({k: v.to(device) for k, v in prior.items()}, tape['draws'])
                estimator = dust.DUST(model, settings, seed=0, reward_baseline=baseline, baseline_model=prior)
                try:
                    for warm in range(args.warmup):
                        estimate_gradients(estimator, x, y, seed=10_000_000 + warm)
                    total, squares = {}, {}
                    for seed in args.seeds:
                        sync()
                        begin = time.monotonic()
                        estimate, _ = estimate_gradients(estimator, x, y, seed=seed)
                        sync()
                        seconds = time.monotonic() - begin
                        samples.append(dict(checkpoint=name, rows=offset, arm=arm, seed=seed, seconds=seconds,
                                            **sample_metrics(reference, estimate, shrink)))
                        for key, value in estimate.items():
                            value = value.double()
                            total[key] = total.get(key, 0) + value
                            squares[key] = squares.get(key, 0) + value.square()
                    count = len(args.seeds)
                    if count > 1:  # per-coordinate variance over seeds, and the seed mean against backprop
                        variance = {k: (squares[k] - total[k].square() / count) / (count - 1) for k in total}
                        mean = {k: total[k] / count for k in total}
                        var_groups, mean_groups = group_vectors(variance), group_vectors(mean)
                        ref_groups = group_vectors({k: v.double() for k, v in reference.items() if k in mean})
                        for group, vector in var_groups.items():
                            target = shrink * ref_groups[group]
                            spreads.append(dict(
                                checkpoint=name, rows=offset, arm=arm, group=group,
                                variance=vector.mean().item(),
                                bias_norm=((mean_groups[group] - target).norm() / target.norm()).item(),
                                noise_norm=((vector.sum() / count).sqrt() / target.norm()).item(),
                                mean_cosine=torch.nn.functional.cosine_similarity(
                                    mean_groups[group], target, dim=0, eps=1e-20).item(),
                            ))
                finally:
                    estimator.close()
            print(f'{unit}: loss {loss:.4f}, {len(arms)} arms, {time.monotonic() - started:.0f}s', flush=True)
    payload = dict(samples=samples, spreads=spreads, arms=[name for name, _, _ in arms], seeds=list(args.seeds),
                   rows=list(args.rows), checkpoints=checkpoints, shrink=shrink, population=args.population,
                   toy=args.toy, fast=args.fast, device=str(device), seconds=time.monotonic() - started,
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   models={item.partition('=')[0]: BaselineModel.load(item.partition('=')[2]).sha256()
                           for item in args.arms if '=' in item})
    args.output.write_text(json.dumps(payload) + '\n')
    print(f'SCORE_OK {args.output}: {len(samples)} estimates, {payload["seconds"]:.0f}s')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    def common(command):
        command.add_argument('--checkpoints', nargs='+', required=True, help="'init' or NAME=state.pt")
        command.add_argument('--rows', type=int, nargs='+', required=True, help='First validation row of each batch.')
        command.add_argument('--batch', type=int, default=8)
        command.add_argument('--seed', type=int, default=42, help='Model seed (the architecture and init).')
        command.add_argument('--tokens', choices=dust.DEFAULT_CONFIGS, default='1M')
        command.add_argument('--population', type=int, choices=dust.DRAW_CHUNK_SIZES, default=256)
        command.add_argument('--data-dir', type=Path, default=Path('data'))
        command.add_argument('--device')
        command.add_argument('--fast', action='store_true', help='Fused kernels (model.set_fast), as in training.')
        command.add_argument('--toy', action='store_true', help='Tiny model and synthetic data, for CPU checks.')
        command.add_argument('--toy-scale', type=int, default=2)
        command.add_argument('--output', type=Path, required=True)

    tape = commands.add_parser('tape')
    common(tape)
    tape.add_argument('--draws', type=int, default=64, help='Diagnostic draws per group and token.')
    tape.add_argument('--noise-seed', type=int, default=500)
    tape.set_defaults(run=run_tape)

    fitting = commands.add_parser('fit')
    fitting.add_argument('--tape', type=Path, required=True)
    fitting.add_argument('--features', choices=FEATURE_SETS, required=True)
    fitting.add_argument('--units', nargs='*', help='Only tape units whose name starts with one of these.')
    fitting.add_argument('--penalty', type=float, default=1e-3)
    fitting.add_argument('--output', type=Path, required=True)
    fitting.add_argument('--report', type=Path)
    fitting.set_defaults(run=run_fit)

    score = commands.add_parser('score')
    common(score)
    score.add_argument('--arms', nargs='+', required=True, help='clean, running, mean, oracle, NAME=MODEL.json')
    score.add_argument('--seeds', type=int, nargs='+', required=True, help='Perturbation seeds, shared by the arms.')
    score.add_argument('--tape', type=Path, help='For the oracle arm: the tape with these units.')
    score.add_argument('--warmup', type=int, default=1, help='Discarded estimates per arm and batch.')
    score.add_argument('--reference-chunk', type=int, default=1)
    score.set_defaults(run=run_score)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
