"""Priority 5: the marginal value of a draw, per group, from paired trial updates.

Method B allocated draws by gradient noise: Neyman (K_i proportional to sigma_i / sqrt(c_i)) or the
agreement norm test. In a pure variance model a unit's error after K draws is b + v / K, so one more
draw is worth v / K^2. Ranking units by that per unit of cost is the Neyman rule, which already lost.
This probe asks a different question: **how much lower is the loss after the update** when a group
gets more draws, per extra unit of cost? That answer includes what the variance rule ignores: each
parameter's learning rate (the token embedding steps at lr 1000), the loss curvature, and the
(1 - 1/n) centering shrink.

The protocol, from one model and optimizer state, for every replicate seed s:

1. ``base``: the recipe as shipped. One DUST estimate with ``noise_streams = s``, one SGD step,
   then the mean loss on the dev rows.
2. For each coarse group g and factor f (default 0.5 and 1.5): the same, with only g's draws
   scaled by f (rounded to whole chunks, at least one). With per-group noise streams every other
   group sees exactly the same noise as ``base``, and g's first draws are the same draws, so the
   paired difference measures the count change alone.
3. Restore the weights and optimizer state before every arm.

Per group, the central difference value = (dev loss at f_low - dev loss at f_high) / (cost at f_high -
cost at f_low) is the loss drop bought per unit of extra work, in modeled FLOPs ('needed') and in
measured estimate seconds. A positive value means more draws help. Seeds give a paired mean and
standard error. With ``reference``, each arm also records the squared gradient error per parameter
group against FP32 backprop on the probe batch: the variance rule's view, for contrast.

The dev rows are validation rows [0, dev_rows); [dev_rows, 2 * dev_rows) are kept for testing any
reallocation built from these numbers (Priority 5 decision step). The test split is never read.

Run on a GPU:   python new_implementation/marginal_allocation.py --tokens 1M --states 0 30 --seeds 32 \
                    --fast --reference --output runs/p5-marginal
CPU check:      python new_implementation/marginal_allocation.py --toy --states 0 5 --seeds 2 --output runs/p5-toy
"""
import argparse
import copy
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accounting import analytic_cost  # noqa: E402
from allocation import override_draws, unit_counts, with_counts  # noqa: E402
from dust import DUST, evaluate, make_model, make_optimizer, recipe as make_recipe  # noqa: E402
from groups import layer_of, param_group  # noqa: E402

DEFAULT_FACTORS = (0.5, 1.5)


def coarse_groups(n_layer):
    """Allocation units pooled into six probe groups: writers and hidden, early and late blocks;
    the attention outputs (hubs); the token embedding."""
    half = n_layer // 2
    groups = {}
    for kind in ('writers', 'hidden'):
        groups[f'{kind}.early'] = [f'{kind}.{layer}' for layer in range(half)]
        groups[f'{kind}.late'] = [f'{kind}.{layer}' for layer in range(half, n_layer)]
    groups['hubs'] = [f'hubs.{layer}' for layer in range(n_layer)]
    groups['embedding'] = ['embedding']
    return groups


def error_group(name, n_layer):
    """The group a parameter's gradient error is reported under: writers/hidden split early and late."""
    group = param_group(name)
    if group in ('writers', 'hidden'):
        return f"{group}.{'early' if layer_of(name) < n_layer // 2 else 'late'}"
    return group


def scaled(recipe, units, factor, quantum):
    """``recipe`` with each of ``units`` scaled by ``factor``, in whole multiples of ``quantum``, at least one."""
    counts = unit_counts(recipe, hubs=True)
    for unit in units:
        counts[unit] = max(quantum, quantum * math.floor(counts[unit] * factor / quantum + 0.5))  # half up
    return with_counts(recipe, counts)


def arms(recipe, n_layer, factors=DEFAULT_FACTORS, world=1):
    """[(name, group, factor, recipe)], ``base`` first; arms that round back to the base are dropped."""
    quantum = world * recipe.nrep
    out = [('base', None, 1.0, recipe)]
    for group, units in coarse_groups(n_layer).items():
        for factor in factors:
            changed = scaled(recipe, units, factor, quantum)
            if changed != recipe:
                out.append((f'{group}x{factor:g}', group, factor, changed))
    return out


def shift_arms(recipe, sizes, donor='hidden.0', receiver='embedding', world=1):
    """[(name, None, 1.0, recipe)]: ``base`` first, then for each n in ``sizes`` the recipe with n draws
    moved from ``donor`` to ``receiver`` (the Priority 5 decision step). The donor keeps at least one chunk."""
    quantum = world * recipe.nrep
    counts = unit_counts(recipe, hubs=True)
    out = [('base', None, 1.0, recipe)]
    for n in sizes:
        if n <= 0 or n % quantum or counts[donor] - n < quantum:
            raise ValueError(f'shift {n}: must be a positive multiple of {quantum} leaving {donor} at least {quantum}')
        changed = override_draws(recipe, [f'{receiver}={counts[receiver] + n}', f'{donor}={counts[donor] - n}'], quantum)
        out.append((f'shift{n}', None, 1.0, changed))
    return out


def compare(records):
    """Per non-base arm: paired mean dev-loss change vs ``base`` (negative = better), its SE and z,
    and how many seeds it beat base on."""
    by = {}
    for r in records:
        by.setdefault(r['arm'], {})[r['seed']] = r
    base = by['base']
    out = {}
    for arm, rows in by.items():
        if arm == 'base':
            continue
        deltas = [rows[s]['dev_loss'] - base[s]['dev_loss'] for s in base]
        mean, se = _mean_se(deltas)
        out[arm] = dict(dev_loss_delta=mean, se=se, z=mean / se if se and se > 0 else math.nan,
                        wins=sum(d < 0 for d in deltas), seeds=len(deltas),
                        seconds_delta=statistics.median(rows[s]['seconds'] for s in base)
                        - statistics.median(base[s]['seconds'] for s in base))
    return out


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def trial(model, start, optimizer, optimizer_start, recipe, x, y, dev, streams, *, reference=None,
          antithetic=False, later=()):
    """Updates from ``start`` with ``recipe``: (dev loss after the last, estimate seconds, errors).

    The first update uses (x, y); ``later`` holds the (x, y) batches of any further updates, which keep
    the same recipe and momentum. Update i > 0 uses noise streams '<streams>.<i>', the same in every arm.
    Errors (vs ``reference``) are for the first update's estimate; seconds sum over all updates.
    """
    device = x.device
    model.load_state_dict(start)
    optimizer.load_state_dict(copy.deepcopy(optimizer_start))
    estimator = DUST(model, recipe, seed=0, antithetic=antithetic)
    estimator.noise_streams = streams
    try:
        sync(device)
        began = time.perf_counter()
        gradients, valid_tokens, _ = estimator.estimate(x, y)
        sync(device)
        seconds = time.perf_counter() - began
        errors = None
        if reference is not None:
            n_layer = model.config.n_layer
            errors = {}
            for name, ref in reference.items():
                diff = (gradients[name] / valid_tokens).float() - ref.float()
                group = error_group(name, n_layer)
                errors[group] = errors.get(group, 0.0) + diff.pow(2).sum().item()
        estimator.apply(gradients, valid_tokens, optimizer)
        for i, (bx, by) in enumerate(later, start=1):
            estimator.noise_streams = f'{streams}.{i}'
            sync(device)
            began = time.perf_counter()
            gradients, valid_tokens, _ = estimator.estimate(bx, by)
            sync(device)
            seconds += time.perf_counter() - began
            estimator.apply(gradients, valid_tokens, optimizer)
    finally:
        estimator.close()
    return evaluate(model, dev, device), seconds, errors


def _mean_se(values):
    if len(values) < 2:
        return values[0] if values else math.nan, math.nan
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def summarize(records, arm_table, flops):
    """Per group: paired central-difference loss drop, its value per GFLOP and per second, and the
    paired change in each group's squared gradient error (when recorded)."""
    by = {}
    for r in records:
        by.setdefault(r['arm'], {})[r['seed']] = r
    base = by['base']
    seconds = {arm: statistics.median(r['seconds'] for r in rows.values()) for arm, rows in by.items()}
    groups = {}
    for name, group, factor, _ in arm_table:
        if group is not None:  # base is every group's factor-1 point, so a dropped arm leaves a one-sided difference
            groups.setdefault(group, {1.0: 'base'})[factor] = name
    out = {}
    for group, named in groups.items():
        low, high = named.get(min(named)), named.get(max(named))
        entry = {'arms': named}
        for name in named.values():
            if name == 'base':
                continue
            deltas = [by[name][s]['dev_loss'] - base[s]['dev_loss'] for s in base]
            mean, se = _mean_se(deltas)
            entry[name] = dict(dev_loss_delta=mean, se=se, extra_gflops=(flops[name] - flops['base']) / 1e9,
                               extra_seconds=seconds[name] - seconds['base'])
        if low != high:
            drops = [by[low][s]['dev_loss'] - by[high][s]['dev_loss'] for s in base]
            mean, se = _mean_se(drops)
            gflops = (flops[high] - flops[low]) / 1e9
            dt = seconds[high] - seconds[low]
            entry['central'] = dict(
                loss_drop=mean, se=se, z=mean / se if se and se > 0 else math.nan,
                gflops=gflops, seconds=dt,
                drop_per_tflop=mean / gflops * 1e3 if gflops else math.nan,
                drop_per_second=mean / dt if dt > 0 else math.nan,
            )
            if base[next(iter(base))].get('errors'):
                err = {}
                for key in base[next(iter(base))]['errors']:
                    diffs = [by[low][s]['errors'][key] - by[high][s]['errors'][key] for s in base]
                    m, e = _mean_se(diffs)
                    err[key] = dict(error_drop=m, se=e)
                entry['central']['gradient_error_drop'] = err
        out[group] = entry
    return out


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def advance(model, recipe, optimizer, training, start, stop, batch_size, seed, generator_state=None):
    """Stock DUST updates ``start`` .. ``stop - 1`` (one generator, no streams), on the training rows in
    order. Returns the generator state, so a later call continues the same noise sequence."""
    estimator = DUST(model, recipe, seed=seed)
    if generator_state is not None:
        estimator.generator.set_state(generator_state)
    device = next(model.parameters()).device
    try:
        for step in range(start, stop):
            batch = training[step * batch_size:(step + 1) * batch_size].to(device)
            estimator.step(batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), optimizer)
        return estimator.generator.get_state()
    finally:
        estimator.close()


def probe_state(model, recipe, optimizer, x, y, dev, seeds, arm_table, *, reference=False, echo=print, later=()):
    """Every arm for every seed from the model's current state. Returns the raw records.
    ``later``: batches for further updates per trial (multi-step probe, see trial)."""
    from gradient_check import reference_gradients
    start, optimizer_start = snapshot(model), copy.deepcopy(optimizer.state_dict())
    ref = None
    if reference:
        ref, _ = reference_gradients(model, x, y)
        ref = {k: v.detach().clone() for k, v in ref.items()}
        model.load_state_dict(start)
    records = []
    for seed in seeds:
        for name, group, factor, arm_recipe in arm_table:
            loss, seconds, errors = trial(model, start, optimizer, optimizer_start, arm_recipe, x, y, dev,
                                          streams=seed, reference=ref, later=later)
            if not math.isfinite(loss):
                raise FloatingPointError(f'{name} seed {seed}: non-finite dev loss')
            records.append(dict(arm=name, group=group, factor=factor, seed=seed, dev_loss=loss,
                                seconds=seconds, errors=errors))
            echo(f'  seed {seed} {name:>20}: dev {loss:.5f}  {seconds:.2f} s')
    model.load_state_dict(start)
    optimizer.load_state_dict(optimizer_start)
    return records


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--tokens', default='1M', choices=('1M', '10M'))
    p.add_argument('--population', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8, help='Sequences per update (probe batch).')
    p.add_argument('--seed', type=int, default=42, help='Model init, data order and warm-up noise.')
    p.add_argument('--states', type=int, nargs='+', default=[0, 30],
                   help='Probe after this many stock DUST updates (0 = initialization).')
    p.add_argument('--seeds', type=int, default=32, help='Paired noise replicates per arm.')
    p.add_argument('--first-seed', type=int, default=0, help='Replicates are first-seed .. first-seed + seeds - 1.')
    p.add_argument('--trial-steps', type=int, default=1,
                   help='Updates per trial with the changed allocation, on consecutive training batches.')
    p.add_argument('--factors', type=float, nargs=2, default=list(DEFAULT_FACTORS))
    p.add_argument('--dev-rows', type=int, default=32)
    p.add_argument('--reserved', action='store_true',
                   help='Score on the reserved validation rows [dev_rows, 2 * dev_rows) instead of the dev rows.')
    p.add_argument('--shifts', type=int, nargs='+',
                   help='Decision step: compare base with recipes that move N draws from hidden.0 to the embedding '
                        '(same modeled FLOPs), instead of the per-group arms.')
    p.add_argument('--reference', action='store_true', help='Also record gradient error vs FP32 backprop.')
    p.add_argument('--checkpoint', type=Path, help='Start from these weights (zero momentum) instead of init.')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--toy', action='store_true', help='CPU toy model and data.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wandb', metavar='PROJECT')
    p.add_argument('--wandb-entity')
    p.add_argument('--wandb-group', default='p5-marginal')
    return p.parse_args(argv)


def merge(directories, output):
    """Pool the records of probe runs that differ only in their seeds; write the combined result.json."""
    manifests = [json.loads((Path(d) / 'manifest.json').read_text()) for d in directories]
    arms_ = manifests[0]['arms']
    if any(m['arms'] != arms_ for m in manifests):
        raise ValueError('The runs probe different arms')
    arm_table = [(name, a['group'], a['factor'], None) for name, a in arms_.items()]
    flops = {name: a['flops_needed'] for name, a in arms_.items()}
    pooled = {}
    for d in directories:
        for state, entry in json.loads((Path(d) / 'result.json').read_text())['states'].items():
            pooled.setdefault(state, []).extend(entry['records'])
    result = dict(merged=[str(d) for d in directories], states={})
    for state, records in pooled.items():
        seeds = [r['seed'] for r in records if r['arm'] == 'base']
        if len(seeds) != len(set(seeds)):
            raise ValueError(f'state {state}: a seed appears in more than one run')
        shifted = all(a['group'] is None for a in arms_.values())
        summary = compare(records) if shifted else summarize(records, arm_table, flops)
        result['states'][state] = dict(records=records, summary=summary)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    (output / 'manifest.json').write_text(json.dumps(manifests[0], indent=2))
    return result


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == '--merge':  # marginal_allocation.py --merge OUTPUT RUN_DIR...
        return merge(argv[2:], argv[1])
    args = parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        sys.exit(f'{args.output} is not empty; use a new output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.toy:
        from toy import TOY_CONFIG, toy_data, toy_recipe
        config, recipe = TOY_CONFIG, toy_recipe()
        training, validation, _ = toy_data(steps=max(args.states) + args.trial_steps, batch=args.batch_size,
                                           held_out=2 * args.dev_rows)
    else:
        from dust import DEFAULT_CONFIGS, load_sequences
        from model import GPTConfig
        config, recipe = GPTConfig(), make_recipe(args.tokens, args.population)
        steps = DEFAULT_CONFIGS[args.tokens]['steps']
        training = load_sequences(args.data_dir / f'train_{args.tokens}.pt', steps * 8)
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed + 1))
        training = training[order]  # the training run's data order (dust.py main)
        validation = load_sequences(args.data_dir / 'val.pt', 544)
        if (max(args.states) + args.trial_steps) * args.batch_size > len(training):
            sys.exit('--states runs past the training data')
    if args.fast:
        import model as model_module
        model_module.set_fast(True)
    rows = (args.dev_rows, 2 * args.dev_rows) if args.reserved else (0, args.dev_rows)
    dev = validation[rows[0]:rows[1]]
    if args.shifts:
        arm_table = shift_arms(recipe, args.shifts)
    else:
        arm_table = arms(recipe, config.n_layer, tuple(args.factors))
    flops = {name: analytic_cost(r, config, batch=args.batch_size).flops_total for name, _, _, r in arm_table}

    manifest = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        commit=git_commit(), device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
        torch=torch.__version__, dev_rows=[0, args.dev_rows], reserved_rows=[args.dev_rows, 2 * args.dev_rows], scored_rows=list(rows),
        arms={name: dict(group=group, factor=factor, writers=r.writers, hidden=r.hidden, hubs=r.hubs,
                         embedding=r.embedding, flops_needed=flops[name])
              for name, group, factor, r in arm_table},
    )
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))

    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(project=args.wandb, entity=args.wandb_entity, group=args.wandb_group,
                               name=f'{args.wandb_group}/{args.output.parent.name}/{args.output.name}', config=manifest,
                               dir=str(args.output), tags=['p5', 'marginal-allocation'])

    model = make_model(config, device, args.seed)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    result = dict(states={})
    optimizer, done, generator_state = make_optimizer(model, recipe), 0, None
    for state in sorted(args.states):
        generator_state = advance(model, recipe, optimizer, training, done, state, args.batch_size,
                                  args.seed, generator_state)
        done = state
        batch = training[state * args.batch_size:(state + 1) * args.batch_size].to(device)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        later = []
        for step in range(state + 1, state + args.trial_steps):
            b = training[step * args.batch_size:(step + 1) * args.batch_size].to(device)
            later.append((b[:, :-1].contiguous(), b[:, 1:].contiguous()))
        print(f'state {state}: dev {evaluate(model, dev, device):.5f}')
        records = probe_state(model, recipe, optimizer, x, y, dev,
                              range(args.first_seed, args.first_seed + args.seeds), arm_table,
                              reference=args.reference, later=later)
        if args.shifts:
            summary = compare(records)
            result['states'][str(state)] = dict(records=records, summary=summary)
            for arm, c in summary.items():
                print(f"  {arm:>14}: dev change {c['dev_loss_delta']:+.5f} ± {c['se']:.5f} (z {c['z']:+.2f}), "
                      f"better on {c['wins']}/{c['seeds']} seeds, {c['seconds_delta']:+.2f} s")
                if wandb_run:
                    wandb_run.log({f'state{state}/{arm}/{k}': v for k, v in c.items() if isinstance(v, (int, float))})
            (args.output / 'result.json').write_text(json.dumps(result, indent=2))
            continue
        summary = summarize(records, arm_table, flops)
        result['states'][str(state)] = dict(records=records, summary=summary)
        for group, entry in summary.items():
            c = entry.get('central', {})
            print(f"  {group:>14}: drop {c.get('loss_drop', math.nan):+.5f} ± {c.get('se', math.nan):.5f} "
                  f"(z {c.get('z', math.nan):+.2f}), {c.get('drop_per_tflop', math.nan):+.5f} per TFLOP")
            if wandb_run:
                wandb_run.log({f'state{state}/{group}/{k}': v for k, v in c.items() if isinstance(v, float)})
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))
    if wandb_run:
        wandb_run.finish()
    return result


if __name__ == '__main__':
    main()
