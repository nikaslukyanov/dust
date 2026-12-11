"""Priority 3 frozen diagnostic: attention-internal credit rules scored against FP32 backprop.

For one frozen model and batch, and each perturbation seed:
1. run a stock DUST estimate, which yields DUST's own attention-output targets ĝ (the o@ hubs);
2. compute the exact targets ĝ* by autograd;
3. for each target (dust, exact) and credit rule (gamma, uniform, attention, exact), produce the q, k, v,
   gate and value-embedding weight gradients and score them against the FP32 backprop gradient.
Every draw-based rule consumes the same noise (the generator is reseeded per rule). The exact rule has no
draws; with the exact target it must reproduce backprop (cosine 1), which the run checks.

The question it answers: does exact local credit beat the paper's gamma with DUST's own target? If it wins
only with the exact target, the idea is capped by the target's noise (as local-horizon rewards were).

CPU:  python new_implementation/attention_credit_diagnostic.py --toy --seeds 4 --output runs/p3-cpu
GPU:  python new_implementation/attention_credit_diagnostic.py --tokens 1M --population 256 \\
          --data-dir data --checkpoint runs/bp/best.pt --seeds 3 --output runs/p3-frozen

W&B:  add --wandb PROJECT [--wandb-entity E --wandb-group G --wandb-name N --wandb-tags ...] to log the
      result (config, one summary metric per target/credit/kind, the tables, and the txt/json files).
      --upload OUTPUT/attention_credit.json logs a finished run without recomputing it.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import DUST, load_sequences, make_model, recipe  # noqa: E402
from model import GPTConfig  # noqa: E402
import attention_credit as ac  # noqa: E402
import gradient_check as gc  # noqa: E402
from toy import TOY_CONFIG, toy_recipe, toy_sequences  # noqa: E402

CREDITS = ('gamma', 'uniform', 'attention', 'exact')
TARGETS = ('dust', 'exact')


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def mean_sd(values):
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, sd


def run(model, settings, x, y, seeds, scale, credits, chunk):
    device = x.device
    sites = ac.internal_sites(model.config)
    reference, _ = gc.reference_gradients(model, x, y, chunk=chunk)
    valid = (y != -1).sum()
    reference = {name: reference[name] * valid for name in sites}
    exact_targets = ac.exact_targets(model, x, y, chunk=chunk)
    draws = {kind: count * scale for kind, count in settings.local.items()}
    samples = []  # one row per (seed, target, credit, parameter)
    timings = {}
    for seed in seeds:
        estimator = DUST(model, settings, seed=seed)
        try:
            with torch.no_grad():
                estimator.estimate(x, y)
                dust_targets = dict(estimator.targets)
                hub_cosine = {layer: cosine(dust_targets[layer], exact_targets[layer]) for layer in dust_targets}
                for target_name, targets in (('dust', dust_targets), ('exact', exact_targets)):
                    for credit in credits:
                        estimator.generator.manual_seed(10_000 + seed)
                        synchronize(device)
                        start = time.perf_counter()
                        found = ac.internal_errors(estimator, credit, targets, draws, kinds=tuple(settings.local))
                        synchronize(device)
                        timings.setdefault((target_name, credit), []).append(time.perf_counter() - start)
                        for name, gradient in found.items():
                            kind, layer = sites[name]
                            truth = reference[name]
                            samples.append(dict(
                                seed=seed, target=target_name, credit=credit, parameter=name, kind=kind,
                                layer=layer, cosine=cosine(gradient, truth),
                                norm_ratio=(gradient.norm() / truth.norm()).item(),
                            ))
        finally:
            estimator.close()
        samples.append(dict(seed=seed, hub_cosine=hub_cosine))
    return samples, {f'{t}/{c}': v for (t, c), v in timings.items()}


def summarize(samples, credits, kinds):
    """Per (target, credit, kind): mean over seeds of the equally weighted mean over that kind's matrices."""
    rows = [s for s in samples if 'credit' in s]
    seeds = sorted({s['seed'] for s in rows})
    table = {}
    for target in TARGETS:
        for credit in credits:
            for kind in kinds:
                per_seed_cos, per_seed_norm = [], []
                for seed in seeds:
                    picked = [s for s in rows if (s['seed'], s['target'], s['credit'], s['kind'])
                              == (seed, target, credit, kind)]
                    if picked:
                        per_seed_cos.append(sum(s['cosine'] for s in picked) / len(picked))
                        per_seed_norm.append(sum(s['norm_ratio'] for s in picked) / len(picked))
                if per_seed_cos:
                    table[f'{target}/{credit}/{kind}'] = dict(
                        cosine=mean_sd(per_seed_cos), norm_ratio=mean_sd(per_seed_norm), seeds=len(per_seed_cos))
    hubs = [s['hub_cosine'] for s in samples if 'hub_cosine' in s]
    hub_summary = {layer: mean_sd([h[layer] for h in hubs]) for layer in hubs[0]} if hubs else {}
    return table, hub_summary


def render(table, hubs, timings, credits, kinds, header):
    lines = [header, '',
             'Cosine to FP32 backprop (mean ± sample SD over perturbation seeds; each seed averages the',
             "kind's matrices equally) | norm / backprop. Rows: target x kind. Columns: credit rule.", '']
    lines.append(f'{"target":8s}{"kind":6s}' + ''.join(f'{c:>24s}' for c in credits))
    for target in TARGETS:
        for kind in kinds:
            cells = ''
            for credit in credits:
                entry = table.get(f'{target}/{credit}/{kind}')
                if entry is None:
                    cells += f'{"-":>24s}'
                    continue
                (c, sd), (r, _) = entry['cosine'], entry['norm_ratio']
                cells += f'{c:+8.3f} ±{sd:5.3f} |x{r:6.2f}'
            lines.append(f'{target:8s}{kind:6s}{cells}')
        lines.append('')
    lines.append("DUST's attention-output target vs exact (cosine per block): " + ', '.join(
        f'{layer}: {m:+.3f}' for layer, (m, _) in hubs.items()))
    lines.append('')
    lines.append('Median seconds for the local phase, per rule (target/credit): ' + ', '.join(
        f'{name} {sorted(v)[len(v) // 2]:.3f}' for name, v in timings.items()))
    return '\n'.join(lines)


def log_to_wandb(report, output, args):
    """One W&B run per diagnostic: config, flat summary metrics, two tables, and the result files."""
    import wandb

    config = {k: v for k, v in report.items() if k not in ('samples', 'summary', 'timings', 'hub_cosine')}
    run = wandb.init(project=args.wandb, entity=args.wandb_entity, group=args.wandb_group,
                     name=args.wandb_name or output.name, tags=args.wandb_tags, config=config,
                     job_type='attention-credit-diagnostic', dir=str(output))
    summary = {}
    table = wandb.Table(columns=['target', 'credit', 'kind', 'cosine', 'cosine_sd', 'norm_ratio', 'seeds'])
    for key, entry in report['summary'].items():
        target, credit, kind = key.split('/')
        (c, sd), (r, _) = entry['cosine'], entry['norm_ratio']
        summary[f'cosine/{target}/{credit}/{kind}'] = c
        summary[f'norm_ratio/{target}/{credit}/{kind}'] = r
        table.add_data(target, credit, kind, c, sd, r, entry['seeds'])
    for layer, (m, _) in report['hub_cosine'].items():
        summary[f'hub_cosine/block{layer}'] = m
    for name, values in report['timings'].items():
        summary[f'local_seconds/{name}'] = sorted(values)[len(values) // 2]
    summary['check/exact_credit_exact_target_min_cosine'] = report['check']['exact_credit_exact_target_min_cosine']
    samples = [s for s in report['samples'] if 'credit' in s]
    columns = ['seed', 'target', 'credit', 'parameter', 'kind', 'layer', 'cosine', 'norm_ratio']
    run.log({'summary_table': table,
             'samples': wandb.Table(columns=columns, data=[[s[c] for c in columns] for s in samples])})
    run.summary.update(summary)
    for name in ('attention_credit.txt', 'attention_credit.json'):
        if (output / name).exists():
            run.save(str(output / name), base_path=str(output), policy='now')
    run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--toy', action='store_true', help='CPU toy model and data (a correctness run only)')
    parser.add_argument('--tokens', default='1M', help='Recipe table (1M or 10M)')
    parser.add_argument('--population', type=int, default=256)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--train-file', default='train_1M.pt')
    parser.add_argument('--checkpoint', type=Path, help='Model state dict (e.g. backprop best.pt); default: init')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--model-seed', type=int, default=0)
    parser.add_argument('--scale', type=int, default=1, help='Multiply the recipe local draws (draw rules only)')
    parser.add_argument('--hub-scale', type=int, default=1,
                        help="Multiply the recipe's hub draws (a better target ĝ for every rule)")
    parser.add_argument('--credits', nargs='+', choices=CREDITS, default=list(CREDITS))
    parser.add_argument('--chunk', type=int, help='Sequences per reference backward (default: 1 on CUDA)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--wandb', metavar='PROJECT', help='Log the result to this W&B project')
    parser.add_argument('--wandb-entity')
    parser.add_argument('--wandb-group', default='p3-attention-credit')
    parser.add_argument('--wandb-name')
    parser.add_argument('--wandb-tags', nargs='*', default=['p3', 'attention-credit', 'frozen'])
    parser.add_argument('--upload', type=Path, metavar='JSON', help='Log a finished attention_credit.json to W&B')
    args = parser.parse_args()
    if args.upload:
        if not args.wandb:
            parser.error('--upload needs --wandb PROJECT')
        log_to_wandb(json.loads(args.upload.read_text()), args.upload.parent, args)
        return
    if args.output is None:
        parser.error('--output is required')

    device = torch.device(args.device)
    if args.toy:
        config, settings = TOY_CONFIG, toy_recipe()
        rows = toy_sequences(args.batch, args.model_seed)
        data = dict(source='toy rule', seed=args.model_seed)
    else:
        config, settings = GPTConfig(), recipe(args.tokens, args.population)
        rows = load_sequences(args.data_dir / args.train_file, args.batch, config.sequence_len)
        data = dict(source=str(args.data_dir / args.train_file), first_row=0, rows=args.batch)
    if args.hub_scale != 1:
        settings = replace(settings, hubs=[h * args.hub_scale for h in settings.hubs])
    model = make_model(config, device, args.model_seed).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True), strict=True)
    rows = rows.to(device)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    chunk = args.chunk or (1 if device.type == 'cuda' else None)
    kinds = tuple(settings.local)

    started = time.time()
    samples, timings = run(model, settings, x, y, range(args.seeds), args.scale, args.credits, chunk)
    table, hubs = summarize(samples, args.credits, kinds)

    exact_rows = [s for s in samples if s.get('target') == 'exact' and s.get('credit') == 'exact']
    worst = min((s['cosine'] for s in exact_rows), default=None)
    check = dict(exact_credit_exact_target_min_cosine=worst,
                 passed=worst is None or worst > (0.999 if device.type == 'cpu' else 0.99))

    header = (f'{"toy" if args.toy else "real"} model, '
              f'{"checkpoint " + str(args.checkpoint) if args.checkpoint else "initial weights"}, '
              f'batch {args.batch} x {config.sequence_len}, {args.seeds} seeds, local draws x{args.scale} '
              f'{dict(settings.local)}, hubs {list(settings.hubs)}, gamma {settings.gamma}, device {device}')
    text = render(table, hubs, timings, args.credits, kinds, header)
    text += f"\n\nSanity check (exact credit + exact target = backprop): min cosine {worst}, " \
            f"{'PASS' if check['passed'] else 'FAIL'}"
    print(text, flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True,
                                    cwd=Path(__file__).parent).stdout.strip())
    except OSError:
        commit, dirty = None, None
    report = dict(
        command=sys.argv, commit=commit, dirty=dirty, torch=torch.__version__, python=platform.python_version(),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        config=str(config), recipe=dict(local=dict(settings.local), gamma=settings.gamma, nrep=settings.nrep),
        scale=args.scale, hub_scale=args.hub_scale, hubs=list(settings.hubs), seeds=args.seeds, checkpoint=str(args.checkpoint) if args.checkpoint else None,
        data=data, seconds=time.time() - started, check=check,
        summary={k: v for k, v in table.items()}, hub_cosine=hubs, timings=timings, samples=samples,
    )
    (args.output / 'attention_credit.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    (args.output / 'attention_credit.txt').write_text(text + '\n')
    if args.wandb:
        log_to_wandb(json.loads(json.dumps(report, default=str)), args.output, args)
    if not check['passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
