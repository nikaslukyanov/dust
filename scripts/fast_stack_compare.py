"""Paired comparison for results/fast-stack/PROTOCOL.md: the fast-path changes one at a time and together.

Expects ROOT/seed<S>/<arm>/{config.json,metrics.jsonl,result.json} for the five arms and seeds 42-46.
Checks that every arm ran the configuration and the source the protocol names, then applies its rules:

- head phase: ``head`` against ``relu2`` (faster, loss unchanged);
- combined: ``stack`` against ``base`` (faster, loss unchanged), and whether the savings add up.

If a seed folder holds gpu-samples.csv and arm-times.csv, each run also gets its mean GPU utilisation
and power, and the energy of its 61 updates.

Run: python scripts/fast_stack_compare.py ROOT [--json out.json] [--seeds 42 43 44 45 46]
"""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev

ARMS = ('upstream', 'base', 'relu2', 'head', 'stack')
SEEDS = (42, 43, 44, 45, 46)
WARMUP = 3  # updates dropped from step-time medians, as in result.json's timing
PAIRS = (('head', 'relu2'), ('stack', 'base'), ('relu2', 'base'), ('stack', 'head'),
         ('base', 'upstream'), ('stack', 'upstream'))
EXPECTED = {
    'upstream': dict(fast=False, execution='full-replay', reward_baseline='mean', site_resume=False),
    'base': dict(fast=True, execution='cached-suffix', reward_baseline='running', site_resume=False),
    'relu2': dict(fast=True, execution='cached-suffix', reward_baseline='running', site_resume=False),
    'head': dict(fast=True, execution='cached-suffix', reward_baseline='running', site_resume=False),
    'stack': dict(fast=True, execution='cached-suffix', reward_baseline='running', site_resume=True),
}
DEFAULTS = dict(fast=False, reward_baseline='mean', site_resume=False)
# The protocol's numbers
MEAN_LIMIT, SEED_LIMIT, TARGET_MARGIN, ADD_UP = 0.005, 0.01, 0.02, 0.22


def load(root, seed, arm):
    folder = Path(root) / f'seed{seed}' / arm
    config = json.loads((folder / 'config.json').read_text())
    result = json.loads((folder / 'result.json').read_text())
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in records] != list(range(config['steps'] + 1)):
        raise ValueError(f'{folder}: incomplete metrics')
    if config['seed'] != seed:
        raise ValueError(f'{folder}: config seed {config["seed"]}')
    for key, wanted in EXPECTED[arm].items():
        found = config.get(key, DEFAULTS.get(key))
        if found != wanted:
            raise ValueError(f'{folder}: {key} is {found!r}, the arm needs {wanted!r}')
    if min(r['val_loss'] for r in records if 'val_loss' in r) != result['best_val']:
        raise ValueError(f'{folder}: best validation loss does not match metrics.jsonl')
    return dict(config=config, result=result, records=records)


def check_sources(runs, seed):
    """base -> relu2 changes model.py only; relu2 -> head changes dust.py only; head and stack share both."""
    model = {arm: runs[seed, arm]['config']['model_sha256'] for arm in ARMS}
    code = {arm: runs[seed, arm]['config']['source_sha256'] for arm in ARMS}
    problems = []
    if model['base'] == model['relu2'] or code['base'] != code['relu2']:
        problems.append('base and relu2 must differ in model.py and share dust.py')
    if model['relu2'] != model['head'] or code['relu2'] == code['head']:
        problems.append('relu2 and head must share model.py and differ in dust.py')
    if (model['head'], code['head']) != (model['stack'], code['stack']):
        problems.append('head and stack must run the same source')
    if (model['head'], code['head']) != (model['upstream'], code['upstream']):
        problems.append('upstream must run the newest source')
    if problems:
        raise ValueError(f'seed {seed}: ' + '; '.join(problems))


def seconds_to(run, target):
    """Training seconds at the first evaluation at or below ``target``; None if never reached."""
    for record in run['records']:
        if record['step'] > 0 and record.get('val_loss', float('inf')) <= target:
            return record['train_seconds']
    return None


def gpu_samples(folder):
    """{arm: (mean utilisation %, mean power W, samples)} from the job's once-a-second nvidia-smi log."""
    samples, times = Path(folder) / 'gpu-samples.csv', Path(folder) / 'arm-times.csv'
    if not samples.is_file() or not times.is_file():
        return {}
    rows = []
    for line in samples.read_text().splitlines():
        cells = [cell.strip() for cell in line.split(',')]
        if len(cells) >= 5 and cells[0][:1].isdigit():  # skips the header, repeated if the job was resubmitted
            try:
                rows.append((cells[0][:19], float(cells[1]), float(cells[4])))
            except ValueError:
                continue
    out = {}
    for line in times.read_text().splitlines()[1:]:
        arm, start, end = line.split(',')
        inside = [(u, w) for stamp, u, w in rows if start <= stamp < end]
        if inside:
            out[arm] = (mean(u for u, _ in inside), mean(w for _, w in inside), len(inside))
    return out


def summarize(run, target, gpu=None):
    steps = [r for r in run['records'] if r['step'] > 0]
    kept, last = steps[WARMUP:], steps[-1]
    probes = [r['probe'] for r in steps if 'probe' in r]
    phases = sorted({name for r in kept for name in r.get('phase_seconds', ())})
    row = dict(
        best_val=run['result']['best_val'], best_step=run['result']['best_step'],
        test=run['result']['test_at_best_val'], train_seconds=last['train_seconds'],
        step_ms=median(r['step_host_ms'] for r in kept),
        step_gpu_ms=median(r['step_gpu_ms'] for r in kept) if all('step_gpu_ms' in r for r in kept) else None,
        phases={name: median(r['phase_seconds'][name] for r in kept if name in r['phase_seconds']) for name in phases},
        peak_memory_gib=last.get('peak_memory_gib'), flops_executed_per_step=last.get('flops_executed', 0) / last['step'],
        probe_cosine=mean(p['mean_group_cosine'] for p in probes) if probes else None,
        probe_head_cosine=mean(p['per_group']['head']['cosine'] for p in probes) if probes else None,
        seconds_to_target=seconds_to(run, target),
    )
    if gpu:
        utilisation, power, count = gpu
        row.update(gpu_utilisation=utilisation, gpu_power_w=power, gpu_samples=count,
                   # energy of the 61 updates: mean power over the arm's wall time, times its training seconds
                   train_energy_wh=power * last['train_seconds'] / 3600)
    return row


def paired(deltas):
    """Each delta, the mean, sample SD, SE and how many are below zero. None if a value is missing."""
    if any(d is None for d in deltas):
        return None
    spread = stdev(deltas) if len(deltas) > 1 else float('nan')
    return dict(deltas=deltas, mean=mean(deltas), sd=spread, se=spread / sqrt(len(deltas)),
                lower=sum(d < 0 for d in deltas), n=len(deltas))


def faster(summary, factor=2.0):
    """Lower on every seed and the mean saving above ``factor`` standard errors."""
    return summary is not None and summary['lower'] == summary['n'] and -summary['mean'] > factor * summary['se']


def loss_verdict(summary):
    """The protocol's 'loss unchanged' / 'loss changed' / 'inconclusive' for a paired best-validation delta."""
    if abs(summary['mean']) <= MEAN_LIMIT and max(abs(d) for d in summary['deltas']) <= SEED_LIMIT:
        return 'unchanged'
    if abs(summary['mean']) > MEAN_LIMIT and abs(summary['mean']) > 2 * summary['se']:
        return 'changed'
    return 'inconclusive'


def compare(root, seeds=SEEDS):
    runs = {(s, a): load(root, s, a) for s in seeds for a in ARMS}
    report = dict(seeds=list(seeds), runs={}, paired={}, decisions={})
    for seed in seeds:
        check_sources(runs, seed)
        gpu = gpu_samples(Path(root) / f'seed{seed}')
        target = runs[seed, 'base']['result']['best_val'] + TARGET_MARGIN
        for arm in ARMS:
            report['runs'][f'seed{seed}/{arm}'] = summarize(runs[seed, arm], target, gpu.get(arm))

    def delta(arm, reference, field, relative=False):
        values = []
        for seed in seeds:
            a, b = report['runs'][f'seed{seed}/{arm}'].get(field), report['runs'][f'seed{seed}/{reference}'].get(field)
            values.append(None if a is None or b is None else (a / b - 1 if relative else a - b))
        return paired(values)

    for arm, reference in PAIRS:
        report['paired'][f'{arm} - {reference}'] = dict(
            best_val=delta(arm, reference, 'best_val'), test=delta(arm, reference, 'test'),
            step_time_relative=delta(arm, reference, 'step_ms', relative=True),
            train_seconds_relative=delta(arm, reference, 'train_seconds', relative=True),
            seconds_to_target_relative=delta(arm, reference, 'seconds_to_target', relative=True),
            probe_cosine=delta(arm, reference, 'probe_cosine'),
            probe_head_cosine=delta(arm, reference, 'probe_head_cosine'),
            train_energy_relative=delta(arm, reference, 'train_energy_wh', relative=True),
        )

    def decide(pair):
        fields = report['paired'][pair]
        loss, speed = loss_verdict(fields['best_val']), faster(fields['step_time_relative'])
        saving = -100 * fields['step_time_relative']['mean']
        if loss == 'changed':
            return f'fail: loss changed (mean {fields["best_val"]["mean"]:+.4f})'
        if loss == 'unchanged' and speed:
            return f'pass: loss unchanged, step {saving:.1f}% lower on every seed'
        return f'inconclusive: loss {loss}, {"faster" if speed else "not faster on every seed beyond 2 SE"}'

    report['decisions']['1. head phase (head vs relu2)'] = decide('head - relu2')
    report['decisions']['2. combined (stack vs base)'] = decide('stack - base')
    saving = -report['paired']['stack - base']['step_time_relative']['mean']
    report['decisions']['3. savings add up'] = (
        f'{"yes" if saving >= ADD_UP else "no"}: combined saving {100 * saving:.1f}%, the rule needs {100 * ADD_UP:.0f}%')
    return report


def text(report):
    def cell(value, spec, width):
        return f'{"-":>{width}}' if value is None else f'{value:{spec}}'

    lines = [f'{"run":<18}{"best val":>10}{"step":>5}{"test":>10}{"step ms":>9}{"train s":>9}{"to target":>10}'
             f'{"probe":>7}{"GPU %":>7}{"W":>6}{"Wh":>7}']
    for name, r in report['runs'].items():
        lines.append(f'{name:<18}{r["best_val"]:>10.5f}{r["best_step"]:>5}{r["test"]:>10.5f}{r["step_ms"]:>9.1f}'
                     f'{r["train_seconds"]:>9.1f}{cell(r["seconds_to_target"], ">10.1f", 10)}'
                     f'{cell(r["probe_cosine"], ">7.3f", 7)}{cell(r.get("gpu_utilisation"), ">7.1f", 7)}'
                     f'{cell(r.get("gpu_power_w"), ">6.0f", 6)}{cell(r.get("train_energy_wh"), ">7.2f", 7)}')
    for name, fields in report['paired'].items():
        lines += ['', name]
        for field, summary in fields.items():
            if summary is None:
                lines.append(f'  {field:<27} not available on every seed')
                continue
            scale, unit = (100, ' %') if field.endswith('_relative') else (1, '')
            deltas = ' '.join(f'{scale * d:+.4f}' for d in summary['deltas'])
            lines.append(f'  {field:<27} {deltas}  mean {scale * summary["mean"]:+.4f}{unit} sd {scale * summary["sd"]:.4f} '
                         f'se {scale * summary["se"]:.4f} lower {summary["lower"]}/{summary["n"]}')
    lines += ['', 'median seconds per phase, mean over seeds']
    phases = sorted({p for r in report['runs'].values() for p in r['phases']})
    lines.append(f'{"arm":<10}' + ''.join(f'{p:>11}' for p in phases))
    for arm in ARMS:
        rows = [r['phases'] for name, r in report['runs'].items() if name.endswith('/' + arm)]
        lines.append(f'{arm:<10}' + ''.join(
            f'{mean(row[p] for row in rows if p in row):>11.4f}' if any(p in row for row in rows) else f'{"-":>11}'
            for p in phases))
    lines += ['', 'decisions (results/fast-stack/PROTOCOL.md)']
    lines += [f'  {name}: {decision}' for name, decision in report['decisions'].items()]
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('--json', type=Path, help='Also write the comparison as JSON.')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    args = parser.parse_args()
    summary = compare(args.root, tuple(args.seeds))
    print(text(summary))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + '\n')
