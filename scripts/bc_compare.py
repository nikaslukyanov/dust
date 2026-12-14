"""Paired comparison for results/bc-gpu/PROTOCOL.md: site resume (F2) and block-0 pass sharing (C1).

Expects ROOT/seed<S>/<arm>/{config.json,metrics.jsonl,result.json} for the five arms and seeds 42-44.
Checks that the arms of a seed differ only in the flags under test, then applies the protocol's rules:

- F2: running-site against running (step time lower, validation loss unchanged);
- C1: cprime against chubs (step time lower, validation loss not worse);
- C against the control: cprime against running, on seconds to target. The target of a seed is its
  ``mean`` arm's best validation loss; seconds to target is the training time at the first evaluation at
  or below it.

Run: python scripts/bc_compare.py ROOT [--json out.json] [--seeds 42 43 44]
"""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev

ARMS = ('mean', 'running', 'running-site', 'chubs', 'cprime')
SEEDS = (42, 43, 44)
WARMUP = 3  # updates dropped from the step-time median, as in result.json's timing
# config.json keys that the arms are allowed to differ in (the flags under test and what they imply)
# (--direct-multiple 4 rounds the coded arms' writer and hidden draws up, hence recipe and population)
MAY_DIFFER = {'reward_baseline', 'reward_centering', 'site_resume', 'multiplex', 'multiplex_hubs',
              'multiplex_match_lr', 'multiplex_shared0', 'recipe', 'population'}
EXPECTED = {
    'mean': {},
    'running': dict(reward_baseline='running'),
    'running-site': dict(reward_baseline='running', site_resume=True),
    'chubs': dict(multiplex='hadamard', multiplex_hubs=True, multiplex_match_lr=True),
    'cprime': dict(multiplex='hadamard', multiplex_hubs=True, multiplex_match_lr=True, multiplex_shared0=True,
                   site_resume=True),
}
OFF = dict(reward_baseline='mean', site_resume=False, multiplex=None, multiplex_hubs=False,
           multiplex_match_lr=False, multiplex_shared0=False)


def load(root, seed, arm):
    folder = Path(root) / f'seed{seed}' / arm
    config = json.loads((folder / 'config.json').read_text())
    result = json.loads((folder / 'result.json').read_text())
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in records] != list(range(config['steps'] + 1)):
        raise ValueError(f'{folder}: incomplete metrics')
    if config['seed'] != seed:
        raise ValueError(f'{folder}: config seed {config["seed"]}')
    for key, off in OFF.items():
        wanted = EXPECTED[arm].get(key, off)
        if config.get(key, off) != wanted:
            raise ValueError(f'{folder}: {key} is {config.get(key, off)!r}, the arm needs {wanted!r}')
    if min(r['val_loss'] for r in records if 'val_loss' in r) != result['best_val']:
        raise ValueError(f'{folder}: best validation loss does not match metrics.jsonl')
    return dict(config=config, result=result, records=records)


def seconds_to(run, target):
    """Training seconds at the first evaluation at or below ``target``; None if never reached."""
    for record in run['records']:
        if record['step'] > 0 and record.get('val_loss', float('inf')) <= target:
            return record['train_seconds']
    return None


def summarize(run, target):
    steps = [r for r in run['records'] if r['step'] > 0]
    last = steps[-1]
    return dict(
        best_val=run['result']['best_val'], best_step=run['result']['best_step'],
        test=run['result']['test_at_best_val'], train_seconds=last['train_seconds'],
        step_ms=median(r['step_host_ms'] for r in steps[WARMUP:]), flops=last['flops'],
        seconds_to_target=seconds_to(run, target),
    )


def paired(deltas):
    """Each delta, the mean, sample SD, SE and how many are below zero. None if a value is missing."""
    if any(d is None for d in deltas):
        return None
    spread = stdev(deltas) if len(deltas) > 1 else float('nan')
    return dict(deltas=deltas, mean=mean(deltas), sd=spread, se=spread / sqrt(len(deltas)),
                lower=sum(d < 0 for d in deltas), n=len(deltas))


def beats(summary, factor=2.0):
    """Lower on every seed and the mean saving above ``factor`` standard errors."""
    return summary is not None and summary['lower'] == summary['n'] and -summary['mean'] > factor * summary['se']


def compare(root, seeds=SEEDS):
    runs = {(s, a): load(root, s, a) for s in seeds for a in ARMS}
    report = dict(seeds=list(seeds), runs={}, paired={}, decisions={})
    for (seed, arm), run in runs.items():
        stock = runs[seed, 'mean']
        changed = {k for k in stock['config'].keys() | run['config'].keys()
                   if stock['config'].get(k) != run['config'].get(k)} - MAY_DIFFER
        if changed:
            raise ValueError(f'seed {seed} {arm}: config also differs in {sorted(changed)}')
        report['runs'][f'seed{seed}/{arm}'] = summarize(run, stock['result']['best_val'])

    def delta(arm, reference, field, relative=False):
        values = []
        for seed in seeds:
            a, b = report['runs'][f'seed{seed}/{arm}'][field], report['runs'][f'seed{seed}/{reference}'][field]
            values.append(None if a is None or b is None else (a / b - 1 if relative else a - b))
        return paired(values)

    for arm, reference in (('running', 'mean'), ('running-site', 'running'), ('chubs', 'running'),
                           ('cprime', 'chubs'), ('cprime', 'running')):
        report['paired'][f'{arm} - {reference}'] = dict(
            best_val=delta(arm, reference, 'best_val'), test=delta(arm, reference, 'test'),
            step_time_relative=delta(arm, reference, 'step_ms', relative=True),
            train_seconds=delta(arm, reference, 'train_seconds'),
            seconds_to_target=delta(arm, reference, 'seconds_to_target'),
        )

    f2 = report['paired']['running-site - running']
    gaps = [abs(d) for d in f2['best_val']['deltas']]
    if max(gaps) > 0.02:
        report['decisions']['F2'] = 'fail: validation loss moved by more than 0.02, not exact on GPU'
    elif beats(f2['step_time_relative']) and max(gaps) <= 0.01:
        report['decisions']['F2'] = 'pass: same loss, lower step time on every seed'
    else:
        report['decisions']['F2'] = 'inconclusive'

    c1 = report['paired']['cprime - chubs']
    if beats(c1['step_time_relative']) and c1['best_val']['mean'] <= 0.01:
        report['decisions']['C1'] = 'pass: lower step time on every seed, validation loss not worse'
    elif c1['best_val']['mean'] > 0.01:
        report['decisions']['C1'] = 'fail: validation loss worse by more than 0.01'
    else:
        report['decisions']['C1'] = 'inconclusive'

    c = report['paired']['cprime - running']
    if c['seconds_to_target'] is None:
        report['decisions']['C vs running'] = 'negative: an arm never reached the target on some seed'
    elif not beats(c['seconds_to_target']):
        report['decisions']['C vs running'] = 'negative: not faster to target'
    elif c['best_val']['mean'] > 0.01:
        report['decisions']['C vs running'] = 'trade: faster to target, final validation loss higher by more than 0.01'
    else:
        report['decisions']['C vs running'] = 'advance: faster to target, final validation loss not worse'
    return report


def text(report):
    def cell(value, spec):
        return f'{"-":>10}' if value is None else f'{value:{spec}}'

    lines = [f'{"run":<22}{"best val":>10}{"step":>6}{"test":>10}{"train s":>10}{"step ms":>10}{"to target s":>12}']
    for name, r in report['runs'].items():
        lines.append(f'{name:<22}{r["best_val"]:>10.5f}{r["best_step"]:>6}{r["test"]:>10.5f}{r["train_seconds"]:>10.2f}'
                     f'{r["step_ms"]:>10.1f}{cell(r["seconds_to_target"], ">12.2f")}')
    for name, fields in report['paired'].items():
        lines += ['', name]
        for field, summary in fields.items():
            if summary is None:
                lines.append(f'  {field:<20} not reached on every seed')
                continue
            scale, unit = (100, ' %') if field == 'step_time_relative' else (1, '')
            deltas = ' '.join(f'{scale * d:+.4f}' for d in summary['deltas'])
            lines.append(f'  {field:<20} {deltas}  mean {scale * summary["mean"]:+.4f}{unit} sd {scale * summary["sd"]:.4f} '
                         f'se {scale * summary["se"]:.4f} lower {summary["lower"]}/{summary["n"]}')
    lines += ['', 'decisions (results/bc-gpu/PROTOCOL.md)']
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
