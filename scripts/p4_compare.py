"""The decision rules of results/p4-learned-baseline/PROTOCOL.md, applied to saved results.

    headroom  Stage 0: is an ideal baseline worth at least 10% variance over the existing rules?
    heldout   Stage 2: which treatments beat both controls on unseen checkpoints, batches and seeds?
              Writes the training arms to --arms-file.
    training  Stage 3: paired validation-loss deltas against the running baseline.

Each command prints its tables, writes --json when given and exits 3 when the rule says stop, so a
Slurm job chained with afterok does not start the next stage.

    python scripts/p4_compare.py headroom ROOT/stage0-score.json --json ROOT/stage0.json
    python scripts/p4_compare.py heldout ROOT/heldout-score.json --arms-file ROOT/arms.txt
    python scripts/p4_compare.py training ROOT --arms running clean const token
"""
import argparse
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev

CONTROLS = ('clean', 'running')
TREATMENTS = ('const', 'token')
T_CRITICAL = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}  # two-sided 95%, by n
HEADROOM = 0.90        # stage 0 stops unless ideal / best control variance is at or below this
TIME_RATIO = 1.02      # a treatment's estimate time over the running arm's
DECISION_SEEDS = (43, 44, 45, 46)  # seed 42 supplied the development checkpoints
STOP = 3


def interval(values):
    """Mean and the 95% Student-t interval of a list of paired values."""
    count = len(values)
    if count < 2:
        raise ValueError('An interval needs at least two values')
    center, spread = mean(values), stdev(values)
    half = T_CRITICAL[count] * spread / sqrt(count)
    return dict(values=values, mean=center, sd=spread, se=spread / sqrt(count), low=center - half, high=center + half)


# ---- stage 0 ------------------------------------------------------------------------------------------

def headroom(score):
    """Ideal-baseline variance over the better existing rule, per group, from ``spreads``."""
    totals = {}
    for row in score['spreads']:
        key = row['group'], row['arm']
        totals[key] = totals.get(key, 0.0) + row['variance']
    report = dict(groups={}, threshold=HEADROOM)
    for group in sorted({g for g, _ in totals}):
        if not all((group, arm) in totals for arm in (*CONTROLS, 'oracle')):
            continue
        best = min(CONTROLS, key=lambda arm: totals[group, arm])
        report['groups'][group] = dict(
            best_control=best, ratio=totals[group, 'oracle'] / totals[group, best],
            clean_over_oracle=totals[group, 'clean'] / totals[group, 'oracle'],
            running_over_oracle=totals[group, 'running'] / totals[group, 'oracle'],
        )
    decisive = [report['groups'][g]['ratio'] for g in ('writers', 'hidden')]
    report['proceed'] = min(decisive) <= HEADROOM
    report['decision'] = ('proceed: an ideal baseline cuts variance by at least 10% in writers or hidden'
                          if report['proceed'] else 'stop: the ceiling is under 10% variance in writers and hidden')
    return report


def headroom_text(report):
    lines = [f'{"group":<12}{"best control":>14}{"ideal / best":>14}{"clean / ideal":>15}{"running / ideal":>17}']
    for group, r in report['groups'].items():
        lines.append(f'{group:<12}{r["best_control"]:>14}{r["ratio"]:>14.3f}{r["clean_over_oracle"]:>15.3f}'
                     f'{r["running_over_oracle"]:>17.3f}')
    return '\n'.join(lines + ['', f'stage 0: {report["decision"]}'])


# ---- stage 2 ------------------------------------------------------------------------------------------

def improvements(samples, treatment, control, field='primary'):
    """Per perturbation seed, the mean over checkpoints and batches of (control - treatment) / control."""
    cells = {}
    for row in samples:
        cells[row['checkpoint'], row['rows'], row['seed'], row['arm']] = row
    by_seed, by_checkpoint = {}, {}
    for (checkpoint, rows, seed, arm), row in cells.items():
        if arm != treatment:
            continue
        base = cells[checkpoint, rows, seed, control][field]
        gain = (base - row[field]) / base
        by_seed.setdefault(seed, []).append(gain)
        by_checkpoint.setdefault(checkpoint, {}).setdefault(seed, []).append(gain)
    pooled = interval([mean(by_seed[seed]) for seed in sorted(by_seed)])
    per_checkpoint = {name: interval([mean(seeds[seed]) for seed in sorted(seeds)])
                      for name, seeds in sorted(by_checkpoint.items())}
    return pooled, per_checkpoint


def time_ratio(samples, treatment, control='running'):
    """Per seed, the treatment's summed estimate seconds over the control's."""
    seconds = {}
    for row in samples:
        key = row['seed'], row['arm']
        seconds[key] = seconds.get(key, 0.0) + row['seconds']
    seeds = sorted({seed for seed, _ in seconds})
    return interval([seconds[seed, treatment] / seconds[seed, control] for seed in seeds])


def heldout(score):
    samples = score['samples']
    arms = score['arms']
    report = dict(comparisons={}, time={}, arms=list(CONTROLS), decisions={})
    passed = {}
    for treatment in [arm for arm in TREATMENTS if arm in arms]:
        ok = True
        for control in CONTROLS:
            pooled, per_checkpoint = improvements(samples, treatment, control)
            worse = [name for name, value in per_checkpoint.items() if value['high'] < 0]
            report['comparisons'][f'{treatment} vs {control}'] = dict(pooled=pooled, checkpoints=per_checkpoint,
                                                                      significantly_worse=worse)
            ok = ok and pooled['low'] > 0 and not worse
        report['time'][treatment] = time_ratio(samples, treatment)
        cheap = report['time'][treatment]['high'] <= TIME_RATIO
        passed[treatment] = ok and cheap
        report['decisions'][treatment] = ('pass' if passed[treatment] else
                                          'fail: not better than both controls' if not ok else
                                          'fail: estimate time above the cap')
    if 'token' in passed and 'const' in arms:
        pooled, per_checkpoint = improvements(samples, 'token', 'const')
        report['comparisons']['token vs const'] = dict(pooled=pooled, checkpoints=per_checkpoint)
        if passed['token'] and pooled['low'] <= 0:
            passed['token'] = False
            report['decisions']['token'] = 'stop: not better than the constant prior, so learning token features is not justified'
    report['arms'] += [arm for arm in TREATMENTS if passed.get(arm)]
    report['proceed'] = len(report['arms']) > len(CONTROLS)
    return report


def heldout_text(report):
    lines = []
    for name, comparison in report['comparisons'].items():
        p = comparison['pooled']
        lines.append(f'{name}: relative error reduction {100 * p["mean"]:+.2f}% '
                     f'[{100 * p["low"]:+.2f}, {100 * p["high"]:+.2f}] over {len(p["values"])} seeds')
        for checkpoint, c in comparison['checkpoints'].items():
            lines.append(f'    {checkpoint:<22}{100 * c["mean"]:+8.2f}% [{100 * c["low"]:+.2f}, {100 * c["high"]:+.2f}]')
    for arm, t in report['time'].items():
        lines.append(f'{arm} estimate time / running: {t["mean"]:.4f} [{t["low"]:.4f}, {t["high"]:.4f}]')
    lines += [f'{arm}: {decision}' for arm, decision in report['decisions'].items()]
    lines.append('stage 2: training arms ' + ' '.join(report['arms']) if report['proceed']
                 else 'stage 2: stop, no treatment passed')
    return '\n'.join(lines)


# ---- stage 3 ------------------------------------------------------------------------------------------

def load_run(root, seed, arm):
    folder = Path(root) / f'seed{seed}' / arm
    config = json.loads((folder / 'config.json').read_text())
    result = json.loads((folder / 'result.json').read_text())
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in records] != list(range(config['steps'] + 1)):
        raise ValueError(f'{folder}: incomplete metrics')
    wanted = dict(running='running', clean='clean').get(arm, 'prior')
    if config['seed'] != seed or config.get('reward_baseline', 'mean') != wanted:
        raise ValueError(f'{folder}: config does not match its folder')
    if min(r['val_loss'] for r in records if 'val_loss' in r) != result['best_val']:
        raise ValueError(f'{folder}: best validation loss does not match metrics.jsonl')
    return dict(config=config, result=result, records=records)


def capped(run, seconds):
    """Best validation loss among evaluations finished within ``seconds`` of training."""
    return min(r['val_loss'] for r in run['records'] if 'val_loss' in r and r['train_seconds'] <= seconds)


def training(root, arms, seeds):
    may_differ = {'reward_baseline', 'reward_centering', 'baseline_model'}
    runs = {(s, a): load_run(root, s, a) for s in seeds for a in arms}
    report = dict(seeds=list(seeds), runs={}, paired={}, decisions={})
    for (seed, arm), run in runs.items():
        control = runs[seed, 'running']
        changed = {k for k in control['config'].keys() | run['config'].keys()
                   if control['config'].get(k) != run['config'].get(k)} - may_differ
        if changed:
            raise ValueError(f'seed {seed} {arm}: config also differs in {sorted(changed)}')
        steps = [r for r in run['records'] if r['step'] > 0]
        report['runs'][f'seed{seed}/{arm}'] = dict(
            best_val=run['result']['best_val'], best_step=run['result']['best_step'],
            capped_val=capped(run, control['records'][-1]['train_seconds']), test=run['result']['test_at_best_val'],
            train_seconds=steps[-1]['train_seconds'], step_ms=median(r['step_host_ms'] for r in steps[3:]),
            flops=steps[-1]['flops'])
    decisive = [s for s in seeds if s in DECISION_SEEDS]
    for arm in arms:
        if arm == 'running':
            continue
        fields = {}
        for field in ('best_val', 'capped_val', 'test', 'train_seconds'):
            deltas = [report['runs'][f'seed{s}/{arm}'][field] - report['runs'][f'seed{s}/running'][field]
                      for s in decisive]
            spread = stdev(deltas) if len(deltas) > 1 else float('nan')
            fields[field] = dict(deltas=deltas, mean=mean(deltas), sd=spread, se=spread / sqrt(len(deltas)),
                                 lower=sum(d < 0 for d in deltas), n=len(deltas))
        report['paired'][f'{arm} - running'] = fields
        primary = fields['capped_val']
        consistent = primary['lower'] == primary['n'] and -primary['mean'] > 2 * primary['se']
        if primary['mean'] > -0.01:  # too small to matter, however consistent
            report['decisions'][arm] = ('negative: validation loss not lower by 0.01'
                                        + (' (a smaller gain is consistent across seeds)' if consistent else ''))
        elif consistent:
            report['decisions'][arm] = 'pass: lower by at least 0.01, on every decision seed, mean beyond 2 SE'
        else:
            report['decisions'][arm] = 'inconclusive'
    report['decision_seeds'] = decisive
    return report


def training_text(report):
    lines = [f'{"run":<20}{"best val":>10}{"step":>6}{"capped":>10}{"test":>10}{"train s":>10}{"step ms":>10}']
    for name, r in report['runs'].items():
        lines.append(f'{name:<20}{r["best_val"]:>10.5f}{r["best_step"]:>6}{r["capped_val"]:>10.5f}{r["test"]:>10.5f}'
                     f'{r["train_seconds"]:>10.2f}{r["step_ms"]:>10.1f}')
    lines.append(f'\npaired over decision seeds {report["decision_seeds"]}')
    for name, fields in report['paired'].items():
        lines.append(name)
        for field, s in fields.items():
            deltas = ' '.join(f'{d:+.5f}' for d in s['deltas'])
            lines.append(f'  {field:<14} {deltas}  mean {s["mean"]:+.5f} sd {s["sd"]:.5f} se {s["se"]:.5f} '
                         f'lower {s["lower"]}/{s["n"]}')
    lines += [''] + [f'{arm}: {decision}' for arm, decision in report['decisions'].items()]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('headroom', 'heldout'):
        command = commands.add_parser(name)
        command.add_argument('score', type=Path)
        command.add_argument('--json', type=Path)
    commands.choices['heldout'].add_argument('--arms-file', type=Path)
    train = commands.add_parser('training')
    train.add_argument('root', type=Path)
    train.add_argument('--arms', nargs='+', required=True)
    train.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    train.add_argument('--json', type=Path)
    args = parser.parse_args(argv)

    if args.command == 'training':
        report = training(args.root, args.arms, args.seeds)
        print(training_text(report))
        proceed = True
    else:
        score = json.loads(args.score.read_text())
        report = headroom(score) if args.command == 'headroom' else heldout(score)
        print(headroom_text(report) if args.command == 'headroom' else heldout_text(report))
        proceed = report['proceed']
        if args.command == 'heldout' and args.arms_file:
            args.arms_file.write_text(' '.join(report['arms']) + '\n')
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return 0 if proceed else STOP


if __name__ == '__main__':
    sys.exit(main())
