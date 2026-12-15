"""Tables and verdicts of results/exact-credit/PROTOCOL.md from the saved runs.

    python scripts/exact_credit_compare.py ROOT --kind train  [--seeds 42 43 ...] [--json FILE]
    python scripts/exact_credit_compare.py ROOT --kind oracle [--seeds 42 43 44]
    python scripts/exact_credit_compare.py ROOT --kind pool   [--seeds 42 43 ...]
    python scripts/exact_credit_compare.py ROOT --kind train10m [--seeds 42 43 44]

ROOT holds KIND-seedS/ARM/{result.json, metrics.jsonl}. Arms and seeds that have not finished are left
out; a verdict needs all five seeds (rule 4), or all three at 10M tokens (addendum 4), where no seed
may be worse.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # two-sided 95% paired t threshold by number of seeds
TRAINING_ARMS = ('base', 'head', 'hidden', 'local', 'hubs', 'all', 'all2x', 'b4', 'all-b4', 'all2x-b4')
POOL_ARMS = ('base', 'pool', 'all', 'all-pool', 'b4', 'all-pool-b4')  # addendum 1
TRAIN2_ARMS = ('base', 'head', 'all', 'all2x', 'pool', 'all-pool', 'b4', 'all-b4', 'all-pool-b4')  # addendum 2
TRAIN3_ARMS = ('base', 'all-pool-b4', 'all-pool-b2', 'all-pool-b1', 'all2x-pool-b4', 'all-pool-b4-lr15',
               'all-pool-b2-lr15', 'head-b4', 'frozen-b4')  # addendum 3
TRAIN10M_ARMS = ('base', 'b4', 'all-pool', 'all-pool-b4')  # addendum 4
ARMS = dict(train=TRAINING_ARMS, pool=POOL_ARMS, train2=TRAIN2_ARMS, train3=TRAIN3_ARMS, train10m=TRAIN10M_ARMS)
PLANNED_SEEDS = dict(oracle=(42, 43, 44), oracle2=(42, 43, 44), train10m=(42, 43, 44))  # others: 42-46
CONTROLS = {'hubs': ('base', 'local'), 'all-b4': ('base', 'b4'), 'all2x-b4': ('base', 'b4'),
            'all-pool': ('base', 'all'), 'all-pool-b4': ('base', 'b4'),
            **{arm: ('base', 'all-pool-b4') for arm in ('all-pool-b2', 'all-pool-b1', 'all2x-pool-b4',
                                                        'all-pool-b4-lr15', 'all-pool-b2-lr15', 'head-b4', 'frozen-b4')}}
TIME_RULE = {'hidden': 0.20, 'all': 0.30}  # rule 2: required drop of the median update time
MARGIN = 0.015
GROUPS = ('head', 'embedding', 'writers', 'hidden', 'attention', 'scalars')
PROBE_GROUPS = ('head', 'writers', 'hidden', 'embedding', 'q', 'k', 'v')


def load_run(folder):
    """One finished run's numbers, or None."""
    if not (folder / 'result.json').is_file():
        return None
    result = json.loads((folder / 'result.json').read_text())
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line]
    steps = [r for r in records if 'step_host_ms' in r]
    probes = [r['probe']['per_group'] for r in records if 'probe' in r]
    timed = [r['step_host_ms'] for r in steps if r['step'] >= 5] or [r['step_host_ms'] for r in steps]
    return dict(test=result['test_at_best_val'], val=result['best_val'], updates=steps[-1]['step'],
                train_seconds=steps[-1]['train_seconds'], step_ms=statistics.median(timed),
                cosine={g: statistics.mean(p[g]['cosine'] for p in probes) for g in PROBE_GROUPS} if probes else {})


def load(root, kind, seeds):
    runs = {}
    for seed in seeds:
        for folder in sorted(Path(root, f'{kind}-seed{seed}').glob('*/')):
            run = load_run(folder)
            if run is not None:
                runs.setdefault(folder.name, {})[seed] = run
    return runs


def failures(root, kind, seeds):
    """{arm: [seeds]} of the runs that ended in an error (ARM/FAILED), e.g. a non-finite estimate."""
    found = {}
    for seed in seeds:
        for marker in sorted(Path(root, f'{kind}-seed{seed}').glob('*/FAILED')):
            found.setdefault(marker.parent.name, []).append(seed)
    return found


def paired(runs, arm, control, key='test'):
    """Paired differences arm - control over the seeds both finished: mean, SD, standard error, t, worse."""
    seeds = sorted(set(runs.get(arm, {})) & set(runs.get(control, {})))
    deltas = [runs[arm][s][key] - runs[control][s][key] for s in seeds]
    if not deltas:
        return None
    mean = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else float('nan')
    se = sd / math.sqrt(len(deltas))
    t = mean / se if len(deltas) > 1 and se > 0 else float('nan')
    return dict(seeds=seeds, deltas=deltas, mean=mean, sd=sd, se=se, t=t, worse=sum(d > 0 for d in deltas))


def verdicts(runs, arm, required=5):
    """The protocol's rules for one training arm; an empty dict until ``required`` seeds finished."""
    found = {}
    for control in CONTROLS.get(arm, ('base',)):
        stats = paired(runs, arm, control)
        if stats is None or len(stats['seeds']) < required:
            continue
        threshold = T95[len(stats['seeds'])]
        allowed_worse = 1 if len(stats['seeds']) >= 5 else 0
        lower = stats['mean'] < 0 and stats['t'] <= -threshold and stats['worse'] <= allowed_worse
        found[f'lower loss than {control}'] = lower
        if control == 'base':
            ratios = [runs[arm][s]['step_ms'] / runs['base'][s]['step_ms'] for s in stats['seeds']]
            if arm in TIME_RULE:
                same = stats['mean'] + threshold * stats['se'] <= MARGIN
                found['same loss, less time'] = same and max(ratios) <= 1 - TIME_RULE[arm]
            found['dominates base'] = lower and all(
                runs[arm][s]['train_seconds'] <= runs['base'][s]['train_seconds'] for s in stats['seeds'])
    return found


def training_table(runs, arms=TRAINING_ARMS):
    lines = ['| Arm | Seeds | Test loss | vs base | t | Worse | Update ms | vs base | Train s | head | writers | hidden | q | v |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        if arm not in runs:
            continue
        values = list(runs[arm].values())
        mean = lambda key: statistics.mean(v[key] for v in values)
        stats = paired(runs, arm, 'base') if arm != 'base' else None
        delta = f"{stats['mean']:+.4f} ± {stats['sd']:.4f}" if stats else ''
        ratio = paired(runs, arm, 'base', 'step_ms')
        speed = f"{100 * statistics.mean(runs[arm][s]['step_ms'] / runs['base'][s]['step_ms'] - 1 for s in ratio['seeds']):+.1f}%" \
            if stats and ratio else ''
        cosines = [statistics.mean(v['cosine'][g] for v in values) if values[0]['cosine'] else float('nan')
                   for g in ('head', 'writers', 'hidden', 'q', 'v')]
        lines.append(f"| `{arm}` | {len(values)} | {mean('test'):.4f} | {delta} | "
                     f"{stats['t']:.2f} | {stats['worse']} | " if stats else
                     f"| `{arm}` | {len(values)} | {mean('test'):.4f} |  |  |  | ")
        lines[-1] += f"{mean('step_ms'):.0f} | {speed} | {mean('train_seconds'):.0f} | " \
                     + ' | '.join(f'{c:.3f}' for c in cosines) + ' |'
    return lines


def oracle_table(runs, frozen_runs=None):
    """``frozen_runs``: where the freeze-G runs and their own base are, when not in ``runs`` (addendum 2
    reruns only the oracle arms; a frozen group does not depend on the oracle's scale)."""
    lines = ['| Group | Frozen vs base | Exact vs base | Share captured by DUST |', '|---|---:|---:|---:|']
    for group in GROUPS:
        frozen = paired(frozen_runs or runs, f'freeze-{group}', 'base')
        exact = paired(runs, f'oracle-{group}', 'base')
        if frozen is None or exact is None:
            continue
        span = frozen['mean'] - exact['mean']
        share = f"{100 * frozen['mean'] / span:.0f}%" if span > 0 else 'n/a'
        lines.append(f"| {group} | {frozen['mean']:+.4f} ± {frozen['sd']:.4f} | {exact['mean']:+.4f} ± {exact['sd']:.4f} "
                     f"| {share} |")
    everything = paired(runs, 'oracle-all', 'base')
    if everything is not None:
        lines.append(f"| every group | | {everything['mean']:+.4f} ± {everything['sd']:.4f} | |")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('root', type=Path)
    parser.add_argument('--kind', choices=('train', 'oracle', 'pool', 'train2', 'oracle2', 'train3', 'train10m'),
                        default='train')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args(argv)
    seeds = args.seeds or PLANNED_SEEDS.get(args.kind, (42, 43, 44, 45, 46))
    runs = load(args.root, args.kind, seeds)
    summary = dict(kind=args.kind, seeds=list(seeds), runs=runs, failed=failures(args.root, args.kind, seeds))
    if args.kind in ARMS:
        print('\n'.join(training_table(runs, ARMS[args.kind])))
        required = len(PLANNED_SEEDS.get(args.kind, (42, 43, 44, 45, 46)))
        summary['verdicts'] = {arm: verdicts(runs, arm, required) for arm in ARMS[args.kind][1:] if arm in runs}
        for arm, found in summary['verdicts'].items():
            for rule, passed in found.items():
                print(f"{arm}: {rule}: {'PASS' if passed else 'no'}")
    else:
        frozen = load(args.root, 'oracle', seeds) if args.kind == 'oracle2' else None
        print('\n'.join(oracle_table(runs, frozen)))
    for arm, failed in summary['failed'].items():
        print(f"{arm}: run failed (diverged) on seeds {failed}")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
