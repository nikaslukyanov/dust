"""Paired P2 training comparison: reward baselines against stock 'mean' across seeds.

Expects ROOT/seed<S>/<arm>/{config.json,metrics.jsonl,result.json} for arms mean, running and clean.
Checks that the arms of a seed differ only in the reward baseline, then reports each treatment's paired
loss deltas (treatment minus mean). The capped validation loss is the treatment's best at the last
evaluation within the mean arm's total training seconds for that seed.

Run: python scripts/p2_training.py results/p2-training [--json out.json]
"""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ARMS = ('mean', 'running', 'clean')
SEEDS = (42, 43, 44)
MAY_DIFFER = {'reward_baseline', 'reward_centering'}


def load(root, seed, arm):
    folder = root / f'seed{seed}' / arm
    config = json.loads((folder / 'config.json').read_text())
    result = json.loads((folder / 'result.json').read_text())
    records = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in records] != list(range(config['steps'] + 1)):
        raise ValueError(f'{folder}: incomplete metrics')
    if config['seed'] != seed or config.get('reward_baseline', 'mean') != arm:
        raise ValueError(f'{folder}: config does not match its folder')
    if min(r['val_loss'] for r in records if 'val_loss' in r) != result['best_val']:
        raise ValueError(f'{folder}: best validation loss does not match metrics.jsonl')
    return dict(config=config, result=result, records=records)


def capped(run, seconds):
    return min(r['val_loss'] for r in run['records'] if 'val_loss' in r and r['train_seconds'] <= seconds)


def paired(deltas):
    spread = stdev(deltas)
    return dict(deltas=deltas, mean=mean(deltas), sd=spread, se=spread / sqrt(len(deltas)),
                improved=sum(d < 0 for d in deltas))


def compare(root):
    runs = {(s, a): load(root, s, a) for s in SEEDS for a in ARMS}
    report = dict(runs={}, paired={})
    for (seed, arm), run in runs.items():
        stock = runs[seed, 'mean']
        changed = {k for k in stock['config'].keys() | run['config'].keys()
                   if stock['config'].get(k) != run['config'].get(k)} - MAY_DIFFER
        if changed:
            raise ValueError(f'seed {seed} {arm}: config also differs in {sorted(changed)}')
        cap = stock['records'][-1]['train_seconds']
        report['runs'][f'seed{seed}/{arm}'] = dict(
            best_val=run['result']['best_val'], best_step=run['result']['best_step'],
            capped_val=capped(run, cap), test=run['result']['test_at_best_val'],
            train_seconds=run['records'][-1]['train_seconds'], flops=run['records'][-1]['flops'])
    for arm in ARMS[1:]:
        report['paired'][arm] = {
            metric: paired([report['runs'][f'seed{s}/{arm}'][metric] - report['runs'][f'seed{s}/mean'][metric]
                            for s in SEEDS])
            for metric in ('best_val', 'capped_val', 'test', 'train_seconds')}
    report['paired']['clean_minus_running'] = {
        metric: paired([report['runs'][f'seed{s}/clean'][metric] - report['runs'][f'seed{s}/running'][metric]
                        for s in SEEDS]) for metric in ('best_val', 'test')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = compare(args.root)
    print(f'{"run":16s}{"best val":>10s}{"step":>6s}{"capped":>10s}{"test":>10s}{"train s":>9s}')
    for name, r in report['runs'].items():
        print(f'{name:16s}{r["best_val"]:10.5f}{r["best_step"]:6d}{r["capped_val"]:10.5f}{r["test"]:10.5f}'
              f'{r["train_seconds"]:9.2f}')
    for arm, metrics in report['paired'].items():
        print(f'\n{arm}' + ('' if 'minus' in arm else ' minus mean'))
        for metric, p in metrics.items():
            print(f'  {metric:14s}' + ' '.join(f'{d:+.5f}' for d in p['deltas']) +
                  f'  mean {p["mean"]:+.5f} sd {p["sd"]:.5f} se {p["se"]:.5f} lower {p["improved"]}/{len(SEEDS)}')
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
