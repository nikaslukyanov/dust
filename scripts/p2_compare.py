"""Compare P2 reward-baseline arms from frozen gpu_diagnostics quality runs.

Expects ROOT/<checkpoint>-<arm>/diagnostics/result.json with arms mean, clean, running and antithetic.
The mean, clean and running arms share perturbation seeds and so share noise draws: per-seed differences
against the stock 'mean' arm are paired. Antithetic draws its noise differently and is only compared
by seed means.

For each checkpoint and population it prints, per draw group, the seed-mean cosine to the FP32 backprop
reference, the paired cosine difference against 'mean' (mean, sample SD, seeds improved), the summed
per-coordinate estimator variance relative to 'mean' over the group's matrices, and median host time.

Run: python scripts/p2_compare.py runs/p2-reward-baselines [--json out.json]
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

ARMS = ('mean', 'clean', 'running', 'antithetic')
GROUPS = ('writers', 'hidden', 'embedding', 'q', 'k', 'v', 'gate', 've', 'head')
GROUP_MATCH = {
    'writers': ('attn.c_proj', 'mlp.c_proj'), 'hidden': ('mlp.c_fc',), 'embedding': ('transformer.wte',),
    'q': ('attn.c_q',), 'k': ('attn.c_k',), 'v': ('attn.c_v',), 'gate': ('ve_gate',), 've': ('value_embeds',),
    'head': ('lm_head',),
}


def load(root):
    runs = {}
    for path in sorted(Path(root).glob('*-*/diagnostics/result.json')):
        checkpoint, arm = path.parent.parent.name.rsplit('-', 1)
        result = json.loads(path.read_text())
        runs[checkpoint, arm] = result
    return runs


def group_variance(statistics, group):
    keys = GROUP_MATCH[group]
    return sum(entry['sample_variance_per_coordinate'] * entry['coordinates']
               for name, entry in statistics.items() if any(key in name for key in keys))


def compare(runs):
    report = {}
    for checkpoint in sorted({c for c, _ in runs}):
        stock = runs.get((checkpoint, 'mean'))
        if stock is None:
            continue
        for index, population in enumerate(stock['quality']['populations']):
            label = population.get('population', population.get('scale'))
            base = {s['seed']: s for s in population['samples']}
            rows = report.setdefault(checkpoint, {}).setdefault(str(label), {})
            for arm in ARMS:
                run = runs.get((checkpoint, arm))
                if run is None or run['status'] != 'complete':
                    rows[arm] = dict(status=None if run is None else run['status'])
                    continue
                entry = run['quality']['populations'][index]
                samples = {s['seed']: s for s in entry['samples']}
                arm_rows = dict(host_ms_median=median(s['host_ms'] for s in samples.values()), groups={})
                for group in GROUPS:
                    cos = [s['per_group'][group]['cosine'] for s in samples.values() if group in s['per_group']]
                    if not cos:
                        continue
                    row = dict(cosine=mean(cos), cosine_sd=stdev(cos) if len(cos) > 1 else 0.0)
                    if arm in ('clean', 'running'):
                        diffs = [samples[k]['per_group'][group]['cosine'] - base[k]['per_group'][group]['cosine']
                                 for k in samples if k in base]
                        row.update(paired_diff=mean(diffs), paired_sd=stdev(diffs) if len(diffs) > 1 else 0.0,
                                   improved=sum(d > 0 for d in diffs), pairs=len(diffs))
                    reference = group_variance(population['matrix_statistics'], group)
                    if reference:
                        row['variance_vs_mean'] = group_variance(entry['matrix_statistics'], group) / reference
                    arm_rows['groups'][group] = row
                rows[arm] = arm_rows
    return report


def render(report):
    lines = []
    for checkpoint, populations in report.items():
        for population, arms in populations.items():
            lines.append(f'\n== {checkpoint}, population {population} ==')
            lines.append(f'{"group":10s}' + ''.join(f'{arm:>30s}' for arm in ARMS))
            for group in GROUPS:
                cells = []
                for arm in ARMS:
                    row = arms.get(arm, {}).get('groups', {}).get(group)
                    if row is None:
                        cells.append(f'{"-":>30s}')
                        continue
                    text = f'{row["cosine"]:.4f}'
                    if 'paired_diff' in row:
                        text += f' {row["paired_diff"]:+.4f}({row["improved"]}/{row["pairs"]})'
                    if 'variance_vs_mean' in row and arm != 'mean':
                        text += f' v{row["variance_vs_mean"]:.2f}'
                    cells.append(f'{text:>30s}')
                if any(c.strip() != '-' for c in cells):
                    lines.append(f'{group:10s}' + ''.join(cells))
            lines.append(f'{"host ms":10s}' + ''.join(
                f'{arms[arm]["host_ms_median"]:>30.0f}' if 'host_ms_median' in arms.get(arm, {}) else f'{"-":>30s}'
                for arm in ARMS))
    lines.append('\ncell: seed-mean cosine, paired diff vs mean (seeds improved/pairs), variance / mean-arm variance')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = compare(load(args.root))
    print(render(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
