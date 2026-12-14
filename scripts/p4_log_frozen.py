"""Log the frozen-stage results of results/p4-learned-baseline/PROTOCOL.md to Weights & Biases (Forge).

One run in group ``p4-frozen`` whose summary holds the headroom, fit and held-out numbers, with the
JSON and text reports attached as an artifact. Does nothing without WANDB_API_KEY or --wandb.

    python scripts/p4_log_frozen.py ROOT --wandb dust-hpml --wandb-entity TEAM
"""
import argparse
import json
import os
from pathlib import Path

REPORTS = ('stage0.json', 'heldout.json', 'fit-const.json', 'fit-token.json', 'stage0.txt', 'heldout.txt',
           'arms.txt', 'prior-const.json', 'prior-token.json', 'prior-sha256.txt', 'PROTOCOL.md', 'commit.txt')


def summary(root):
    """Flat {key: number or text} from whichever reports exist."""
    read = lambda name: json.loads((root / name).read_text()) if (root / name).is_file() else None
    flat = {}
    stage0 = read('stage0.json')
    if stage0:
        flat['stage0/decision'] = stage0['decision']
        for group, row in stage0['groups'].items():
            flat[f'stage0/{group}/ideal_over_best_control'] = row['ratio']
            flat[f'stage0/{group}/clean_over_ideal'] = row['clean_over_oracle']
            flat[f'stage0/{group}/running_over_ideal'] = row['running_over_oracle']
    for name in ('const', 'token'):
        report = read(f'fit-{name}.json')
        if not report:
            continue
        flat[f'fit/{name}/seconds'] = report['fit_seconds']
        flat['fit/tape_gpu_seconds'] = report['tape_seconds']
        for key, row in report['groups'].items():
            flat[f'fit/{name}/{key}/kappa'] = row['kappa']
            if row['explained'] is not None:
                flat[f'fit/{name}/{key}/explained'] = row['explained']
        if name == 'token':
            for key, row in report['headroom'].items():
                flat[f'tape/{key}/x'] = row['x']
                flat[f'tape/{key}/excess_kurtosis'] = row['excess_kurtosis']
                flat[f'tape/{key}/top_percent_share'] = row['top_percent_share']
                if row['constant_share'] is not None:
                    flat[f'tape/{key}/constant_share'] = row['constant_share']
    held = read('heldout.json')
    if held:
        flat['heldout/arms'] = ' '.join(held['arms'])
        for name, comparison in held['comparisons'].items():
            key = name.replace(' vs ', '_vs_')
            flat[f'heldout/{key}/error_reduction'] = comparison['pooled']['mean']
            flat[f'heldout/{key}/low'] = comparison['pooled']['low']
            flat[f'heldout/{key}/high'] = comparison['pooled']['high']
        for arm, ratio in held['time'].items():
            flat[f'heldout/{arm}/time_ratio'] = ratio['mean']
        for arm, decision in held['decisions'].items():
            flat[f'heldout/{arm}/decision'] = decision
    return flat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wandb', metavar='PROJECT')
    parser.add_argument('--wandb-entity')
    args = parser.parse_args()
    if not args.wandb or not os.environ.get('WANDB_API_KEY'):
        print('W&B: off, frozen summary not logged')
        return
    import wandb
    commit = (args.root / 'commit.txt').read_text().strip() if (args.root / 'commit.txt').is_file() else 'unknown'
    run = wandb.init(project=args.wandb, entity=args.wandb_entity, group='p4-frozen', job_type='diagnostic',
                     name=f'p4-frozen/{commit[:7]}', dir=str(args.root), tags=['p4', 'frozen'],
                     config=dict(commit=commit, protocol='results/p4-learned-baseline/PROTOCOL.md'))
    run.summary.update(summary(args.root))
    artifact = wandb.Artifact(f'p4-frozen-{commit[:7]}', type='diagnostic')
    for name in REPORTS:
        if (args.root / name).is_file():
            artifact.add_file(str(args.root / name))
    run.log_artifact(artifact)
    run.finish()
    print(f'W&B: frozen summary logged as {run.name}')


if __name__ == '__main__':
    main()
