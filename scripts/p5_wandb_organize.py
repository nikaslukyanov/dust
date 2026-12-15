"""Put every Priority 5 reallocation training run on W&B into one group, with matching fields.

    python scripts/p5_wandb_organize.py            # dry run: check each run and print the planned changes
    python scripts/p5_wandb_organize.py --apply    # set group, tags, config fields and notes

Two sets of runs train the same three arms (base, shift10, shift20) on L40S:
- `p5-realloc/seed{42,43,44}/<arm>`: Insomnia, logged live by scripts/p5_realloc.sbatch;
- `p5-verify/seed{42..46}/<arm>`: Modal (scripts/modal_p5_verify.py), uploaded later from
  results/p5-verify by wandb_backfill.py, which grouped them per seed.
Afterwards all of them sit in group `p5-realloc`, tagged p5, realloc, seedN, the arm, and insomnia or
modal, with config fields p5_arm, p5_seed, p5_source, p5_original_group and p5_delta_vs_base (arm test
loss - base test loss, same source and seed). Names are kept, so the source stays visible.

Before changing anything, each run is checked against the files in results/:
- the arm must match the run's own recipe (embedding / hidden.0 draws);
- its test loss must equal result.json;
- for Insomnia runs, its id must equal wandb_id.txt.
A failed check stops the script. Nothing is deleted. Rerunning is idempotent.
"""
import argparse
import json
import math
import os
import re
from pathlib import Path

ENTITY = os.environ.get('WANDB_ENTITY', 'dyf2101-columbia-university')
PROJECT = os.environ.get('WANDB_PROJECT', 'dust-hpml')
GROUP = 'p5-realloc'
ROOT = Path(__file__).resolve().parent.parent
ARMS = {  # arm: (embedding draws, block-0 MLP hidden draws, description)
    'base': (10, 38, 'CONTROL. Paper recipe at 1M tokens / population 256: embedding 10, hidden.0 38.'),
    'shift10': (20, 28, '10 draws moved from block 0\'s MLP hidden layer to the token embedding (20 / 28). '
                        'Same FLOPs: both rerun the whole network.'),
    'shift20': (30, 18, '20 draws moved from block 0\'s MLP hidden layer to the token embedding (30 / 18). '
                        'Same FLOPs: both rerun the whole network.'),
}
SOURCES = {  # name prefix: (source tag, results folder pattern)
    'p5-realloc': ('insomnia', 'results/p5-realloc/train-seed{seed}/{arm}'),
    'p5-verify': ('modal', 'results/p5-verify/seed{seed}/{arm}'),
}
NAME = re.compile(r'^(p5-realloc|p5-verify)/seed(\d+)/(base|shift10|shift20)$')
RESULT = ('P5 result (paired test-loss change vs base, mean ± SD over seeds, same FLOPs): Modal seeds 42-46: '
          'shift20 -0.0460 ± 0.0076, better on 5/5 (confirmed, t -13.6); shift10 -0.0229 ± 0.0209 (not '
          'confirmed). Insomnia seeds 42-44: shift20 -0.0467 ± 0.0080; shift10 -0.0250 ± 0.0203. '
          'See results/p5-verify and results/p5-realloc.')


def recipe_draws(config):
    """(embedding, hidden.0) from a run's config, nested or flattened."""
    recipe = config.get('recipe') or {}
    embedding = recipe.get('embedding', config.get('recipe.embedding'))
    hidden = recipe.get('hidden', config.get('recipe.hidden'))
    return embedding, (hidden[0] if hidden else None)


def plan(run):
    """Checked target fields for one P5 training run, or None if the run is not one."""
    name = run.config.get('p5_original_name') or run.name
    match = NAME.match(name)
    if not match:
        return None
    prefix, seed, arm = match.group(1), int(match.group(2)), match.group(3)
    source, folder = SOURCES[prefix]
    folder = ROOT / folder.format(seed=seed, arm=arm)
    embedding, hidden0 = recipe_draws(run.config)
    if (embedding, hidden0) != ARMS[arm][:2]:
        raise SystemExit(f'{name}: recipe embedding/hidden.0 = {embedding}/{hidden0}, expected {ARMS[arm][:2]}')
    result = json.loads((folder / 'result.json').read_text())
    online = run.summary.get('test_at_best_val')
    if online is None or not math.isclose(online, result['test_at_best_val'], abs_tol=1e-9):
        raise SystemExit(f'{name}: W&B test {online} != {folder}/result.json {result["test_at_best_val"]}')
    if (folder / 'wandb_id.txt').is_file() and (folder / 'wandb_id.txt').read_text().strip() != run.id:
        raise SystemExit(f'{name}: W&B id {run.id} != {folder}/wandb_id.txt')
    base = json.loads((folder.parent / 'base' / 'result.json').read_text())['test_at_best_val']
    tags = sorted((set(run.tags) - {'p5-verify'}) | {'p5', 'realloc', f'seed{seed}', arm, source})
    config = dict(p5_arm=arm, p5_seed=seed, p5_source=f'{source}-l40s', p5_original_name=name,
                  p5_original_group=run.config.get('p5_original_group') or run.group,
                  p5_delta_vs_base=result['test_at_best_val'] - base)
    notes = f'{ARMS[arm][2]}\n\n{RESULT}'
    return dict(name=name, group=GROUP, tags=tags, config=config, notes=notes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    import wandb
    api = wandb.Api(timeout=60)
    runs = api.runs(f'{ENTITY}/{PROJECT}', filters={'$or': [
        {'group': {'$regex': '^p5-(realloc|verify)'}}, {'display_name': {'$regex': '^p5-(realloc|verify)/seed'}}]})
    plans = [(run, p) for run in runs if (p := plan(run))]
    counts = {}
    for run, p in sorted(plans, key=lambda x: x[1]['name']):
        key = (p['config']['p5_source'], p['config']['p5_arm'])
        counts[key] = counts.get(key, 0) + 1
        changed = (run.group != p['group'] or sorted(run.tags) != p['tags'] or run.notes != p['notes']
                   or any(run.config.get(k) != v for k, v in p['config'].items()))
        print(f'{"update" if changed else "ok    "} {run.id:22} {p["name"]:28} group {run.group} -> {p["group"]}, '
              f'delta {p["config"]["p5_delta_vs_base"]:+.4f}')
        if args.apply and changed:
            run.group, run.tags, run.notes = p['group'], p['tags'], p['notes']
            run.config.update(p['config'])
            run.update()
    print({f'{s}/{a}': n for (s, a), n in sorted(counts.items())})
    expected = {('insomnia-l40s', a): 3 for a in ARMS} | {('modal-l40s', a): 5 for a in ARMS}
    if counts != expected:
        raise SystemExit(f'run counts {counts} differ from expected {expected}')
    print('applied' if args.apply else 'dry run: nothing changed (use --apply)')


if __name__ == '__main__':
    main()
