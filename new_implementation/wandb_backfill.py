"""Backfill Weights & Biases from runs that were saved without ``--wandb``.

Every run directory under ``results/`` that holds ``metrics.jsonl`` and ``result.json`` becomes one W&B run,
logged as ``tracking.WandbLogger`` would have logged it live: config.json as the config, each metrics record
at its training step (flattened with ``tracking.flatten``), and result.json without its history as the
summary. Each directory holding a profiler trace (``trace.json.gz``) becomes a ``profile`` run with the trace
and the small files next to it attached as an artifact, to download and open in Perfetto.

Runs are grouped by their parent directory (one group per campaign and seed) and tagged with the top-level
campaign and the seed. Run ids come from the directory path, so running the backfill again updates the same
runs instead of making copies (W&B drops steps it already holds). The config records the source path and,
when the job saved one, the commit (``commit.txt`` in the run directory or a parent).

Offline by default: W&B writes under ``--dir`` (``runs/wandb-backfill``) for review, then
``wandb sync runs/wandb-backfill/wandb/offline-run-*`` publishes it. ``--online`` sends directly.

Use: python new_implementation/wandb_backfill.py --project dust-hpml [--entity TEAM] [--match TEXT]
     [--dry-run] [--online]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracking import flatten  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRACE = 'trace.json.gz'
TRACE_COMPANIONS = ('*.json', '*.txt')  # summaries and tables next to a trace, attached with it
AXES = ('flops', 'flops_executed', 'forward_equivalents', 'train_seconds', 'gpu_hours')


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def run_id(relative):
    """Stable W&B id for a results path: same directory, same run."""
    return 'bf-' + hashlib.sha1(relative.encode()).hexdigest()[:16]


def commit_for(directory, root):
    """commit.txt in the directory or the nearest parent up to root (the job's ``git rev-parse HEAD``)."""
    for folder in (directory, *directory.parents):
        if (folder / 'commit.txt').is_file():
            return (folder / 'commit.txt').read_text().strip()
        if folder == root:
            break
    return None


def placement(directory, root):
    relative = directory.relative_to(root).as_posix()
    parent = directory.parent.relative_to(root).as_posix()
    return relative, (parent if parent != '.' else root.name)


def tags_for(relative, config):
    tags = [relative.split('/')[0]]
    if isinstance(config, dict) and config.get('seed') is not None:
        tags.append(f"seed{config['seed']}")
    return tags


def training_run(directory, root):
    relative, group = placement(directory, root)
    config = read_json(directory / 'config.json') or {}
    records = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines() if line]
    history, last = [], None
    for record in records:  # keep the first copy of a step, as W&B does
        if last is None or record['step'] > last:
            history.append(record)
            last = record['step']
    result = read_json(directory / 'result.json')
    summary = flatten({k: v for k, v in result.items() if k != 'history'})
    source = dict(source=f'{root.name}/{relative}', commit=commit_for(directory, root))
    return dict(id=run_id(relative), name=relative, group=group, tags=tags_for(relative, config), job_type='train',
                config={**config, 'backfill': source}, history=history, summary=summary, files=[])


def profile_run(directory, root):
    relative, group = placement(directory, root)
    files = sorted({directory / TRACE, *(f for pattern in TRACE_COMPANIONS for f in directory.glob(pattern))})
    summary = {}
    for name in ('trace-summary.json', 'summary.json'):
        data = read_json(directory / name)
        if isinstance(data, dict):
            summary.update(flatten(data))
    source = dict(source=f'{root.name}/{relative}', commit=commit_for(directory, root))
    return dict(id=run_id(relative), name=relative, group=group, tags=[relative.split('/')[0], 'profile'],
                job_type='profile', config={'backfill': source}, history=[], summary=summary, files=files)


def discover(root, match=None):
    """(runs, skipped): one entry per finished training run and per trace; skipped = runs without result.json."""
    root = Path(root)
    runs, skipped = [], []
    for metrics in sorted(root.rglob('metrics.jsonl')):
        directory = metrics.parent
        if match and match not in directory.relative_to(root).as_posix():
            continue
        if (directory / 'result.json').is_file():
            runs.append(training_run(directory, root))
        else:
            skipped.append(directory.relative_to(root).as_posix())
    for trace in sorted(root.rglob(TRACE)):
        if not match or match in trace.parent.relative_to(root).as_posix():
            runs.append(profile_run(trace.parent, root))
    return runs, skipped


def artifact_name(relative):
    return 'trace-' + re.sub(r'[^A-Za-z0-9_.-]+', '-', relative)


def upload(runs, wandb, *, project, entity=None, mode='offline', directory=None):
    for entry in runs:
        run = wandb.init(project=project, entity=entity, group=entry['group'], name=entry['name'],
                         tags=entry['tags'], job_type=entry['job_type'], config=entry['config'], id=entry['id'],
                         resume='allow', dir=None if directory is None else str(directory), mode=mode)
        if entry['history']:
            for key in AXES:
                run.define_metric(key)
            run.define_metric('val_loss', summary='min')
        for record in entry['history']:
            run.log(flatten(record), step=record['step'])
        run.summary.update(entry['summary'])
        if entry['files']:
            artifact = wandb.Artifact(artifact_name(entry['name']), type='profile-trace')
            for path in entry['files']:
                artifact.add_file(str(path))
            run.log_artifact(artifact)
        run.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--project', default='dust-hpml')
    parser.add_argument('--entity', help='W&B team or user.')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--match', help='Only runs whose path under results/ contains this text.')
    parser.add_argument('--dir', type=Path, default=ROOT / 'runs' / 'wandb-backfill',
                        help='Where W&B writes its local files (offline runs to sync later).')
    parser.add_argument('--online', action='store_true', help='Send to W&B now instead of writing offline.')
    parser.add_argument('--dry-run', action='store_true', help='List what would be logged; do not import wandb.')
    args = parser.parse_args(argv)
    runs, skipped = discover(args.results, args.match)
    trains = sum(r['job_type'] == 'train' for r in runs)
    print(f'{trains} training runs, {len(runs) - trains} profile traces, {len(skipped)} skipped (no result.json)')
    for name in skipped:
        print(f'  skipped: {name}')
    if args.dry_run:
        for r in runs:
            print(f"  {r['job_type']:7s} {r['id']}  {r['name']}  ({len(r['history'])} steps, group {r['group']})")
        return runs
    import wandb  # optional dependency
    args.dir.mkdir(parents=True, exist_ok=True)
    upload(runs, wandb, project=args.project, entity=args.entity, mode='online' if args.online else 'offline',
           directory=args.dir)
    if not args.online:
        print(f'offline runs under {args.dir / "wandb"}; publish with: wandb sync {args.dir / "wandb"}/offline-run-*')
    return runs


if __name__ == '__main__':
    main()
