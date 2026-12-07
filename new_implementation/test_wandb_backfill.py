"""Checks for wandb_backfill.py: saved runs replayed into W&B.

The truth is the files on disk. A small results tree is written here by hand; what reaches a fake W&B
(one timeline per run id, and like W&B it drops a step it already holds) must equal those files record by
record. One test drives the real wandb package in offline mode on a real saved run when wandb is installed.

Run: python -m pytest new_implementation/test_wandb_backfill.py
"""
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wandb_backfill  # noqa: E402
from tracking import flatten  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class FakeWandb(types.ModuleType):
    def __init__(self):
        super().__init__('wandb')
        self.runs, self.inits = {}, []

        class Artifact:
            def __init__(self, name, type):
                self.name, self.type, self.files = name, type, []

            def add_file(self, path):
                self.files.append(Path(path))

        self.Artifact = Artifact

    def init(self, *, id, resume, config, **options):
        self.inits.append(dict(id=id, resume=resume, config=config, **options))
        run = self.runs.setdefault(id, types.SimpleNamespace(timeline={}, summary={}, artifacts=[], finished=0))
        run.define_metric = lambda *args, **kwargs: None

        def log(data, step):
            if not run.timeline or step > max(run.timeline):
                run.timeline[step] = data

        def finish():
            run.finished += 1

        run.log, run.finish, run.log_artifact = log, finish, run.artifacts.append
        return run


def write_run(directory, config, records, result=None):
    directory.mkdir(parents=True)
    (directory / 'config.json').write_text(json.dumps(config))
    (directory / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    if result is not None:
        (directory / 'result.json').write_text(json.dumps(result))


@pytest.fixture
def tree(tmp_path):
    """results/{campA/seed-42/{fixed,fast}, campA/seed-42/crashed, campB/run, profile/stock}."""
    root = tmp_path / 'results'
    seed = root / 'campA' / 'seed-42'
    rows = [dict(step=0, val_loss=8.3, flops=0.0),
            dict(step=1, train_loss=8.2, flops=1e12, probe=dict(per_group=dict(head=dict(cosine=0.9))),
                 allocation=dict(writers=[4, 2])),
            dict(step=2, train_loss=8.0, flops=2e12, val_loss=7.9)]
    result = dict(best_val=7.9, best_step=2, test_at_best_val=7.95, history=[1, 2, 3], timing=dict(median_s=8.0))
    write_run(seed / 'fixed', dict(seed=42, fast=False), rows, result)
    # Resumed run: step 1 was rerun after a crash and appended again; W&B keeps the first copy.
    write_run(seed / 'fast', dict(seed=42, fast=True), rows[:2] + [dict(rows[1], train_loss=99.0)] + rows[2:],
              result)
    write_run(seed / 'crashed', dict(seed=42), rows[:2])  # no result.json: never finished
    write_run(root / 'campB' / 'run', dict(method='backprop'), rows, dict(best_val=7.0, history=[]))
    (seed / 'commit.txt').write_text('abc123\n')
    profile = root / 'profile' / 'stock'
    profile.mkdir(parents=True)
    (profile / 'trace.json.gz').write_bytes(b'\x1f\x8b fake')
    (profile / 'trace-summary.json').write_text(json.dumps(dict(gpu=dict(busy_fraction=0.99))))
    (profile / 'table.txt').write_text('table')
    (profile / 'big.bin').write_bytes(b'not attached')
    return root, rows, result


def backfill(root, **kwargs):
    fake = FakeWandb()
    runs, skipped = wandb_backfill.discover(root, **kwargs)
    wandb_backfill.upload(runs, fake, project='p')
    return fake, runs, skipped


def by_name(fake):
    return {init['name']: fake.runs[init['id']] for init in fake.inits}, {i['name']: i for i in fake.inits}


def test_history_and_summary_equal_the_files(tree):
    root, rows, result = tree
    fake, runs, skipped = backfill(root)
    runs_, inits = by_name(fake)
    assert skipped == ['campA/seed-42/crashed']
    assert set(runs_) == {'campA/seed-42/fixed', 'campA/seed-42/fast', 'campB/run', 'profile/stock'}
    for name in ('campA/seed-42/fixed', 'campA/seed-42/fast'):
        run = runs_[name]
        assert run.timeline == {r['step']: flatten(r) for r in rows}  # the rerun step-1 copy (99.0) is dropped
        assert run.timeline[1]['probe/per_group/head/cosine'] == 0.9 and run.timeline[1]['allocation/writers/1'] == 2
        assert run.summary == {'best_val': 7.9, 'best_step': 2, 'test_at_best_val': 7.95, 'timing/median_s': 8.0}
        assert run.finished == 1
    assert len(runs_['campB/run'].timeline) == len(rows)


def test_config_group_tags_and_provenance(tree):
    root, _, _ = tree
    fake, _, _ = backfill(root)
    _, inits = by_name(fake)
    fast = inits['campA/seed-42/fast']
    assert fast['config']['fast'] is True and fast['config']['seed'] == 42
    assert fast['config']['backfill'] == dict(source='results/campA/seed-42/fast', commit='abc123')
    assert fast['group'] == 'campA/seed-42' and fast['tags'] == ['campA', 'seed42'] and fast['job_type'] == 'train'
    other = inits['campB/run']
    assert other['config']['backfill']['commit'] is None and other['tags'] == ['campB']
    assert fast['resume'] == 'allow' and fast['mode'] == 'offline'


def test_trace_attached_as_artifact(tree):
    root, _, _ = tree
    fake, _, _ = backfill(root)
    runs_, inits = by_name(fake)
    run = runs_['profile/stock']
    assert inits['profile/stock']['job_type'] == 'profile' and run.timeline == {}
    [artifact] = run.artifacts
    assert artifact.type == 'profile-trace' and artifact.name == 'trace-profile-stock'
    assert sorted(p.name for p in artifact.files) == ['table.txt', 'trace-summary.json', 'trace.json.gz']
    assert run.summary == {'gpu/busy_fraction': 0.99}


def test_ids_are_stable_and_a_rerun_adds_nothing(tree):
    root, rows, _ = tree
    fake, runs, _ = backfill(root)
    again, _ = wandb_backfill.discover(root)
    assert [r['id'] for r in runs] == [r['id'] for r in again]
    assert len({r['id'] for r in runs}) == len(runs)
    wandb_backfill.upload(again, fake, project='p')  # same ids: W&B continues the runs, drops held steps
    assert len(fake.runs) == len(runs)
    assert all(len(fake.runs[r['id']].timeline) == len(r['history']) for r in runs)


def test_match_filters_by_path(tree):
    root, _, _ = tree
    runs, skipped = wandb_backfill.discover(root, match='campB')
    assert [r['name'] for r in runs] == ['campB/run'] and skipped == []


def test_dry_run_never_imports_wandb(tree, monkeypatch, capsys):
    root, _, _ = tree
    monkeypatch.setitem(sys.modules, 'wandb', None)  # any import of wandb would raise
    runs = wandb_backfill.main(['--results', str(root), '--dry-run'])
    assert len(runs) == 4 and '3 training runs, 1 profile traces, 1 skipped' in capsys.readouterr().out


def test_real_wandb_offline_on_a_saved_run(tmp_path, monkeypatch):
    """The real package accepts everything the backfill sends, on a real GPU run (offline: no account)."""
    pytest.importorskip('wandb')
    monkeypatch.setenv('WANDB_SILENT', 'true')
    source = ROOT / 'results' / 'baseline-three-seed'
    if not source.is_dir():
        pytest.skip('saved baseline results not present')
    runs = wandb_backfill.main(['--results', str(source), '--match', 'seed-42/cached-suffix', '--dir',
                                str(tmp_path)])
    [entry] = runs
    assert list((tmp_path / 'wandb').glob(f"offline-run-*-{entry['id']}/run-{entry['id']}.wandb"))
