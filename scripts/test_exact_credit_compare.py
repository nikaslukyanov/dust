"""exact_credit_compare.py on synthetic run folders with known answers."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exact_credit_compare as ec  # noqa: E402


def write_run(root, kind, seed, arm, test, step_ms, updates=61):
    folder = Path(root, f'{kind}-seed{seed}', arm)
    folder.mkdir(parents=True)
    (folder / 'result.json').write_text(json.dumps(dict(test_at_best_val=test, best_val=test + 0.01)))
    probe = dict(per_group={g: dict(cosine=0.5, rel_norm=1.0) for g in ec.PROBE_GROUPS})
    records = [dict(step=0, val_loss=8.3)]
    for step in range(1, updates + 1):
        record = dict(step=step, step_host_ms=step_ms, train_seconds=step * step_ms / 1000)
        if step % 10 == 0:
            record['probe'] = probe
        records.append(record)
    (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))


def campaign(tmp_path, seeds, arms):
    for i, seed in enumerate(seeds):
        for arm, (delta, step_ms) in arms.items():
            write_run(tmp_path, 'train', seed, arm, 6.0 + 0.01 * i + delta(i), step_ms)
    return ec.load(tmp_path, 'train', seeds)


def test_rules_on_known_outcomes(tmp_path):
    seeds = (42, 43, 44, 45, 46)
    runs = campaign(tmp_path, seeds, {
        'base': (lambda i: 0.0, 4000),
        'head': (lambda i: -0.05 + 0.002 * i, 3900),           # clearly lower, slightly faster
        'hidden': (lambda i: 0.001 * (i - 2), 2800),           # same loss, 30% faster
        'all': (lambda i: 0.001 * (i - 2), 3000),              # same loss but only 25% faster: fails rule 2
        'all2x': (lambda i: -0.05 + 0.002 * i, 4200),          # lower but slower: does not dominate
        'local': (lambda i: 0.03 * (-1) ** i, 3900),           # noise
    })
    assert ec.verdicts(runs, 'head') == {'lower loss than base': True, 'dominates base': True}
    assert ec.verdicts(runs, 'hidden') == {'lower loss than base': False, 'same loss, less time': True,
                                          'dominates base': False}
    assert ec.verdicts(runs, 'all')['same loss, less time'] is False
    assert ec.verdicts(runs, 'all2x') == {'lower loss than base': True, 'dominates base': False}
    assert ec.verdicts(runs, 'local') == {'lower loss than base': False, 'dominates base': False}
    stats = ec.paired(runs, 'head', 'base')
    assert abs(stats['mean'] - (-0.046)) < 1e-9 and stats['worse'] == 0


def test_no_verdict_before_five_seeds(tmp_path):
    runs = campaign(tmp_path, (42, 43, 44), {'base': (lambda i: 0.0, 4000), 'head': (lambda i: -0.05, 3900)})
    assert ec.verdicts(runs, 'head') == {}
    assert any('`head`' in line for line in ec.training_table(runs))


def test_oracle_table_shares(tmp_path):
    for i, seed in enumerate((42, 43, 44)):
        write_run(tmp_path, 'oracle', seed, 'base', 6.0 + 0.01 * i, 4000)
        write_run(tmp_path, 'oracle', seed, 'freeze-hidden', 6.3 + 0.01 * i, 4000)   # worth 0.3 when learned
        write_run(tmp_path, 'oracle', seed, 'oracle-hidden', 5.9 + 0.01 * i, 4000)   # 0.1 more when exact
    table = ec.oracle_table(ec.load(tmp_path, 'oracle', (42, 43, 44)))
    assert len(table) == 3 and '| hidden | +0.3000' in table[2] and '-0.1000' in table[2] and '75%' in table[2]


def test_failed_runs_are_listed_and_get_no_verdict(tmp_path):
    seeds = (42, 43, 44, 45, 46)
    for i, seed in enumerate(seeds):
        write_run(tmp_path, 'train3', seed, 'base', 6.0 + 0.01 * i, 4000)
        if seed == 43:
            write_run(tmp_path, 'train3', seed, 'all-pool-b1', 5.7, 300)
        else:
            folder = Path(tmp_path, f'train3-seed{seed}', 'all-pool-b1')
            folder.mkdir(parents=True)
            (folder / 'FAILED').write_text('exit status 1')
    assert ec.failures(tmp_path, 'train3', seeds) == {'all-pool-b1': [42, 44, 45, 46]}
    runs = ec.load(tmp_path, 'train3', seeds)
    assert list(runs['all-pool-b1']) == [43] and ec.verdicts(runs, 'all-pool-b1') == {}
