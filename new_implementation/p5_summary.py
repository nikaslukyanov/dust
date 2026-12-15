"""Summarize the P5 verification runs (scripts/p5_verify.sh): paired test-loss deltas across seeds.

    python new_implementation/p5_summary.py runs/p5-verify

Expects ROOT/seed<N>/{base,shift10,shift20}/ with dust.py's config.json, metrics.jsonl, result.json.
For each shifted arm and seed: delta = arm test loss - base test loss (same seed, same data, same
FLOPs). Across seeds: mean, sample SD, paired t = mean / (SD / sqrt(n)), and seeds better.

Pass rule, fixed before the runs: an arm is confirmed when at least 3 seeds finished, the mean delta
is negative, t <= -t95(n - 1) (two-sided 95% critical value), and at most one seed is worse. Every
shifted run must also have the base's FLOPs per step and step count, or the summary refuses.
Writes ROOT/summary.json and prints a table.
"""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_runs import load, summarize  # noqa: E402

ARMS = ('shift10', 'shift20')
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228}


def t95(df):
    """Two-sided 95% Student t critical value; df > 10 uses the df = 10 value (conservative)."""
    return T95[min(df, 10)]


def collect(root):
    """{seed: {arm: summarize() row}} for every seed whose base and at least one arm finished."""
    seeds = {}
    for folder in sorted(Path(root).glob('seed*')):
        seed = int(folder.name[4:])
        rows = {}
        for arm in ('base',) + ARMS:
            if (folder / arm / 'result.json').is_file():
                rows[arm] = summarize(load(folder / arm))
        if 'base' in rows and len(rows) > 1:
            seeds[seed] = rows
    return seeds


def check_matched(seeds):
    """Every shifted run must use the base's FLOPs per step and step count (same seed)."""
    for seed, rows in seeds.items():
        base = rows['base']
        for arm in ARMS:
            if arm not in rows:
                continue
            row = rows[arm]
            if row['steps'] != base['steps']:
                raise ValueError(f'seed {seed} {arm}: {row["steps"]} steps vs base {base["steps"]}')
            if not math.isclose(row['FLOPs / step'], base['FLOPs / step'], rel_tol=1e-9):
                raise ValueError(f'seed {seed} {arm}: FLOPs/step {row["FLOPs / step"]:.6g} '
                                 f'vs base {base["FLOPs / step"]:.6g}')


def compare(seeds):
    """Per arm: per-seed deltas and the paired statistics, plus the pass verdict."""
    out = {}
    for arm in ARMS:
        pairs = {s: rows for s, rows in seeds.items() if arm in rows}
        deltas = {s: rows[arm]['test at best val'] - rows['base']['test at best val'] for s, rows in pairs.items()}
        times = {s: rows[arm]['step host ms (median)'] / rows['base']['step host ms (median)'] - 1
                 for s, rows in pairs.items()}
        n = len(deltas)
        values = list(deltas.values())
        mean = statistics.fmean(values) if values else float('nan')
        sd = statistics.stdev(values) if n > 1 else float('nan')
        t = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else (-math.inf if n > 1 and mean < 0 else float('nan'))
        worse = sum(d > 0 for d in values)
        confirmed = n >= 3 and mean < 0 and t <= -t95(n - 1) and worse <= 1
        out[arm] = dict(seeds=sorted(deltas), deltas={str(s): d for s, d in sorted(deltas.items())},
                        mean_delta=mean, sd=sd, t=t, t_critical=t95(n - 1) if n > 1 else None,
                        better=n - worse, n=n, mean_step_time_change=statistics.fmean(times.values()) if times else None,
                        confirmed=confirmed)
    return out


def main(argv=None):
    root = Path((argv or sys.argv[1:] or ['runs/p5-verify'])[0])
    seeds = collect(root)
    if not seeds:
        sys.exit(f'no finished seed folders under {root}')
    check_matched(seeds)
    stats = compare(seeds)
    print(f'{"seed":>6} {"base test":>10} {"shift10":>10} {"shift20":>10}')
    for seed, rows in sorted(seeds.items()):
        cells = [f'{rows[a]["test at best val"]:10.4f}' if a in rows else f'{"-":>10}' for a in ('base',) + ARMS]
        print(f'{seed:>6} ' + ' '.join(cells))
    print()
    for arm, s in stats.items():
        if not s['n']:
            continue
        verdict = 'CONFIRMED' if s['confirmed'] else 'not confirmed'
        print(f'{arm}: delta {s["mean_delta"]:+.4f} ± {s["sd"]:.4f} (SD, n={s["n"]}), t {s["t"]:.2f} '
              f'(need <= -{s["t_critical"] or float("nan"):.2f}), better on {s["better"]}/{s["n"]}, '
              f'step time {100 * s["mean_step_time_change"]:+.1f}% -> {verdict}')
    (root / 'summary.json').write_text(json.dumps(dict(
        test_loss={str(s): {a: r['test at best val'] for a, r in rows.items()} for s, rows in sorted(seeds.items())},
        arms=stats), indent=2) + '\n', encoding='utf-8')
    return stats


if __name__ == '__main__':
    main()
