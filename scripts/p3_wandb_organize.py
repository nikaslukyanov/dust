"""Organize the Priority 3 (attention credit) runs on W&B: readable names, notes, grouping fields, report.

    python scripts/p3_wandb_organize.py runs            # dry run: print the planned changes
    python scripts/p3_wandb_organize.py runs --apply    # rename runs, set notes/tags/config fields
    python scripts/p3_wandb_organize.py report          # create the walkthrough report (needs wandb-workspaces)

Each run's arm is derived from its own config (local_credit, hub_scale, local_scale, seed, tokens), not
from its name, and the original name is kept in config `p3_original_name`, so reruns are idempotent and
new runs (e.g. the 10M ones) get organized the same way. Nothing is deleted.
"""
import argparse
import os
import re

ENTITY = os.environ.get('WANDB_ENTITY', 'dyf2101-columbia-university')
PROJECT = os.environ.get('WANDB_PROJECT', 'dust-hpml')
GROUP = 'p3-attention-credit'

# Letter (sort order), short label, plain-English description.
ARMS = {
    'A': ('stock DUST (γ credit)',
          'CONTROL. The paper\'s method: q/k/v/gate/ve are trained with 48 random draws per layer, '
          'each credited to later tokens with a γ^(s−t) discount.'),
    'B': ('exact attention credit',
          'Replaces the 48 attention-internal draws with one exact local calculation (a vector-Jacobian '
          'product through the attention op) against the same hub target ĝ.'),
    'C': ('exact credit + 2× hubs',
          'B, plus twice as many hub draws, so the target ĝ that exact credit works from is less noisy.'),
    'D': ('stock, ¼ attention draws',
          'A with the attention-internal draws cut to ~¼ (48 → 14 per layer). Backprop-free.'),
    'E': ('stock, no attention draws',
          'A with the attention-internal draws removed: q/k/v/gate/ve stay frozen at initialization. '
          'Tests whether training the attention internals matters at all.'),
}

# Paired result vs A (case − control, mean ± SD over seeds 42/43/44), from results/p3-attention-credit/README.md.
RESULTS = {
    ('1M', 'A'): 'Control for the other arms.',
    ('1M', 'B'): 'vs A: test loss −0.0088 ± 0.0122 (not significant), training time −5.7% ± 0.2 pp, FLOPs −3.5%.',
    ('1M', 'C'): 'vs A: test loss −0.0101 ± 0.0078 (not significant), time +1.1% ± 0.9 pp, FLOPs +4.2%. '
                 'vs B: test −0.0013 ± 0.0048, time +7.1%: extra hubs add cost, no gain.',
    ('1M', 'D'): 'vs A: test loss −0.0024 ± 0.0274 (not significant), training time −3.2% ± 1.0 pp.',
    ('1M', 'E'): 'vs A: test loss −0.0031 ± 0.0146 (not significant), training time −6.0% ± 0.8 pp, FLOPs −3.8%. '
                 'At 61 updates, training the attention internals makes no measurable difference.',
}

EXPERIMENTS = {  # tag -> arms compared
    'exp1-exact-vs-stock': ['A', 'B'],
    'exp2-more-hubs': ['A', 'B', 'C'],
    'exp3-fewer-attention-draws': ['A', 'B', 'D', 'E'],
}


def classify(run):
    """Return the planned (name, notes, tags, config) for one run, or None if it isn't a P3 run."""
    cfg = run.config
    original = cfg.get('p3_original_name') or run.name
    if 'frozen' in original:
        weights = 'trained 1M weights' if cfg.get('checkpoint') or 'bp1M' in original else 'init weights'
        match = re.search(r'hubs(\d+)', original)
        hubs = int(match.group(1)) if match else 1
        name = f'P3 0 frozen check | {weights} | hubs ×{hubs}'
        notes = ('Gradient-quality check, no training: on one fixed batch, cosine between each credit rule\'s '
                 'q/k/v/gate/ve gradient and true backprop (summary keys cosine/dust/<credit>/<kind>; '
                 'higher = more accurate). Hubs ×N = N× hub draws, i.e. a better target ĝ.')
        return name, notes, ['exp0-frozen-check'], {
            'p3_original_name': original, 'p3_arm': f'frozen-hubs{hubs}', 'p3_weights': weights}
    if cfg.get('local_credit') is None:
        return None
    credit, hubs, local = cfg['local_credit'], float(cfg.get('hub_scale') or 1), float(cfg.get('local_scale', 1))
    key = (credit, hubs, local)
    arm = {('gamma', 1, 1): 'A', ('exact', 1, 1): 'B', ('exact', 2, 1): 'C',
           ('gamma', 1, 0.25): 'D', ('gamma', 1, 0): 'E'}.get(key)
    if arm is None:
        raise ValueError(f'{run.id} {original}: unknown arm {key}')
    tokens, seed = cfg['tokens'], cfg['seed']
    label, description = ARMS[arm]
    name = f'P3 {tokens} | {arm} {label} | seed {seed}'
    result = RESULTS.get((tokens, arm), 'Result: see results/p3-attention-credit/README.md.')
    notes = f'{description}\n\n{tokens} tokens, seed {seed}. {result}'
    tags = [t for t, arms in EXPERIMENTS.items() if arm in arms] + [tokens, f'arm-{arm}']
    if arm == 'A':
        tags.append('control')
    return name, notes, tags, {
        'p3_original_name': original, 'p3_arm': f'{arm} {label}', 'p3_tokens': tokens}


def organize_runs(api, apply):
    runs = api.runs(f'{ENTITY}/{PROJECT}', filters={'group': GROUP})
    for run in runs:
        plan = classify(run)
        if plan is None:
            print(f'skip {run.id} {run.name}')
            continue
        name, notes, tags, config = plan
        new_tags = sorted(set(run.tags) | set(tags))
        print(f'{run.id}  {run.name!r} -> {name!r}  +tags {sorted(set(tags) - set(run.tags))}')
        if apply:
            run.name, run.notes, run.tags = name, notes, new_tags
            for k, v in config.items():
                run.config[k] = v
            run.update()
    if not apply:
        print('\nDry run. Re-run with --apply to write these changes.')


def build_report(url=None):
    import wandb_workspaces.reports.v2 as wr

    def runset(arms, name):
        return wr.Runset(ENTITY, PROJECT, name=name,
                         filters=f"Config('p3_arm') in {[f'{a} {ARMS[a][0]}' for a in arms]!r}",
                         groupby=['config.p3_arm'])

    def comparison(arms, name):
        group = dict(groupby=wr.Config('p3_arm'), groupby_aggfunc='mean', groupby_rangefunc='stddev')
        return wr.PanelGrid(runsets=[runset(arms, name)], panels=[
            wr.BarPlot(title='Test loss at best validation step (lower is better; bar = mean, whisker = SD over 3 seeds)',
                       metrics=[wr.SummaryMetric('test_at_best_val')], range_x=(6.0, 6.12), **group,
                       layout=wr.Layout(x=0, y=0, w=12, h=8)),
            wr.BarPlot(title='Training time, seconds, excluding evaluation (lower is faster)',
                       metrics=[wr.SummaryMetric('train_seconds')], **group,
                       layout=wr.Layout(x=12, y=0, w=12, h=8)),
            wr.LinePlot(title='Validation loss during training', x='step', y=['val_loss'], range_y=(6.0, 7.0), **group,
                        layout=wr.Layout(x=0, y=8, w=24, h=9)),
        ])

    arm_list = '\n'.join(f'- **{a} — {label}.** {desc}' for a, (label, desc) in ARMS.items())
    blocks = [
        wr.TableOfContents(),
        wr.CalloutBlock(text=(
            'How to read this page. Every number is a language-model loss on held-out FineWeb text: lower is better. '
            '"Test at best val" is the test loss at the step where validation loss was lowest; it is the headline '
            'number. Each arm ran with seeds 42, 43 and 44; a difference smaller than its seed-to-seed SD is noise. '
            'All runs: 8-layer, 512-wide GPT, 1M training tokens (61 SGD updates), population K = 256, one L40S.')),
        wr.H1('What Priority 3 tests'),
        wr.MarkdownBlock(text=(
            'DUST trains the attention internals (the q, k, v projections, the value-embedding gate and the value '
            'embeddings) differently from the rest of the network. It first estimates ĝ, the error at each attention '
            'output, using hub draws. Then it trains the internals to match ĝ with 48 more random draws per layer. '
            'Priority 3 asks whether that second step can be done better or cheaper.\n\n'
            '**The arms** (run names start with the letter):\n\n' + arm_list + '\n\n'
            '**Bottom line at 1M tokens:** no arm changes the loss beyond seed noise. B and E are both ~6% faster '
            'than A because they skip the 48 draws. E being as good as B means the speedup, not the better '
            'gradient, is the robust result at this training length. The 10M-token runs test whether that holds '
            'for 10× longer training.')),
        wr.H1('Experiment 0: are the exact gradients more accurate? (frozen check)'),
        wr.MarkdownBlock(text=(
            'No training. On one fixed batch, compare each method\'s q/k/v/gate/ve gradient to true backprop '
            '(cosine similarity: 1 = identical direction, 0 = unrelated). Exact credit is 5–10× better than γ, '
            'but both are low in absolute terms, because the hub target ĝ itself is noisy.\n\n'
            '| Kind | init, γ | init, exact | trained, γ | trained, exact |\n|---|---:|---:|---:|---:|\n'
            '| q | 0.021 | **0.098** | 0.010 | **0.050** |\n| v | 0.027 | **0.251** | 0.009 | **0.101** |\n'
            '| gate | −0.035 | **0.165** | 0.002 | **0.091** |\n| k | 0.001 | **0.100** | 0.000 | **0.066** |\n'
            '| ve | 0.003 | **0.165** | −0.001 | **0.067** |')),
        wr.PanelGrid(runsets=[wr.Runset(ENTITY, PROJECT, name='frozen checks',
                                        filters="Config('p3_weights') in ['init weights', 'trained 1M weights']")],
                     panels=[wr.BarPlot(title=f'Cosine to backprop, {kind} (γ vs exact)',
                                        metrics=[wr.SummaryMetric(f'cosine/dust/gamma/{kind}'),
                                                 wr.SummaryMetric(f'cosine/dust/exact/{kind}')],
                                        layout=wr.Layout(x=(i % 3) * 8, y=(i // 3) * 8, w=8, h=8))
                             for i, kind in enumerate(['q', 'v', 'gate', 'k', 've'])]),
        wr.H1('Experiment 1: exact credit vs stock (A vs B)'),
        wr.MarkdownBlock(text=(
            f'**Result.** {RESULTS[("1M", "B")]} Lower test loss on all 3 seeds, but by less than the seed noise. '
            'The speedup is real and consistent.')),
        comparison(['A', 'B'], 'A vs B'),
        wr.H1('Experiment 2: does a better target help exact credit? (C)'),
        wr.MarkdownBlock(text=f'**Result.** {RESULTS[("1M", "C")]}'),
        comparison(['A', 'B', 'C'], 'A vs B vs C'),
        wr.H1('Experiment 3: do the attention-internal draws matter at all? (D, E)'),
        wr.MarkdownBlock(text=(
            f'**D.** {RESULTS[("1M", "D")]}\n\n**E.** {RESULTS[("1M", "E")]}\n\n'
            'E is backprop-free and matches B on both loss (E − B test +0.0057 ± 0.0134) and time (−0.4%). '
            'So at 61 updates B\'s speedup comes from dropping the draws, not from the exact gradient.')),
        comparison(['A', 'B', 'D', 'E'], 'A vs B vs D vs E'),
        wr.H1('Where to find more'),
        wr.MarkdownBlock(text=(
            'Repo branch `p3-attention-credit`, `results/p3-attention-credit/README.md`: job IDs, comparison files, '
            'Slurm logs and the exact job scripts. Original run names are kept in each run\'s config as '
            '`p3_original_name`.')),
    ]
    if url:
        report = wr.Report.from_url(url)
        report.blocks = blocks
    else:
        report = wr.Report(project=PROJECT, entity=ENTITY, title='Priority 3: attention-aware credit — results walkthrough',
                           description='What each P3 run tests, and what the results mean.', blocks=blocks, width='fluid')
    report.save()
    print(report.url)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=['runs', 'report'])
    parser.add_argument('--apply', action='store_true', help='runs: write the changes (default: dry run)')
    parser.add_argument('--report-url', help='report: update this report instead of creating a new one')
    args = parser.parse_args()
    if args.what == 'runs':
        import wandb
        organize_runs(wandb.Api(timeout=60), args.apply)
    else:
        build_report(args.report_url)


if __name__ == '__main__':
    main()
