"""Recompute the native training ledger and validation selections from compact records."""

from functools import partial
from statistics import mean

from verify_archive import (
    ALLOCATION, PHASES, STEPS, WARMUP, check_decision, check_recipe, close, distribution,
    metric_columns, number, percentile, require, selected_validation, update_work,
)


B_RATES = (0.175, 0.25)
B_MOMENTA = (0.90, 0.95)
C_RATES = (0.125, 0.25)
C_METHODS = ('fixed-full', 'fixed-half', 'hadamard', 'rademacher')
C_MATCHES = {
    ('fixed-half', 'fixed-full'): 'reduced-writer-hidden-draws',
    ('hadamard', 'fixed-full'): 'direct-draws',
    ('hadamard', 'fixed-half'): 'suffix-rows-and-modeled-flops',
    ('rademacher', 'fixed-full'): 'direct-draws',
    ('rademacher', 'fixed-half'): 'suffix-rows-and-modeled-flops',
}
WORK = ('draws', 'analytic_needed_flops', 'analytic_executed_flops')
TOTALS = ('draws', 'flops', 'flops_executed', 'forward_equivalents', 'train_seconds')


def training_work(recipe, settings, coded):
    if not coded:
        return update_work(recipe, settings)

    hidden = recipe['hidden']
    require(recipe['writers'] == hidden, 'coded writer and hidden draws must match layer by layer')
    # The hidden draws ride the writers' suffix passes, but both perturbation streams use draws.
    shared = update_work({**recipe, 'hidden': [0] * len(hidden)}, settings)
    return dict(shared, draws=shared['draws'] + sum(hidden), population=shared['population'] + sum(hidden))


def history(case, settings, rows, result):
    require([row['step'] for row in rows] == list(range(STEPS + 1))
            and all(type(row['step']) is int for row in rows), 'missing or duplicate training updates')
    validations = [{key: row[key] for key in ('step', 'val_loss', 'flops_executed')}
                   for row in rows if 'val_loss' in row]
    require([row['step'] for row in validations] == [0, 1, *range(2, STEPS + 1, 2)],
            'validation checkpoint schedule differs')
    require(result['history'] == [dict(step=0, val_loss=rows[0]['val_loss']), *rows[1:]],
            'result history differs from metrics')
    best_step, best_val = selected_validation(rows)
    require((result['best_step'], result['best_val']) == (best_step, best_val),
            'result does not select the first validation minimum')

    totals = dict.fromkeys(TOTALS, 0)
    require(rows[0].keys() == {*totals, 'step', 'val_loss', 'gpu_hours'}
            and all(number(rows[0][key], key) == 0 for key in (*totals, 'gpu_hours')),
            'initial validation contains training work')
    recipe, options = case['initial_recipe'], case['allocation']
    cost = partial(training_work, settings=settings, coded=case['multiplex'] is not None)
    changes, decisions = [], []
    previous_elapsed = peak = 0
    decision = False
    for row in rows[1:]:
        step = row['step']
        require(('allocation' in row) == (step == 1 or decision),
                f'update {step}: allocation differs from the preceding decision')
        if 'allocation' in row:
            recorded = row['allocation']
            require(recorded.keys() == set(ALLOCATION), 'allocation field roster differs')
            updated = dict(recipe, **recorded)
            if step == 1:
                require(updated == recipe, 'first update does not use the starting recipe')
            else:
                require(updated != recipe, 'allocation decision did not change the recipe')
                check_recipe(recipe, updated, options)
            recipe = updated
            work = cost(recipe)
            require((work['population'], work['draws']) == (case['direct_k'], case['total_draws']),
                    'effective recipe changes the draw budget')
            changes.append(dict(step=step, **recorded))
        for key in ('draws', 'flops', 'flops_executed'):
            totals[key] += work[key]
            require(number(row[key], key) == totals[key], f'update {step}: cumulative {key} differs')
        for key in ('population', 'direct_forwards'):
            require(number(row[key], key) == work[key], f'update {step}: {key} differs')
        totals['forward_equivalents'] += work['forward_equivalents']
        close(row['forward_equivalents'], totals['forward_equivalents'], 'forward_equivalents')
        number(row['train_loss'], 'train_loss')
        host, gpu = (number(row[f'step_{clock}_ms'], f'{clock} step time') for clock in ('host', 'gpu'))
        require(host > 0 and gpu > 0, 'step time must be positive')
        totals['train_seconds'] += host / 1000
        close(row['train_seconds'], totals['train_seconds'], 'training seconds')
        close(row['gpu_hours'], totals['train_seconds'] / 3600, 'training GPU hours')
        previous_elapsed = number(row['elapsed_seconds'], 'elapsed_seconds',
                                  minimum=max(previous_elapsed, totals['train_seconds']))
        peak = number(row['peak_memory_gib'], 'peak memory', minimum=peak)
        require(row['phase_seconds'].keys() == set(PHASES), 'step phase roster differs')
        require(sum(number(value, phase) for phase, value in row['phase_seconds'].items()) <= host / 1000,
                'phase durations exceed the host step time')
        if (decision := check_decision(row, recipe, options)):
            decisions.append(step)

    timing = result['timing']
    scopes = {name: number(timing['totals'][name], name)
              for name in ('eval_seconds', 'checkpoint_seconds', 'probe_seconds', 'allocation_seconds')}
    allocation = scopes['allocation_seconds']
    require(scopes['eval_seconds'] > 0 and scopes['checkpoint_seconds'] > 0 and scopes['probe_seconds'] == 0
            and (0 < allocation <= totals['train_seconds'] if options else allocation == 0),
            'evaluation, checkpoint, probe or allocation scope differs')
    require(timing['totals'] == {**scopes, **totals}, 'final ledger differs from training updates')
    elapsed = number(timing['elapsed_seconds'], 'final elapsed time',
                     minimum=max(previous_elapsed, totals['train_seconds'] + scopes['eval_seconds']
                                 + scopes['checkpoint_seconds']))
    samples = {clock: [row[f'step_{clock}_ms'] for row in rows[WARMUP + 1:]]
               for clock in ('host', 'gpu')}
    quantiles = {f'{clock}_{label}_ms': percentile(values, fraction)
                 for clock, values in samples.items()
                 for label, fraction in (('median', 0.5), ('p10', 0.1), ('p90', 0.9))}
    close(timing['wall_seconds'], totals['train_seconds'], 'meter wall time')
    close(timing['gpu_hours'], totals['train_seconds'] / 3600, 'meter GPU hours')
    require(all(timing[key] == value for key, value in quantiles.items())
            and timing['steps_kept'] == STEPS - WARMUP and timing['warmup_discarded'] == WARMUP
            and timing['peak_memory_gib'] == peak, 'meter warmup or retained timing distribution differs')
    metrics = dict(best_val=best_val, best_step=best_step, training_seconds=totals['train_seconds'],
                   draws=totals['draws'], population=work['population'],
                   analytic_needed_flops=float(totals['flops']), analytic_executed_flops=float(totals['flops_executed']),
                   allocation_seconds=allocation, **quantiles, elapsed_seconds=elapsed)
    report = dict(metrics=metrics, allocation_history=changes, validation_checkpoints=validations)
    details = dict(final_validation=rows[-1]['val_loss'], direct_forwards_per_update=work['direct_forwards'],
                   forward_equivalents=totals['forward_equivalents'], allocation_decisions=decisions,
                   peak_memory_gib=peak, evaluation_seconds=scopes['eval_seconds'],
                   checkpoint_seconds=scopes['checkpoint_seconds'],
                   retained_step_ms={clock: distribution(values) for clock, values in samples.items()})
    return report, details, recipe


def paired_metrics(treatment, control, keys, *, percent=False):
    require([row['seed'] for row in treatment] == [row['seed'] for row in control], 'paired seeds differ')
    pairs = []
    for measured, base in zip(treatment, control, strict=True):
        delta = {key: measured['metrics'][key] - base['metrics'][key] for key in keys}
        pair = dict(seed=measured['seed'], delta=delta)
        if percent:
            pair['reduction_percent'] = {
                key: 100 * (1 - measured['metrics'][key] / base['metrics'][key]) for key in keys
                if key.endswith('_ms') or key in ('training_seconds', *WORK[1:])
            }
        pairs.append(pair)
    return dict(seeds=pairs, **{key: metric_columns([pair[key] for pair in pairs])
                               for key in pairs[0] if key != 'seed'})


def summarize(manifest, seeds, manifest_sha256):
    def series(name):
        return [dict(seed=run['seed'], **run['cases'][name]) for run in seeds]

    comparisons = []
    cases = {}
    for case in manifest['cases']:
        name, control = case['name'], case['control']
        treatment = series(name)
        cases[name] = metric_columns([row['metrics'] for row in treatment])
        if control:
            keys = [key for key in treatment[0]['metrics'] if key != 'best_step']
            comparisons.append(dict(case=name, control=control, match=case['match'],
                                    **paired_metrics(treatment, series(control), keys, percent=True)))
    return dict(matrix=manifest['matrix'], mode='l40s', warmup_steps=WARMUP, source=manifest['source'],
                data=manifest['data'], runtime=seeds[0]['runtime'], seeds=seeds, cases=cases,
                comparisons=comparisons, manifest_sha256=manifest_sha256)


def candidate(case, seeds, *, step_cap, flops_cap=None):
    observations = []
    for run in seeds:
        checkpoints = run['cases'][case['name']]['validation_checkpoints']
        eligible = [row for row in checkpoints if row['step'] <= step_cap
                    and (flops_cap is None or row['flops_executed'] <= flops_cap)]
        best = min(eligible, key=lambda row: (row['val_loss'], row['step']))
        observation = dict(seed=run['seed'], **best)
        if flops_cap is not None:
            observation['unused_flops'] = flops_cap - best['flops_executed']
        observations.append(observation)
    recipe = case['initial_recipe']
    return dict(case=case['name'], lr=recipe['lr'], momentum=recipe['momentum'],
                mean_best_val=mean(row['val_loss'] for row in observations), seeds=observations)


def choose(rows):
    return min(rows, key=lambda row: row['mean_best_val'])


def paired_loss(treatment, control):
    left, right = treatment['seeds'], control['seeds']
    require([row['seed'] for row in left] == [row['seed'] for row in right], 'paired seeds differ')
    pairs = [dict(seed=row['seed'], delta_val_loss=row['val_loss'] - base['val_loss'])
             for row, base in zip(left, right, strict=True)]
    return dict(seeds=pairs, delta=distribution([row['delta_val_loss'] for row in pairs]))


def b_selection(cases, seeds, settings):
    methods = dict(fixed=cases[::2], adaptive=cases[1::2])
    primary = {method: [candidate(case, seeds, step_cap=STEPS) for case in rows]
               for method, rows in methods.items()}
    cap = STEPS * training_work(cases[0]['initial_recipe'], settings, False)['flops_executed']
    bounded = {method: [candidate(case, seeds, step_cap=STEPS, flops_cap=cap) for case in rows]
               for method, rows in methods.items()}
    selected = {method: choose(rows)['case'] for method, rows in primary.items()}

    def comparison(fixed, adaptive):
        pair = paired_loss(adaptive, fixed)
        return dict(fixed=fixed['case'], adaptive=adaptive['case'], seeds=pair['seeds'],
                    mean_delta_val_loss=pair['delta']['mean'])

    def selected_rows(view):
        return {method: next(row for row in rows if row['case'] == selected[method])
                for method, rows in view.items()}

    draws = cases[0]['total_draws']
    return dict(
        search_space=dict(seeds=[run['seed'] for run in seeds], methods=list(methods),
                          learning_rates=list(B_RATES), momenta=list(B_MOMENTA), steps=STEPS,
                          draws_per_update=draws, training_draws=STEPS * draws),
        primary=dict(
            objective='Mean across seeds of the first minimum validation loss within the training draw budget',
            tie_break='Declared learning rate order, then declared momentum order',
            candidates=primary, selected=selected, selected_comparison=comparison(**selected_rows(primary)),
            matched_optimizer=[dict(lr=fixed['lr'], momentum=fixed['momentum'], **comparison(fixed, adaptive))
                               for fixed, adaptive in zip(primary['fixed'], primary['adaptive'], strict=True)],
        ),
        resource_bound=dict(
            basis='Fixed tilted recipe charged for the full step cap in modeled dense executed training FLOPs',
            checkpoint_rule='First minimum validation loss at an observed checkpoint at or below both caps',
            flops_cap=cap, step_cap=STEPS, candidates=bounded,
            selected_comparison=comparison(**selected_rows(bounded)),
        ),
    )


def c_selection(cases, seeds):
    def observations(case):
        row = candidate(case, seeds, step_cap=STEPS)
        for run, record in zip(seeds, row['seeds'], strict=True):
            report = run['cases'][case['name']]
            metrics = report['metrics']
            record.update(completion_sha256=report['completion_sha256'],
                          work={key: metrics[key] for key in WORK},
                          training_seconds=metrics['training_seconds'], elapsed_seconds=metrics['elapsed_seconds'])
        return row

    def series(row):
        return [dict(seed=obs['seed'], metrics=dict(best_val=obs['val_loss'], **obs['work'],
                                                   training_seconds=obs['training_seconds'],
                                                   elapsed_seconds=obs['elapsed_seconds']))
                for obs in row['seeds']]

    candidates = {method: [observations(case) for case in cases if case['variant'] == method]
                  for method in C_METHODS}
    by_rate = {method: {row['lr']: row for row in rows} for method, rows in candidates.items()}
    comparisons = []
    for rate in C_RATES:
        for (method, control), match in C_MATCHES.items():
            treatment, base = by_rate[method][rate], by_rate[control][rate]
            paired = paired_metrics(series(treatment), series(base), ('best_val', *WORK,
                                                                      'training_seconds', 'elapsed_seconds'))
            comparisons.append(dict(case=treatment['case'], control=base['case'], lr=rate, match=match, **paired))
    return dict(
        search_space=dict(seeds=[run['seed'] for run in seeds], methods=list(C_METHODS),
                          learning_rates=list(C_RATES), momentum=0.95, steps=STEPS),
        objective='Mean across seeds of the first minimum validation loss within the update limit',
        tie_break='Declared learning rate order',
        reference=observations(cases[0]), candidates=candidates, comparisons=comparisons,
        selected={method: choose(rows)['case'] for method, rows in candidates.items()},
    )
