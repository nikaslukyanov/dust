"""Select optimizers from verified validation checkpoints."""
from statistics import mean

from ab_results import metric_columns
from campaign_matrix import (
    B_OPTIMIZER, C_RETUNE, C_RETUNE_LRS, C_RETUNE_MATCHES, C_RETUNE_METHODS, OPTIMIZER_LRS, OPTIMIZER_MOMENTA,
)
from dust import GPTConfig, Recipe
from run_metrics import dust_update_cost


def _candidate(case, seeds, step_cap, flops_cap=None):
    observations = []
    for seed in seeds:
        checkpoints = seed['cases'][case['name']]['validation_checkpoints']
        eligible = (row for row in checkpoints if row['step'] <= step_cap
                    and (flops_cap is None or row['flops_executed'] <= flops_cap))
        best = min(eligible, key=lambda row: (row['val_loss'], row['step']))
        observation = dict(seed=seed['seed'], **best)
        if flops_cap is not None:
            observation['unused_flops'] = flops_cap - best['flops_executed']
        observations.append(observation)
    recipe = case['initial_recipe']
    return dict(case=case['name'], lr=recipe['lr'], momentum=recipe['momentum'],
                mean_best_val=mean(row['val_loss'] for row in observations), seeds=observations)


def _compare(fixed, adaptive):
    paired = [dict(seed=base['seed'], delta_val_loss=treatment['val_loss'] - base['val_loss'])
              for base, treatment in zip(fixed['seeds'], adaptive['seeds'], strict=True)]
    return dict(fixed=fixed['case'], adaptive=adaptive['case'], seeds=paired,
                mean_delta_val_loss=mean(row['delta_val_loss'] for row in paired))


def build_selection(manifest, summary, *, summary_sha256):
    """Calculate the receipt from a verified manifest and complete summary."""
    cases, seeds = manifest['cases'], summary['seeds']
    names = {case['name'] for case in cases}
    if (manifest['matrix'] != B_OPTIMIZER or summary['matrix'] != B_OPTIMIZER
            or [seed['seed'] for seed in seeds] != manifest['seeds']
            or any(seed['cases'].keys() != names for seed in seeds)):
        raise ValueError('Selection requires all b-optimizer seeds and cases')

    settings = manifest['settings']
    steps = settings['steps']
    fixed, adaptive = cases[::2], cases[1::2]
    methods = dict(fixed=fixed, adaptive=adaptive)
    primary = {method: [_candidate(case, seeds, steps) for case in candidates]
               for method, candidates in methods.items()}
    pairs = [dict(lr=base['lr'], momentum=base['momentum'], **_compare(base, treatment))
             for base, treatment in zip(primary['fixed'], primary['adaptive'], strict=True)]
    selected = {method: min(candidates, key=lambda row: row['mean_best_val'])
                for method, candidates in primary.items()}

    recipe = Recipe(**fixed[0]['initial_recipe'])
    cost = dust_update_cost(recipe, GPTConfig(**settings['model']), world=settings['world'],
                            batch=settings['batch_size'], suffix=settings['execution'] == 'cached-suffix')
    cap = int(steps * cost['flops_executed'])
    resource = {method: [_candidate(case, seeds, steps, cap) for case in candidates]
                for method, candidates in methods.items()}
    bounded_selected = {method: next(row for row in rows if row['case'] == selected[method]['case'])
                        for method, rows in resource.items()}
    draws = fixed[0]['total_draws']
    return dict(
        version=1, matrix=B_OPTIMIZER, mode=settings['mode'], source=manifest['source'],
        data=manifest['data'], loaded_data=manifest['loaded_data'],
        manifest_sha256=summary['manifest_sha256'], summary_sha256=summary_sha256,
        search_space=dict(seeds=manifest['seeds'], methods=list(methods), learning_rates=list(OPTIMIZER_LRS),
                          momenta=list(OPTIMIZER_MOMENTA), steps=steps, draws_per_update=draws,
                          training_draws=steps * draws),
        primary=dict(
            objective='Mean across seeds of the first minimum validation loss within the training draw budget',
            tie_break='Declared learning rate order, then declared momentum order',
            candidates=primary, matched_optimizer=pairs,
            selected={method: row['case'] for method, row in selected.items()},
            selected_comparison=_compare(**selected),
        ),
        resource_bound=dict(
            basis='Fixed tilted recipe charged for the full step cap in modeled dense executed training FLOPs',
            checkpoint_rule='First minimum validation loss at an observed checkpoint at or below both caps',
            flops_cap=cap, step_cap=steps, candidates=resource,
            selected_comparison=_compare(**bounded_selected),
        ),
    )


_C_WORK = ('draws', 'analytic_needed_flops', 'analytic_executed_flops')


def _c_candidate(case, seeds, steps):
    candidate = _candidate(case, seeds, steps)
    for seed, observation in zip(seeds, candidate['seeds'], strict=True):
        report = seed['cases'][case['name']]
        metrics = report['metrics']
        observation.update(
            completion_sha256=report['completion_sha256'], work={key: metrics[key] for key in _C_WORK},
            training_seconds=metrics['training_seconds'], elapsed_seconds=metrics['elapsed_seconds'],
        )
    return candidate


def _compare_c(treatment, control, match):
    paired = []
    for measured, base in zip(treatment['seeds'], control['seeds'], strict=True):
        delta = dict(
            best_val=measured['val_loss'] - base['val_loss'],
            **{key: measured['work'][key] - base['work'][key] for key in _C_WORK},
            training_seconds=measured['training_seconds'] - base['training_seconds'],
            elapsed_seconds=measured['elapsed_seconds'] - base['elapsed_seconds'],
        )
        paired.append(dict(seed=measured['seed'], delta=delta))
    return dict(case=treatment['case'], control=control['case'], lr=treatment['lr'], match=match,
                seeds=paired, delta=metric_columns([row['delta'] for row in paired]))


def build_c_selection(manifest, summary, *, summary_sha256):
    """Select a matrix learning rate per method from the verified C campaign."""
    cases, seeds = manifest['cases'], summary['seeds']
    names = {case['name'] for case in cases}
    if (manifest['matrix'] != C_RETUNE or summary['matrix'] != C_RETUNE
            or [seed['seed'] for seed in seeds] != manifest['seeds']
            or any(seed['cases'].keys() != names for seed in seeds)):
        raise ValueError('Selection requires all c-retune seeds and cases')

    settings = manifest['settings']
    steps = settings['steps']
    candidates = {method: [_c_candidate(case, seeds, steps) for case in cases if case['variant'] == method]
                  for method in C_RETUNE_METHODS}
    by_rate = {method: {row['lr']: row for row in rows} for method, rows in candidates.items()}
    comparisons = [
        _compare_c(by_rate[method][lr], by_rate[control][lr], match)
        for lr in C_RETUNE_LRS
        for (method, control), match in C_RETUNE_MATCHES.items()
    ]
    return dict(
        version=1, matrix=C_RETUNE, mode=settings['mode'], source=manifest['source'],
        data=manifest['data'], loaded_data=manifest['loaded_data'],
        manifest_sha256=summary['manifest_sha256'], summary_sha256=summary_sha256,
        search_space=dict(seeds=manifest['seeds'], methods=list(C_RETUNE_METHODS),
                          learning_rates=list(C_RETUNE_LRS), momentum=0.95, steps=steps),
        objective='Mean across seeds of the first minimum validation loss within the update limit',
        tie_break='Declared learning rate order',
        reference=_c_candidate(next(case for case in cases if case['variant'] == 'stock-a'), seeds, steps),
        candidates=candidates, comparisons=comparisons,
        selected={method: min(rows, key=lambda row: row['mean_best_val'])['case']
                  for method, rows in candidates.items()},
    )
