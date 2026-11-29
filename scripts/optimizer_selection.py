"""Select optimizers from verified validation checkpoints."""
from statistics import mean

from campaign_matrix import B_OPTIMIZER, OPTIMIZER_LRS, OPTIMIZER_MOMENTA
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
