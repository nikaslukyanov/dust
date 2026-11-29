"""Build the finite B pilot campaign plan."""

from copy import deepcopy
from dataclasses import asdict, replace

from ab_experiment import experiment_plan
from dust import recipe
from groups import population, total_draws
from toy import toy_recipe


def _fixed_cases(toy):
    if toy:
        stock = toy_recipe(scale=2)
        budgets = (
            ('toy-low', 'direct-draws', ([12, 4, 4, 4], [4] * 4, 4), ([4] * 4, [6] * 4, 12)),
            ('toy-high', 'direct-group-totals', ([14, 14, 10, 10], [8] * 4, 8), ([12] * 4, [8] * 4, 8)),
        )
    else:
        stock = recipe('1M', 256)
        high_hubs = [8, 8, 8, 8, 6, 6, 6, 6]
        budgets = (
            ('B128', 'direct-draws', ([12, 8, 4, 4, 4, 4, 4, 4], [4] * 8, 8), ([4] * 8, [6] * 8, 16)),
            ('B256', 'direct-group-totals', ([32, 28, 12, 8, 4, 4, 4, 4], high_hubs, 8), ([12] * 8, high_hubs, 8)),
        )

    cases = []
    for label, match, tilted, uniform in budgets:
        tilted_name = f'{label.lower()}-tilted'
        for profile, (writers, hubs, embedding) in (('tilted', tilted), ('uniform', uniform)):
            start = replace(stock, writers=writers, hidden=writers, hubs=hubs, embedding=embedding)
            cases.append(dict(
                name=f'{label.lower()}-{profile}', method='dust',
                requested_recipe=asdict(start), initial_recipe=asdict(start), allocation=None,
                multiplex=None, control=tilted_name if profile == 'uniform' else None,
                match=match if profile == 'uniform' else None, budget_label=label,
                direct_k=population(start), total_draws=total_draws(start),
            ))
    return cases


def campaign_plan(matrix, *, toy=False):
    """Return the validation-only B pilot plan."""
    if matrix != 'b-pilot':
        raise ValueError(f'Unknown campaign matrix {matrix!r}')

    plan = experiment_plan(toy, (81, 82))
    settings = plan['settings']
    steps = settings['steps'] if toy else 16
    settings.update(steps=steps, training_tokens=steps * settings['batch_size'] * settings['model']['sequence_len'],
                    test_sequences=0)

    cases = _fixed_cases(toy)
    low_tilted = cases[0]
    minimum = 2 * settings['world'] * low_tilted['initial_recipe']['nrep']
    cells = [
        ('measure-variance', 'variance', 'update', 0),
        ('measure-agreement', 'agreement', 'update', 0),
    ]
    for policy, objective in (('variance', 'update'), ('variance', 'gradient'), ('agreement', 'update')):
        for interval in (1, 4, 8):
            cells.append((f'{policy}-{objective}-i{interval}', policy, objective, interval))
    for name, policy, objective, interval in cells:
        cases.append(dict(
            deepcopy(low_tilted), name=name, control=low_tilted['name'], match='identical-start',
            allocation=dict(policy=policy, interval=interval, ema=0.7, rate=0.5, minimum=minimum,
                            budget='draws', objective=objective),
        ))

    names = [case['name'] for case in cases]
    for offset, run in enumerate(plan['runs']):
        run.update(order=names[offset:] + names[:offset], paths={name: f"{run['path']}/{name}" for name in names})
    plan.update(version=2, matrix=matrix, tokens='1M', test_enabled=False, cases=cases)
    return plan
