"""Build the stock and named campaign plans."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
import json
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from new_implementation.native_gpu import expected_gpu_for  # noqa: E402

DEFAULT_SEEDS = (42, 43, 44)
B_PILOT_SEEDS = (81, 82)
B_OPTIMIZER = 'b-optimizer'
B_SELECTED = 'b-selected'
C_RETUNE = 'c-retune'
D_TRAINING = 'd-training'
P1_SIGMA = 'p1-sigma'
CONTROLS_10M_SMOKE = 'controls-10m-smoke'
CONTROLS_10M = 'controls-10m'
TEN_MILLION_CONTROLS = (CONTROLS_10M_SMOKE, CONTROLS_10M)
CAMPAIGN_SEEDS = {
    'b-pilot': B_PILOT_SEEDS, B_OPTIMIZER: (91, 92), B_SELECTED: DEFAULT_SEEDS, C_RETUNE: (93, 94),
    D_TRAINING: (95, 96, 97), P1_SIGMA: DEFAULT_SEEDS, CONTROLS_10M_SMOKE: (83,), CONTROLS_10M: DEFAULT_SEEDS,
}
C_RETUNE_LRS = (0.125, 0.25)
C_RETUNE_METHODS = ('fixed-full', 'fixed-half', 'hadamard', 'rademacher')
C_RETUNE_MATCHES = {
    ('fixed-half', 'fixed-full'): 'reduced-writer-hidden-draws',
    ('hadamard', 'fixed-full'): 'direct-draws',
    ('hadamard', 'fixed-half'): 'suffix-rows-and-modeled-flops',
    ('rademacher', 'fixed-full'): 'direct-draws',
    ('rademacher', 'fixed-half'): 'suffix-rows-and-modeled-flops',
}
OPTIMIZER_LRS = (0.175, 0.25)
OPTIMIZER_MOMENTA = (0.90, 0.95)
WARMUP_STEPS = 3


def validate_seeds(seeds):
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= seed < 2**64 - 3 for seed in seeds):
        raise ValueError('Seeds must be unique non-negative integers below 2**64 - 3')


def campaign_tokens(matrix):
    if matrix is not None and matrix not in CAMPAIGN_SEEDS:
        raise ValueError(f'Unknown campaign matrix {matrix!r}')
    return '10M' if matrix in TEN_MILLION_CONTROLS else '1M'


def data_files(matrix=None):
    return (f'train_{campaign_tokens(matrix)}.pt', 'val.pt', 'test.pt')


def experiment_plan(toy, seeds, steps=None, checkpoint_interval=None, *, tokens='1M'):
    from dust import DEFAULT_CONFIGS, GPTConfig, recipe
    from allocation import Allocator
    from toy import TOY_BATCH, TOY_CONFIG, TOY_EVAL_INTERVAL, TOY_STEPS, toy_recipe

    validate_seeds(seeds)
    total_steps = TOY_STEPS if toy else DEFAULT_CONFIGS[tokens]['steps']
    if steps is not None and (not toy or not WARMUP_STEPS < steps <= total_steps):
        raise ValueError(f'--steps is for toy runs and must be between {WARMUP_STEPS + 1} and {TOY_STEPS}')
    if checkpoint_interval is not None and checkpoint_interval < 1:
        raise ValueError('--checkpoint-interval must be positive')
    steps = steps or (5 if toy else total_steps)
    batch = TOY_BATCH if toy else 8
    config = TOY_CONFIG if toy else GPTConfig()
    stock = toy_recipe(scale=2) if toy else recipe(tokens, 256)
    allocation = {
        policy: dict(policy=policy, interval=4, ema=0.7, rate=0.5, minimum=2 * stock.nrep,
                     budget='draws', objective='update')
        for policy in ('variance', 'agreement')
    }
    initial = {policy: Allocator(stock, policy=policy).recipe(stock) for policy in allocation}
    matrix = [
        ('fixed', stock, stock, None, None),
        ('adaptive-variance', stock, initial['variance'], allocation['variance'], 'fixed'),
        ('adaptive-agreement', stock, initial['agreement'], allocation['agreement'], 'fixed'),
        ('fixed-variance', initial['variance'], initial['variance'], None, None),
        ('measure-variance', stock, initial['variance'], dict(allocation['variance'], interval=0), 'fixed-variance'),
        ('fixed-agreement', initial['agreement'], initial['agreement'], None, None),
        ('measure-agreement', stock, initial['agreement'], dict(allocation['agreement'], interval=0), 'fixed-agreement'),
    ]
    cases = [dict(name=name, requested_recipe=asdict(requested), initial_recipe=asdict(effective),
                  allocation=options, control=control)
             for name, requested, effective, options, control in matrix]
    names = [case['name'] for case in cases]
    runs = []
    for index, seed in enumerate(seeds):
        offset = index % len(names)
        runs.append(dict(seed=seed, path=f'seed-{seed}', order=names[offset:] + names[:offset],
                         paths={name: f'seed-{seed}/{name}' for name in names}))
    return dict(
        version=1, seeds=list(seeds), settings=dict(
            model=asdict(config), steps=steps, batch_size=batch, train_sequences=total_steps * batch,
            training_tokens=steps * batch * config.sequence_len,
            evaluation_interval=TOY_EVAL_INTERVAL if toy else DEFAULT_CONFIGS[tokens]['eval_interval'],
            validation_sequences=32 if toy else 544, test_sequences=32 if toy else 544,
            checkpoint_interval=checkpoint_interval or (1 if toy else 10),
            warmup_steps=WARMUP_STEPS, execution='cached-suffix', world=1, probe_interval=0,
            mode='cpu-toy' if toy else 'l40s', matmul_precision='high',
        ),
        cases=cases, runs=runs, summary_path='summary.json',
    )


def _fixed_cases(toy):
    from dust import recipe
    from groups import population, total_draws
    from toy import toy_recipe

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


def _adaptive_case(fixed, name, policy, objective, interval, minimum):
    return dict(
        deepcopy(fixed), name=name, control=fixed['name'], match='identical-start',
        allocation=dict(policy=policy, interval=interval, ema=0.7, rate=0.5, minimum=minimum,
                        budget='draws', objective=objective),
    )


def _optimizer_cases(low_tilted, minimum, *, optimizers=None):
    cases = []
    if optimizers is None:
        optimizers = product(OPTIMIZER_LRS, OPTIMIZER_MOMENTA)
    for lr, momentum in optimizers:
        suffix = f'lr{lr:g}-m{momentum:.2f}'
        fixed = deepcopy(low_tilted)
        fixed['name'] += f'-{suffix}'
        for field in ('requested_recipe', 'initial_recipe'):
            fixed[field].update(lr=lr, momentum=momentum)
        cases.extend((fixed, _adaptive_case(
            fixed, f'variance-update-i4-{suffix}', 'variance', 'update', 4, minimum,
        )))
    return cases


def _c_retune_cases(toy):
    from dust import recipe
    from groups import population, total_draws
    from multiplexing import KINDS
    from toy import toy_recipe

    stock = toy_recipe(scale=2) if toy else recipe('1M', 256)
    writers = [36, 32, 16, 8, 8, 4, 4, 4]
    full = stock if toy else replace(stock, writers=writers, hidden=writers, hubs=[4, 4, 4, 2, 2, 2, 2, 2])
    half = replace(full, writers=[count // 2 for count in full.writers],
                   hidden=[count // 2 for count in full.hidden])

    def case(name, variant, start, multiplex=None):
        return dict(
            name=name, method='dust', variant=variant, requested_recipe=asdict(start),
            initial_recipe=asdict(start), allocation=None, multiplex=multiplex, control=None,
            direct_k=population(start), total_draws=total_draws(start),
        )

    cases = [case('stock-a', 'stock-a', stock)]
    for lr, method in product(C_RETUNE_LRS, C_RETUNE_METHODS):
        start = replace(half if method == 'fixed-half' else full, lr=lr, momentum=0.95)
        suffix = f'-lr{lr:g}'
        code = method if method in KINDS else None
        entry = case(f'{method}{suffix}', method, start, code)
        control = 'fixed-half' if code else 'fixed-full'
        match = C_RETUNE_MATCHES.get((method, control))
        if match:
            entry.update(control=f'{control}{suffix}', match=match)
        cases.append(entry)
    return cases


def _d_training_cases(toy):
    from dust import recipe
    from groups import population, total_draws
    from toy import toy_recipe

    writers = [28, 24, 12, 8, 8, 8, 8, 8]
    start = toy_recipe(scale=4) if toy else replace(recipe('1M', 256), writers=writers, hidden=writers,
                                                    hubs=[6, 6, 6, 4, 4, 4, 4, 4])
    fixed = dict(name='a-fixed', method='dust', requested_recipe=asdict(start), initial_recipe=asdict(start),
                 allocation=None, multiplex=None, control=None,
                 direct_k=population(start), total_draws=total_draws(start))
    coded = dict(deepcopy(fixed), name='c-hadamard', multiplex='hadamard', control=fixed['name'], match='direct-draws')
    separate_adaptive = _adaptive_case(fixed, 'b-agreement', 'agreement', 'update', 4, 2 * start.nrep)
    coded_adaptive = _adaptive_case(coded, 'd-hadamard-agreement', 'agreement', 'update', 4, 2 * start.nrep)
    return [fixed, separate_adaptive, coded, coded_adaptive]


def _control_cases(toy):
    from baselines.backprop import DEFAULT_CONFIGS
    from dust import recipe
    from groups import population, total_draws
    from toy import toy_recipe

    stock = toy_recipe(lr=0.175, scale=2) if toy else recipe('10M', 256)
    optimizer = {key: DEFAULT_CONFIGS['10M'][key] for key in ('lr', 'momentum')}
    return [
        dict(name='fixed', method='dust', requested_recipe=asdict(stock), initial_recipe=asdict(stock),
             allocation=None, multiplex=None, control='backprop', match='same-model-data-updates',
             direct_k=population(stock), total_draws=total_draws(stock)),
        dict(name='backprop', method='backprop', requested_recipe=None, initial_recipe=None,
             allocation=None, multiplex=None, control=None, optimizer=optimizer),
    ]


def sigma_cases(evidence, toy):
    from dust import GPTConfig, recipe
    from sigma_control import SigmaConfig
    from toy import TOY_CONFIG, toy_recipe

    if not isinstance(evidence, dict):
        raise ValueError('P1 requires verified frozen sigma evidence')
    training = evidence['training']
    cases = evidence['cases']
    labels = {'stock': 'stock', 'fixed': 'fixed', 'adaptive': 'ema'}
    if (training['seeds'] != list(DEFAULT_SEEDS)
            or set(cases) != set(labels)
            or any(cases[case]['kind'] != kind for case, kind in labels.items())
            or any(not isinstance(evidence[key], str) or re.fullmatch('[0-9a-f]{64}', evidence[key]) is None
                   for key in ('protocol_sha256', 'selection_sha256', 'summary_sha256'))
            or not 0 < training['gpu_time_cap_seconds'] < math.inf
            or not 0 <= training['validation_margin'] < math.inf):
        raise ValueError('Invalid P1 frozen evidence or training criteria')
    stock = asdict(toy_recipe() if toy else recipe('1M', 256))
    for treatment in cases.values():
        SigmaConfig.parse(treatment, TOY_CONFIG.n_layer if toy else GPTConfig().n_layer)
    return [dict(name=case, requested_recipe=stock, initial_recipe=stock, allocation=None,
                 multiplex=None, sigma=cases[case], control=None if case == 'stock' else 'stock')
            for case in labels]


def campaign_plan(matrix, *, toy=False, sigma_evidence=None):
    """Return a sealed campaign plan."""
    if matrix not in CAMPAIGN_SEEDS:
        raise ValueError(f'Unknown campaign matrix {matrix!r}')

    tokens = campaign_tokens(matrix)
    plan = experiment_plan(toy, CAMPAIGN_SEEDS[matrix], tokens=tokens)
    settings = plan['settings']
    full_run = matrix in (B_SELECTED, CONTROLS_10M, P1_SIGMA)
    test_enabled = matrix in (B_SELECTED, CONTROLS_10M, D_TRAINING)
    steps = settings['steps'] if toy or full_run else 16
    if matrix == P1_SIGMA:
        cases = sigma_cases(sigma_evidence, toy)
        mode = sigma_evidence.get('mode', 'cpu-toy' if toy else None)
        if toy != (expected_gpu_for(dict(sigma_evidence, mode=mode)) is None):
            raise ValueError('Campaign GPU mode differs from the frozen sigma evidence')
        plan['sigma_evidence'] = sigma_evidence
        settings['mode'] = mode
        settings['gpu_time_cap_seconds'] = sigma_evidence['training']['gpu_time_cap_seconds']
    elif matrix in TEN_MILLION_CONTROLS:
        if matrix == CONTROLS_10M_SMOKE and not toy:
            steps = 8
        cases = _control_cases(toy)
    elif matrix == C_RETUNE:
        cases = _c_retune_cases(toy)
    elif matrix == D_TRAINING:
        cases = _d_training_cases(toy)
        plan['selection_evidence'] = dict(
            pilot_commit='b28ea442e4fd0f8f215326ecd81a228eab2e215f',
            manifest_sha256='7dd2efd195207ffdbdf1a36ea1ce6192931a347f03e41fa99ae7d435f74aee48',
            result_sha256='4c369c506583725982d18daf8934de708a752def5b0938b6c57b89ab8d4c35ac',
            selected=dict(multiplex='hadamard', policy='agreement'),
            scope='Frozen gradient alignment and cost on initialized and trained states',
        )
        _, separate_adaptive, _, coded_adaptive = cases
        plan['extra_comparisons'] = [dict(name=coded_adaptive['name'], control=separate_adaptive['name'],
                                          match='direct-draws')]
    else:
        cases = _fixed_cases(toy)
        low_tilted = cases[0]
        minimum = 2 * settings['world'] * low_tilted['initial_recipe']['nrep']
        if matrix == B_OPTIMIZER:
            cases = _optimizer_cases(low_tilted, minimum)
        elif matrix == B_SELECTED:
            cases = _optimizer_cases(low_tilted, minimum, optimizers=((0.25, 0.90),))
            plan['selection_evidence'] = dict(
                pilot_commit='d67a1a2211524c459c9eced14ca971986ae688b1',
                manifest_sha256='bd756ca8a78c5f57d2fb3c50216d33abc83ae80cbd7b24d286814bb8ec6a21b9',
                summary_sha256='75c7344c27d34f5320b6e53f208ec111c5aa1389be28cc80f06159dac2a9d144',
                selection_sha256='ea34ee57fa647f7263971bd4e3f60b7eea51adb9ac703f8f65e343e7f9bf3f7a',
                audit_sha256='d1e7f61ed1d26e4ad454f1ddafe1f803833e9a1836993156e3b2d0c19cd16e61',
                selected=dict(fixed='b128-tilted-lr0.25-m0.90', adaptive='variance-update-i4-lr0.25-m0.90'),
            )
        else:
            cells = [
                ('measure-variance', 'variance', 'update', 0),
                ('measure-agreement', 'agreement', 'update', 0),
            ]
            for policy, objective in (('variance', 'update'), ('variance', 'gradient'), ('agreement', 'update')):
                for interval in (1, 4, 8):
                    cells.append((f'{policy}-{objective}-i{interval}', policy, objective, interval))
            cases.extend(_adaptive_case(low_tilted, *cell, minimum) for cell in cells)

    settings.update(steps=steps, training_tokens=steps * settings['batch_size'] * settings['model']['sequence_len'],
                    test_sequences=settings['test_sequences'] if test_enabled else 0)
    names = [case['name'] for case in cases]
    for index, run in enumerate(plan['runs']):
        offset = index % len(names)
        run.update(order=names[offset:] + names[:offset], paths={name: f"{run['path']}/{name}" for name in names})
    plan.update(version=2, matrix=matrix, tokens=tokens, test_enabled=test_enabled, cases=cases)
    return plan


if __name__ == '__main__':
    launch = json.loads(Path(sys.argv[1]).read_text())
    print(data_files(launch.get('matrix'))[0])
