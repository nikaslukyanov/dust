import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ('toy', 'prefixes', 'steps', 'train_sequences', 'sequence_len', 'layers'),
    [(False, ('b128', 'b256'), 16, 488, 2048, 8), (True, ('toy-low', 'toy-high'), 5, 320, 64, 4)],
)
def test_b_pilot_settings_and_roster(toy, prefixes, steps, train_sequences, sequence_len, layers):
    from ab_experiment import experiment_plan
    from campaign_matrix import campaign_plan

    plan = campaign_plan('b-pilot', toy=toy)
    assert plan['version'] == 2
    assert plan['matrix'] == 'b-pilot'
    assert plan['tokens'] == '1M'
    assert plan['test_enabled'] is False
    assert plan['seeds'] == [81, 82]
    assert plan['summary_path'] == 'summary.json'

    settings = plan['settings']
    legacy_settings = experiment_plan(toy, [81, 82])['settings']
    assert settings == dict(legacy_settings, steps=steps, training_tokens=steps * 8 * sequence_len,
                            test_sequences=0)
    assert settings['batch_size'] == 8
    assert settings['train_sequences'] == train_sequences
    assert settings['model']['sequence_len'] == sequence_len
    assert settings['model']['n_layer'] == layers

    fixed = [f'{prefix}-{profile}' for prefix in prefixes for profile in ('tilted', 'uniform')]
    policy_cells = [
        ('measure-variance', 'variance', 'update', 0),
        ('measure-agreement', 'agreement', 'update', 0),
        *((f'{policy}-{objective}-i{interval}', policy, objective, interval)
          for policy, objective in (('variance', 'update'), ('variance', 'gradient'), ('agreement', 'update'))
          for interval in (1, 4, 8)),
    ]
    names = fixed + [name for name, *_ in policy_cells]
    assert [case['name'] for case in plan['cases']] == names
    assert len(plan['runs']) == 2
    for offset, (run, seed) in enumerate(zip(plan['runs'], (81, 82))):
        assert run == dict(seed=seed, path=f'seed-{seed}', order=names[offset:] + names[:offset],
                           paths={name: f'seed-{seed}/{name}' for name in names})
    assert sum(len(run['paths']) for run in plan['runs']) == 30

    cases = {case['name']: case for case in plan['cases']}
    for case in plan['cases']:
        assert case['method'] == 'dust'
        assert case['multiplex'] is None
        assert case['initial_recipe'] == case['requested_recipe']
    for name in fixed:
        assert cases[name]['allocation'] is None

    low_tilted = cases[fixed[0]]
    for name, policy, objective, interval in policy_cells:
        case = cases[name]
        assert case['control'] == low_tilted['name']
        assert case['match'] == 'identical-start'
        for key in ('requested_recipe', 'budget_label', 'direct_k', 'total_draws'):
            assert case[key] == low_tilted[key]
        assert case['allocation'] == dict(policy=policy, objective=objective, interval=interval, ema=0.7, rate=0.5,
                                           minimum=4, budget='draws')


@pytest.mark.parametrize(
    ('toy', 'labels', 'direct_budgets', 'recipes'),
    [
        (False, ('B128', 'B256'), (128, 256), [
            ([12, 8, 4, 4, 4, 4, 4, 4], [4] * 8, 8),
            ([4] * 8, [6] * 8, 16),
            ([32, 28, 12, 8, 4, 4, 4, 4], [8, 8, 8, 8, 6, 6, 6, 6], 8),
            ([12] * 8, [8, 8, 8, 8, 6, 6, 6, 6], 8),
        ]),
        (True, ('toy-low', 'toy-high'), (68, 136), [
            ([12, 4, 4, 4], [4] * 4, 4),
            ([4] * 4, [6] * 4, 12),
            ([14, 14, 10, 10], [8] * 4, 8),
            ([12] * 4, [8] * 4, 8),
        ]),
    ],
)
def test_b_pilot_counts_floors_and_matches(toy, labels, direct_budgets, recipes):
    from campaign_matrix import campaign_plan
    from dust import GPTConfig, Recipe, recipe
    from allocation import Allocator
    from run_metrics import dust_update_cost
    from toy import toy_recipe

    plan = campaign_plan('b-pilot', toy=toy)
    settings = plan['settings']
    fixed = [case for case in plan['cases'] if case['allocation'] is None]
    assert len(fixed) == 4
    stock = toy_recipe(scale=2) if toy else recipe('1M', 256)
    toy_fixed_draws = 104
    gpu_fixed_draws = 1360
    non_direct = toy_fixed_draws if toy else gpu_fixed_draws
    group_totals = []
    for index, (case, (writers, hubs, embedding)) in enumerate(zip(fixed, recipes)):
        start = Recipe(**case['initial_recipe'])
        assert (start.writers, start.hidden, start.hubs, start.embedding) == (writers, writers, hubs, embedding)
        for field in ('head', 'local', 'nrep', 'lr', 'momentum', 'gamma'):
            assert getattr(start, field) == getattr(stock, field)

        counts = [*start.writers, *start.hidden, *start.hubs, start.embedding]
        assert all(count >= 4 and count % 2 == 0 for count in counts)
        direct_k = direct_budgets[index // 2]
        assert sum(counts) == case['direct_k'] == direct_k
        assert case['budget_label'] == labels[index // 2]
        assert case['total_draws'] == direct_k + non_direct
        cost = dust_update_cost(start, GPTConfig(**settings['model']), batch=settings['batch_size'])
        assert (cost['population'], cost['draws']) == (direct_k, direct_k + non_direct)
        for policy in ('variance', 'agreement'):
            assert Allocator(start, policy=policy, minimum=4).recipe(start) == start
        group_totals.append((sum(start.writers), sum(start.hidden), sum(start.hubs), start.embedding))

    low_tilted, low_uniform, high_tilted, high_uniform = fixed
    assert low_tilted['control'] is high_tilted['control'] is None
    assert (low_uniform['control'], low_uniform['match']) == (low_tilted['name'], 'direct-draws')
    assert (high_uniform['control'], high_uniform['match']) == (high_tilted['name'], 'direct-group-totals')
    assert all(tilted != uniform for tilted, uniform in zip(*group_totals[:2]))
    assert group_totals[2] == group_totals[3]
    assert high_tilted['initial_recipe']['hubs'] == high_uniform['initial_recipe']['hubs']


@pytest.mark.parametrize('name', ['', 'B-pilot', 'b-tune', 'coded-pilot'])
def test_campaign_plan_rejects_unknown_names(name):
    from campaign_matrix import campaign_plan

    with pytest.raises(ValueError):
        campaign_plan(name)


@pytest.mark.parametrize(
    ('args', 'c0c2cc5_stdout_sha256'),
    [
        ((), 'dd6154cf073e0dec47de3dd5593023c5801bd31cd4ac20d6cd0b5e5ea475ee35'),
        (('--toy',), '2f74b64280da4ce2e1c613152f29a56221cb7bdd1acd42a06bc733c3df40cc0e'),
    ],
)
def test_legacy_default_plan_serialization(args, c0c2cc5_stdout_sha256):
    output = subprocess.check_output([sys.executable, '-B', 'scripts/ab_experiment.py', 'plan', *args], cwd=ROOT)
    assert hashlib.sha256(output).hexdigest() == c0c2cc5_stdout_sha256


def test_standalone_planner_imports_outside_the_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', str(ROOT / 'scripts'))
    command = 'from campaign_matrix import campaign_plan; print(campaign_plan("b-pilot")["seeds"])'
    output = subprocess.check_output([sys.executable, '-B', '-c', command], cwd=tmp_path, text=True)
    assert output == '[81, 82]\n'
