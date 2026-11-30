from dataclasses import asdict
import json
import shutil
from statistics import stdev

import pytest
import torch

from ab_experiment import (
    case_metadata, completed_case, load_data, loaded_data_identity, read_json, result_hashes, run_dust_case, seed_order,
)
from ab_results import read_records, summarize_campaign
from allocation import Allocator
from campaign_matrix import campaign_plan
from dust import Recipe
from test_b_pilot import file_snapshot
from test_b_pilot_recovery import checkpoint
from toy import toy_recipe

MATRIX = 'd-training'
SEEDS = [95, 96, 97]
A, B, C, D = NAMES = ['a-fixed', 'b-agreement', 'c-hadamard', 'd-hadamard-agreement']
CONTRASTS = [
    (B, A, 'identical-start'), (C, A, 'direct-draws'),
    (D, C, 'identical-start'), (D, B, 'direct-draws'),
]
AGREEMENT = dict(policy='agreement', objective='update', interval=4, budget='draws', minimum=4, ema=0.7, rate=0.5)


@pytest.mark.parametrize('toy', [False, True])
def test_training_matrix_matches_the_sealed_recipe(toy):
    plan = campaign_plan(MATRIX, toy=toy)
    assert (plan['seeds'], plan['tokens'], plan['test_enabled']) == (SEEDS, '1M', True)
    settings = plan['settings']
    assert settings['steps'] == (5 if toy else 16)
    assert settings['train_sequences'] == (320 if toy else 488)
    assert settings['training_tokens'] == (2560 if toy else 262144)
    assert settings['validation_sequences'] == settings['test_sequences'] == (32 if toy else 544)
    assert settings['evaluation_interval'] == (5 if toy else 2)
    assert settings['checkpoint_interval'] == (1 if toy else 10)
    assert settings['batch_size'] == 8
    assert settings['warmup_steps'] == 3
    assert settings['world'] == 1 and settings['execution'] == 'cached-suffix'
    assert (settings['model']['n_layer'], settings['model']['n_embd'], settings['model']['sequence_len']) == (
        (4, 64, 64) if toy else (8, 512, 2048)
    )
    counts = [28, 24, 12, 8, 8, 8, 8, 8]
    recipe = asdict(toy_recipe(scale=4)) if toy else dict(
        writers=counts, hidden=counts, hubs=[6, 6, 6, 4, 4, 4, 4, 4], embedding=10,
        head=1024, local=dict(q=2, v=20, gate=6, k=12, ve=8), nrep=2, lr=0.25, momentum=0.95, gamma=0.98,
    )
    assert [case['name'] for case in plan['cases']] == NAMES
    assert [case['control'] for case in plan['cases']] == [None, A, A, C]
    for case, options, code in zip(plan['cases'], [None, AGREEMENT, None, AGREEMENT],
                                   [None, None, 'hadamard', 'hadamard'], strict=True):
        assert case['method'] == 'dust'
        assert case['requested_recipe'] == case['initial_recipe'] == recipe
        assert (case['direct_k'], case['total_draws']) == ((136, 240) if toy else (256, 1616))
        assert (case['allocation'], case['multiplex']) == (options, code)
        if options:
            start = Recipe(**case['initial_recipe'])
            allocator = Allocator(start, policy='agreement', minimum=4, code_order=4 if code else None)
            assert allocator.recipe(start) == start
            assert allocator.budget == case['direct_k']
            if code:
                assert all(spec.quantum == 4 and spec.minimum == 8 for unit, spec in allocator.units.items()
                           if unit.startswith('coded.'))
    assert plan['extra_comparisons'] == [dict(name=D, control=B, match='direct-draws')]
    receipt = plan['selection_evidence']
    assert receipt['pilot_commit'] == 'b28ea442e4fd0f8f215326ecd81a228eab2e215f'
    assert receipt['manifest_sha256'] == '7dd2efd195207ffdbdf1a36ea1ce6192931a347f03e41fa99ae7d435f74aee48'
    assert receipt['result_sha256'] == '4c369c506583725982d18daf8934de708a752def5b0938b6c57b89ab8d4c35ac'
    assert receipt['selected'] == dict(multiplex='hadamard', policy='agreement')
    for offset, run in enumerate(plan['runs']):
        seed = SEEDS[offset]
        assert run['seed'] == seed
        assert run['order'] == NAMES[offset:] + NAMES[:offset]
        assert run['paths'] == {name: f'seed-{seed}/{name}' for name in NAMES}


@pytest.fixture(scope='module')
def completed_coded_case(tmp_path_factory):
    folder = tmp_path_factory.mktemp('coded-case')
    plan = campaign_plan(MATRIX, toy=True)
    case = next(case for case in plan['cases'] if case['name'] == D)
    rows, _ = load_data(plan, None)
    plan['loaded_data'] = loaded_data_identity(plan, rows)
    seed = SEEDS[0]
    metadata = case_metadata(plan, case, seed, {})
    run_dust_case(folder, metadata, (rows[0][seed_order(seed, len(rows[0]))], *rows[1:]), torch.device('cpu'))
    completed_case(folder, metadata, seal=True)
    return folder, metadata


def test_coded_decisions_use_the_coded_units(completed_coded_case):
    folder, metadata = completed_coded_case
    records = read_records(folder)
    state = checkpoint(folder)
    units = {'embedding', *(f'{group}.{layer}' for layer in range(4) for group in ('coded', 'hubs'))}
    assert records[4]['allocation_noise'].keys() == records[4]['allocation_agreement'].keys() == units
    assert state['allocator_state']['counts'].keys() == units
    config = read_json(folder / 'config.json')
    layout = config['adaptive_multiplexing']
    assert (layout['code_kind'], layout['code_order'], layout['budget'], layout['budget_kind']) == (
        'hadamard', 4, 136, 'draws',
    )
    assert layout['requested_recipe'] == layout['effective_recipe'] == metadata['case']['initial_recipe']
    assert layout['units']['coded.0'] == dict(members=['writers.0', 'hidden.0'], quantum=4, minimum=8, cost=2)
    assert layout['units'].keys() == units
    report = completed_case(folder, metadata)
    assert [change['step'] for change in report['allocation_history']] == [1, 5]
    assert report['metrics']['draws'] == 5 * 240


@pytest.mark.parametrize(('mutation', 'message'), [
    ('untied', 'outside the allocation layout'),
    ('quantum', 'violates the allocation minimum or quantum'),
    ('floor', 'violates the allocation minimum or quantum'),
    ('budget', 'outside the policy budget'),
    ('incomplete', 'incomplete allocation'),
    ('missing-unit', 'invalid allocation noise'),
    ('configuration', 'configuration differs'),
])
def test_resealed_coded_records_reject_incompatible_allocation(completed_coded_case, tmp_path, mutation, message):
    source, metadata = completed_coded_case
    folder = shutil.copytree(source, tmp_path / 'case')
    records = read_records(folder)
    draws = records[5]['allocation']
    if mutation == 'untied':
        draws['writers'][0] += 4
        draws['hidden'][0] -= 4
    elif mutation == 'quantum':
        donors = draws['writers']
        donor = max(range(len(donors)), key=donors.__getitem__)
        recipient = (donor + 1) % len(donors)
        assert donors[donor] >= 12
        for group in ('writers', 'hidden'):
            draws[group][donor] -= 2
            draws[group][recipient] += 2
    elif mutation == 'floor':
        draws['embedding'] += 2 * (draws['writers'][0] - 4)
        draws['writers'][0] = draws['hidden'][0] = 4
    elif mutation == 'budget':
        draws['embedding'] += 2
    elif mutation == 'incomplete':
        draws.pop('hidden')
    elif mutation == 'missing-unit':
        records[4]['allocation_noise'].pop('coded.0')
    else:
        path = folder / 'config.json'
        config = read_json(path)
        config['adaptive_multiplexing']['units']['coded.0']['quantum'] = 2
        path.write_text(json.dumps(config))
    (folder / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    (folder / 'complete.json').write_text(json.dumps(result_hashes(folder)))
    before = file_snapshot(folder)
    with pytest.raises(ValueError, match=message):
        completed_case(folder, metadata)
    assert file_snapshot(folder) == before


def test_extra_contrasts_pair_each_seed_before_averaging():
    metrics = ('best_val', 'test_at_best_val', 'training_seconds', 'analytic_executed_flops')
    values = [
        [(8, 6, 10, 1000), (6, 8, 9, 900), (7, 5, 5, 800), (4, 3, 4, 700)],
        [(6, 7, 40, 2000), (7, 7, 20, 1800), (7, 7, 32, 1500), (9, 9, 28, 1400)],
        [(7, 8, 80, 4000), (5, 6, 60, 3200), (6, 4, 40, 3000), (5, 12, 20, 2400)],
    ]
    seeds = [dict(seed=seed, runtime={}, cases={
        name: dict(metrics=dict(zip(metrics, row, strict=True))) for name, row in zip(NAMES, per_case, strict=True)
    }) for seed, per_case in zip(SEEDS, values, strict=True)]
    manifest = dict(settings=dict(mode='cpu-toy', warmup_steps=3), source={}, data={}, cases=[
        dict(name=A, control=None), *(dict(name=name, control=control, match=match)
                                      for name, control, match in CONTRASTS[:3])
    ], extra_comparisons=[dict(name=D, control=B, match='direct-draws')])
    comparisons = summarize_campaign(manifest, seeds)['comparisons']
    assert [(pair['case'], pair['control'], pair['match']) for pair in comparisons] == CONTRASTS
    for pair, (name, control, _) in zip(comparisons, CONTRASTS, strict=True):
        assert [row['seed'] for row in pair['seeds']] == SEEDS
        for index, metric in enumerate(metrics):
            base = [row[NAMES.index(control)][index] for row in values]
            measured = [row[NAMES.index(name)][index] for row in values]
            differences = [b - a for a, b in zip(base, measured, strict=True)]
            assert [row['delta'][metric] for row in pair['seeds']] == differences
            assert pair['delta'][metric] == dict(n=3, mean=pytest.approx(sum(differences) / 3),
                                                sample_std=pytest.approx(stdev(differences)),
                                                minimum=min(differences), maximum=max(differences))
            if index >= 2:
                percentages = [100 * (a - b) / a for a, b in zip(base, measured, strict=True)]
                assert [row['reduction_percent'][metric] for row in pair['seeds']] == pytest.approx(percentages)
                assert pair['reduction_percent'][metric]['mean'] == pytest.approx(sum(percentages) / 3)
