import hashlib
import json
import math
import shlex
import signal
from dataclasses import asdict

import pytest

from ab_experiment import read_json
from allocation import Allocator
from campaign_matrix import campaign_plan
from dust import Recipe
from test_b_pilot import RUNNER, STOP_AFTER_SAVE, check, cli, file_snapshot
from test_b_pilot_recovery import checkpoint
from verify_data import sha256

GRID = [(0.175, 0.90), (0.175, 0.95), (0.25, 0.90), (0.25, 0.95)]


@pytest.mark.parametrize(('toy', 'steps', 'draws', 'prefix'), [
    (False, 16, 1488, 'b128-tilted'), (True, 5, 172, 'toy-low-tilted'),
])
def test_optimizer_matrix_matches_the_declared_grid_and_pilot_start(toy, steps, draws, prefix):
    plan = campaign_plan('b-optimizer', toy=toy)
    pilot = campaign_plan('b-pilot', toy=toy)
    assert (plan['version'], plan['seeds'], plan['test_enabled']) == (2, [91, 92], False)
    assert plan['settings'] == pilot['settings']
    assert plan['settings']['steps'] == steps
    assert plan['settings']['test_sequences'] == 0

    names = []
    for (lr, momentum), fixed, adaptive in zip(GRID, plan['cases'][::2], plan['cases'][1::2], strict=True):
        suffix = f'lr{lr:g}-m{momentum:.2f}'
        assert fixed['name'] == f'{prefix}-{suffix}'
        assert adaptive['name'] == f'variance-update-i4-{suffix}'
        assert fixed['allocation'] is None
        assert adaptive['allocation'] == next(case['allocation'] for case in pilot['cases']
                                              if case['name'] == 'variance-update-i4')
        assert adaptive['control'] == fixed['name']
        expected = dict(pilot['cases'][0]['requested_recipe'], lr=lr, momentum=momentum)
        start = Recipe(**expected)
        actual = Allocator(start, policy='variance', minimum=adaptive['allocation']['minimum']).recipe(start)
        for case in (fixed, adaptive):
            assert case['requested_recipe'] == case['initial_recipe'] == expected == asdict(actual)
            assert case['total_draws'] == draws
            names.append(case['name'])

    paths = []
    for entry, seed in zip(plan['runs'], (91, 92), strict=True):
        assert entry['seed'] == seed
        assert sorted(entry['order']) == sorted(names)
        assert entry['paths'] == {name: f'seed-{seed}/{name}' for name in names}
        paths.extend(entry['paths'].values())
    assert len(set(paths)) == 16


@pytest.mark.parametrize(('args', 'expected'), [
    ((), '4a7ba457c801aebaf5f2c2e5a9ef4770463b8da5152cffa3315d3048e03763b8'),
    (('--toy',), '7a4be53b2c69995a2827ffea107516214b23067f0456e7e1a02fad9d7d447e03'),
])
def test_b_pilot_plan_serialization(args, expected):
    output = check(cli(RUNNER, 'plan', '--matrix', 'b-pilot', *args))
    assert hashlib.sha256(output.encode()).hexdigest() == expected


def test_optimizer_dry_run_and_frozen_seeds(tmp_path):
    out = tmp_path / "optimizer space ' quoted"
    invocation = ('scripts/launch_ab.py', '--dry-run', '--matrix', 'b-optimizer', '--output', out)
    dry = check(cli(*invocation))
    content, commands = dry.split('\nsbatch ', 1)
    assert json.loads(content) == json.loads(check(cli(RUNNER, 'plan', '--matrix', 'b-optimizer')))
    setup, first, second = map(shlex.split, ('sbatch ' + commands).splitlines())
    assert setup[-2:] == [str(out), 'ab-b-optimizer']
    for seed, command in zip((91, 92), (first, second)):
        assert '--dependency=afterok:DRYRUN' in command
        assert command[-2:] == [str(out), str(seed)]
    rejected = cli(*invocation, '--seeds', 92, 91)
    assert rejected.returncode == 2
    assert 'b-optimizer fixes the seeds' in rejected.stderr
    assert not out.exists()


def test_optimizer_selection_known_answers_and_cutoff():
    from optimizer_selection import build_selection

    plan = campaign_plan('b-optimizer', toy=True)
    cap = 200152186880
    above, below = math.nextafter(cap, math.inf), math.nextafter(cap, 0)
    manifest = dict(plan, source={'commit': 'commit'}, data={'source': 'toy rule'}, loaded_data={'orders': {}})
    final_losses = ([2.25, 2.0, 3.0, 3.125, 4.0, 1.0, 4.0, 4.0],
                    [4.25, 3.0, 3.5, 3.125, 4.0, 1.5, 4.0, 4.0])
    summaries = []
    for seed, losses in zip((91, 92), final_losses):
        cases = {}
        for index, (case, loss) in enumerate(zip(plan['cases'], losses, strict=True)):
            first_loss = loss if index == 0 else 7.0
            first_cost = above if index == 5 else 40030437376
            final_cost = {1: above, 3: below}.get(index, cap)
            final_cost = 2 * cap if index == 5 else final_cost
            cases[case['name']] = dict(validation_checkpoints=[
                dict(step=0, val_loss=8.0, flops_executed=0),
                dict(step=1, val_loss=first_loss, flops_executed=first_cost),
                dict(step=5, val_loss=loss, flops_executed=final_cost),
            ])
        summaries.append(dict(seed=seed, cases=cases))
    summary = dict(matrix='b-optimizer', manifest_sha256='manifest', seeds=summaries)
    result = build_selection(manifest, summary, summary_sha256='summary')
    assert result['search_space']['seeds'] == [91, 92]
    assert result['search_space']['training_draws'] == 860
    assert result['manifest_sha256'] == 'manifest'
    assert result['summary_sha256'] == 'summary'
    primary = result['primary']
    assert [row['mean_best_val'] for row in primary['candidates']['fixed']] == [3.25, 3.25, 4, 4]
    assert [row['mean_best_val'] for row in primary['candidates']['adaptive']] == [2.5, 3.125, 1.25, 4]
    assert [row['step'] for row in primary['candidates']['fixed'][0]['seeds']] == [1, 1]
    assert primary['selected'] == dict(fixed='toy-low-tilted-lr0.175-m0.90', adaptive='variance-update-i4-lr0.25-m0.90')
    assert primary['selected_comparison']['mean_delta_val_loss'] == -2.0
    assert primary['matched_optimizer'][0]['seeds'] == [
        dict(seed=91, delta_val_loss=-0.25), dict(seed=92, delta_val_loss=-1.25),
    ]

    resource = result['resource_bound']
    assert resource['flops_cap'] == cap and type(resource['flops_cap']) is int
    assert resource['step_cap'] == 5
    exact = resource['candidates']['fixed'][1]['seeds'][0]
    assert (exact['step'], exact['flops_executed'], exact['unused_flops']) == (5, cap, 0)
    above_row, below_row, zero_row = [row['seeds'][0] for row in resource['candidates']['adaptive'][:3]]
    assert (above_row['step'], above_row['flops_executed']) == (1, 40030437376)
    assert (below_row['step'], below_row['flops_executed'], below_row['unused_flops']) == (5, below, cap - below)
    assert (zero_row['step'], zero_row['flops_executed'], zero_row['unused_flops']) == (0, 0, cap)

    for invalid in (summaries[:1], [dict(summaries[0], seed=42), summaries[1]]):
        with pytest.raises(ValueError):
            build_selection(manifest, dict(summary, seeds=invalid), summary_sha256='summary')
    summaries[0]['cases'].pop(plan['cases'][0]['name'])
    with pytest.raises(ValueError):
        build_selection(manifest, summary, summary_sha256='summary')


def test_optimizer_cli_resumes_and_binds_selection(tmp_path):
    output = tmp_path / 'optimizer'
    run = (RUNNER, 'run', '--toy', '--matrix', 'b-optimizer', '--output', output)
    select = (RUNNER, 'select', '--output', output)
    name = 'variance-update-i4-lr0.175-m0.90'
    stop = STOP_AFTER_SAVE.replace("'seed-81'", "'seed-91'")
    interrupted = cli('-c', stop, name, 4, *run)
    assert interrupted.returncode == -signal.SIGTERM, interrupted.stderr
    folder = output / 'seed-91' / name
    assert checkpoint(folder)['step'] == 4
    assert not (folder / 'complete.json').exists()
    with (folder / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    failed = cli(*select)
    assert failed.returncode == 2
    assert not (output / 'selection.json').exists()
    resumed = check(cli(*run))
    assert f'Resuming {folder} at step 4 of 5' in resumed
    assert 'test:' not in resumed
    for case_result in output.glob('seed-*/*/result.json'):
        result = read_json(case_result)
        assert 'test_at_best_val' not in result
        assert result['history'][-1]['draws'] == 860

    before = file_snapshot(output)
    assert check(cli(*run)).count('Skipping verified') == 16
    assert file_snapshot(output) == before

    check(cli(RUNNER, 'summary', '--output', output))
    check(cli(*select))
    selection_path = output / 'selection.json'
    selection = read_json(selection_path)
    manifest = read_json(output / 'manifest.json')
    assert selection['source'] == manifest['source']
    assert selection['loaded_data'] == manifest['loaded_data']
    assert selection['manifest_sha256'] == sha256(output / 'manifest.json')
    assert selection['summary_sha256'] == sha256(output / 'summary.json')
    assert 'test_at_best_val' not in json.dumps(selection)
    assert 'scripts/optimizer_selection.py' in selection['source']['files']
    selected_before = file_snapshot(output)
    assert 'Skipping verified' in check(cli(*select))
    assert file_snapshot(output) == selected_before

    result_path = folder / 'complete.json'
    foreign_config = (output / 'seed-92' / name / 'config.json').read_bytes()
    for path, corrupt, message in (
        (output / 'manifest.json', dict(manifest, source={}), 'Source differs'),
        (output / 'manifest.json', dict(manifest, cases=manifest['cases'][1:]), 'case matrix'),
        (output / 'summary.json', {}, 'summary'),
        (result_path, {}, 'checksums'),
        (result_path, result_path.read_bytes() + b'\n', 'summary'),
        (folder / 'config.json', foreign_config, 'case configuration'),
        (selection_path, {}, 'incompatible selection'),
    ):
        original = path.read_bytes()
        path.write_bytes(corrupt if isinstance(corrupt, bytes) else json.dumps(corrupt).encode())
        before_reject = file_snapshot(output)
        rejected = cli(*select)
        assert rejected.returncode == 2 and message in rejected.stderr, rejected.stderr
        assert file_snapshot(output) == before_reject
        path.write_bytes(original)

    selection_path.unlink()
    check(cli(*select))
    assert selection_path.read_bytes() == selected_before[selection_path.relative_to(output)][0]
