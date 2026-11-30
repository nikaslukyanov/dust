from collections import Counter
from dataclasses import asdict, replace
import json
from math import sqrt
import shlex
import signal

import pytest
import torch

from ab_experiment import case_metadata, load_data, read_json, run_case, seed_order
from ab_results import check_records, summarize_campaign
from campaign_matrix import campaign_plan
from dust import DUST, GPTConfig, Recipe, make_model, recipe
from test_b_pilot import RUNNER, STOP_AFTER_SAVE, check, cli, file_snapshot
from test_b_pilot_recovery import checkpoint, untimed
from toy import toy_recipe, toy_sequences
from verify_data import sha256

METHODS = ('fixed-full', 'fixed-half', 'hadamard', 'rademacher')
LRS = (0.125, 0.25)
NAMES = ['stock-a', *(f'{method}-lr{lr:g}' for lr in LRS for method in METHODS)]
TOY_WORK = {
    'fixed-full': (172, 68, 68, 38_077_726_720, 39_560_675_328),
    'fixed-half': (148, 44, 44, 27_967_750_144, 29_125_246_976),
    'hadamard': (172, 68, 44, 27_967_750_144, 29_125_246_976),
    'rademacher': (172, 68, 44, 27_967_750_144, 29_125_246_976),
}
PAIR_MATCHES = (
    ('fixed-half', 'fixed-full', 'reduced-writer-hidden-draws'),
    ('hadamard', 'fixed-full', 'direct-draws'),
    ('hadamard', 'fixed-half', 'suffix-rows-and-modeled-flops'),
    ('rademacher', 'fixed-full', 'direct-draws'),
    ('rademacher', 'fixed-half', 'suffix-rows-and-modeled-flops'),
)
PAIR_METRICS = ('best_val', 'draws', 'analytic_needed_flops', 'analytic_executed_flops',
                'training_seconds', 'elapsed_seconds')


def assert_c_pairs(comparisons, seeds, *, primary_only=False):
    expected = [(f'{method}-lr{lr:g}', f'{control}-lr{lr:g}', match)
                for lr in LRS for method, control, match in PAIR_MATCHES
                if not primary_only or match != 'direct-draws']
    assert [(pair['case'], pair['control']) for pair in comparisons] == [
        (case, control) for case, control, _ in expected
    ]
    for pair in comparisons:
        assert [row['seed'] for row in pair['seeds']] == [93, 94]
        for key in PAIR_METRICS:
            first, second = [
                seed['cases'][pair['case']]['metrics'][key] - seed['cases'][pair['control']]['metrics'][key]
                for seed in seeds
            ]
            assert [row['delta'][key] for row in pair['seeds']] == [first, second]
            assert pair['delta'][key] == dict(n=2, mean=pytest.approx((first + second) / 2),
                                              sample_std=pytest.approx(abs(first - second) / sqrt(2)),
                                              minimum=min(first, second), maximum=max(first, second))
    assert [pair['match'] for pair in comparisons] == [match for _, _, match in expected]


@pytest.mark.parametrize(('toy', 'steps', 'full_draws', 'half_draws'), [
    (True, 5, 172, 148), (False, 16, 1616, 1504),
])
def test_c_retune_matrix(toy, steps, full_draws, half_draws):
    plan = campaign_plan('c-retune', toy=toy)
    settings = plan['settings']
    assert (plan['version'], plan['seeds'], plan['test_enabled']) == (2, [93, 94], False)
    assert settings == campaign_plan('b-pilot', toy=toy)['settings']
    assert (settings['steps'], settings['test_sequences']) == (steps, 0)
    cases = plan['cases']
    assert [case['name'] for case in cases] == NAMES
    stock = toy_recipe(scale=2) if toy else recipe('1M', 256)
    assert cases[0]['requested_recipe'] == cases[0]['initial_recipe'] == asdict(stock)
    assert cases[0]['multiplex'] is None
    full = stock if toy else replace(stock, writers=[36, 32, 16, 8, 8, 4, 4, 4],
                                     hidden=[36, 32, 16, 8, 8, 4, 4, 4], hubs=[4, 4, 4, 2, 2, 2, 2, 2])
    for index, lr in enumerate(LRS):
        for method, case in zip(METHODS, cases[1 + 4 * index:5 + 4 * index], strict=True):
            expected = replace(full, lr=lr, momentum=.95)
            if method == 'fixed-half':
                expected = replace(expected, writers=[k // 2 for k in expected.writers],
                                   hidden=[k // 2 for k in expected.hidden])
            assert case['requested_recipe'] == case['initial_recipe'] == asdict(expected)
            assert case['allocation'] is None
            assert case['total_draws'] == (half_draws if method == 'fixed-half' else full_draws)
            assert all(k % expected.nrep == 0 for k in expected.writers + expected.hidden)
            code = method if method in ('hadamard', 'rademacher') else None
            assert case['multiplex'] == code
            if code:
                assert all(k >= 4 and k % 4 == 0 for k in expected.writers + expected.hidden)
    for offset, entry in enumerate(plan['runs']):
        assert entry['seed'] == 93 + offset
        assert entry['order'] == NAMES[offset:] + NAMES[:offset]
        assert entry['paths'] == {name: f"seed-{entry['seed']}/{name}" for name in NAMES}


@pytest.mark.parametrize('method', METHODS)
def test_c_retune_work_uses_real_cpu_suffix_counts(method):
    from run_metrics import dust_update_cost
    from test_accounting import tokens

    plan = campaign_plan('c-retune', toy=True)
    case = next(case for case in plan['cases'] if case['name'] == f'{method}-lr0.125')
    config = GPTConfig(**plan['settings']['model'])
    settings = Recipe(**case['initial_recipe'])
    batch = 8
    model = make_model(config, torch.device('cpu'), seed=93)
    rows = Counter()

    def count(layer):
        def record(_module, inputs):
            rows[layer] += inputs[0].shape[0] // batch
        return record

    for index, module in enumerate([*model.transformer.h, model.lm_head]):
        module.register_forward_pre_hook(count(index))
    estimator = DUST(model, settings, seed=93, multiplex=case['multiplex'])
    try:
        estimator.estimate(*tokens(config, batch))
    finally:
        estimator.close()
    expected_rows = ([41, 61, 73, 85, 85] if method == 'fixed-full' else [33, 45, 53, 61, 61])
    assert [rows[index] for index in range(5)] == expected_rows

    def counted_flops(pair_counts):
        # One optimizer batch per counted row of replays. Local attention has three groups
        # on all blocks and two on odd blocks. Each group has two draws and one baseline.
        attention = [4 * 8 * 64 * pairs for pairs in pair_counts]
        projections_and_mlp = 2 * 8 * 64 * 12 * 64**2
        blocks = sum(rows[index] * (projections_and_mlp + cost) for index, cost in enumerate(attention))
        head = 2 * 8 * 64 * 64 * (rows[4] * 4096 + 64 * 256)
        local = 9 * sum(attention) + 6 * (attention[1] + attention[3])
        return blocks + head + local

    draws, population, forwards, needed, executed = TOY_WORK[method]
    assert rows[4] - 17 == forwards  # clean pass plus 16 two-sided scalar passes
    needed_pairs = [sum(0 <= query - key <= window for query in range(64) for key in range(64))
                    for window in (32, 32, 32, 64)]
    assert counted_flops(needed_pairs) == needed
    assert counted_flops([64**2] * 4) == executed
    cost = dust_update_cost(settings, config, batch=batch, multiplex=case['multiplex'] is not None)
    assert (cost['draws'], cost['population'], cost['direct_forwards'], cost['flops'], cost['flops_executed']) == (
        draws, population, forwards, needed, executed,
    )


def test_record_validation_charges_shared_forwards():
    settings = campaign_plan('b-pilot', toy=True)['settings']
    start = asdict(toy_recipe(scale=2))
    case = dict(initial_recipe=start, allocation=None, multiplex='hadamard')
    first = dict.fromkeys(('flops', 'flops_executed', 'forward_equivalents', 'draws', 'train_seconds'), 0)
    draws, population, forwards, needed, executed = TOY_WORK['hadamard']
    clean = 2 * 8 * 64 * (4 * 12 * 64**2 + 64 * 4096) + 4 * 8 * 64 * (3 * 1584 + 2080)
    second = dict(
        step=1, train_loss=8, val_loss=7, elapsed_seconds=2, step_host_ms=1000, train_seconds=1,
        draws=draws, population=population, direct_forwards=forwards, flops=needed,
        flops_executed=executed, forward_equivalents=needed / clean,
        allocation={key: start[key] for key in ('writers', 'hidden', 'hubs', 'embedding', 'head', 'local', 'nrep')},
    )
    rows = [dict(first, step=0, val_loss=8), second]
    _, totals = check_records(rows, case, settings, 1, validation_only=True)
    assert totals['flops'] == needed
    with pytest.raises(ValueError, match='inconsistent flops'):
        check_records([rows[0], dict(second, flops=TOY_WORK['fixed-full'][3])],
                      case, settings, 1, validation_only=True)


def test_run_case_uses_the_declared_code(tmp_path):
    settings = dict(campaign_plan('b-pilot', toy=True)['settings'], steps=1)
    start = asdict(toy_recipe(scale=2))
    case = dict(initial_recipe=start, requested_recipe=start, allocation=None, multiplex='hadamard')
    rows = toy_sequences(8, 0), toy_sequences(32, 1), None
    metadata = dict(case=case, settings=settings, seed=93, test_enabled=False)
    run_case(tmp_path / 'coded', metadata, rows, torch.device('cpu'))
    state = checkpoint(tmp_path / 'coded')
    assert state['extra']['fingerprint']['multiplex'] == 'hadamard'


@pytest.fixture
def c_retune_reports():
    plan = campaign_plan('c-retune', toy=True)
    manifest = dict(plan, source={'commit': 'sha'}, data={'source': 'toy rule'}, loaded_data={'orders': {}})
    all_losses = [
        [7, 2, 8, 1, 6, 5, 2, 3, 4],
        [8, 6, 2, 5, 2, 3, 4, 2, 3],
    ]
    seeds = []
    for seed, losses, times in zip((93, 94), all_losses, ((20, 10), (10, 15)), strict=True):
        cases = {}
        for index, (name, loss) in enumerate(zip(NAMES, losses, strict=True)):
            draws, _, _, needed, executed = TOY_WORK.get(name.split('-lr')[0], TOY_WORK['fixed-full'])
            training_seconds = times[index - 1] if index in (1, 2) else index + seed
            cases[name] = dict(
                completion_sha256=f'{seed}/{name}',
                metrics=dict(best_val=loss, draws=5 * draws, analytic_needed_flops=5 * needed,
                             analytic_executed_flops=5 * executed, training_seconds=training_seconds,
                             elapsed_seconds=training_seconds + 1),
                validation_checkpoints=[
                    dict(step=0, val_loss=9, flops_executed=0),
                    dict(step=1, val_loss=loss if index == 1 else 9, flops_executed=executed),
                    dict(step=5, val_loss=loss, flops_executed=5 * executed),
                    dict(step=6, val_loss=0, flops_executed=6 * executed),
                ],
            )
        seeds.append(dict(seed=seed, cases=cases, runtime={}))
    return manifest, seeds


def test_c_retune_summary_known_answers(c_retune_reports):
    manifest, seeds = c_retune_reports
    pairs = summarize_campaign(manifest, seeds)['comparisons']
    assert_c_pairs(pairs, seeds, primary_only=True)
    first = pairs[0]
    assert [row['reduction_percent']['training_seconds'] for row in first['seeds']] == [50, -50]
    assert first['reduction_percent']['training_seconds'] == dict(
        n=2, mean=0, sample_std=pytest.approx(50 * sqrt(2)), minimum=-50, maximum=50,
    )


def test_c_retune_selection_known_answers(c_retune_reports):
    from optimizer_selection import build_c_selection

    manifest, seeds = c_retune_reports
    summary = dict(matrix='c-retune', manifest_sha256='manifest', seeds=seeds)
    receipt = build_c_selection(manifest, summary, summary_sha256='summary')
    assert (receipt['manifest_sha256'], receipt['summary_sha256']) == ('manifest', 'summary')
    assert receipt['reference']['case'] == 'stock-a'
    assert receipt['selected'] == {
        'fixed-full': 'fixed-full-lr0.125', 'fixed-half': 'fixed-half-lr0.25',
        'hadamard': 'hadamard-lr0.25', 'rademacher': 'rademacher-lr0.25',
    }
    candidates = receipt['candidates']
    assert {method: [row['mean_best_val'] for row in candidates[method]] for method in METHODS} == {
        'fixed-full': [4, 4], 'fixed-half': [5, 3], 'hadamard': [3, 2.5], 'rademacher': [4, 3.5],
    }
    assert [row['step'] for row in candidates['fixed-full'][0]['seeds']] == [1, 1]
    assert [row['step'] for row in candidates['hadamard'][1]['seeds']] == [5, 5]
    assert len(receipt['comparisons']) == 10
    full, half = [row for row in receipt['comparisons'] if row['case'] == 'hadamard-lr0.125']
    assert (full['control'], half['control']) == ('fixed-full-lr0.125', 'fixed-half-lr0.125')
    assert (full['seeds'][0]['seed'], full['seeds'][1]['seed']) == (93, 94)
    assert full['seeds'][0]['delta'] == dict(
        best_val=-1, draws=0, analytic_needed_flops=-50_549_882_880,
        analytic_executed_flops=-52_177_141_760, training_seconds=76, elapsed_seconds=76,
    )
    assert half['seeds'][1]['delta'] == dict(
        best_val=3, draws=120, analytic_needed_flops=0,
        analytic_executed_flops=0, training_seconds=82, elapsed_seconds=82,
    )
    assert_c_pairs(receipt['comparisons'], seeds)
    with pytest.raises(ValueError, match='all c-retune seeds and cases'):
        build_c_selection(manifest, dict(summary, seeds=seeds[:1]), summary_sha256='summary')


def test_c_retune_dry_run_submits_the_declared_seed_jobs(tmp_path):
    output = tmp_path / "c retune ' quoted"
    launch = ('scripts/launch_ab.py', '--dry-run', '--matrix', 'c-retune', '--output', output)
    content, commands = check(cli(*launch)).split('\nsbatch ', 1)
    assert json.loads(content) == json.loads(check(cli(RUNNER, 'plan', '--matrix', 'c-retune')))
    setup, first, second = map(shlex.split, ('sbatch ' + commands).splitlines())
    assert setup[-2:] == [str(output), 'ab-c-retune']
    for seed, command in zip((93, 94), (first, second), strict=True):
        assert '--dependency=afterok:DRYRUN' in command
        assert command[-2:] == [str(output), str(seed)]
    rejected = cli(*launch, '--seeds', 94, 93)
    assert rejected.returncode == 2 and 'c-retune fixes the seeds' in rejected.stderr
    assert not output.exists()


def test_c_retune_run_resume_and_selection(tmp_path):
    output = tmp_path / 'campaign'
    run = (RUNNER, 'run', '--toy', '--matrix', 'c-retune', '--output', output)
    select = (RUNNER, 'select', '--output', output)
    name = 'rademacher-lr0.125'
    stop = STOP_AFTER_SAVE.replace("'seed-81'", "'seed-93'")
    interrupted = cli('-c', stop, name, 2, *run)
    assert interrupted.returncode == -signal.SIGTERM, interrupted.stderr
    folder = output / 'seed-93' / name
    saved = checkpoint(folder)
    assert saved['step'] == 2 and saved['extra']['fingerprint']['multiplex'] == 'rademacher'
    assert not (folder / 'complete.json').exists()
    with (folder / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    before = file_snapshot(output)
    assert cli(*select).returncode == 2
    assert file_snapshot(output) == before

    saved['extra']['fingerprint']['multiplex'] = 'hadamard'
    state_file = folder / 'state.pt'
    original = state_file.read_bytes()
    torch.save(saved, state_file)
    before = file_snapshot(output)
    rejected = cli(*run)
    assert rejected.returncode == 2 and 'checkpoint configuration or data differs' in rejected.stderr
    assert file_snapshot(output) == before
    state_file.write_bytes(original)

    resumed = check(cli(*run))
    assert f'Resuming {folder} at step 2 of 5' in resumed
    assert 'test:' not in resumed
    manifest = read_json(output / 'manifest.json')
    for seed in (93, 94):
        initial_losses = set()
        for name_in_plan in NAMES:
            case_folder = output / f'seed-{seed}' / name_in_plan
            result = read_json(case_folder / 'result.json')
            assert 'test_at_best_val' not in result
            initial_losses.add(result['history'][0]['val_loss'])
            kind = name_in_plan.split('-lr')[0]
            draws, population, forwards, needed, executed = TOY_WORK.get(kind, TOY_WORK['fixed-full'])
            final = result['history'][-1]
            assert (final['draws'], final['population'], final['direct_forwards'], final['flops'],
                    final['flops_executed']) == (5 * draws, population, forwards, 5 * needed, 5 * executed)
        assert len(initial_losses) == 1

    # Run just the interrupted case with the campaign's original seed, start, and permuted rows.
    reference = tmp_path / 'uninterrupted'
    case = next(case for case in manifest['cases'] if case['name'] == name)
    runtime = read_json(folder.parent / 'runtime.json')
    (training, validation, testing), _ = load_data(manifest, None)
    rows = (training[seed_order(93, len(training))], validation, testing)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(manifest['settings']['matmul_precision'])
        run_case(reference, case_metadata(manifest, case, 93, runtime), rows, torch.device('cpu'))
    finally:
        torch.set_float32_matmul_precision(precision)
    recovered, expected = checkpoint(folder), checkpoint(reference)
    for key in ('model', 'optimizer', 'generator', 'torch_rng', 'allocator_state', 'settings'):
        torch.testing.assert_close(recovered[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(recovered['extra']['best_state'], expected['extra']['best_state'], rtol=0, atol=0)
    assert untimed(folder) == untimed(reference)
    rates = recovered['optimizer']['param_groups']
    assert {group['lr'] for group in rates} == {.125, 1000.0, .3, .03}
    assert {group['momentum'] for group in rates} == {.95}
    before = file_snapshot(output)
    assert check(cli(*run)).count('Skipping verified') == 18
    assert file_snapshot(output) == before

    check(cli(RUNNER, 'summary', '--output', output))
    check(cli(*select))
    selection = output / 'selection.json'
    receipt = read_json(selection)
    summary = read_json(output / 'summary.json')
    assert_c_pairs(summary['comparisons'], summary['seeds'], primary_only=True)
    assert_c_pairs(receipt['comparisons'], summary['seeds'])
    assert receipt['manifest_sha256'] == sha256(output / 'manifest.json')
    assert receipt['summary_sha256'] == sha256(output / 'summary.json')
    assert receipt['loaded_data'] == manifest['loaded_data']
    coded = receipt['candidates']['rademacher'][0]['seeds'][0]
    assert coded['completion_sha256'] == sha256(folder / 'complete.json')
    assert coded['work']['analytic_executed_flops'] == 5 * TOY_WORK['rademacher'][4]
    before = file_snapshot(output)
    assert 'Skipping verified' in check(cli(*select))
    assert file_snapshot(output) == before

    altered_cases = [dict(case, multiplex='hadamard') if case['name'] == name else case
                     for case in manifest['cases']]
    altered_recipe = dict(case['initial_recipe'], embedding=6)
    wrong_settings = dict(case, requested_recipe=altered_recipe, initial_recipe=altered_recipe)
    original_selection = selection.read_bytes()
    for path, corrupt, message in (
        (output / 'manifest.json', dict(manifest, cases=altered_cases), 'case matrix'),
        (output / 'manifest.json', dict(manifest, cases=[
            wrong_settings if row['name'] == name else row for row in manifest['cases']
        ]), 'case matrix'),
        (output / 'manifest.json', dict(manifest, source={}), 'Source differs'),
        (folder / 'config.json', read_json(output / 'seed-94' / name / 'config.json'), 'case configuration'),
        (folder / 'complete.json', {}, 'checksums'),
        (output / 'summary.json', {}, 'summary differs'),
        (selection, {}, 'incompatible selection'),
    ):
        original = path.read_bytes()
        path.write_text(json.dumps(corrupt))
        before = file_snapshot(output)
        rejected = cli(*select)
        assert rejected.returncode == 2 and message in rejected.stderr, rejected.stderr
        assert file_snapshot(output) == before
        path.write_bytes(original)
    assert selection.read_bytes() == original_selection
