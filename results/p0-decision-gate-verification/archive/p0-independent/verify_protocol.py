from copy import deepcopy
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
ARTIFACTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'new_implementation'))
from quality_protocol import QualityRun, compare_quality, quality_identity, select_validation_checkpoint


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    return sha256(path.read_bytes()).hexdigest()


def expect_error(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), (message, error)
    else:
        raise AssertionError(f'Accepted the bad input expected to mention {message}')


def cpu_inputs():
    cases = ('stock', 'control-copy', 'treatment-copy')
    primary_groups = [f'transformer.h.{block}.mlp.c_fc.weight' for block in range(4)]
    protocol = dict(
        schema_version=1, cases={}, treatment='treatment-copy', controls=list(cases[:-1]), seeds=[0, 1, 2],
        primary=dict(scope='per_matrix', metric='relative_squared_error', groups=primary_groups, minimum_improvement=0),
        ci='student-t-95', max_cuda_cost_ratio=1.05,
        training=dict(gpu_time_cap_seconds=30, validation_margin=0.01),
        reserved_batches=dict(calibration=[dict(first_row=32, row_count=8)], controller_history=[]),
        checkpoints={},
    )
    roster, runs = [], []
    for checkpoint in ('init', 'trained'):
        point = protocol['checkpoints'][checkpoint] = dict(batches={}, histories={})
        for offset in (0, 16):
            batch = str(offset)
            for case in cases:
                directory = f'{case}-{checkpoint}-{offset}'
                roster.append(dict(case=case, checkpoint=checkpoint, batch=batch, directory=directory))
                path = ARTIFACTS / directory
                manifest = read(path / 'manifest.json')
                result = read(path / 'result.json')
                runs.append(QualityRun(case, checkpoint, batch, manifest, result))
                identity = quality_identity(manifest)
                protocol.setdefault('common', identity['common'])
                point.setdefault('identity', identity['checkpoint'])
                point['batches'].setdefault(batch, identity['batch'])
                protocol['cases'].setdefault(case, identity['treatment'])
    return protocol, roster, runs


def check_cpu_cli(protocol, roster):
    run_path = ARTIFACTS / 'cli-cases'
    run_path.mkdir(exist_ok=True)
    protocol_path, roster_path = run_path / 'protocol.json', run_path / 'roster.json'
    lock_sha = write(protocol_path, protocol)
    roster = [dict(row, directory=f'../{row["directory"]}') for row in roster]
    original_roster_sha = write(roster_path, roster)
    script = ROOT / 'scripts' / 'compare_quality.py'

    def run(label, expected_message, valid=False):
        destination = run_path / f'{label}.json'
        result = subprocess.run([sys.executable, str(script), '--protocol', str(protocol_path),
                                 '--protocol-sha256', lock_sha, '--roster', str(roster_path),
                                 '--output', str(destination)], check=False, capture_output=True, text=True)
        (run_path / f'{label}.log').write_text(result.stdout + result.stderr)
        assert result.returncode == (0 if valid else 1), (label, result)
        if valid:
            report = read(destination)
            assert report['decision'] == 'inconclusive'
            assert report['protocol_sha256'] == lock_sha and report['roster_sha256'] == original_roster_sha
            assert len(report['artifacts']) == 12
            assert len({a['result_sha256'] for a in report['artifacts']}) == 12
            assert len(report['comparisons']) == 4
            for row in report['comparisons']:
                assert row['decision'] == 'inconclusive'
                assert row['cuda_cost_ratio'] is None and row['improvement']['ci95'] == [0.0, 0.0]
        else:
            assert expected_message in result.stderr and not destination.exists(), (label, result)
        print(f'CLI {label}: exit {result.returncode}, {expected_message}')

    run('decision', 'inconclusive CPU result', valid=True)
    original_protocol = protocol_path.read_bytes()
    protocol_path.write_bytes(original_protocol + b' ')
    run('rejected-lock', 'Protocol checksum')
    protocol_path.write_bytes(original_protocol)
    for label, rows, error in [('missing', roster[:-1], 'Missing run roster'), ('duplicate', roster + roster[:1], 'Duplicate')]:
        write(roster_path, rows)
        run(f'rejected-{label}', error)
    damage = run_path / 'damaged'
    damage.mkdir(exist_ok=True)
    original_run = (run_path / roster[0]['directory']).resolve()
    saved = {filename: (original_run / filename).read_bytes() for filename in ('manifest.json', 'result.json', 'receipt.json')}
    for filename, content in saved.items():
        (damage / filename).write_bytes(content)
    damaged_roster = [dict(roster[0], directory='damaged')] + roster[1:]
    write(roster_path, damaged_roster)
    for filename, label in (('manifest.json', 'manifest'), ('result.json', 'result')):
        (damage / filename).write_bytes(saved[filename] + b' ')
        run(f'rejected-{label}-bytes', f'{label} hash')
        (damage / filename).write_bytes(saved[filename])
    (damage / 'receipt.json').unlink()
    run('rejected-no-receipt', 'receipt.json')
    (damage / 'receipt.json').write_bytes(saved['receipt.json'])
    for label in ('partial', 'required-nonfinite'):
        result = json.loads(saved['result.json'])
        if label == 'partial':
            result['status'] = 'partial'
            rendered = json.dumps(result)
            error = 'complete frozen quality result'
        else:
            result['quality']['populations'][0]['samples'][0]['per_matrix'][protocol['primary']['groups'][0]][
                protocol['primary']['metric']] = 'replace_with_infinity'
            rendered = json.dumps(result).replace('"replace_with_infinity"', '1e999')
            error = 'expected a finite number'
        (damage / 'result.json').write_text(rendered)
        receipt = json.loads(saved['receipt.json'])
        receipt['result_sha256'] = sha256(rendered.encode()).hexdigest()
        write(damage / 'receipt.json', receipt)
        run(f'rejected-{label}', error)
    write(roster_path, roster)


def synthetic_native_inputs(cpu_protocol, cpu_runs):
    protocol = deepcopy(cpu_protocol)
    protocol['common'].update(mode='l40s')
    protocol['common']['runtime'].update(device='cuda:0', gpu='NVIDIA L40S')
    protocol['common']['execution']['precision'] = 'bf16'
    protocol['seeds'] = [10, 20, 30, 40, 50]
    protocol['primary']['groups'] = protocol['primary']['groups'][:2]
    protocol['cases'] = {'stock': {'kind': 'stock'}, 'control-copy': {'kind': 'fixed'},
                         'treatment-copy': {'kind': 'adaptive'}}
    history_batch = dict(first_row=24, row_count=8, tensor_sha256='1' * 64)
    protocol['reserved_batches']['controller_history'] = [dict(first_row=24, row_count=8)]
    for point in protocol['checkpoints'].values():
        receipt = dict(identity=dict(batches=[history_batch], seeds=[101]), state_sha256='2' * 64)
        point['histories'] = {'treatment-copy': {batch: receipt for batch in point['batches']}}
    runs = []
    for run in deepcopy(cpu_runs):
        manifest, result = run.manifest, run.result
        manifest.update(mode='l40s')
        manifest['runtime'].update(device='cuda:0', gpu='NVIDIA L40S')
        manifest['execution'].update(precision='bf16', treatment=protocol['cases'][run.case])
        manifest['options']['seeds'] = protocol['seeds']
        population, = result['quality']['populations']
        sample = population['samples'][0]
        population['samples'] = []
        if run.case == 'treatment-copy':
            result['quality']['history'] = deepcopy(protocol['checkpoints'][run.checkpoint]['histories'][run.case][run.batch])
        for index, seed in enumerate(protocol['seeds'], start=1):
            sample = deepcopy(sample)
            values = {
                'stock': (31, 41),
                'control-copy': (30, 40),
                'treatment-copy': (30 - 2 * index - (2 if run.batch == '0' else 0), 41),
            }
            for name, value in zip(protocol['primary']['groups'], values[run.case]):
                metric = sample['per_matrix'][name]
                metric['relative_squared_error'] = value
                metric['ref_norm'] = 1 if name == protocol['primary']['groups'][0] else 10
            ms = 1 if run.batch == '0' else 9
            if run.case == 'treatment-copy':
                ms = 2 if run.batch == '0' else 10 * (1.01 + 0.01 * index) - 2
                sample['history_state_sha256'] = '2' * 64
            sample.update(seed=seed, host_ms=ms, cuda_event_ms=ms)
            population['samples'].append(sample)
        runs.append(run)
    return protocol, runs


def check_native_gate(cpu_protocol, cpu_runs):
    protocol, runs = synthetic_native_inputs(cpu_protocol, cpu_runs)
    report = compare_quality(protocol, list(reversed(runs)))
    assert report['decision'] == 'inconclusive'
    exact_quality_radius = 2.7764451051977987 * sqrt(2.5 / 5)
    exact_cost_radius = exact_quality_radius / 100
    row = next(row for row in report['comparisons'] if row['checkpoint'] == 'init' and row['control'] == 'control-copy')
    assert [seed['improvement'] for seed in row['paired_by_seed']] == [1, 2, 3, 4, 5]
    assert row['improvement']['sample_sd'] == sqrt(2.5)
    for actual, expected in zip(row['improvement']['ci95'], [3 - exact_quality_radius, 3 + exact_quality_radius]):
        assert isclose(actual, expected, abs_tol=0.0004)
    for actual, expected in zip(row['cuda_cost_ratio']['ci95'], [1.04 - exact_cost_radius, 1.04 + exact_cost_radius]):
        assert isclose(actual, expected, abs_tol=0.000004)
    assert row['cuda_cost_ratio']['ci95'][0] < 1.05 < row['cuda_cost_ratio']['ci95'][1]
    assert isclose(row['cuda_cost_ratio']['mean'], 1.04)
    assert isclose(row['paired_by_seed'][0]['cuda_cost_ratio'], 1.02)
    assert isclose(row['paired_by_seed'][0]['host_cost_ratio'], 1.02)
    first_seed = row['paired_by_seed'][0]['batches']['0']
    assert first_seed['improvement'] == 1.5
    assert first_seed['cuda_cost_ratio'] == 2
    assert (4 - 100) / 101 < 0 < first_seed['improvement']
    print('synthetic native: equal matrix/batch weights, five-seed CI and per-seed ratio of summed times verified')
    for case in runs:
        if case.case == 'treatment-copy' and case.batch == '16':
            for sample in case.result['quality']['populations'][0]['samples']:
                sample['cuda_event_ms'] = 8.5
    assert compare_quality(protocol, runs)['decision'] == 'pass'
    for case in runs:
        if case.case == 'treatment-copy' and case.checkpoint == 'trained' and case.batch == '16':
            for sample in case.result['quality']['populations'][0]['samples']:
                sample['cuda_event_ms'] = 9
    assert compare_quality(protocol, runs)['decision'] == 'fail'
    print('synthetic native: inclusive 1.05 upper bound passes; trained bound above cutoff fails')
    run = next(run for run in runs if run.case == 'treatment-copy')
    population, = run.result['quality']['populations']
    sample = population['samples'][-1]
    sample['history_state_sha256'] = 'f' * 64
    expect_error(lambda: compare_quality(protocol, runs), 'history state')
    sample['history_state_sha256'] = '2' * 64
    overlap = deepcopy(protocol)
    overlap['reserved_batches']['calibration'][0]['first_row'] = 20
    expect_error(lambda: compare_quality(overlap, runs), 'overlap')
    for key, update, expected in [
        ('source', {'commit': 'b' * 40}, 'common identity'),
        ('data', {'input_target_sha256': 'b' * 64}, 'batch identity'),
        ('options', {'warmup': 4}, 'checkpoint identity'),
        ('execution', {'fast': True}, 'common identity'),
        ('model_state', {'sha256': 'b' * 64}, 'checkpoint identity'),
    ]:
        original = deepcopy(run.manifest[key])
        run.manifest[key].update(update)
        expect_error(lambda: compare_quality(protocol, runs), expected)
        run.manifest[key] = original
    seeds = deepcopy(population['samples'])
    sample['seed'] = population['samples'][0]['seed']
    expect_error(lambda: compare_quality(protocol, runs), 'seeds differ')
    population['samples'] = seeds
    sample = population['samples'][-1]
    sample['cuda_event_ms'] = None
    expect_error(lambda: compare_quality(protocol, runs), 'defined value')
    print('synthetic native: source, data, recipe options, checkpoint, runtime setting, duplicate seed, null timing, history rejected')


def check_time_cap():
    rows = [dict(step=i, cumulative_gpu_seconds=seconds, val_loss=loss) for i, seconds, loss in
            [(4, 41, 1.1), (3, 40, 1.3), (1, 8, 3.0), (2, 23, 1.3)]]
    assert select_validation_checkpoint(rows, 40) == rows[-1]
    assert select_validation_checkpoint(rows, 41) == rows[0]
    assert select_validation_checkpoint(rows, 7) is None
    expect_error(lambda: select_validation_checkpoint(rows + rows[:1], 42), 'Duplicate validation step')
    backwards = rows + [dict(step=5, cumulative_gpu_seconds=40, val_loss=1.0)]
    expect_error(lambda: select_validation_checkpoint(backwards, 42), 'nondecreasing')
    print('validation cap: exact inclusion, earliest tied loss, over-cap exclusion, no interpolation, chronology checked')


def check_base():
    base = ARTIFACTS / 'base-stock-init-0'
    here = ARTIFACTS / 'stock-init-0'
    old_manifest, new_manifest = [read(path / 'manifest.json') for path in (base, here)]
    assert old_manifest['data']['tensor_sha256'] == new_manifest['data']['tensor_sha256']
    assert old_manifest['model_state']['sha256'] == new_manifest['model_state']['sha256']
    assert old_manifest['recipes'] == new_manifest['recipes']
    old, new = [read(path / 'result.json') for path in (base, here)]
    old_pop, new_pop = [r['quality']['populations'][0] for r in (old, new)]
    for a, b in zip(old_pop['samples'], new_pop['samples'], strict=True):
        assert a['seed'] == b['seed'] and a['clean_loss'] == b['clean_loss']
        for name, metrics in a['per_matrix'].items():
            for key in ('cosine', 'ref_norm', 'est_norm', 'rel_norm'):
                assert isclose(metrics[key], b['per_matrix'][name][key], rel_tol=1e-12)
    assert old_pop['matrix_statistics'] == new_pop['matrix_statistics']
    print('base stock parity: same batch/model hashes, recipe, seeds, clean loss, matrix metrics and bias/variance')


if __name__ == '__main__':
    cpu_protocol, roster, runs = cpu_inputs()
    check_base()
    check_native_gate(cpu_protocol, runs)
    check_time_cap()
    check_cpu_cli(cpu_protocol, roster)
