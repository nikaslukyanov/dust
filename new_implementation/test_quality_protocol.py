from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

import quality_protocol as qp


def digest(key):
    return key * 64


def matrix_errors(squared_error=2, ref_norm=2, coordinates=2):
    relative = squared_error / ref_norm**2 if ref_norm else None
    return dict(squared_error=squared_error, ref_norm=ref_norm, coordinates=coordinates,
                mse=squared_error / coordinates, relative_squared_error=relative,
                relative_error=math.sqrt(relative) if relative is not None else None)


def fixture(*, mode='l40s'):
    native = mode == 'l40s'
    seeds = [11, 13, 17]
    cases = dict(stock=dict(kind='stock'), fixed=dict(kind='fixed', scale=0.4),
                 adaptive=dict(kind='adaptive', ema=0.5))
    batches = dict(a=dict(first_row=16, row_count=8, tensor_sha256=digest('a'), input_target_sha256=digest('6'), shape=[8, 65], dtype='torch.int64'),
                   b=dict(first_row=24, row_count=8, tensor_sha256=digest('b'), input_target_sha256=digest('7'), shape=[8, 65], dtype='torch.int64'))
    workload = dict(population=256, recipe=dict(nrep=2), analytic_cost=dict(population_K=256, total_draws=1616,
                                                                            direct_forwards=256))
    work = dict(total_draws=1616, loss_forward_calls=145, full_loss_forward_calls=18,
                extra_treatment_forward_calls=0)
    common = dict(
        mode=mode, source=dict(commit='c' * 40, files={'dust.py': digest('c')}),
        runtime=dict(device='cuda:0', gpu='NVIDIA L40S') if native else dict(device='cpu'),
        config=dict(batch_size=8, sequence_len=64),
        execution=dict(fast=False, precision='bf16' if native else 'fp32', reference=dict(precision='fp32')),
        data=dict(source='train_1M.pt', files={'train_1M.pt': digest('d')}),
    )
    protocol = dict(
        schema_version=1, common=common, cases=cases, treatment='adaptive', controls=['stock', 'fixed'], seeds=seeds,
        primary=dict(scope='per_group', metric='relative_squared_error', groups=['hidden', 'q'],
                     minimum_improvement=0.0),
        ci='student-t-95', max_cuda_cost_ratio=1.1,
        training=dict(gpu_time_cap_seconds=300, validation_margin=0.05),
        reserved_batches=dict(calibration=[dict(first_row=0, row_count=8)],
                              controller_history=[dict(first_row=8, row_count=8)]),
        checkpoints={},
    )
    runs = []
    for checkpoint, checkpoint_sha, model_sha in [('init', None, digest('e')), ('trained', digest('f'), digest('1'))]:
        identity = dict(model_seed=42, model_sha256=model_sha, checkpoint_sha256=checkpoint_sha,
                        options=dict(populations=[256], warmup=0), recipe=workload)
        protocol['checkpoints'][checkpoint] = dict(identity=identity, batches=batches, histories={})
        for batch, batch_identity in batches.items():
            for case, treatment in cases.items():
                manifest = dict(
                    **deepcopy(common), command='quality', schema_version=2, seed=42, recipes=[workload],
                    options=dict(populations=[256], warmup=0, batch_offset=batch_identity['first_row'], seeds=seeds),
                    model_state=dict(model_seed=42, sha256=model_sha,
                                     checkpoint=dict(sha256=checkpoint_sha) if checkpoint_sha else None),
                )
                manifest['source']['launch_sha256'] = digest('2')
                manifest['runtime']['cuda_visible_devices'] = '3'
                manifest['execution']['treatment'] = treatment
                manifest['data'].update(batch_identity)
                samples = []
                for index, seed in enumerate(seeds):
                    value = {'stock': 1.0, 'fixed': 0.9, 'adaptive': 0.9}[case]
                    improvement = (0.2 + 0.1 * index + (0.1 if batch == 'a' else -0.1)) if case == 'adaptive' else 0
                    samples.append(dict(
                        seed=seed, host_ms=5, cuda_event_ms=5 if native else None,
                        per_matrix={'lm_head.weight': matrix_errors()},
                        per_group={
                            'hidden': dict(relative_squared_error=value - 1.25 * improvement),
                            'q': dict(relative_squared_error=value - 0.75 * improvement),
                        },
                    ))
                result = dict(schema_version=2, command='quality', status='complete',
                              model_state_sha256_after=model_sha, source_after=deepcopy(manifest['source']),
                              batch_after=deepcopy(batch_identity),
                              quality=dict(populations=[dict(**workload, status='complete', samples=samples,
                                                             estimator_work=work)]))
                runs.append(qp.QualityRun(case, checkpoint, batch, manifest, result))
    return deepcopy(protocol), [deepcopy(run) for run in runs]


def test_pairing_uses_seed_means_with_equal_batch_and_group_weights():
    protocol, runs = fixture()
    report = qp.compare_quality(protocol, list(reversed(runs)))
    assert report['decision'] == 'pass'
    assert len(report['comparisons']) == 4
    row = next(row for row in report['comparisons'] if row['checkpoint'] == 'init' and row['control'] == 'fixed')
    assert [seed['improvement'] for seed in row['paired_by_seed']] == pytest.approx([0.2, 0.3, 0.4])
    assert row['improvement']['n'] == 3
    assert row['improvement']['sample_sd'] == pytest.approx(0.1)
    assert row['improvement']['ci95'] == pytest.approx([0.05156, 0.54844], abs=1e-5)
    assert row['cuda_cost_ratio']['ci95'] == pytest.approx([1, 1])


@pytest.mark.parametrize(('field', 'value'), [
    ('squared_error', 4), ('ref_norm', 4), ('relative_squared_error', 1),
    ('relative_error', 1), ('mse', 2), ('coordinates', 4),
    ('squared_error', True), ('ref_norm', '2'), ('mse', math.inf),
    ('relative_squared_error', math.nan), ('relative_error', False),
    ('coordinates', True), ('coordinates', 2.0), ('coordinates', 0),
    ('squared_error', -1), ('ref_norm', -1), ('relative_squared_error', None),
])
def test_rejects_inconsistent_raw_matrix_errors(field, value):
    protocol, runs = fixture()
    row = runs[0].result['quality']['populations'][0]['samples'][0]['per_matrix']['lm_head.weight']
    row[field] = value
    with pytest.raises(ValueError):
        qp.compare_quality(protocol, runs)


@pytest.mark.parametrize('field', ['squared_error', 'ref_norm', 'mse', 'coordinates',
                                  'relative_squared_error', 'relative_error'])
def test_rejects_missing_raw_matrix_error_fields(field):
    protocol, runs = fixture()
    del runs[0].result['quality']['populations'][0]['samples'][0]['per_matrix']['lm_head.weight'][field]
    with pytest.raises(ValueError):
        qp.compare_quality(protocol, runs)


@pytest.mark.parametrize('squared_error', [0, 2, 2e-200])
@pytest.mark.parametrize('ref_norm', [0, 2, 2e-100])
def test_raw_matrix_error_validation_preserves_zero_and_scaled_values(squared_error, ref_norm):
    protocol, runs = fixture()
    rows = runs[0].result['quality']['populations'][0]['samples'][0]['per_matrix']
    rows['lm_head.weight'] = matrix_errors(squared_error, ref_norm)
    assert qp.compare_quality(protocol, runs)['decision'] == 'pass'


@pytest.mark.parametrize('field', ['relative_squared_error', 'relative_error'])
def test_zero_reference_requires_null_relative_errors(field):
    protocol, runs = fixture()
    row = matrix_errors(ref_norm=0)
    runs[0].result['quality']['populations'][0]['samples'][0]['per_matrix']['lm_head.weight'] = row
    row[field] = 0
    with pytest.raises(ValueError):
        qp.compare_quality(protocol, runs)


def test_raw_matrix_error_validation_accepts_roundoff_but_rejects_tiny_inconsistency():
    protocol, runs = fixture()
    row = matrix_errors(squared_error=2e-200)
    runs[0].result['quality']['populations'][0]['samples'][0]['per_matrix']['lm_head.weight'] = row
    row['relative_squared_error'] *= 1 + 2e-15
    row['mse'] *= 1 + 2e-15
    assert qp.compare_quality(protocol, runs)['decision'] == 'pass'
    row['relative_squared_error'] *= 2
    with pytest.raises(ValueError):
        qp.compare_quality(protocol, runs)


def ironman_fixture():
    protocol, runs = fixture()
    gpu = 'NVIDIA GeForce RTX 3090'
    for identity in (protocol['common'], *(run.manifest for run in runs)):
        identity.update(mode='cuda', expected_gpu=gpu)
        identity['runtime'].update(gpu=gpu, gpus=1, bf16_supported=True, torch='2.10.0+cu128', cuda='12.8')
    return protocol, runs


def test_cuda_protocol_uses_the_native_cost_gate():
    protocol, runs = ironman_fixture()
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'pass'
    assert all(row['cuda_cost_ratio']['ci95'] == [1, 1] for row in report['comparisons'])
    for run in runs:
        if run.case == 'adaptive' and run.checkpoint == 'trained':
            for sample in run.result['quality']['populations'][0]['samples']:
                sample['cuda_event_ms'] = 6
    assert qp.compare_quality(protocol, runs)['decision'] == 'fail'
    runs[0].result['quality']['populations'][0]['samples'][0]['cuda_event_ms'] = None
    with pytest.raises(ValueError, match='cuda_event_ms'):
        qp.compare_quality(protocol, runs)


@pytest.mark.parametrize(('field', 'value'), [
    ('expected_gpu', None), ('expected_gpu', 'unrecognized GPU'), ('expected_gpu', 'NVIDIA L40S'),
    ('mode', 'l40s'), ('mode', 'cpu-toy'), ('gpu', 'NVIDIA L40S'), ('gpus', 2),
    ('bf16_supported', False), ('cuda', '12.6'), ('torch', '2.9.0+cu128'),
])
def test_cuda_protocol_rejects_unbound_identity_or_runtime(field, value):
    protocol, _ = ironman_fixture()
    common = protocol['common']
    identity = common if field in ('mode', 'expected_gpu') else common['runtime']
    if value is None:
        identity.pop(field)
    else:
        identity[field] = value
    with pytest.raises(ValueError, match='GPU|CUDA|PyTorch'):
        qp.validate_protocol(protocol)


def test_explicit_l40s_requires_recorded_cuda_capabilities():
    protocol, _ = fixture()
    qp.validate_protocol(protocol)
    common = protocol['common']
    common['expected_gpu'] = 'NVIDIA L40S'
    with pytest.raises(ValueError, match='exactly one'):
        qp.validate_protocol(protocol)
    common['runtime'].update(gpus=1, bf16_supported=True, torch='2.10.0+cu128', cuda='12.8')
    qp.validate_protocol(protocol)


@pytest.mark.parametrize(('key', 'value', 'error'), [
    ('gpus', True, 'exactly one'),
    ('gpus', 1.0, 'exactly one'),
    ('bf16_supported', 1, 'bfloat16'),
])
def test_case_cuda_runtime_rejects_numeric_aliases(key, value, error):
    protocol, runs = ironman_fixture()
    runs[0].manifest['runtime'][key] = value
    with pytest.raises(ValueError, match=error):
        qp.compare_quality(protocol, runs)


@pytest.mark.parametrize('damage, message', [
    ('missing', 'roster'),
    ('duplicate', 'Duplicate'),
    ('missing_seed', 'seeds'),
    ('duplicate_seed', 'seeds'),
    ('nonfinite', 'finite'),
    ('undefined', 'defined'),
    ('batch', 'batch identity'),
    ('source', 'common identity'),
    ('runtime', 'common identity'),
    ('case', 'treatment'),
    ('recipe', 'checkpoint identity'),
    ('checkpoint', 'checkpoint identity'),
    ('work', 'work'),
    ('partial', 'complete'),
    ('source_after', 'source.*changed'),
    ('batch_after', 'batch.*changed'),
])
def test_rejects_invalid_pairs(damage, message):
    protocol, runs = fixture()
    run = runs[0]
    population = run.result['quality']['populations'][0]
    if damage == 'missing':
        runs.pop()
    elif damage == 'duplicate':
        runs.append(run)
    elif damage == 'missing_seed':
        population['samples'].pop()
    elif damage == 'duplicate_seed':
        population['samples'][1]['seed'] = population['samples'][0]['seed']
    elif damage in ('nonfinite', 'undefined'):
        population['samples'][0]['per_group']['q']['relative_squared_error'] = math.nan if damage == 'nonfinite' else None
    elif damage == 'batch':
        run.manifest['data']['tensor_sha256'] = digest('3')
    elif damage == 'source':
        run.manifest['source']['files']['dust.py'] = digest('3')
    elif damage == 'runtime':
        run.manifest['runtime']['gpu'] = 'other device'
    elif damage == 'case':
        run.manifest['execution']['treatment'] = dict(kind='other')
    elif damage == 'recipe':
        run.manifest['recipes'][0]['recipe']['nrep'] = 4
    elif damage == 'checkpoint':
        run.manifest['model_state']['sha256'] = digest('3')
    elif damage == 'work':
        population['estimator_work']['total_draws'] -= 1
    elif damage == 'partial':
        run.result['status'] = 'partial'
    elif damage == 'source_after':
        run.result['source_after']['files']['dust.py'] = digest('3')
    elif damage == 'batch_after':
        run.result['batch_after']['input_target_sha256'] = digest('3')
    with pytest.raises(ValueError, match=message):
        qp.compare_quality(protocol, runs)


def test_does_not_pool_checkpoints_or_advance_on_cost_or_missing_cuda():
    protocol, runs = fixture(mode='cpu-toy')
    assert qp.compare_quality(protocol, runs)['decision'] == 'inconclusive'
    protocol, runs = fixture()
    for run in runs:
        if run.case == 'adaptive' and run.checkpoint == 'trained':
            for sample in run.result['quality']['populations'][0]['samples']:
                sample['cuda_event_ms'] = 6
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'fail'
    assert {row['checkpoint'] for row in report['comparisons'] if row['decision'] == 'fail'} == {'trained'}


def test_does_not_advance_with_only_two_seeds():
    protocol, runs = fixture()
    protocol['seeds'] = protocol['seeds'][:2]
    for run in runs:
        run.manifest['options']['seeds'] = protocol['seeds']
        run.result['quality']['populations'][0]['samples'].pop()
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'inconclusive'
    assert all(row['decision'] == 'inconclusive' for row in report['comparisons'])


def test_overlap_with_history_is_invalid():
    protocol, runs = fixture()
    protocol['reserved_batches']['controller_history'][0]['first_row'] = 15
    with pytest.raises(ValueError, match='overlap'):
        qp.compare_quality(protocol, runs)


def test_history_identity_and_restored_state_are_checked_for_every_seed():
    protocol, runs = fixture()
    run = next(run for run in runs if (run.case, run.checkpoint, run.batch) == ('adaptive', 'init', 'a'))
    identity = dict(batches=[dict(first_row=8, row_count=8, tensor_sha256=digest('4'))], seeds=[19])
    locked_history = dict(identity=identity, state_sha256=digest('5'))
    protocol['checkpoints']['init']['histories']['adaptive'] = {'a': locked_history}
    run.result['quality']['history'] = deepcopy(locked_history)
    population, = run.result['quality']['populations']
    for sample in population['samples']:
        sample['history_state_sha256'] = digest('5')
    assert qp.compare_quality(protocol, runs)['decision'] == 'pass'
    population['samples'][-1]['history_state_sha256'] = digest('6')
    with pytest.raises(ValueError, match='history state'):
        qp.compare_quality(protocol, runs)
    for sample in population['samples']:
        sample['history_state_sha256'] = digest('6')
    run.result['quality']['history']['state_sha256'] = digest('6')
    with pytest.raises(ValueError, match='history state'):
        qp.compare_quality(protocol, runs)


def test_cost_cap_uses_only_evaluated_checkpoints_and_breaks_ties_by_step():
    rows = [
        dict(step=3, val_loss=1, cumulative_gpu_seconds=10),
        dict(step=2, val_loss=2, cumulative_gpu_seconds=7),
        dict(step=0, val_loss=3, cumulative_gpu_seconds=0),
        dict(step=1, val_loss=2, cumulative_gpu_seconds=5),
    ]
    assert qp.select_validation_checkpoint(rows, 7) == rows[-1]
    assert qp.select_validation_checkpoint(rows, 10) == rows[0]
    assert qp.select_validation_checkpoint(rows[:-2], 6) is None
    with pytest.raises(ValueError, match='Duplicate'):
        qp.select_validation_checkpoint([rows[0], rows[0]], 10)
    with pytest.raises(ValueError, match='finite'):
        qp.select_validation_checkpoint([dict(step=1, val_loss=math.inf, cumulative_gpu_seconds=5)], 10)


@pytest.mark.parametrize('mode', ['cpu-toy', 'cuda', 'cuda-missing-source'])
def test_comparison_cli_binds_fresh_artifacts_to_the_locked_protocol(tmp_path, mode):
    def write(path, value):
        path.write_text(json.dumps(value) + '\n')
        return hashlib.sha256(path.read_bytes()).hexdigest()

    protocol, runs = fixture(mode=mode) if mode == 'cpu-toy' else ironman_fixture()
    root = Path(__file__).resolve().parents[1]
    sources = ['new_implementation/quality_protocol.py', 'scripts/compare_quality.py']
    if mode == 'cuda':
        sources.append('new_implementation/native_gpu.py')
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources}
    protocol['common']['source']['files'].update(files)
    for run in runs:
        run.manifest['source']['files'].update(files)
        run.result['source_after']['files'].update(files)
    lock_path, roster_path, output = (tmp_path / name for name in ('protocol.json', 'roster.json', 'report.json'))
    lock_sha = write(lock_path, protocol)
    roster = []
    for run in runs:
        directory = tmp_path / f'{run.case}-{run.checkpoint}-{run.batch}'
        directory.mkdir()
        manifest_sha = write(directory / 'manifest.json', run.manifest)
        result_sha = write(directory / 'result.json', dict(run.result, manifest_sha256=manifest_sha))
        write(directory / 'receipt.json', dict(schema_version=1, manifest_sha256=manifest_sha,
                                               result_sha256=result_sha))
        roster.append(dict(case=run.case, checkpoint=run.checkpoint, batch=run.batch, directory=directory.name))
    write(roster_path, roster)
    script = root / 'scripts' / 'compare_quality.py'

    def cli(destination):
        return subprocess.run([
            sys.executable, str(script), '--protocol', str(lock_path), '--protocol-sha256', lock_sha,
            '--roster', str(roster_path), '--output', str(destination),
        ], capture_output=True, text=True, check=False)

    run = cli(output)
    if mode == 'cuda-missing-source':
        assert run.returncode == 1 and 'new_implementation/native_gpu.py' in run.stderr
        assert not output.exists()
        return
    assert run.returncode == 0, run.stderr
    report = json.loads(output.read_text())
    assert report['decision'] == ('pass' if mode == 'cuda' else 'inconclusive')
    assert report['protocol_sha256'] == lock_sha
    assert len(report['artifacts']) == 12

    rejected = tmp_path / 'rejected.json'
    manifest = tmp_path / roster[0]['directory'] / 'manifest.json'
    original = manifest.read_bytes()
    manifest.write_bytes(original + b' ')
    run = cli(rejected)
    assert run.returncode == 1 and 'manifest hash' in run.stderr
    assert not rejected.exists()

    manifest.write_bytes(original)
    result = manifest.with_name('result.json')
    original = result.read_bytes()
    result.write_bytes(original + b' ')
    run = cli(rejected)
    assert run.returncode == 1 and 'result hash' in run.stderr
    assert not rejected.exists()
    result.write_bytes(original)
    lock_path.write_bytes(lock_path.read_bytes() + b' ')
    run = cli(rejected)
    assert run.returncode == 1 and 'Protocol checksum' in run.stderr
    assert not rejected.exists()


def test_cost_confidence_interval_must_fit_inside_tolerance():
    protocol, runs = fixture()
    for run in runs:
        if run.case == 'adaptive' and run.checkpoint == 'trained':
            for index, sample in enumerate(run.result['quality']['populations'][0]['samples']):
                sample['cuda_event_ms'] = 5 + 0.25 * index
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'inconclusive'
    trained = [row for row in report['comparisons'] if row['checkpoint'] == 'trained']
    assert all(row['decision'] == 'inconclusive' for row in trained)
    assert all(row['cuda_cost_ratio']['mean'] == pytest.approx(1.05) for row in trained)


def test_equal_matrix_weights_can_reverse_the_pooled_group_comparison():
    protocol, runs = fixture()
    first = 'transformer.h.0.mlp.c_fc.weight'
    second = 'transformer.h.1.mlp.c_fc.weight'
    protocol['primary'].update(scope='per_matrix', groups=[first, second])
    reference_squared = {first: 1, second: 100}
    for run in runs:
        squared_error = {first: 0, second: 100} if run.case == 'adaptive' else {first: 4, second: 0}
        for sample in run.result['quality']['populations'][0]['samples']:
            sample['per_matrix'] = {
                name: matrix_errors(error, math.sqrt(reference_squared[name]))
                for name, error in squared_error.items()
            }
            sample['per_group']['hidden']['relative_squared_error'] = (
                sum(squared_error.values()) / sum(reference_squared.values())
            )
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'pass'
    assert all(row['improvement']['mean'] == 1.5 for row in report['comparisons'])
    protocol['primary'].update(scope='per_group', groups=['hidden'])
    assert qp.compare_quality(protocol, runs)['decision'] == 'fail'


def test_seed_cost_ratios_weight_unequal_batch_durations_by_time():
    protocol, runs = fixture()
    protocol['max_cuda_cost_ratio'] = 1.3
    for run in runs:
        duration = 8 if run.batch == 'b' else 4 if run.case == 'adaptive' else 2
        for sample in run.result['quality']['populations'][0]['samples']:
            sample.update(host_ms=duration, cuda_event_ms=duration)
    report = qp.compare_quality(protocol, runs)
    assert report['decision'] == 'pass'
    for comparison in report['comparisons']:
        assert comparison['cuda_cost_ratio']['mean'] == pytest.approx(1.2)
        for seed in comparison['paired_by_seed']:
            assert seed['host_cost_ratio'] == pytest.approx(1.2)
            assert seed['cuda_cost_ratio'] == pytest.approx(1.2)
            assert seed['batches']['a']['cuda_cost_ratio'] == 2
            assert seed['batches']['b']['cuda_cost_ratio'] == 1
