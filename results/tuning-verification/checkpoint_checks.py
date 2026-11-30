from hashlib import sha256
import json
from math import nextafter
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch


def inventory(directory):
    return {
        path.relative_to(directory): (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in directory.rglob('*') if path.is_file()
    }


@pytest.fixture(scope='module')
def campaign():
    batch = Path(os.environ['TUNING_AUDIT_BATCH'])
    sys.path.insert(0, str(batch / 'source/scripts'))
    import ab_experiment as ab

    manifest = ab.validated_manifest(batch)
    rows, _ = ab.load_data(manifest, None)
    return ab, batch, manifest, rows


@pytest.fixture
def case(campaign, tmp_path):
    ab, batch, manifest, rows = campaign
    seed = manifest['seeds'][0]
    name = 'variance-update-i4-lr0.175-m0.90' if batch.name == 'b-optimizer' else 'hadamard-lr0.125'
    config = next(case for case in manifest['cases'] if case['name'] == name)
    directory = batch / f'seed-{seed}'
    metadata = ab.case_metadata(manifest, config, seed, ab.read_json(directory / 'runtime.json'))
    folder = tmp_path / name
    shutil.copytree(directory / name, folder)
    return ab, folder, metadata, (rows[0][ab.seed_order(seed, len(rows[0]))], rows[1])


def audit_case(case, *, native=False):
    import audit

    assert Path(audit.__file__).resolve() == Path(__file__).resolve().with_name('audit.py')
    ab, folder, metadata, rows = case
    model = audit.reference_model(ab, metadata['settings'], metadata['seed'], native=native)
    return audit.audit_case(ab, folder, metadata, rows, model, native=native)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def change_tensor(tensors):
    tensor = tensors['transformer.wte.weight']
    tensor[0, 0] += 1


def rewrite_state(ab, folder, state, *, reseal=True):
    torch.save(state, folder / 'state.pt')
    if reseal:
        ab.write_json(folder / 'complete.json', ab.result_hashes(folder))


def rewrite_timing_case(ab, folder, state, result, records):
    state['extra']['history'][1:] = result['history'][1:] = records[1:]
    (folder / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    rewrite_state(ab, folder, state, reseal=False)
    ab.write_json(folder / 'result.json', result)
    ab.write_json(folder / 'complete.json', ab.result_hashes(folder))


def test_full_case(case):
    ab, folder, metadata, (training, validation) = case
    before = inventory(folder)
    summary, receipt = audit_case(case)
    saved = ab.read_json(folder / 'result.json')
    log = load(folder / 'state.pt')['extra']['log']
    assert saved['timing']['totals']['checkpoint_seconds'] > log['totals']['checkpoint_seconds']
    assert receipt['updates'] == 5
    assert receipt['best_step'] == saved['best_step']
    assert receipt['best_val'] == saved['best_val']
    assert receipt['rng']['perturbation_cpu']['seed'] == metadata['seed'] + 3
    assert receipt['rng']['torch_cpu']['seed'] == metadata['seed']
    assert summary['completion_sha256'] == before[Path('complete.json')][0]
    with pytest.raises(ValueError, match='checkpoint configuration or data differs'):
        audit_case((ab, folder, metadata, (training.flip(0), validation)))
    assert inventory(folder) == before


@pytest.mark.parametrize(('problem', 'message'), [
    ('optimizer', 'invalid checkpoint optimizer momentum state'),
    ('tensor', 'checkpoint model tensors contain non-finite values'),
    ('best', 'best.pt and saved best state differs'),
    ('next-recipe', 'invalid settings for the next step'),
    ('receipt', 'completed artifacts differ from their checksums'),
    ('extra-file', 'unexpected case artifacts'),
    ('test-field', 'unexpected test field'),
])
def test_case_corruption(case, problem, message):
    ab, folder, _, _ = case
    state = load(folder / 'state.pt')
    if problem == 'optimizer':
        state['optimizer']['state'].pop(next(iter(state['optimizer']['state'])))
    elif problem == 'tensor':
        state['model']['transformer.wte.weight'][0, 0] = float('nan')
    elif problem == 'best':
        change_tensor(state['extra']['best_state'])
    elif problem == 'next-recipe':
        state['settings']['lr'] *= 2
    elif problem == 'receipt':
        change_tensor(state['model'])
    elif problem == 'extra-file':
        (folder / 'state.pt.tmp').touch()
    else:
        state['extra']['test_loss'] = 2.0
    rewrite_state(ab, folder, state, reseal=problem != 'receipt')
    before = inventory(folder)
    with pytest.raises(ValueError, match=message):
        audit_case(case)
    assert inventory(folder) == before


@pytest.mark.parametrize('problem', [
    'checkpoint-total', 'elapsed-before-row', 'elapsed-before-checkpoint',
    'host-quantile', 'checkpoint-time-regression', 'checkpoint-time-exceeds-elapsed',
    'timed-scopes-exceed-elapsed',
])
def test_resealed_timing_corruption(case, problem):
    ab, folder, metadata, _ = case
    result = ab.read_json(folder / 'result.json')
    timing = result['timing']
    state = load(folder / 'state.pt')
    log = state['extra']['log']
    if problem == 'checkpoint-total':
        key = 'allocation_seconds' if metadata['case']['allocation'] is not None else 'eval_seconds'
        assert log['totals'][key] > 0
        log['totals'][key] /= 2
        rewrite_state(ab, folder, state, reseal=False)
    elif problem == 'timed-scopes-exceed-elapsed':
        log['totals']['eval_seconds'] = timing['totals']['eval_seconds'] = log['elapsed']
        rewrite_state(ab, folder, state, reseal=False)
    elif problem == 'elapsed-before-row':
        timing['elapsed_seconds'] = result['history'][-1]['train_seconds']
    elif problem == 'elapsed-before-checkpoint':
        timing['elapsed_seconds'] = result['history'][-1]['elapsed_seconds']
    elif problem == 'host-quantile':
        timing['host_p90_ms'] *= 2
    elif problem == 'checkpoint-time-regression':
        timing['totals']['checkpoint_seconds'] = log['totals']['checkpoint_seconds'] / 2
    else:
        timing['totals']['checkpoint_seconds'] = log['totals']['checkpoint_seconds'] + timing['elapsed_seconds']
    ab.write_json(folder / 'result.json', result)
    ab.write_json(folder / 'complete.json', ab.result_hashes(folder))
    before = inventory(folder)
    with pytest.raises(ValueError, match='result timing disagrees'):
        audit_case(case)
    assert inventory(folder) == before


@pytest.mark.parametrize(('problem', 'message'), [
    ('extra-log-field', 'invalid checkpoint log totals'),
    ('extra-total', 'invalid checkpoint log totals'),
    ('saved-total-differs-from-row', 'invalid checkpoint log totals'),
    ('saved-scopes-exceed-elapsed', 'invalid checkpoint log timing totals'),
    ('short-row-elapsed', 'checkpoint history timing does not cover its host samples'),
    ('wrong-gpu-hours', 'checkpoint history timing disagrees with its host samples'),
    ('cpu-peak', 'checkpoint history has inconsistent GPU samples'),
    ('negative-phase', 'invalid checkpoint history phase_seconds'),
])
def test_resealed_checkpoint_timing_corruption(case, problem, message):
    from ab_results import read_records

    ab, folder, _, _ = case
    state = load(folder / 'state.pt')
    result = ab.read_json(folder / 'result.json')
    records = read_records(folder)
    log = state['extra']['log']
    timing = result['timing']
    row = records[2]
    if problem == 'extra-log-field':
        log['ignored_counter'] = 1
    elif problem == 'extra-total':
        log['totals']['unknown_seconds'] = timing['totals']['unknown_seconds'] = 1.0
    elif problem == 'saved-total-differs-from-row':
        train_seconds = log['totals']['train_seconds']
        assert train_seconds == records[-1]['train_seconds']
        log['totals']['train_seconds'] = timing['totals']['train_seconds'] = nextafter(train_seconds, 0.0)
    elif problem == 'saved-scopes-exceed-elapsed':
        log['totals']['eval_seconds'] = timing['totals']['eval_seconds'] = nextafter(log['elapsed'], 0.0)
        scopes = ('train_seconds', 'eval_seconds', 'probe_seconds', 'checkpoint_seconds')
        saved = sum(log['totals'][key] for key in scopes)
        assert saved > log['elapsed'] + 1e-7
        timing['elapsed_seconds'] += saved
    elif problem == 'short-row-elapsed':
        previous = records[1]['elapsed_seconds']
        row['elapsed_seconds'] = max(previous, row['train_seconds'])
        assert row['elapsed_seconds'] - previous < row['step_host_ms'] / 1000 - 1e-7
    elif problem == 'wrong-gpu-hours':
        row['gpu_hours'] = 0.0
    elif problem == 'cpu-peak':
        row['peak_memory_gib'] = 1.0
    else:
        row['phase_seconds']['direct'] = -1.0
    rewrite_timing_case(ab, folder, state, result, records)
    before = inventory(folder)
    with pytest.raises(ValueError, match=message):
        audit_case(case)
    assert inventory(folder) == before


def cuda_fixture(seed, offset=328):
    return torch.tensor(list(seed.to_bytes(8, 'little') + offset.to_bytes(8, 'little')), dtype=torch.uint8)


@pytest.fixture
def native_storage_case(case):
    from ab_results import read_records
    from accounting import RunMeters
    from checkpoint import validation_checkpoint_identity

    ab, folder, metadata, rows = case
    state = load(folder / 'state.pt')
    best = load(folder / 'best.pt')
    for tensors in (state['model'], state['extra']['best_state'], best):
        for key, tensor in tensors.items():
            if key == 'transformer.wte.weight' or key.startswith('value_embeds.'):
                tensors[key] = tensor.bfloat16()
    momentum = state['optimizer']['state']
    groups = state['optimizer']['param_groups']
    for group in groups:
        if group['lr'] in (1000.0, 0.3):
            for key in group['params']:
                momentum[key]['momentum_buffer'] = momentum[key]['momentum_buffer'].bfloat16()
    seed = metadata['seed']
    state['generator'] = cuda_fixture(seed + 3, 713856)
    state['cuda_rng'] = [cuda_fixture(seed)]
    torch.save(best, folder / 'best.pt')

    metadata = dict(metadata, settings=dict(metadata['settings'], mode='l40s'))
    ab.write_json(folder / 'config.json', metadata)
    state['extra']['fingerprint'].update(validation_checkpoint_identity(metadata))
    result = ab.read_json(folder / 'result.json')
    records = read_records(folder)
    for row in records[1:]:
        row.update(step_gpu_ms=row['step_host_ms'] * 2, peak_memory_gib=1.0)
    meters = state['extra']['log']['meters']
    meters.update(step_gpu_ms=[row['step_gpu_ms'] for row in records[1:]], peak_memory_bytes=1024**3)
    result['timing'].update(RunMeters(**meters).summary(world=metadata['settings']['world']))
    rewrite_timing_case(ab, folder, state, result, records)
    return (ab, folder, metadata, rows), state, result, records


def test_native_storage(native_storage_case):
    case, state, _, _ = native_storage_case
    ab, folder, metadata, _ = case
    seed = metadata['seed']
    before = inventory(folder)
    _, receipt = audit_case(case, native=True)
    assert receipt['rng']['perturbation_cuda']['offset'] == 713856
    assert receipt['rng']['torch_cuda']['bytes_hex'] == (bytes([seed]) + bytes(7) + b'\x48\x01' + bytes(6)).hex()
    assert inventory(folder) == before

    for wrong, message in [(cuda_fixture(seed + 1), 'saved RNG seeds'),
                           (cuda_fixture(seed, 329), 'invalid CUDA Philox offset'),
                           (cuda_fixture(seed)[:-1], 'unexpected CUDA generator state size')]:
        state['cuda_rng'] = [wrong]
        rewrite_state(ab, folder, state)
        before = inventory(folder)
        with pytest.raises(ValueError, match=message):
            audit_case(case, native=True)
        assert inventory(folder) == before

    state['cuda_rng'] = [cuda_fixture(seed)]
    state['model']['transformer.wte.weight'] = state['model']['transformer.wte.weight'].float()
    rewrite_state(ab, folder, state)
    with pytest.raises(ValueError, match='invalid checkpoint model tensors'):
        audit_case(case, native=True)


@pytest.mark.parametrize(('problem', 'message'), [
    ('missing-peak', 'checkpoint history has inconsistent GPU samples'),
    ('decreasing-peak', 'checkpoint history peak memory decreases'),
])
def test_resealed_native_peak_history(native_storage_case, problem, message):
    case, state, result, records = native_storage_case
    ab, folder, _, _ = case
    if problem == 'missing-peak':
        records[2].pop('peak_memory_gib')
    else:
        records[2]['peak_memory_gib'] *= 2
    rewrite_timing_case(ab, folder, state, result, records)
    before = inventory(folder)
    with pytest.raises(ValueError, match=message):
        audit_case(case, native=True)
    assert inventory(folder) == before


def test_summary_and_selection(campaign):
    import audit

    ab, batch, manifest, rows = campaign
    before = inventory(batch)
    seeds, cases, _ = audit.audit_cases(ab, batch, manifest, rows)
    receipt = audit.audit_summary(ab, batch, manifest, seeds)
    assert len(cases) == (16 if batch.name == 'b-optimizer' else 18)
    assert receipt == {
        'manifest_sha256': before[Path('manifest.json')][0],
        'summary_sha256': before[Path('summary.json')][0],
        'selection_sha256': before[Path('selection.json')][0],
    }
    saved = json.loads((batch / 'selection.json').read_bytes())
    summary = json.loads((batch / 'summary.json').read_bytes())
    first = manifest['cases'][0]['name']
    losses = []
    for seed in manifest['seeds']:
        metrics = batch / f'seed-{seed}' / first / 'metrics.jsonl'
        records = [json.loads(line) for line in metrics.read_text().splitlines()]
        checkpoints = [(row['val_loss'], row['step']) for row in records if 'val_loss' in row]
        loss, step = min(checkpoints)
        losses.append(loss)
        reported = summary['seeds'][len(losses) - 1]['cases'][first]
        assert reported['metrics']['best_step'] == step
        assert reported['completion_sha256'] == before[Path(f'seed-{seed}/{first}/complete.json')][0]
    candidate = saved['primary']['candidates']['fixed'][0] if batch.name == 'b-optimizer' else saved['reference']
    assert candidate['mean_best_val'] == sum(losses) / len(losses)
    if batch.name == 'c-retune':
        by_name = {case['case']: case['work'] for case in cases if case['seed'] == 93}
        assert by_name['hadamard-lr0.125']['draws'] == by_name['fixed-full-lr0.125']['draws']
        assert by_name['hadamard-lr0.125']['population'] == by_name['fixed-full-lr0.125']['population']
        assert by_name['hadamard-lr0.125']['direct_forwards'] == by_name['fixed-half-lr0.125']['direct_forwards']
        assert by_name['hadamard-lr0.125']['direct_forwards'] < by_name['hadamard-lr0.125']['population']
    assert inventory(batch) == before


@pytest.mark.parametrize(('file', 'message'), [
    ('summary.json', 'saved summary differs'),
    ('selection.json', 'saved selection differs'),
])
def test_saved_receipt_corruption(campaign, tmp_path, file, message):
    import audit

    ab, batch, manifest, _ = campaign
    for name in ('manifest.json', 'summary.json', 'selection.json'):
        shutil.copyfile(batch / name, tmp_path / name)
    seeds = ab.read_json(batch / 'summary.json')['seeds']
    path = tmp_path / file
    saved = ab.read_json(path)
    saved['manifest_sha256'] = '0' * 64
    ab.write_json(path, saved)
    before = inventory(tmp_path)
    with pytest.raises(ValueError, match=message):
        audit.audit_summary(ab, tmp_path, manifest, seeds)
    assert inventory(tmp_path) == before


def test_missing_case(campaign, tmp_path):
    import audit

    ab, batch, manifest, rows = campaign
    directory = tmp_path / manifest['runs'][0]['path']
    directory.mkdir()
    shutil.copyfile(batch / directory.name / 'runtime.json', directory / 'runtime.json')
    before = inventory(tmp_path)
    with pytest.raises(ValueError, match='missing case'):
        audit.audit_cases(ab, tmp_path, manifest, rows)
    assert inventory(tmp_path) == before


def test_stale_source(campaign, tmp_path):
    import audit

    _, batch, manifest, _ = campaign
    source = tmp_path / 'source'
    shutil.copytree(batch / 'source', source)
    manifest = dict(manifest, source=dict(manifest['source'], commit=os.environ['TUNING_AUDIT_COMMIT']))
    audit.verify_source(source, manifest)
    with (source / 'dust.py').open('ab') as stream:
        stream.write(b'\n')
    changed = dict(manifest['source']['files'], **{'dust.py': sha256((source / 'dust.py').read_bytes()).hexdigest()})
    for identity in (manifest['source'], dict(manifest['source'], files=changed),
                     dict(manifest['source'], commit='0' * 40)):
        with pytest.raises(ValueError, match='source'):
            audit.verify_source(source, dict(manifest, source=identity))


def test_native_cli_checks_pins_and_receipt_path(campaign, tmp_path):
    import audit

    ab, batch, toy_manifest, _ = campaign
    fixture = tmp_path / 'native'
    shutil.copytree(batch / 'source', fixture / 'source')
    commit = os.environ['TUNING_AUDIT_COMMIT']
    manifest = ab.selected_plan(False, matrix=batch.name)
    ab.write_json(fixture / 'launch.json', dict(matrix=batch.name, commit=commit, seeds=manifest['seeds']))
    manifest.update(
        source=dict(toy_manifest['source'], commit=commit), data={}, loaded_data={},
        runtime_requirements=dict(device='cuda:0', gpu='NVIDIA L40S', gpus=1, precision='bfloat16 autocast',
                                  torch='2.10.0', cuda='12.8'),
    )
    ab.write_json(fixture / 'manifest.json', manifest)
    for name in ('summary.json', 'selection.json'):
        ab.write_json(fixture / name, {})
    before = inventory(fixture)
    command = [sys.executable, '-B', audit.__file__, str(fixture), str(tmp_path / 'prepared-data')]
    for receipt, message in [
        (fixture / 'audit.json', 'write the audit receipt outside the campaign'),
        (tmp_path / 'audit.json', 'prepared-data/manifest.json'),
    ]:
        result = subprocess.run([*command, str(receipt)], cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 2, result.stdout + result.stderr
        assert message in result.stderr
        assert not receipt.exists()
        assert inventory(fixture) == before
