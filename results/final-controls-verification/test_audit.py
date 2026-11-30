import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = '43ad4c7898ee80d5a01c8423db213b027368029b'
MATRIX = 'controls-10m'
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
           PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1')


def invoke(script, *args):
    return subprocess.run([sys.executable, '-B', script, *map(str, args)], env=ENV,
                          capture_output=True, text=True, timeout=180)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(folder):
    return {path.relative_to(folder): (path.stat().st_size, path.stat().st_mtime_ns, digest(path))
            for path in folder.rglob('*') if path.is_file()}


@pytest.fixture(scope='module')
def campaign(tmp_path_factory):
    retained = os.environ.get('DUST_FINAL_CONTROLS_FIXTURE')
    batch = Path(retained) if retained else tmp_path_factory.mktemp('frozen-controls')
    source = batch / 'source'
    if not source.exists():
        source.mkdir(parents=True)
        archive = batch.parent / f'{batch.name}-source.tar'
        with archive.open('wb') as stream:
            subprocess.run(['git', 'archive', COMMIT, 'scripts', 'new_implementation', 'baselines',
                            'dust.py', 'model.py', 'requirements.txt', 'tokenizer/tokenizer.json'],
                           cwd=ROOT, stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(source, filter='data')
        archive.unlink()
        result = invoke(source / 'scripts/ab_experiment.py', 'run', '--toy', '--matrix', MATRIX,
                        '--output', batch)
        (batch.parent / f'{batch.name}-training.log').write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    return batch


@pytest.fixture(scope='module')
def auditor(campaign):
    spec = importlib.util.spec_from_file_location('final_controls_audit', HERE / 'audit.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    previous_path = sys.path.copy()
    previous_bytecode = sys.dont_write_bytecode
    previous_modules = set(sys.modules)
    try:
        ab = audit.load_frozen_source(campaign / 'source')
        yield audit, ab
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode
        for name in sys.modules.keys() - previous_modules:
            origin = getattr(sys.modules[name], '__file__', None)
            if origin and Path(origin).is_relative_to(campaign / 'source'):
                del sys.modules[name]


@pytest.fixture
def cases(campaign, tmp_path):
    batch = tmp_path / 'campaign'
    for seed in (42, 43, 44):
        shutil.copytree(campaign / f'seed-{seed}', batch / f'seed-{seed}')
    yield batch
    shutil.rmtree(batch)


def load_state(folder):
    return torch.load(folder / 'state.pt', weights_only=True)


def reseal(ab, folder):
    method = 'dust' if folder.name == 'fixed' else 'backprop'
    write(folder / 'complete.json', ab.result_hashes(folder, method=method))


def test_frozen_toy_cli_checks_six_cases_and_rebuilds_summary(campaign, tmp_path):
    receipt = tmp_path / 'receipt.json'
    before = snapshot(campaign)
    result = invoke(HERE / 'audit.py', campaign, receipt, '--toy')
    assert result.returncode == 0, result.stdout + result.stderr
    evidence = read(receipt)
    assert (evidence['status'], evidence['mode'], evidence['matrix']) == ('pass', 'cpu-toy', MATRIX)
    assert [(row['seed'], row['case'], row['updates']) for row in evidence['cases']] == [
        (seed, case, 5) for seed in (42, 43, 44) for case in ('fixed', 'backprop')
    ]
    assert set(evidence['loaded_data']['tensors']) == {'train', 'validation', 'test'}
    summary = evidence['summary']
    assert summary['test_enabled'] and summary['checkpoint_selection'] == 'first-minimum-validation'
    paired, = summary['comparisons']
    assert paired['delta']['test_at_best_val']['n'] == 3
    for row in evidence['cases']:
        folder = campaign / row['path']
        result = read(folder / 'result.json')
        assert row['test_at_best_val'] == result['test_at_best_val']
        assert row['checksums'] == read(folder / 'complete.json')
        assert row['stats']['best.pt']['mtime_ns'] == (folder / 'best.pt').stat().st_mtime_ns
        assert ('rng' in row) == (row['case'] == 'fixed')
    assert snapshot(campaign) == before


@pytest.mark.parametrize(('problem', 'message'), [
    ('partial', 'seed-44'), ('source', 'source file hashes'), ('native-with-toy', 'launch.json'),
    ('inside', 'outside the campaign'),
])
def test_cli_fails_before_receipt(campaign, tmp_path, problem, message):
    batch = tmp_path / 'batch'
    shutil.copytree(campaign, batch, copy_function=os.link)
    receipt = tmp_path / 'receipt.json'
    args = ['--toy']
    if problem == 'partial':
        shutil.rmtree(batch / 'seed-44')
    elif problem == 'source':
        path = batch / 'manifest.json'
        manifest = read(path)
        manifest['source']['files']['dust.py'] = 'foreign'
        path.unlink()
        write(path, manifest)
    elif problem == 'native-with-toy':
        args = []
    else:
        receipt = batch / 'receipt.json'
    before = snapshot(batch)
    result = (invoke(HERE / 'audit.py', batch, receipt, *args) if args else
              invoke(HERE / 'audit.py', batch, tmp_path / 'data', receipt))
    assert result.returncode != 0
    assert message in result.stderr
    assert not receipt.exists()
    assert snapshot(batch) == before


@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('phase_seconds', None, 'phase_seconds exceed its host sample'),
    ('gpu_hours', 1_000_000.0, 'invalid DUST step 0 record'),
    ('step', 0.0, 'invalid DUST step 0 record'),
    ('step', False, 'invalid DUST step 0 record'),
])
def test_cli_rejects_resealed_dust_clocks(campaign, auditor, tmp_path, field, value, message):
    _, ab = auditor
    batch = tmp_path / 'batch'
    shutil.copytree(campaign, batch, copy_function=os.link)
    folder = batch / 'seed-42/fixed'
    metrics = folder / 'metrics.jsonl'
    records = [json.loads(line) for line in metrics.read_text().splitlines()]
    if field == 'phase_seconds':
        row = records[2]
        phase_seconds = 0.75 * row['step_host_ms'] / 1000
        row[field].update(clean=phase_seconds, direct=phase_seconds)
        result_file, state_file = folder / 'result.json', folder / 'state.pt'
        result, state = read(result_file), load_state(folder)
        result['history'][1:] = records[1:]
        state['extra']['history'] = result['history']
        result_file.unlink()
        state_file.unlink()
        write(result_file, result)
        torch.save(state, state_file)
    else:
        records[0][field] = value
    metrics.unlink()
    metrics.write_text(''.join(json.dumps(row) + '\n' for row in records))
    (folder / 'complete.json').unlink()
    reseal(ab, folder)

    receipt = tmp_path / 'receipt.json'
    before = snapshot(batch)
    result = invoke(HERE / 'audit.py', batch, receipt, '--toy')
    assert result.returncode == 2, result.stdout + result.stderr
    assert message in result.stderr
    assert not receipt.exists()
    assert snapshot(batch) == before


@pytest.mark.parametrize(('case', 'problem', 'message'), [
    ('fixed', 'missing', 'expected a regular file'),
    ('fixed', 'checksums', 'checksums'),
    ('fixed', 'state-step', 'checkpoint step'),
    ('fixed', 'tensor', 'non-finite'),
    ('fixed', 'optimizer', 'optimizer momentum'),
    ('fixed', 'rng', 'RNG seeds'),
    ('fixed', 'best-weights', 'saved best state'),
    ('fixed', 'test-identity', 'configuration or data'),
    ('fixed', 'test-config', 'configuration'),
    ('fixed', 'phase', 'phase_seconds'),
    ('fixed', 'elapsed', 'host samples'),
    ('fixed', 'log', 'timing'),
    ('fixed', 'result-extra', 'result has invalid fields'),
    ('backprop', 'test-missing', 'test_at_best_val'),
    ('backprop', 'test-nan', 'test_at_best_val'),
    ('backprop', 'test-negative', 'test_at_best_val'),
    ('backprop', 'test-config', 'configuration'),
    ('backprop', 'best-weights', 'backprop best tensors'),
    ('backprop', 'best-tie', 'first best validation'),
    ('backprop', 'history', 'history differs'),
    ('backprop', 'elapsed', 'host samples'),
])
def test_corrupted_cases_fail_read_only(auditor, campaign, cases, case, problem, message):
    audit, ab = auditor
    manifest = read(campaign / 'manifest.json')
    rows, _ = ab.load_data(manifest, None)
    folder = cases / 'seed-42' / case
    state_file, result_file = folder / 'state.pt', folder / 'result.json'
    result = read(result_file)
    if problem == 'missing':
        state_file.unlink()
    elif problem == 'checksums':
        (folder / 'complete.json').write_text('{}')
    elif problem in ('state-step', 'tensor', 'optimizer', 'rng', 'test-identity', 'log'):
        state = load_state(folder)
        if problem == 'state-step':
            extra = state['extra']
            state['step'] -= 1
            extra['history'].pop()
            best = min((row for row in extra['history'] if 'val_loss' in row), key=lambda row: row['val_loss'])
            extra.update(best=best['val_loss'], best_step=best['step'])
            log = extra['log']
            log['meters']['step_host_ms'].pop()
            final = extra['history'][-1]
            for key in ('flops', 'flops_executed', 'forward_equivalents', 'draws', 'train_seconds'):
                log['totals'][key] = final[key]
        elif problem == 'tensor':
            state['model']['transformer.wte.weight'][0, 0] = float('nan')
        elif problem == 'optimizer':
            state['optimizer']['state'].popitem()
        elif problem == 'rng':
            state['generator'] = torch.Generator().manual_seed(99).get_state()
        elif problem == 'test-identity':
            state['extra']['fingerprint']['test_sha256'] = ab.data_hash(rows[1])
        else:
            state['extra']['log']['elapsed'] = result['timing']['elapsed_seconds'] + 1
        torch.save(state, state_file)
    elif problem == 'best-weights':
        file = folder / 'best.pt'
        data = torch.load(file, weights_only=True)
        data['transformer.wte.weight'][0, 0] = 21 if case == 'fixed' else float('nan')
        torch.save(data, file)
    elif problem == 'test-config':
        file = folder / 'config.json'
        config = read(file)
        config['data']['test'] = config['data']['validation']
        write(file, config)
    elif problem in ('phase', 'elapsed', 'best-tie'):
        from ab_results import read_records

        records = read_records(folder)
        if problem == 'phase':
            records[2]['phase_seconds'].pop('hubs')
        elif problem == 'elapsed':
            records[1]['elapsed_seconds'] = records[2]['elapsed_seconds']
        else:
            records[1]['val_loss'] = records[5]['val_loss'] = 0.5
            result.update(best_step=5, best_val=0.5)
        result['history'][1:] = records[1:]
        (folder / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
        write(result_file, result)
        if case == 'fixed':
            state = load_state(folder)
            state['extra']['history'] = result['history']
            torch.save(state, state_file)
    else:
        if problem == 'test-missing':
            del result['test_at_best_val']
        elif problem == 'test-nan':
            result['test_at_best_val'] = float('nan')
        elif problem == 'test-negative':
            result['test_at_best_val'] = -1
        elif problem == 'history':
            result['history'].pop()
        else:
            result['foreign'] = True
        write(result_file, result)
    if problem not in ('missing', 'checksums'):
        reseal(ab, folder)
    before = snapshot(cases)
    with pytest.raises(ValueError, match=message):
        audit.audit_cases(ab, cases, manifest, rows)
    assert snapshot(cases) == before


def test_paired_summary_known_answers(auditor):
    _, ab = auditor
    manifest = ab.selected_plan(True, matrix=MATRIX)
    manifest.update(source={}, data={})
    reports = [
        dict(seed=seed, runtime={}, cases={
            'fixed': {'metrics': dict(training_seconds=fixed, test_at_best_val=test)},
            'backprop': {'metrics': dict(training_seconds=backprop, test_at_best_val=3.0)},
        })
        for seed, fixed, backprop, test in ((42, 8, 10, 2.0), (43, 10, 20, 3.0), (44, 32, 40, 4.0))
    ]
    paired, = ab.summarize_campaign(manifest, reports)['comparisons']
    assert [row['delta']['training_seconds'] for row in paired['seeds']] == [-2, -10, -8]
    assert paired['delta']['test_at_best_val'] == dict(n=3, mean=0, sample_std=1, minimum=-1, maximum=1)
    assert paired['reduction_percent']['training_seconds'] == dict(
        n=3, mean=pytest.approx(30), sample_std=pytest.approx(300 ** 0.5),
        minimum=pytest.approx(20), maximum=50,
    )


def test_native_shaped_storage_and_gpu_clock(auditor, campaign, cases):
    from ab_results import read_records
    from accounting import RunMeters
    from checkpoint import campaign_checkpoint_identity

    audit, ab = auditor
    manifest = read(campaign / 'manifest.json')
    rows, _ = ab.load_data(manifest, None)
    manifest['settings']['mode'] = 'l40s'
    runtime = audit.NATIVE_RUNTIME

    def philox(seed, offset):
        words = seed.to_bytes(8, 'little') + offset.to_bytes(8, 'little')
        return torch.tensor(list(words), dtype=torch.uint8)

    def cast_embeddings(tensors):
        for name in tensors:
            if name == 'transformer.wte.weight' or name.startswith('value_embeds.'):
                tensors[name] = tensors[name].bfloat16()

    for entry in manifest['runs']:
        seed = entry['seed']
        write(cases / entry['path'] / 'runtime.json', runtime)
        for case in manifest['cases']:
            folder = cases / entry['paths'][case['name']]
            metadata = ab.case_metadata(manifest, case, seed, runtime)
            config = ab.backprop_config(metadata) if case['name'] == 'backprop' else metadata
            write(folder / 'config.json', config)
            best = torch.load(folder / 'best.pt', weights_only=True)
            cast_embeddings(best)
            torch.save(best, folder / 'best.pt')
            records = read_records(folder)
            for row in records[1:]:
                row.update(step_gpu_ms=row['step_host_ms'] * 2, peak_memory_gib=1.0)
            (folder / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
            result = read(folder / 'result.json')
            result['history'][1:] = records[1:]
            meters = dict(warmup=3, step_host_ms=[row['step_host_ms'] for row in records[1:]],
                          step_gpu_ms=[row['step_gpu_ms'] for row in records[1:]], peak_memory_bytes=2**30)
            result['timing'].update(RunMeters(**meters).summary())
            write(folder / 'result.json', result)
            if case['name'] == 'fixed':
                state = load_state(folder)
                state.update(generator=philox(seed + 3, 328), cuda_rng=[philox(seed, 0)])
                extra = state['extra']
                extra['log']['meters'].update(meters)
                extra['history'] = result['history']
                extra['fingerprint'].update(campaign_checkpoint_identity(metadata, test_enabled=True))
                cast_embeddings(state['model'])
                cast_embeddings(extra['best_state'])
                for group in state['optimizer']['param_groups']:
                    if group['lr'] in (1000.0, 0.3):
                        for index in group['params']:
                            slot = state['optimizer']['state'][index]
                            slot['momentum_buffer'] = slot['momentum_buffer'].bfloat16()
                torch.save(state, folder / 'state.pt')
            reseal(ab, folder)

    before = snapshot(cases)
    _, reports = audit.audit_cases(ab, cases, manifest, rows)
    fixed = reports[0]
    assert (fixed['rng']['perturbation_cuda']['seed'], fixed['rng']['perturbation_cuda']['offset']) == (45, 328)
    assert fixed['saved_log']['totals']['checkpoint_seconds'] < fixed['timing']['totals']['checkpoint_seconds']
    assert all(row['timing']['gpu_median_ms'] > row['timing']['host_median_ms'] for row in reports)
    assert snapshot(cases) == before

    folder = cases / 'seed-42/fixed'
    state = load_state(folder)
    state['model']['transformer.wte.weight'] = state['model']['transformer.wte.weight'].float()
    torch.save(state, folder / 'state.pt')
    reseal(ab, folder)
    with pytest.raises(ValueError, match='model tensors'):
        audit.audit_cases(ab, cases, manifest, rows)

    state['model']['transformer.wte.weight'] = state['model']['transformer.wte.weight'].bfloat16()
    state['generator'] = philox(45, 3)
    torch.save(state, folder / 'state.pt')
    reseal(ab, folder)
    with pytest.raises(ValueError, match='Philox offset'):
        audit.audit_cases(ab, cases, manifest, rows)


def test_native_tensor_and_order_identity(auditor, campaign, tmp_path):
    audit, ab = auditor
    data = tmp_path / 'data'
    data.mkdir()
    counts = {'train_10M.pt': 4880, 'val.pt': 544, 'test.pt': 544}
    for offset, (name, count) in enumerate(counts.items()):
        column = (torch.arange(count, dtype=torch.int16) + offset) % 4096
        torch.save(column[:, None].expand(count, 2049).contiguous(), data / name)
    write(data / 'manifest.json', dict(tokenizer_sha256=digest(campaign / 'source/tokenizer/tokenizer.json'),
                                      files={name: dict(sha256=digest(data / name)) for name in counts}))
    batch = tmp_path / 'native-campaign'
    batch.mkdir()
    write(batch / 'launch.json', dict(commit=COMMIT, seeds=[42, 43, 44], matrix=MATRIX))
    ab.prepare_gpu(batch, data)
    manifest = ab.validated_manifest(batch)
    audit.check_manifest(ab, manifest, toy=False)
    rows, _ = ab.load_data(manifest, data)
    audit.verify_loaded_data(ab, manifest, rows)
    for seed in (42, 43, 44):
        order = torch.randperm(4880, generator=torch.Generator().manual_seed(seed + 1))
        assert manifest['loaded_data']['orders'][str(seed)] == dict(
            shape=[4880], sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        )
    with pytest.raises(ValueError, match='test identity'):
        audit.verify_loaded_data(ab, manifest, (rows[0], rows[1], rows[1]))
    manifest['loaded_data']['orders']['43'] = manifest['loaded_data']['orders']['42']
    with pytest.raises(ValueError, match='seeded order'):
        audit.verify_loaded_data(ab, manifest, rows)

    shutil.copytree(campaign / 'source', batch / 'source', copy_function=os.link)
    for seed in (42, 43, 44):
        directory = batch / f'seed-{seed}'
        directory.mkdir()
        write(directory / 'runtime.json', audit.NATIVE_RUNTIME)
    receipt = tmp_path / 'receipt.json'
    result = invoke(HERE / 'audit.py', batch, data, receipt)
    assert result.returncode != 0
    assert 'prepared data manifest differs from the original' in result.stderr
    assert not receipt.exists()
