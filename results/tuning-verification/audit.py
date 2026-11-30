"""Audit the frozen B optimizer or C retune campaign on a CPU node."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

import torch


@dataclass(frozen=True)
class Matrix:
    commit: str
    source_files_sha256: str
    seeds: tuple[int, int]
    cases_per_seed: int
    selection_builder: str


MATRICES = {
    'b-optimizer': Matrix(
        'd67a1a2211524c459c9eced14ca971986ae688b1',
        'b58b565b1a45a569b7736159675877631f731884a23a696b25592943e10f7e05',
        (91, 92), 8, 'build_selection',
    ),
    'c-retune': Matrix(
        '3f451c35c90f1a8dfca812758050688f10f08762',
        'cb5f368fb814d8fb087adaf5c0e1c864d30f1e51fd5a12400933c3e3e5f38076',
        (93, 94), 9, 'build_c_selection',
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_test_fields(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'test_enabled':
                require(item is False, 'test evaluation was enabled')
            elif key == 'test_sequences':
                require(type(item) is int and item == 0, 'test sequences were requested')
            elif isinstance(key, str) and key != 'test.pt':
                require('test' not in key.lower(), f'unexpected test field: {key}')
            check_test_fields(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            check_test_fields(item)


def file_snapshot(directory, names):
    result = {}
    for name in sorted(names):
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f'expected a regular file: {path}')
        stat = path.stat()
        result[name] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino)
    return result


def metadata_snapshot(directory, names):
    return {name: dict(stat, sha256=sha256((directory / name).read_bytes()).hexdigest())
            for name, stat in file_snapshot(directory, names).items()}


def verify_source(source, manifest):
    matrix = MATRICES.get(manifest.get('matrix'))
    require(matrix is not None, 'expected b-optimizer or c-retune')
    identity = manifest['source']
    require(identity['commit'] == matrix.commit, 'source commit differs from the frozen campaign')
    files = identity['files']
    encoded = json.dumps(files, sort_keys=True, allow_nan=False).encode()
    require(sha256(encoded).hexdigest() == matrix.source_files_sha256, 'source file hashes differ from the commit')
    require(source.is_dir() and not source.is_symlink(), f'expected the source snapshot at {source}')
    for name, expected in files.items():
        require(sha256((source / name).read_bytes()).hexdigest() == expected, f'source file differs: {name}')
    return matrix


def rng_tensor(tensor, *, cuda=False):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.uint8
            and tensor.device.type == 'cpu' and tensor.ndim == 1 and tensor.is_contiguous()
            and tensor.numel() > 0, 'invalid RNG state tensor')
    raw = tensor.numpy().tobytes()
    identity = dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=sha256(raw).hexdigest())
    if cuda:
        require(len(raw) == 16, 'unexpected CUDA generator state size')
        seed = int.from_bytes(raw[:8], 'little')
        offset = int.from_bytes(raw[8:], 'little', signed=True)
        require(offset >= 0 and offset % 4 == 0, 'invalid CUDA Philox offset')
        identity.update(bytes_hex=raw.hex(), seed=seed, offset=offset)
    else:
        generator = torch.Generator(device='cpu')
        generator.set_state(tensor)
        require(torch.equal(generator.get_state(), tensor), 'CPU RNG state did not round trip')
        identity.update(seed=generator.initial_seed())
    return identity


def check_rng(checkpoint, seed, *, native):
    rng = dict(torch_cpu=rng_tensor(checkpoint['torch_rng']))
    saved = checkpoint['cuda_rng']
    if native:
        require(isinstance(saved, list) and len(saved) == 1, 'expected one default CUDA RNG tensor')
        rng.update(perturbation_cuda=rng_tensor(checkpoint['generator'], cuda=True),
                   torch_cuda=rng_tensor(saved[0], cuda=True))
        perturbation, defaults = rng['perturbation_cuda'], (rng['torch_cpu'], rng['torch_cuda'])
    else:
        require(saved is None, 'CPU checkpoint contains CUDA RNG state')
        rng['perturbation_cpu'] = perturbation = rng_tensor(checkpoint['generator'])
        defaults = (rng['torch_cpu'],)
    require(perturbation['seed'] == seed + 3 and all(default['seed'] == seed for default in defaults),
            'saved RNG seeds differ from the training seed')
    return rng


def compare_weights(actual, expected, label):
    require(isinstance(actual, dict) and actual.keys() == expected.keys(), f'{label} names differ')
    for key, tensor in actual.items():
        peer = expected[key]
        require(isinstance(tensor, torch.Tensor) and tensor.dtype == peer.dtype and tensor.shape == peer.shape
                and tensor.layout == peer.layout and torch.equal(tensor, peer), f'{label} differs for {key}')


def reference_model(ab, settings, seed, *, native):
    from dust import make_model

    model = make_model(ab.GPTConfig(**settings['model']), torch.device('cpu'), seed)
    if native:
        model.transformer.wte.to(dtype=torch.bfloat16)
        model.value_embeds.to(dtype=torch.bfloat16)
    return model


def duration_fits(duration, available):
    return duration <= available or isclose(duration, available, rel_tol=1e-12, abs_tol=1e-7)


TIMED_SCOPES = ('train_seconds', 'eval_seconds', 'probe_seconds', 'checkpoint_seconds')
HISTORY_TOTALS = {'flops', 'flops_executed', 'forward_equivalents', 'draws', 'train_seconds'}
TRAINING_PHASES = {'clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars'}


def nonnegative(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def check_checkpoint_timing(log, records, *, world):
    totals = log['totals']
    require(log.keys() == {'totals', 'elapsed', 'last_allocation', 'meters'}
            and totals.keys() == HISTORY_TOTALS | set(TIMED_SCOPES) | {'allocation_seconds'}
            and all(nonnegative(value) for value in totals.values())
            and all(totals[key] == records[-1][key] for key in HISTORY_TOTALS),
            'invalid checkpoint log totals')
    require(duration_fits(sum((totals[key] for key in TIMED_SCOPES), 0.0), log['elapsed']),
            'invalid checkpoint log timing totals')

    train_seconds = previous_elapsed = peak_memory = 0.0
    for row in records[1:]:
        phases = row.get('phase_seconds')
        require(isinstance(phases, dict) and phases.keys() == TRAINING_PHASES
                and all(nonnegative(value) for value in phases.values()),
                'invalid checkpoint history phase_seconds')
        host_seconds = row['step_host_ms'] / 1000
        train_seconds += host_seconds
        gpu_hours = row.get('gpu_hours')
        require(row['train_seconds'] == train_seconds
                and nonnegative(gpu_hours) and gpu_hours == train_seconds * world / 3600,
                'checkpoint history timing disagrees with its host samples')
        elapsed = row['elapsed_seconds']
        require(duration_fits(host_seconds, elapsed - previous_elapsed),
                'checkpoint history timing does not cover its host samples')
        previous_elapsed = elapsed

        require(('peak_memory_gib' in row) == ('step_gpu_ms' in row),
                'checkpoint history has inconsistent GPU samples')
        peak = row.get('peak_memory_gib', 0.0)
        require(nonnegative(peak), 'invalid checkpoint history peak memory')
        require(peak >= peak_memory, 'checkpoint history peak memory decreases')
        peak_memory = peak
    require(peak_memory == log['meters']['peak_memory_bytes'] / 1024 ** 3,
            'checkpoint peak memory meter differs from its history')


def check_result_timing(result, log, *, world):
    from accounting import RunMeters

    timing = result['timing']
    final_row = result['history'][-1]
    expected = RunMeters(**log['meters']).summary(world=world)
    require(timing.keys() == expected.keys() | {'totals', 'elapsed_seconds'}
            and all(type(timing[key]) is type(value) and timing[key] == value for key, value in expected.items()),
            'completed result timing disagrees with its meters')

    totals, saved_totals = timing['totals'], log['totals']
    require(totals.keys() == saved_totals.keys()
            and all(nonnegative(value) for value in totals.values()),
            'completed result timing disagrees with its saved totals')
    elapsed = timing['elapsed_seconds']
    final_save = totals['checkpoint_seconds'] - saved_totals['checkpoint_seconds']
    timed = sum((totals[key] for key in TIMED_SCOPES), 0.0)
    require(all(totals[key] == value for key, value in saved_totals.items() if key != 'checkpoint_seconds')
            and 0 <= final_save
            and duration_fits(final_save, elapsed - final_row['elapsed_seconds'])
            and duration_fits(max(log['elapsed'], final_row['elapsed_seconds'], expected['wall_seconds']), elapsed)
            and duration_fits(timed, elapsed),
            'completed result timing disagrees with its checkpoint')


def audit_case(ab, folder, metadata, rows, model, *, native):
    from ab_results import read_records
    from checkpoint import validate_training_state
    from dust import make_optimizer
    from run_metrics import dust_update_cost

    require(folder.is_dir() and not folder.is_symlink(), f'missing case directory: {folder}')
    files = {*ab.RESULT_FILES, 'complete.json'}
    require({path.name for path in folder.iterdir()} == files, 'unexpected case artifacts')
    before = file_snapshot(folder, files)
    completion = folder / 'complete.json'
    summary = ab.completed_case(folder, metadata, include_validation_checkpoints=True)
    summary['completion_sha256'] = ab.sha256(completion)
    checkpoint = ab.preflight_checkpoint(folder, metadata, *rows).state
    extra = checkpoint['extra']
    case, seed, settings = (metadata[key] for key in ('case', 'seed', 'settings'))
    step = checkpoint['step']
    require(step == settings['steps'], 'checkpoint does not include all updates')
    result = ab.read_json(folder / 'result.json')
    require(extra['history'] == result['history'], 'checkpoint and result histories differ')
    require((extra['best_step'], extra['best']) == (result['best_step'], result['best_val']),
            'checkpoint and result best validation differ')
    records = read_records(folder)
    check_result_timing(result, extra['log'], world=settings['world'])
    check_checkpoint_timing(extra['log'], records, world=settings['world'])

    optimizer = make_optimizer(model, ab.Recipe(**case['requested_recipe']))
    validate_training_state(checkpoint, model, optimizer)
    best = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    compare_weights(best, extra['best_state'], 'best.pt and saved best state')
    if extra['best_step'] == step:
        compare_weights(best, checkpoint['model'], 'final model and saved best state')

    next_cost = dust_update_cost(ab.Recipe(**checkpoint['settings']), model.config, world=settings['world'],
                                 batch=settings['batch_size'], suffix=settings['execution'] == 'cached-suffix',
                                 multiplex=case.get('multiplex') is not None)
    require(next_cost['population'] == case['direct_k'] and next_cost['draws'] == case['total_draws'],
            'next recipe changes the draw budget')
    for update, row in enumerate(records[1:], 1):
        require(row['draws'] == case['total_draws'] * update and row['population'] == case['direct_k']
                and row['direct_forwards'] == next_cost['direct_forwards'], f'wrong budget at update {update}')
    work = {key: records[-1][key] for key in
            ('draws', 'population', 'direct_forwards', 'flops', 'flops_executed', 'forward_equivalents')}
    check_test_fields((metadata, records, result, checkpoint))
    rng = check_rng(checkpoint, seed, native=native)
    require(file_snapshot(folder, files) == before, 'case files changed during audit')
    return summary, dict(
        seed=seed, case=case['name'], updates=step, best_step=extra['best_step'], best_val=extra['best'],
        initial_val_loss=records[0]['val_loss'], fingerprint=extra['fingerprint'], rng=rng, work=work,
        next_recipe=checkpoint['settings'], allocator=checkpoint['allocator_state'],
        optimizer_momentum_indices=sorted(checkpoint['optimizer']['state']),
        checksums=ab.read_json(completion), stats=before, receipt_sha256=summary['completion_sha256'],
    )


def audit_cases(ab, batch, manifest, rows):
    settings = manifest['settings']
    native = settings['mode'] == 'l40s'
    model = reference_model(ab, settings, manifest['seeds'][0], native=native)
    expected_layout = {name: dict(shape=list(value.shape), dtype=str(value.dtype))
                       for name, value in model.state_dict().items()}
    seeds, reports = [], []
    for entry in manifest['runs']:
        seed = entry['seed']
        directory = batch / entry['path']
        require(directory.is_dir() and not directory.is_symlink(), f'missing seed directory: {directory}')
        runtime = ab.read_json(directory / 'runtime.json')
        require(not seeds or runtime == seeds[0]['runtime'], 'seed runtimes differ')
        if native:
            require(runtime['gpu'] == 'NVIDIA L40S' and runtime['device'] == 'cuda:0'
                    and runtime['torch'] == '2.10.0+cu128' and runtime['cuda'] == '12.8'
                    and runtime['autocast'] == 'bfloat16' and runtime['matmul_precision'] == 'high',
                    f'seed {seed}: GPU runtime differs')
        ordered = rows[0][ab.seed_order(seed, len(rows[0]))], rows[1]
        summaries, seed_reports = {}, []
        for case in manifest['cases']:
            name = case['name']
            folder = batch / entry['paths'][name]
            try:
                summaries[name], report = audit_case(
                    ab, folder, ab.case_metadata(manifest, case, seed, runtime), ordered, model, native=native,
                )
            except (OSError, TypeError, KeyError, RuntimeError, ValueError) as error:
                raise ValueError(f'{folder}: {error}') from error
            seed_reports.append(dict(report, path=entry['paths'][name]))
            print(f'Verified checkpoint and receipt for seed {seed} {name}', flush=True)
        require(len({report['fingerprint']['data_sha256'] for report in seed_reports}) == 1,
                f'seed {seed}: cases used different ordered input')
        require(len({report['initial_val_loss'] for report in seed_reports}) == 1,
                f'seed {seed}: cases started from different validation losses')
        seeds.append(dict(seed=seed, runtime=runtime, order=entry['order'], cases=summaries))
        reports.extend(seed_reports)
    return seeds, reports, expected_layout


def audit_summary(ab, batch, manifest, seeds):
    import optimizer_selection

    summary = ab.summarize_campaign(manifest, seeds)
    summary['manifest_sha256'] = ab.sha256(batch / 'manifest.json')
    summary_bytes = (batch / manifest['summary_path']).read_bytes()
    require(summary_bytes == (json.dumps(summary, indent=2, allow_nan=False) + '\n').encode(),
            'saved summary differs from the audited summary')
    summary_sha256 = sha256(summary_bytes).hexdigest()
    builder = getattr(optimizer_selection, MATRICES[manifest['matrix']].selection_builder)
    selection = builder(manifest, summary, summary_sha256=summary_sha256)
    selection_bytes = (batch / 'selection.json').read_bytes()
    require(selection_bytes == (json.dumps(selection, indent=2, allow_nan=False) + '\n').encode(),
            'saved selection differs from the audited selection')
    check_test_fields((summary, selection))
    return dict(manifest_sha256=summary['manifest_sha256'], summary_sha256=summary_sha256,
                selection_sha256=sha256(selection_bytes).hexdigest())


def audit_campaign(batch, data_dir, output):
    require(not torch.cuda.is_available(), 'run this audit on a CPU node')
    require(not output.resolve().is_relative_to(batch), 'write the audit receipt outside the campaign')
    names = ('launch.json', 'manifest.json', 'summary.json', 'selection.json')
    before = metadata_snapshot(batch, names)
    manifest = json.loads((batch / 'manifest.json').read_bytes())
    source = batch / 'source'
    matrix = verify_source(source, manifest)
    source_before = file_snapshot(source, manifest['source']['files'])

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / 'scripts'), str(source / 'new_implementation')]
    import ab_experiment as ab

    require(ab.validated_manifest(batch) == manifest, 'manifest changed during audit')
    conditions = dict(device='cuda:0', gpu='NVIDIA L40S', gpus=1,
                      precision='bfloat16 autocast', torch='2.10.0', cuda='12.8')
    settings = manifest['settings']
    require(manifest['version'] == 2 and manifest['seeds'] == list(matrix.seeds)
            and manifest['test_enabled'] is False and manifest['runtime_requirements'] == conditions
            and settings['mode'] == 'l40s' and settings['world'] == 1 and settings['steps'] == 16
            and settings['model']['n_layer'] == 8 and settings['model']['n_embd'] == 512
            and len(manifest['cases']) == matrix.cases_per_seed, 'expected the frozen native campaign')
    check_test_fields(manifest)
    rows, identity = ab.load_data(manifest, data_dir)
    require(rows[2] is None and identity == manifest['data'], 'validation-only data identity differs')
    require(ab.pilot_data_identity(manifest, rows) == manifest['loaded_data'],
            'loaded data tensors or seed permutations differ')

    runtime_names = [f"{entry['path']}/runtime.json" for entry in manifest['runs']]
    runtime_before = metadata_snapshot(batch, runtime_names)
    seeds, reports, layout = audit_cases(ab, batch, manifest, rows)
    require(len(reports) == len(matrix.seeds) * matrix.cases_per_seed, 'wrong number of audited cases')
    hashes = audit_summary(ab, batch, manifest, seeds)

    for report in reports:
        folder = batch / report['path']
        require(ab.sha256(folder / 'complete.json') == report['receipt_sha256']
                and ab.result_hashes(folder) == report['checksums']
                and file_snapshot(folder, report['stats']) == report['stats']
                and {path.name for path in folder.iterdir()} == set(report['stats']),
                f'{folder}: audited files changed')
    require(metadata_snapshot(batch, names) == before and metadata_snapshot(batch, runtime_names) == runtime_before,
            'campaign metadata changed during audit')
    require(file_snapshot(source, source_before) == source_before, 'source snapshot changed during audit')
    verify_source(source, manifest)
    ab.bind_json(output, dict(
        status='pass', matrix=manifest['matrix'], source=manifest['source'], data=identity,
        loaded_data=manifest['loaded_data'], **hashes, runtime=seeds[0]['runtime'],
        expected_layout=layout, cases=reports,
        limits=('CPU audited saved state and selections from recorded validation metrics. '
                'It did not restore CUDA generators, rerun GPU gradients, or evaluate losses.'),
    ))
    print(f'All {len(reports)} cases verified with receipt at {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path, help='Frozen campaign directory with its source snapshot')
    parser.add_argument('data_dir', type=Path, help='Prepared token directory')
    parser.add_argument('receipt', type=Path, help='Audit receipt path outside the campaign')
    args = parser.parse_args()
    try:
        audit_campaign(args.batch.resolve(), args.data_dir, args.receipt)
    except (OSError, TypeError, KeyError, RuntimeError, ValueError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
