"""Audit all three seeds of the frozen 10M controls on a CPU host."""

import argparse
from hashlib import sha256
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
from pathlib import Path
import pickle
import sys

import torch


TUNING_PATH = Path(__file__).resolve().parents[1] / 'tuning-verification/audit.py'
TUNING_SPEC = spec_from_file_location('tuning_checkpoint_audit', TUNING_PATH)
tuning = module_from_spec(TUNING_SPEC)
TUNING_SPEC.loader.exec_module(tuning)

require = tuning.require
COMMIT = '43ad4c7898ee80d5a01c8423db213b027368029b'
MATRIX = 'controls-10m'
SEEDS = [42, 43, 44]
CASE_METHODS = {'fixed': 'dust', 'backprop': 'backprop'}
SOURCE_FILES_SHA256 = '5f025fdc914f4ae95b682f58274577aa4553e021a69501cd127b7d1c7ff3f5dc'
TOKENIZER = 'tokenizer/tokenizer.json'
TOKENIZER_SHA256 = 'a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7'
DATA_MANIFEST_SHA256 = '72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215'
RUNTIME_REQUIREMENTS = dict(device='cuda:0', gpu='NVIDIA L40S', gpus=1, precision='bfloat16 autocast',
                            torch='2.10.0', cuda='12.8')
NATIVE_RUNTIME = dict(device='cuda:0', gpu='NVIDIA L40S', torch='2.10.0+cu128', cuda='12.8',
                      autocast='bfloat16', matmul_precision='high')
FROZEN_MODULES = {
    '.': ('dust', 'model'),
    'scripts': ('ab_experiment', 'ab_results', 'campaign_matrix', 'check_baseline_results', 'verify_data'),
    'new_implementation': ('accounting', 'allocation', 'checkpoint', 'groups', 'multiplexing',
                           'run_metrics', 'toy', 'tracking'),
}
WORK = ('flops', 'flops_executed', 'forward_equivalents', 'population', 'draws')
INITIAL_FIELDS = {'step', 'val_loss', 'flops', 'flops_executed', 'forward_equivalents', 'draws',
                  'train_seconds', 'gpu_hours'}
DUST_FIELDS = INITIAL_FIELDS - {'val_loss'} | {
    'train_loss', 'population', 'elapsed_seconds', 'step_host_ms', 'direct_forwards', 'phase_seconds',
}
STATE_FIELDS = {'model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'step',
                'settings', 'allocator_state', 'extra', 'rank', 'world'}
EXTRA_FIELDS = {'accounting_version', 'fingerprint', 'best', 'best_step', 'best_state', 'history', 'log'}


def read_json(path):
    return json.loads(path.read_bytes())


def verify_source(source, identity, *, toy):
    require(source.is_dir() and not source.is_symlink(), f'expected the frozen source at {source}')
    require(identity['commit'] == COMMIT or (toy and identity['commit'] is None),
            'source commit differs from the frozen campaign')
    files = identity['files']
    encoded = json.dumps(files, sort_keys=True, allow_nan=False).encode()
    require(sha256(encoded).hexdigest() == SOURCE_FILES_SHA256, 'source file hashes differ from the frozen commit')
    expected = dict(files, **{TOKENIZER: TOKENIZER_SHA256})
    for directory in {Path(name).parent for name in expected}:
        require(not (source / directory).is_symlink(), f'unexpected source link: {directory}')
    snapshot = tuning.metadata_snapshot(source, expected)
    require(all(snapshot[name]['sha256'] == digest for name, digest in expected.items()),
            'source snapshot differs from the frozen commit')
    return snapshot


def load_frozen_source(source):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / directory) for directory in FROZEN_MODULES]
    for directory, modules in FROZEN_MODULES.items():
        for module in modules:
            spec = find_spec(module)
            require(spec is not None and spec.origin is not None
                    and Path(spec.origin) == source / directory / f'{module}.py',
                    f'import of {module} would use a different source')
    import ab_experiment

    return ab_experiment


def check_manifest(ab, manifest, *, toy):
    plan = ab.selected_plan(toy, matrix=MATRIX)
    bound = {key: manifest.get(key) for key in plan}
    require(manifest.keys() == plan.keys() | {'source', 'data', 'runtime_requirements', 'loaded_data'}
            and ab.fingerprint(bound) == ab.fingerprint(plan)
            and manifest['matrix'] == MATRIX and manifest['seeds'] == SEEDS
            and manifest['test_enabled'] is True, 'manifest differs from the frozen controls matrix')
    settings = manifest['settings']
    if not toy:
        require(manifest['runtime_requirements'] == RUNTIME_REQUIREMENTS
                and settings['mode'] == 'l40s' and settings['world'] == 1
                and settings['steps'] == 610 and settings['train_sequences'] == 4880
                and settings['test_sequences'] == settings['validation_sequences'] == 544,
                'manifest differs from the full native 10M controls')


def verify_loaded_data(ab, manifest, rows):
    settings = manifest['settings']
    width = settings['model']['sequence_len'] + 1
    require(len(rows) == 3 and all(
        isinstance(tensor, torch.Tensor) and list(tensor.shape) == [settings[f'{name}_sequences'], width]
        for tensor, name in zip(rows, ('train', 'validation', 'test'), strict=True)
    ), 'expected full training, validation, and test tensors')
    require(ab.loaded_data_identity(manifest, rows) == manifest['loaded_data'],
            'loaded training, validation, or test identity or seeded order differs from the manifest')


def capture_case(folder, files):
    require(folder.is_dir() and not folder.is_symlink(), f'missing case directory: {folder}')
    stats = tuning.file_snapshot(folder, (*files, 'complete.json'))
    require({path.name for path in folder.iterdir()} == stats.keys(), f'{folder}: unexpected case artifacts')
    receipt = (folder / 'complete.json').read_bytes()
    return dict(stats=stats, checksums=json.loads(receipt), receipt_sha256=sha256(receipt).hexdigest())


def check_record_times(records):
    previous = 0.0
    for row in records[1:]:
        elapsed = row['elapsed_seconds']
        require(tuning.duration_fits(row['step_host_ms'] / 1000, elapsed - previous),
                f"step {row['step']}: elapsed time does not cover its host samples")
        previous = elapsed


def audit_dust(ab, folder, metadata, ordered, model, records, result, *, native):
    from checkpoint import validate_training_state
    from dust import make_optimizer
    from run_metrics import validate_completed_result

    state = ab.preflight_checkpoint(folder, metadata, *ordered).state
    extra = state['extra']
    settings, case, seed = (metadata[key] for key in ('settings', 'case', 'seed'))
    require(state.keys() == STATE_FIELDS and extra.keys() == EXTRA_FIELDS
            and state['optimizer'].keys() == {'param_groups', 'state'}, 'unexpected checkpoint fields')
    require(state['step'] == settings['steps'], 'checkpoint step does not include all updates')
    require(extra['history'] == result['history'], 'checkpoint and result histories differ')
    require((extra['best_step'], extra['best']) == (result['best_step'], result['best_val']),
            'checkpoint and result best validation differ')

    initial = records[0]
    require(initial.keys() == INITIAL_FIELDS and type(initial['step']) is int and initial['step'] == 0
            and tuning.nonnegative(initial['gpu_hours']) and initial['gpu_hours'] == 0,
            'invalid DUST step 0 record')
    fields = DUST_FIELDS | ({'step_gpu_ms', 'peak_memory_gib'} if native else set())
    for row in records[1:]:
        step = row['step']
        expected = fields | ({'allocation'} if step == 1 else set())
        if step == 1 or step % settings['evaluation_interval'] == 0 or step == settings['steps']:
            expected |= {'val_loss'}
        require(type(step) is int and row.keys() == expected, f'invalid DUST record at step {step}')
        if native:
            require(row['peak_memory_gib'] > 0, f'invalid DUST peak memory at step {step}')

    log = extra['log']
    validate_completed_result(result, extra, world=settings['world'], test_enabled=True)
    tuning.check_checkpoint_timing(log, records, world=settings['world'])
    for row in records[1:]:
        require(tuning.duration_fits(sum(row['phase_seconds'].values()), row['step_host_ms'] / 1000),
                f"DUST step {row['step']}: phase_seconds exceed its host sample")
    tuning.check_result_timing(result, log, world=settings['world'])
    optimizer = make_optimizer(model, ab.Recipe(**case['requested_recipe']))
    validate_training_state(state, model, optimizer)
    best = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    tuning.compare_weights(best, extra['best_state'], 'best.pt and saved best state')
    if extra['best_step'] == state['step']:
        tuning.compare_weights(best, state['model'], 'final model and saved best state')
    rng = tuning.check_rng(state, seed, native=native)
    if native:
        require(rng['perturbation_cuda']['offset'] > 0, 'unused CUDA perturbation RNG')
    return dict(fingerprint=extra['fingerprint'], rng=rng, next_recipe=state['settings'],
                optimizer_momentum_indices=sorted(state['optimizer']['state']), saved_log=log)


def audit_cases(ab, batch, manifest, rows):
    from ab_results import read_records

    settings = manifest['settings']
    native = settings['mode'] == 'l40s'
    canonical_runs = ab.selected_plan(True, matrix=MATRIX)['runs']
    require(manifest['matrix'] == MATRIX and manifest['seeds'] == SEEDS and manifest['test_enabled'] is True
            and manifest['runs'] == canonical_runs and settings['mode'] in ('l40s', 'cpu-toy')
            and [(case['name'], case['method']) for case in manifest['cases']] == list(CASE_METHODS.items()),
            'expected all three seeds and both test-enabled controls')
    verify_loaded_data(ab, manifest, rows)

    files = {'fixed': ab.RESULT_FILES, 'backprop': ab.BACKPROP_FILES}
    saved = {}
    for entry in manifest['runs']:
        directory = batch / entry['path']
        require(directory.is_dir() and not directory.is_symlink(), f'missing seed directory: {directory}')
        for name in CASE_METHODS:
            path = entry['paths'][name]
            saved[path] = capture_case(batch / path, files[name])

    model = tuning.reference_model(ab, settings, SEEDS[0], native=native)
    seeds, reports = [], []
    for entry in manifest['runs']:
        seed = entry['seed']
        runtime_path = batch / entry['path'] / 'runtime.json'
        tuning.file_snapshot(runtime_path.parent, ('runtime.json',))
        runtime = read_json(runtime_path)
        require(not seeds or runtime == seeds[0]['runtime'], 'recorded seed runtimes differ')
        if native:
            require(all(runtime.get(key) == value for key, value in NATIVE_RUNTIME.items()),
                    f'seed {seed}: recorded runtime differs from the frozen L40S run')
        else:
            require(runtime == manifest['runtime_requirements'] and runtime['device'] == 'cpu'
                    and runtime['autocast'] is None and runtime['matmul_precision'] == 'high',
                    f'seed {seed}: runtime differs from the CPU toy manifest')

        ordered = (rows[0][ab.seed_order(seed, len(rows[0]))], *rows[1:])
        summaries, initial = {}, {}
        for case in manifest['cases']:
            name, method = case['name'], case['method']
            path = entry['paths'][name]
            folder = batch / path
            metadata = ab.case_metadata(manifest, case, seed, runtime)
            try:
                summary = ab.completed_case(folder, metadata, include_validation_checkpoints=True)
                records = read_records(folder)
                result = ab.read_json(folder / 'result.json')
                for row in records:
                    require(all(tuning.nonnegative(row[field]) for field in ('val_loss', 'train_loss')
                                if field in row), f"invalid loss at step {row['step']}")
                test = result['test_at_best_val']
                require(tuning.nonnegative(test) and summary['metrics']['test_at_best_val'] == test,
                        'invalid test_at_best_val')
                if method == 'dust':
                    evidence = audit_dust(ab, folder, metadata, ordered, model, records, result, native=native)
                    require(result['timing']['totals']['eval_seconds'] > 0, 'missing DUST evaluation time')
                else:
                    check_record_times(records)
                    evidence = dict(parameter_groups=ab.read_json(folder / 'config.json')['parameter_groups'])

                final = records[-1]
                work = {key: final[key] for key in WORK + (('direct_forwards',) if method == 'dust' else ())}
                initial[name] = records[0]['val_loss']
                reports.append(dict(
                    **saved[path], **evidence, seed=seed, case=name, path=path, updates=final['step'],
                    best_step=result['best_step'], best_val=result['best_val'], test_at_best_val=test,
                    test_identity=metadata['data']['test'], initial_val_loss=initial[name], work=work,
                    validation=[{key: row[key] for key in ('step', 'val_loss')}
                                for row in records if 'val_loss' in row],
                    timing=result['timing'],
                ))
                summaries[name] = {key: summary[key] for key in ('metrics', 'allocation_history')}
            except (OSError, KeyError, TypeError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
                raise ValueError(f'{folder}: {error}') from error
            print(f'Verified seed {seed} {name}', flush=True)
        require(initial['fixed'] == initial['backprop'],
                f'seed {seed}: controls recorded different initial validation losses')
        seeds.append(dict(seed=seed, runtime=runtime, order=entry['order'], cases=summaries))

    for report in reports:
        folder, name = batch / report['path'], report['case']
        require(capture_case(folder, files[name]) == saved[report['path']]
                and ab.result_hashes(folder, method=CASE_METHODS[name]) == report['checksums'],
                f'{folder}: case artifacts changed during audit')
    return seeds, reports


def audit_campaign(batch, data_dir, output, *, toy=False):
    require(not torch.cuda.is_available(), 'run the audit with CUDA hidden')
    require(batch.is_dir(), f'missing campaign: {batch}')
    require(not output.is_relative_to(batch) and (data_dir is None or not output.is_relative_to(data_dir)),
            'write the receipt outside the campaign and data directories')
    require(toy == (data_dir is None), 'supply a prepared data directory for the native audit only')
    names = ['manifest.json', *(f'seed-{seed}/runtime.json' for seed in SEEDS)]
    if not toy:
        names.append('launch.json')
        tuning.file_snapshot(batch, ('launch.json',))
        require(read_json(batch / 'launch.json') == dict(commit=COMMIT, seeds=SEEDS, matrix=MATRIX),
                'launch differs from the frozen full 10M campaign')
    before = tuning.metadata_snapshot(batch, names)
    manifest = read_json(batch / 'manifest.json')
    source = batch / 'source'
    source_before = verify_source(source, manifest['source'], toy=toy)
    ab = load_frozen_source(source)
    check_manifest(ab, manifest, toy=toy)
    if not toy:
        require(ab.validated_manifest(batch) == manifest, 'native manifest changed during audit')
        data_before = tuning.file_snapshot(data_dir, ('manifest.json', *ab.data_files(MATRIX)))
        require(ab.sha256(data_dir / 'manifest.json') == DATA_MANIFEST_SHA256,
                'prepared data manifest differs from the original')
    rows, identity = ab.load_data(manifest, data_dir)
    require(identity == manifest['data'], 'data identity differs from the manifest')
    seeds, reports = audit_cases(ab, batch, manifest, rows)
    summary = ab.summarize_campaign(manifest, seeds)
    require(tuning.metadata_snapshot(batch, names) == before
            and tuning.metadata_snapshot(source, source_before) == source_before,
            'campaign metadata or frozen source changed during audit')
    if not toy:
        require(tuning.file_snapshot(data_dir, data_before) == data_before
                and ab.verified_data(data_dir, MATRIX) == identity, 'prepared data changed during audit')
    ab.bind_json(output, dict(
        status='pass', matrix=MATRIX, mode=manifest['settings']['mode'],
        source=manifest['source'], source_files_sha256=SOURCE_FILES_SHA256, inputs=before,
        data=identity, loaded_data=manifest['loaded_data'], cases=reports, summary=summary,
        limits=('CPU inspection of saved tensors, test identity, and recorded metrics. '
                'Losses are values from the original run. Backprop provides best weights only.'),
    ))
    print(f'Verified all six controls and wrote {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('data_dir', type=Path, nargs='?')
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--toy', action='store_true', help='Verify a full CPU toy campaign')
    args = parser.parse_args()
    try:
        audit_campaign(args.campaign.resolve(), args.data_dir.resolve() if args.data_dir else None,
                       args.receipt.resolve(), toy=args.toy)
    except (OSError, KeyError, TypeError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
