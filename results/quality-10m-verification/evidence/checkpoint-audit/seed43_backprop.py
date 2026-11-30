"""Verify the native 10M seed 43 backprop checkpoint for quality evaluation."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


SEED = 43
SEED_DIRECTORY = 'seed-43'
CASE_DIRECTORY = 'seed-43/backprop'


def inspect_case(audit, ab, batch, manifest, runtime):
    from ab_results import read_records

    case = next(case for case in manifest['cases'] if case['name'] == 'backprop')
    folder = batch / CASE_DIRECTORY
    before = audit.capture_case(folder, ab.BACKPROP_FILES)
    metadata = ab.case_metadata(manifest, case, SEED, runtime)
    checked = ab.completed_case(folder, metadata)
    records = read_records(folder)
    result = ab.read_json(folder / 'result.json')
    audit.check_record_times(records)
    for row in records:
        audit.require(all(audit.tuning.nonnegative(row[key]) for key in ('train_loss', 'val_loss') if key in row),
                      f"invalid loss at step {row['step']}")
    test = result['test_at_best_val']
    audit.require(audit.tuning.nonnegative(test) and checked['metrics']['test_at_best_val'] == test,
                  'invalid recorded test loss')
    audit.require(audit.capture_case(folder, ab.BACKPROP_FILES) == before
                  and ab.result_hashes(folder, method='backprop') == before['checksums'],
                  'backprop case changed during audit')
    return dict(**before, seed=SEED, case='backprop', path=CASE_DIRECTORY, updates=records[-1]['step'],
                best_step=result['best_step'], best_val=result['best_val'], test_at_best_val=test,
                test_identity=metadata['data']['test'], seed_order=metadata['data']['order'],
                validation=[dict(step=row['step'], val_loss=row['val_loss'])
                            for row in records if 'val_loss' in row],
                timing=result['timing'])


def verify(audit, batch, data, receipt):
    require = audit.require
    tune = audit.tuning
    require(not torch.cuda.is_available(), 'run with CUDA hidden')
    require(batch.is_dir() and (batch / SEED_DIRECTORY).is_dir() and not (batch / SEED_DIRECTORY).is_symlink(),
            'missing native seed directory')
    require(not receipt.is_relative_to(batch) and not receipt.is_relative_to(data),
            'write the receipt outside the campaign and prepared data directories')
    inputs = ('launch.json', 'manifest.json', f'{SEED_DIRECTORY}/runtime.json')
    before = tune.metadata_snapshot(batch, inputs)
    launch = dict(commit=audit.COMMIT, seeds=audit.SEEDS, matrix=audit.MATRIX)
    require(audit.read_json(batch / 'launch.json') == launch, 'launch differs from the frozen controls campaign')

    manifest = audit.read_json(batch / 'manifest.json')
    source = batch / 'source'
    source_before = audit.verify_source(source, manifest['source'], toy=False)
    ab = audit.load_frozen_source(source)
    audit.check_manifest(ab, manifest, toy=False)
    require(ab.validated_manifest(batch) == manifest, 'native manifest changed during audit')

    data_before = tune.file_snapshot(data, ('manifest.json', *ab.data_files(audit.MATRIX)))
    require(ab.sha256(data / 'manifest.json') == audit.DATA_MANIFEST_SHA256,
            'prepared data manifest differs from the original')
    rows, identity = ab.load_data(manifest, data)
    require(identity == manifest['data'], 'data identity differs from the manifest')
    audit.verify_loaded_data(ab, manifest, rows)

    runtime = audit.read_json(batch / f'{SEED_DIRECTORY}/runtime.json')
    require(all(runtime.get(key) == value for key, value in audit.NATIVE_RUNTIME.items()),
            'seed 43 runtime differs from the frozen L40S run')
    report = inspect_case(audit, ab, batch, manifest, runtime)
    require(report['updates'] == 610, 'expected all 610 backprop updates')
    require(tune.metadata_snapshot(batch, inputs) == before
            and tune.metadata_snapshot(source, source_before) == source_before,
            'metadata or frozen source changed during audit')
    require(tune.file_snapshot(data, data_before) == data_before and ab.verified_data(data, audit.MATRIX) == identity,
            'prepared data changed during audit')

    ab.bind_json(receipt, dict(
        status='pass', scope='single-backprop-checkpoint-provenance', matrix=audit.MATRIX, mode='l40s',
        source=manifest['source'], source_files_sha256=audit.SOURCE_FILES_SHA256, inputs=before, runtime=runtime,
        data=identity, loaded_data=manifest['loaded_data'], verified_case=report,
        limits=('CPU inspection of one saved best checkpoint and its original run metrics. '
                'The receipt covers only seed 43 backprop.'),
    ))
    print(f'Verified native seed 43 backprop checkpoint and wrote {receipt}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path, help='Path to results/final-controls-verification/audit.py')
    parser.add_argument('campaign', type=Path)
    parser.add_argument('prepared_data', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    try:
        spec = spec_from_file_location('final_controls_audit', args.audit.resolve())
        audit = module_from_spec(spec)
        spec.loader.exec_module(audit)
        verify(audit, args.campaign.resolve(), args.prepared_data.resolve(), args.receipt.resolve())
    except (OSError, KeyError, TypeError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
