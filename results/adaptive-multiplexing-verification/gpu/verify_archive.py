"""Audit the compact evidence for L40S job 14167997."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
import gzip
import hashlib
from importlib import import_module
import io
import json
import math
from pathlib import Path
import re
import shlex
import sys
import tarfile
from tempfile import TemporaryDirectory


INVENTORY_SHA = '2755854cbe87dd9bcb109186bde2940451311b176b4afdbd9f3c9ba99574a014'
SOURCE_SHA = '3c681e60550665351414abdecb527fce1aba8837503c551f04e0300f4a2b0876'
COMMIT = '641104c419ed27e42cb03987d17343f3dcb006df'
JOB = '14167997'
NODE = 'ins061'
BATCH = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/d-functional-641104c-20261129'
DATA = '/insomnia001/home/pts2125/hpml/dust/data'
SOURCE_SCRIPT = 'results/adaptive-multiplexing-verification/verify_functional.py'

CONTROLS = ('hadamard', 'rademacher')
POLICIES = ('variance-draws', 'agreement-flops')
REJECTIONS = {
    'bad-tied-count': ('coded.0', 'The checkpoint count for coded.0 violates its minimum or quantum'),
    'bad-next-recipe': ('embedding', 'The checkpoint settings disagree with the allocation for the next step'),
}
MEASUREMENT_CASES = tuple(f'{code}-d0' for code in CONTROLS)
REQUIRED_CHECKS = {'frozen', *MEASUREMENT_CASES, *POLICIES, *REJECTIONS}
EXITS = {
    **dict.fromkeys(('frozen', *MEASUREMENT_CASES, *(f'{code}-c' for code in CONTROLS)), 0),
    **{f'{policy}-{stage}': status for policy in POLICIES
       for stage, status in (('straight', 0), ('interrupted', -15), ('resumed', 0), ('reopened', 0))},
    **dict.fromkeys(REJECTIONS, 1),
}
WORK = ('flops', 'flops_executed', 'forward_equivalents', 'draws')
DIGEST = re.compile(r'[0-9a-f]{64}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finite_float(value):
    number = float(value)
    assert math.isfinite(number), f'Non-finite JSON number {value}'
    return number


def decode(text):
    return json.loads(text, parse_float=finite_float, parse_constant=finite_float)


def inventory(text):
    return {name: digest for digest, name in (line.split('  ', 1) for line in text.splitlines())}


def verify_inventory(root):
    path = root / 'inventory.sha256'
    assert sha(path.read_bytes()) == INVENTORY_SHA, 'Inventory SHA-256 differs'
    files = inventory(path.read_text())
    assert {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()} == {
        'inventory.sha256', *files,
    }, 'Inventory member roster differs'
    for name, digest in files.items():
        assert sha((root / name).read_bytes()) == digest, f'Archive member SHA-256 differs at {name}'
    remote = inventory((root / 'remote-inventory.sha256').read_text())
    local_only = {'remote-inventory.sha256', 'source.tar.gz', 'slurm-accounting.txt', 'submission.txt'}
    assert remote == {'source.tar': SOURCE_SHA, **{name: files[name] for name in files.keys() - local_only}}, (
        'Native inventory differs from archived members'
    )
    return files


def check_protocol(specification):
    assert specification['source']['commit'] == COMMIT, 'Unexpected source commit'
    assert specification['source']['sha256'] == SOURCE_SHA, 'Unexpected source SHA-256'
    assert specification['source']['archive'] == f'{BATCH}/source.tar', 'Unexpected source path'
    assert specification['spec'] == dict(
        device='cuda', data_dir=DATA, seed=42, steps=3, eval_interval=2, batch_size=8, real_eval_rows=8,
    ), 'Unexpected experiment specification'
    assert specification['model'] == dict(
        sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8, n_embd=512, window_pattern='SSSL',
    ), 'Unexpected model configuration'
    writers = [28, 24, 12, 8, 8, 8, 8, 8]
    assert specification['recipe'] == dict(
        writers=writers, hidden=writers, hubs=[6, 6, 6, 4, 4, 4, 4, 4], embedding=10,
        head=1024, local=dict(q=2, v=20, gate=6, k=12, ve=8), nrep=2, lr=0.25, momentum=0.95, gamma=0.98,
    ), 'Unexpected starting recipe'
    assert specification['mode'] == 'functional verification'
    assert specification['execution'] == 'cached-suffix' and specification['checkpoint_interval'] == 1


def extract_source(root, source, directory):
    archive = gzip.decompress((root / 'source.tar.gz').read_bytes())
    assert sha(archive) == SOURCE_SHA, 'Uncompressed source SHA-256 differs'
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
        assert tar.pax_headers.get('comment') == COMMIT, 'Source tar Git commit differs'
        for name, expected in source['files'].items():
            with tar.extractfile(name) as member:
                data = member.read()
            assert sha(data) == expected, f'Source file SHA-256 differs at {name}'
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    assert (directory / SOURCE_SCRIPT).read_bytes() == (root / 'proof/verify_functional.py').read_bytes(), (
        'Native verifier differs from the source snapshot'
    )


def check_proof_roster(proof):
    assert proof['status'] == 'pass' and 'failure' not in proof, 'GPU proof is incomplete'
    assert proof['checks'].keys() == REQUIRED_CHECKS, 'Required checks differ'
    assert {name: entry['exit_code'] for name, entry in proof['commands'].items()} == EXITS, 'Required commands differ'
    assert proof['checks']['frozen'] == 'frozen.json', 'Frozen proof reference differs'


def check_receipts(root, proof, specification, files):
    launch = decode((root / 'launch.json').read_text())
    assert (launch['commit'], launch['source_archive_sha256'], launch['output']) == (COMMIT, SOURCE_SHA, BATCH)
    assert launch['command'] == specification['invocation'], 'Launch invocation differs'
    assert launch['sbatch_argv'] == [
        'sbatch', '--parsable', f'--output={BATCH}/job-%j.log', f'{BATCH}/verify.sbatch',
        BATCH, str(Path(DATA).parent),
    ], 'Slurm submission differs'
    assert inventory((root / 'inputs.sha256').read_text()) == {
        'source.tar': SOURCE_SHA, **{name: files[name] for name in ('launch.json', 'verify.sbatch')},
    }
    assert (root / 'submission.txt').read_text().strip() == JOB
    accounting = [line.split('|') for line in (root / 'slurm-accounting.txt').read_text().splitlines()]
    assert [row[0] for row in accounting] == [JOB, f'{JOB}.batch', f'{JOB}.extern']
    for row in accounting:
        assert row[2:6] == ['COMPLETED', '0:0', '249', '12'] and row[8] == NODE, row
        assert 'gres/gpu:l40s=1' in row[7].split(','), row
    assert '#SBATCH --cpus-per-task=8' in (root / 'verify.sbatch').read_text().splitlines()
    assert (root / 'environment.txt').read_text().splitlines()[:3] == [
        f'Slurm job {JOB}', 'Allocated CPU threads 11', NODE,
    ]
    for smi in (proof['nvidia_smi'], (root / 'nvidia-smi.txt').read_text()):
        assert 'NVIDIA L40S' in smi and 'Driver Version: 550.54.14' in smi
    job_log = (root / f'job-{JOB}.log').read_text().splitlines()
    runtime = dict(
        device='cuda:0', node=NODE, job=JOB, python='3.11.5', torch='2.10.0+cu128', gpu='NVIDIA L40S',
        cuda='12.8', deterministic=True, warn_only=False, matmul_precision='high', autocast='bfloat16',
        cublas_workspace_config=':4096:8', matmul_tf32=True, cudnn_tf32=True,
        thread_environment=dict(OMP_NUM_THREADS='11', MKL_NUM_THREADS='11'),
        torch_threads=dict(intra_op=11, inter_op=80),
    )
    assert Counter(job_log[3:]) == Counter(shlex.join(entry['argv']) for entry in proof['commands'].values())
    for name, command in proof['commands'].items():
        assert type(command['pid']) is int and command['pid'] > 0
        assert command['log'] == f'{name}.log'
        lines = (root / 'proof' / command['log']).read_text().splitlines()
        parent = launch['command'][:3]
        stem, _, stage = name.rpartition('-')
        case = stem if stem in POLICIES else name
        directory = f'{stem}-resumed' if stem in POLICIES and stage != 'straight' else name
        path = f'{BATCH}/cases/{directory}'
        if name == 'frozen':
            expected = [*parent, '_frozen', f'{BATCH}/proof/specification.json', f'{BATCH}/proof/frozen.json']
        else:
            expected = [*parent, '_train', f'{BATCH}/proof/specification.json', path, '--case',
                        'variance-draws' if name in REJECTIONS else case]
            if stage == 'interrupted':
                expected.extend(('--marker', f'{BATCH}/cases/{stem}.ready'))
            if stage in ('resumed', 'reopened') or name in REJECTIONS:
                expected.append('--resume')
        assert command['argv'] == expected and lines[0] == shlex.join(expected), f'{name}: child invocation differs'
        assert decode(lines[1]) == runtime, f'{name}: child runtime differs'
        if stage in ('resumed', 'reopened'):
            step = 1 if stage == 'resumed' else 3
            assert lines[2].startswith(f'Resuming {path} at step {step} of 3, best val '), name
        if name in REJECTIONS:
            _, error = REJECTIONS[name]
            traceback = lines.index('Traceback (most recent call last):')
            assert [line for line in lines[traceback + 1:] if line and not line[0].isspace()] == [f'ValueError: {error}']
    return runtime


def check_data(specification):
    data = specification['data']
    assert DIGEST.fullmatch(data['manifest_sha256'])
    assert data['tokenizer_sha256'] == specification['source']['files']['tokenizer/tokenizer.json']
    assert data['files'].keys() == {'train_1M.pt', 'val.pt', 'test.pt'}
    assert all(DIGEST.fullmatch(digest) for digest in data['files'].values())
    shapes = dict(train_unpermuted=[488, 2049], train_order=[488], train=[488, 2049],
                  validation=[8, 2049], test=[8, 2049])
    assert data['loaded'].keys() == shapes.keys()
    for name, shape in shapes.items():
        record = data['loaded'][name]
        assert record.keys() == {'dtype', 'shape', 'sha256'}
        assert record['dtype'] == 'torch.int64' and record['shape'] == shape
        assert DIGEST.fullmatch(record['sha256'])


def check_tensors(label, records, frozen_tensors):
    rng = {'state.cuda_rng[0]': [16], 'state.generator': [16], 'state.torch_rng': [5056]}
    groups = ('best', 'state.model', 'state.extra.best_state')
    model = {key: value for key, value in frozen_tensors.items() if key not in ('cos', 'sin')}
    expected = {f'{label}.{group}.{name}': (value['dtype'], value['shape'])
                for group in groups for name, value in model.items()}
    expected.update({f'{label}.{name}': ('torch.uint8', shape) for name, shape in rng.items()})
    momentum = {f'{label}.state.optimizer.state.{i}.momentum_buffer' for i in range(len(model))}
    assert records.keys() == expected.keys() | momentum, f'{label}: incomplete training tensor roster'
    for name, record in records.items():
        assert record.keys() == {'dtype', 'shape', 'sha256', 'max_abs_diff'}, name
        assert type(record['max_abs_diff']) is int and record['max_abs_diff'] == 0, name
        assert DIGEST.fullmatch(record['sha256']), name
        assert all(type(n) is int and n > 0 for n in record['shape']), name
        if name in expected:
            assert (record['dtype'], record['shape']) == expected[name], name
    observed = Counter((records[name]['dtype'], tuple(records[name]['shape'])) for name in momentum)
    assert observed == Counter((value['dtype'], tuple(value['shape'])) for value in model.values()), (
        f'{label}: momentum tensor shapes or dtypes differ'
    )
    for name in model:
        assert records[f'{label}.best.{name}'] == records[f'{label}.state.extra.best_state.{name}'], name


def read_case(root, name):
    case = root / 'cases' / name
    meta = decode((case / 'config.json').read_text())
    rows = [decode(line) for line in (case / 'metrics.jsonl').read_text().splitlines()]
    result = decode((case / 'result.json').read_text()) if name not in REJECTIONS else None
    return meta, rows, result


def history(native, name, rows, result, settings, update_cost, case, starting):
    assert [row['step'] for row in rows] == [0, 1, 2, 3], name
    assert all('val_loss' in row for row in rows), name
    best = min(rows, key=lambda row: row['val_loss'])
    native.compare_exact((best['step'], best['val_loss']), (result['best_step'], result['best_val']), name)
    initial = {key: getattr(settings, key) for key in native.ALLOCATION_FIELDS}
    native.compare_exact(initial, rows[1]['allocation'], name)
    untimed = native.untimed(rows)
    expected_history = [{'step': 0, 'val_loss': rows[0]['val_loss']}, *untimed[1:]]
    native.compare_exact(expected_history, native.untimed(result['history']), f'{name} result history')
    work = dict(flops=0.0, flops_executed=0.0, forward_equivalents=0.0, draws=0)
    native.compare_exact(work, {key: rows[0][key] for key in WORK}, f'{name} step 0 work')
    used = settings
    for step, row in enumerate(rows[1:], start=1):
        if 'allocation' in row:
            assert row['allocation'].keys() == initial.keys(), name
            used = replace(used, **row['allocation'])
        assert used.writers == used.hidden and all(n >= 8 and n % 4 == 0 for n in used.writers), name
        assert all(n >= 4 and n % 2 == 0 for n in (*used.hubs, used.embedding)), name
        cost = update_cost(used)
        for key in WORK:
            work[key] += cost[key]
        native.compare_exact(work, {key: row[key] for key in WORK}, f'{name} step {step} work')
        assert all(cost[key] == row[key] for key in ('population', 'direct_forwards')), name
        if case.budget == 'draws':
            assert cost['draws'] == starting['draws'], name
        else:
            assert cost['flops'] <= starting['flops'], name
    changes = [row['step'] for row in rows[1:] if 'allocation_noise' in row]
    assert changes == [row['step'] for row in rows[1:] if 'allocation_agreement' in row], name
    assert [row['step'] for row in rows[1:] if 'allocation' in row] == [1, *(step + 1 for step in changes if step < 3)]
    assert not changes or case.interval == 1, name
    native.compare_exact(work, native.work_totals(result['timing']['totals']), f'{name} result work')
    return dict(history=untimed, work=work, test_at_best_val=result['test_at_best_val'])


def check_footprint(files, name, fingerprint, stage):
    compact = {'config.json', 'metrics.jsonl'}
    if stage != 'rejected':
        compact.add('result.json')
    assert fingerprint.keys() == {'best.pt', 'state.pt', *compact}, name
    for record in fingerprint.values():
        assert record.keys() == {'sha256', 'mtime_ns'} and DIGEST.fullmatch(record['sha256']), name
        assert type(record['mtime_ns']) is int and record['mtime_ns'] > 0, name
    if stage == 'before':
        compact.remove('result.json')
    for member in compact:
        assert fingerprint[member]['sha256'] == files[f'cases/{name}/{member}'], f'{name} {member} footprint differs'


def check_cases(root, native, specification, checks, files):
    spec = native.Spec(**specification['spec'])
    config, settings = spec.setup()
    native.compare_exact(asdict(config), specification['model'], 'model configuration')
    native.compare_exact(asdict(settings), specification['recipe'], 'starting recipe')
    native.compare_exact(
        [dict(**asdict(case), allocation=case.allocation()) for case in native.CASES],
        specification['cases'], 'case specification',
    )
    assert (REQUIRED_CHECKS, EXITS) == (native.REQUIRED_CHECKS, native.REQUIRED_EXITS)
    assert specification['comparisons']['step_timers'] == sorted(native.TIMERS)
    assert specification['comparisons']['step_memory'] == sorted(native.MEMORY)
    update_cost = partial(native.dust_update_cost, config=config, batch=spec.batch_size, multiplex=True)
    starting = update_cost(settings)
    native.compare_exact(starting, specification['starting_cost'], 'starting cost')
    assert (starting['population'], starting['draws']) == (256, 1616)

    frozen_path = root / 'proof/frozen.json'
    native.frozen_result(frozen_path, spec, config, settings)
    frozen = decode(frozen_path.read_text())
    runs = {}
    for case in native.CASES:
        label = case.name
        names = [f'{label}-{mode}' for mode in ('straight', 'resumed')] if case.interval else [label]
        observed = []
        for name in names:
            meta, rows, result = read_case(root, name)
            assert meta['spec'] == specification['spec'] and meta['recipe'] == specification['recipe'], name
            assert meta['case'] == asdict(case), name
            if case.policy is not None:
                effective = meta['adaptive_multiplexing']
                allocator = native.dust.make_allocator(
                    None, None, config, settings, batch_size=spec.batch_size, world=1,
                    multiplex=case.code, **case.allocation(),
                )
                native.compare_exact(allocator.layout(), {key: effective[key] for key in allocator.layout()}, name)
                assert effective['requested_recipe'] == effective['effective_recipe'] == asdict(settings), name
                expected = dict(code_kind=case.code, budget_kind=case.budget, policy=case.policy,
                                interval=case.interval, rate=1.0, ema=0.7, objective='gradient')
                native.compare_exact(expected, {key: effective[key] for key in expected}, name)
                native.compare_exact(checks[label]['effective'], effective, f'{name} effective recipe')
            observed.append(history(native, name, rows, result, settings, update_cost, case, starting))

        if case.policy is not None:
            native.compare_exact(checks[label]['metrics'], observed[-1]['history'], f'{label} proof history')
            check_tensors(label, checks[label]['tensors'], frozen['model_and_buffers'])
        if case.interval:
            native.compare_exact(*observed, f'{label} recovery')
            check = checks[label]
            step = check['interrupted_step']
            assert step == 1, f'{label}: wrong interruption step'
            saved = check['checkpoint_on_interrupt']
            initial_counts = allocator.counts.copy()
            allocator.load_state_dict(saved['allocator'])
            assert allocator.variance.keys() == allocator.signal.keys() == allocator.counts.keys(), label
            assert allocator.counts != initial_counts, label
            assert asdict(allocator.recipe(settings)) == saved['settings'], label
            applied = replace(settings, **rows[step + 1]['allocation'])
            assert asdict(applied) == saved['settings'], f'{label}: next update used a different recipe'
            for key, values in (('allocation_noise', allocator.sigmas()), ('allocation_agreement', allocator.agreement())):
                native.compare_exact(values, rows[step][key], f'{label} restored {key}')
            interrupted_log = (root / f'proof/{label}-interrupted.log').read_text().splitlines()[2:]
            native.compare_exact(
                native.untimed([decode(line) for line in interrupted_log]),
                observed[-1]['history'][:step + 1], f'{label} interrupted history',
            )
            allocator.counts = initial_counts
            assert allocator.update(step) and asdict(allocator.recipe(settings)) == saved['settings'], label

            before, after = (check['reopened'][stage] for stage in ('before', 'after'))
            check_footprint(files, names[-1], before, stage='before')
            check_footprint(files, names[-1], after, stage='after')
            for member in ('state.pt', 'best.pt', 'config.json', 'metrics.jsonl'):
                assert before[member]['sha256'] == after[member]['sha256'], f'{label} reopened {member}'
        runs[label] = observed[-1]

    for code in CONTROLS:
        native.compare_exact(runs[f'{code}-c'], runs[f'{code}-d0'], f'{code} interval-zero control')
    check_rejections(root, native, checks, files)
    return {name: runs[name]['work'] for name in (*MEASUREMENT_CASES, *POLICIES)}


def check_rejections(root, native, checks, files):
    interrupted = checks['variance-draws']
    saved = interrupted['checkpoint_on_interrupt']
    for name, (key, error) in REJECTIONS.items():
        record = checks[name]
        assert record['key'] == key and record['error'] == error, name
        original = saved['allocator']['counts'][key] if key == 'coded.0' else saved['settings'][key]
        assert (record['original'], record['mutated']) == (original, original + 1), name
        assert DIGEST.fullmatch(record['original_state_sha256']), name
        assert record['original_state_sha256'] != record['files']['state.pt']['sha256'], name
        check_footprint(files, name, record['files'], stage='rejected')
        _, rows, _ = read_case(root, name)
        native.compare_exact(interrupted['metrics'][:interrupted['interrupted_step'] + 1], native.untimed(rows), name)


def verify(root):
    files = verify_inventory(root)
    proof = decode((root / 'proof/proof.json').read_text())
    specification = decode((root / 'proof/specification.json').read_text())
    assert proof['specification_sha256'] == files['proof/specification.json']
    check_protocol(specification)
    check_proof_roster(proof)
    runtime = check_receipts(root, proof, specification, files)
    check_data(specification)
    with TemporaryDirectory() as directory:
        source = Path(directory)
        extract_source(root, specification['source'], source)
        sys.path.insert(0, str((source / SOURCE_SCRIPT).parent))
        native = import_module('verify_functional')
        work = check_cases(root, native, specification, proof['checks'], files)
    return dict(status='pass', job=JOB, source_commit=COMMIT, source_sha256=SOURCE_SHA,
                inventory_sha256=INVENTORY_SHA, files=len(files), checks=sorted(REQUIRED_CHECKS),
                child_exits=dict(sorted(EXITS.items())), runtime=runtime, final_work=work)


def main():
    if not __debug__:
        raise SystemExit('Archive verification requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=Path(__file__).resolve().parent / 'archive')
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
