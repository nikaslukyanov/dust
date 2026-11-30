"""Run a bounded two-rank Gloo or NCCL verification on one host."""
import argparse
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from hashlib import sha256
import json
from math import lcm
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
PREVIOUS_VERIFIER = ROOT / 'results/adaptive-multiplexing-verification'
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation'), str(ROOT / 'scripts'), str(PREVIOUS_VERIFIER)]

import dust
from checkpoint import descriptor_path, read_descriptor, validate_distributed_history
from run_metrics import TrainingLog, allocation, dust_update_cost, validate_completed_result
from toy import TOY_CONFIG, toy_data, toy_recipe
from verify_data import verify_data
from verify_functional import compare_exact, footprint, tensor_record, untimed, work_totals

WORLD, STEPS, BATCH, SEED = 2, 3, 2, 42
INTERRUPTED_STEP = 2
CHILD_TIMEOUT = 480
GROUP_TIMEOUT = timedelta(minutes=3)
CONTROLS = ('b-fixed', 'b-measure', 'd-fixed', 'd-measure')
ADAPTIVE = ('b-variance', 'b-agreement', 'd-variance', 'd-agreement')
EXITS = {'statistics': 0, **dict.fromkeys(CONTROLS, 0),
         **{f'{case}-{phase}': code for case in ADAPTIVE
            for phase, code in (('straight', 0), ('interrupted', -signal.SIGTERM), ('resumed', 0), ('reopened', 0))},
         'bad-payload': 1, 'failed-stage': 1, 'failed-publication': 1}
CHECKS = {'statistics', 'b-control', 'd-control', 'bad-payload', 'failed-stage', 'failed-publication', *ADAPTIVE}


@dataclass(frozen=True)
class Case:
    code: str | None
    options: dict | None

    @classmethod
    def named(cls, name):
        track, method = name.split('-')
        options = None
        if method != 'fixed':
            options = dict(policy='variance' if method == 'measure' else method,
                           interval=0 if method == 'measure' else 1,
                           budget='flops' if method == 'agreement' else 'draws',
                           objective='gradient', rate=1.0)
        return cls('hadamard' if track == 'd' else None, options)


def setup(data_dir):
    if data_dir is None:
        config, recipe = TOY_CONFIG, toy_recipe(scale=8)
        rows = toy_data(steps=STEPS, batch=BATCH, held_out=2)
    else:
        config = dust.GPTConfig()
        counts = [32, 32, 24, 24, 16, 16, 16, 16]
        recipe = replace(dust.recipe('1M', 256), writers=counts, hidden=counts.copy(),
                         hubs=[16, 16, 12, 12, 8, 8, 8, 8], embedding=16, head=64)
        rows = tuple(dust.load_sequences(data_dir / name, count, config.sequence_len)
                     for name, count in (('train_1M.pt', 61 * 8), ('val.pt', 8), ('test.pt', 8)))
    recipe = replace(recipe, local=dict.fromkeys(recipe.local, 4))
    train, val, test = rows
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + 1))
    used = train[order[:STEPS * BATCH]], val, test
    identity = dict(zip(('training', 'validation', 'test', 'order'), map(tensor_record, (*used, order))))
    return config, recipe, used, identity


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def source_files():
    paths = (SCRIPT, ROOT / 'dust.py', ROOT / 'model.py', ROOT / 'scripts/verify_data.py',
             PREVIOUS_VERIFIER / 'verify_functional.py', ROOT / 'tokenizer/tokenizer.json',
             *sorted((ROOT / 'new_implementation').glob('*.py')))
    return {str(path.relative_to(ROOT)): dust.file_hash(path) for path in paths}


def source_record(archive, expected):
    files = source_files()
    if archive is None:
        assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT), 'Use a clean checkout'
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
        return dict(commit=commit, files=files)
    assert dust.file_hash(archive) == expected, 'Source archive SHA-256 differs'
    with tarfile.open(archive) as source:
        for name, digest in files.items():
            with source.extractfile(name) as member:
                assert sha256(member.read()).hexdigest() == digest, f'Source archive differs at {name}'
        assert source.pax_headers.get('comment'), 'Expected a Git source archive'
        return dict(commit=source.pax_headers['comment'], archive=str(archive), sha256=expected, files=files)


def runtime(backend, rank):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    device = torch.device(f'cuda:{rank}' if backend == 'nccl' else 'cpu')
    info = dict(backend=backend, device=str(device), node=platform.node(), job=os.environ.get('SLURM_JOB_ID'),
                local_rank=int(os.environ['LOCAL_RANK']), rank=int(os.environ['RANK']),
                world=int(os.environ['WORLD_SIZE']), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                thread_environment={name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                matmul_precision=torch.get_float32_matmul_precision(),
                cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    if backend == 'nccl':
        assert torch.cuda.device_count() == WORLD and torch.distributed.is_nccl_available(), info
        torch.cuda.set_device(device)
        assert torch.cuda.is_bf16_supported(including_emulation=False), info
        info['gpu'] = torch.cuda.get_device_name(device)
        info['gpu_uuid'] = str(torch.cuda.get_device_properties(device).uuid)
    return device, info


def known_statistics(device, rank):
    estimator = dust.DUST.__new__(dust.DUST)
    estimator.world = WORLD
    estimator.nvtx_phases = False
    a, b = [((1., 2.), (2., 0.)), ((3., 0.), (1., 4.))][rank]
    a, b = (torch.tensor(values, device=device) for values in (a, b))
    estimator.split = {'writer': (torch.stack(((a - b).square().sum(), a.dot(b), a.dot(a), b.dot(b))), 4)}
    stats = estimator.split_statistics()
    vector_mean = dust.average_ranks(torch.tensor([1. + 2 * rank, 4. + 2 * rank], device=device)).tolist()
    return dict(stats=stats, vector_mean=vector_mean)


def child(specification, logs, directory, label, case_name, rank):
    spec = json.loads(specification.read_text())
    assert source_files() == spec['source']['files'], 'Child source differs'
    backend = spec['backend']
    device, info = runtime(backend, rank)
    runtime_path = logs / f'{label}.rank{rank}.runtime.json'
    write_json(runtime_path, info)
    torch.distributed.init_process_group(
        backend, init_method=(logs / f'{label}.rendezvous').as_uri(), rank=rank, world_size=WORLD,
        timeout=GROUP_TIMEOUT, **({'device_id': device} if backend == 'nccl' else {}),
    )
    try:
        if label == 'statistics':
            write_json(logs / f'{label}.rank{rank}.json', known_statistics(device, rank))
            return

        config, recipe, rows, identity = setup(Path(spec['data_dir']) if spec['data_dir'] else None)
        assert identity == spec['loaded_data'], 'Child inputs differ'
        case = Case.named(case_name)
        should_resume = label.endswith(('resumed', 'reopened')) or label in ('bad-payload', 'failed-stage', 'failed-publication')
        metadata = dict(case=asdict(case), backend=backend, recipe=asdict(recipe), data=identity)
        if label.endswith('interrupted'):
            original = dust.save_state

            def pause_after_save(*args, **kwargs):
                original(*args, **kwargs)
                assert kwargs['step'] == INTERRUPTED_STEP
                (logs / f'{label}.rank{rank}.ready').touch(exist_ok=False)
                while True:
                    signal.pause()

            dust.save_state = pause_after_save

        original_replace = Path.replace

        def replace_checkpoint(path, target):
            if ((label == 'failed-stage' and rank == 1 and str(target).endswith('.rank1'))
                    or (label == 'failed-publication' and rank == 0 and target == descriptor_path(directory / 'state.pt'))):
                raise OSError(f'injected {label}')
            return original_replace(path, target)

        with patch.object(Path, 'replace', replace_checkpoint):
            dust.train(config, recipe, *rows, directory, steps=STEPS, eval_interval=2, seed=SEED,
                       device=device, rank=rank, world=WORLD, batch_size=BATCH, checkpoint_interval=2,
                       resume=should_resume, multiplex=case.code, allocation=case.options, metadata=metadata,
                       echo=lambda line: print(line, flush=True))
    finally:
        torch.distributed.destroy_process_group()


def launch(spec, logs, directory, label, case_name, backend):
    processes = []
    commands = []
    starts = time.monotonic()
    try:
        for rank in range(WORLD):
            command = [sys.executable, '-IB', str(SCRIPT), '_rank', str(spec), str(logs), str(directory),
                       label, case_name, str(rank)]
            env = {**os.environ, 'RANK': str(rank), 'LOCAL_RANK': str(rank), 'WORLD_SIZE': str(WORLD),
                   'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            if backend == 'gloo':
                env['CUDA_VISIBLE_DEVICES'] = ''
            log = logs / f'{label}.rank{rank}.log'
            with log.open('x') as output:
                processes.append(subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env))
            commands.append(dict(rank=rank, argv=command, log=log.name, pid=processes[-1].pid))
        if EXITS[label] == -signal.SIGTERM:
            while not all((logs / f'{label}.rank{rank}.ready').is_file() for rank in range(WORLD)):
                assert all(process.poll() is None for process in processes), f'{label} exited before commit'
                if time.monotonic() - starts > CHILD_TIMEOUT:
                    raise TimeoutError(f'{label} timed out before commit')
                time.sleep(0.02)
            for process in processes:
                process.terminate()
        for process, command in zip(processes, commands):
            timeout = 15 if EXITS[label] < 0 else max(1, CHILD_TIMEOUT - (time.monotonic() - starts))
            command['exit_code'] = process.wait(timeout=timeout)
        return commands
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)


def read_run(path, step):
    state_file = path / 'state.pt'
    descriptor = read_descriptor(state_file, WORLD)
    assert descriptor['step'] == step
    states = []
    run_log = TrainingLog(None, world=WORLD)
    for rank, file in enumerate(descriptor['files']):
        payload = path / file['name']
        assert dust.file_hash(payload) == file['sha256']
        state = torch.load(payload, map_location='cpu', weights_only=True)
        assert (state['rank'], state['world'], state['step'], state['generation']) == (
            rank, WORLD, step, descriptor['generation'])
        validate_distributed_history(state['extra'], step, run_log)
        states.append(state)
    left, right = states
    for key in ('model', 'optimizer', 'allocator_state', 'settings'):
        compare_exact(left[key], right[key], key)
    for key in ('fingerprint', 'best', 'best_step'):
        compare_exact(left['extra'][key], right['extra'][key], key)
    compare_exact(untimed(left['extra']['history']), untimed(right['extra']['history']), 'rank history')
    assert not torch.equal(left['generator'], right['generator']), 'Ranks used the same perturbation RNG stream'
    assert left['optimizer']['state'] and right['extra']['best_state'] is None
    metrics = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in metrics] == list(range(step + 1))
    compare_exact(left['extra']['history'], [dict(step=0, val_loss=metrics[0]['val_loss']), *metrics[1:]],
                  'committed metrics')
    best = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    compare_exact(left['extra']['best_state'], best, 'committed best file')
    if step == STEPS:
        result = json.loads((path / 'result.json').read_text())
        compare_exact(left['extra']['history'], result['history'], 'result history')
        compare_exact(left['extra']['best'], result['best_val'], 'result best loss')
        compare_exact(left['extra']['best_step'], result['best_step'], 'result best step')
        validate_completed_result(result, left['extra'], world=WORLD, test_enabled=True)
    return states, metrics, descriptor


def comparable(states, *, measure_only=False):
    comparable_states = []
    for state in states:
        keys = ('model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'settings', 'step')
        if not measure_only:
            keys += ('allocator_state',)
        extra = state['extra']
        log = extra['log']
        comparable_states.append({**{key: state[key] for key in keys}, 'history': untimed(extra['history']),
                                  'best': extra['best_state'], 'totals': work_totals(log['totals']),
                                  'last_allocation': log['last_allocation']})
    return comparable_states


def check_training(config, recipe, case_name, states, metrics):
    case = Case.named(case_name)
    options = case.options
    cap = dust_update_cost(recipe, config, world=WORLD, batch=BATCH, multiplex=case.code is not None)
    active = recipe
    totals = dict.fromkeys(('flops', 'flops_executed', 'forward_equivalents', 'draws'), 0)
    for row in metrics[1:]:
        if 'allocation' in row:
            active = replace(active, **row['allocation'])
        quantum = WORLD * active.nrep
        assert all(count >= quantum and count % quantum == 0
                   for count in (*active.writers, *active.hidden, *active.hubs, active.embedding, *active.local.values()))
        assert active.head % (quantum * config.vocab_size // 256) == 0
        assert active.head == recipe.head and active.local == recipe.local
        if case.code:
            order = dust.code_length(2)
            assert active.writers == active.hidden
            assert all(count >= 2 * WORLD * order and count % (WORLD * lcm(active.nrep, order)) == 0
                       for count in active.writers)
        cost = dust_update_cost(active, config, world=WORLD, batch=BATCH, multiplex=case.code is not None)
        for key in totals:
            totals[key] += cost[key]
        compare_exact(totals, {key: row[key] for key in totals}, f'{case_name} work at step {row["step"]}')
        assert row['population'] == cost['population'] and row['direct_forwards'] == cost['direct_forwards']
        if options is not None and options['budget'] == 'flops':
            assert cost['flops'] <= cap['flops']
        else:
            assert cost['draws'] == cap['draws']
    assert metrics[1]['allocation'] == allocation(recipe)
    assert [row['step'] for row in metrics if 'allocation' in row] == [1] + [
        row['step'] + 1 for row in metrics[1:-1] if 'allocation_noise' in row]
    if options is None or not options['interval']:
        assert states[0]['settings'] == asdict(recipe)
        assert all('allocation_noise' not in row for row in metrics)
    else:
        assert any('allocation' in row for row in metrics[2:]), f'{case_name} never used a reallocation'
    return totals


def verify(args):
    output = args.output.resolve()
    work = args.work_dir.resolve() if args.work_dir else output / 'work'
    data_dir = args.data_dir.resolve() if args.data_dir else None
    assert (args.backend == 'nccl') == (data_dir is not None), 'NCCL verification requires --data-dir'
    archive = args.source_archive.resolve() if args.source_archive else None
    source = source_record(archive, args.source_sha256)
    torch.set_num_threads(1)
    files = (verify_data(data_dir, ROOT / 'tokenizer/tokenizer.json', ['train_1M.pt', 'val.pt', 'test.pt'])
             if data_dir else None)
    config, recipe, _, data = setup(data_dir)
    output.mkdir()
    work.mkdir()
    specification = output / 'specification.json'
    write_json(specification, dict(source=source, backend=args.backend, data_dir=str(data_dir) if data_dir else None,
                                   loaded_data=data, prepared_data=files, invocation=sys.orig_argv, world=WORLD,
                                   steps=STEPS, batch=BATCH, seed=SEED, checkpoint_interval=2,
                                   interrupted_step=INTERRUPTED_STEP, child_timeout_seconds=CHILD_TIMEOUT,
                                   model=asdict(config), recipe=asdict(recipe),
                                   cases={name: asdict(Case.named(name)) for name in (*CONTROLS, *ADAPTIVE)},
                                   expected_exit_codes=EXITS))
    proof = dict(status='incomplete', specification_sha256=dust.file_hash(specification), commands={}, checks={})
    if args.backend == 'nccl':
        proof['nvidia_smi'] = subprocess.check_output(['nvidia-smi', '-L'], text=True)

    def run(label, path, case='', error=None):
        outcomes = launch(specification, output, path, label, case, args.backend)
        proof['commands'][label] = outcomes
        assert [row['exit_code'] for row in outcomes] == [EXITS[label]] * WORLD, (label, outcomes)
        for row in outcomes:
            if error is not None:
                assert error in (output / row['log']).read_text(), row
            rank = row['rank']
            runtime_path = output / f'{label}.rank{rank}.runtime.json'
            info = json.loads(runtime_path.read_text())
            assert (info['rank'], info['local_rank'], info['world'], info['node']) == (
                rank, rank, WORLD, platform.node())
            assert info['intra_op'] == info['inter_op'] == 1 and info['backend'] == args.backend
            row['runtime'] = info
        if args.backend == 'nccl':
            assert len({row['runtime']['gpu_uuid'] for row in outcomes}) == WORLD

    def faults(path):
        checkpoint = descriptor_path(path / 'state.pt')
        record = read_descriptor(path / 'state.pt', WORLD)
        before = footprint(path)
        original = checkpoint.read_bytes()
        record['files'][1]['sha256'] = '0' * 64
        write_json(checkpoint, record)
        corrupt = footprint(path)
        try:
            run('bad-payload', path, 'd-variance', error='Checkpoint payload hash differs')
            assert footprint(path) == corrupt
            proof['checks']['bad-payload'] = corrupt
        finally:
            checkpoint.write_bytes(original)
        committed = {name: item['sha256'] for name, item in before.items()
                     if name == checkpoint.name or name in {entry['name'] for entry in record['files']}}
        for label in ('failed-stage', 'failed-publication'):
            run(label, path, 'd-variance', error=f'injected {label}')
            assert {name: dust.file_hash(path / name) for name in committed} == committed
            proof['checks'][label] = committed

    try:
        run('statistics', work)
        for rank in range(WORLD):
            actual = json.loads((output / f'statistics.rank{rank}.json').read_text())
            expected = dict(stats={'writer': dict(variance=25 / 8, signal=5 / 8,
                                                  cosine=5 / (14 * 21) ** 0.5, draws=8)},
                            vector_mean=[2., 5.])
            compare_exact(expected, actual, f'pooled statistics on rank {rank}')
        proof['checks']['statistics'] = expected
        for fixed, measured in zip(CONTROLS[::2], CONTROLS[1::2]):
            compared = []
            descriptors = {}
            for case in (fixed, measured):
                path = work / case
                run(case, path, case)
                states, metrics, descriptor = read_run(path, STEPS)
                check_training(config, recipe, case, states, metrics)
                compared.append(comparable(states, measure_only=True))
                descriptors[case] = descriptor
            label = fixed.replace('fixed', 'control')
            compare_exact(*compared, label)
            proof['checks'][label] = descriptors
        for case in ADAPTIVE:
            straight, recovered = work / f'{case}-straight', work / f'{case}-recovered'
            run(f'{case}-straight', straight, case)
            want_states, metrics, final = read_run(straight, STEPS)
            totals = check_training(config, recipe, case, want_states, metrics)
            run(f'{case}-interrupted', recovered, case)
            stopped_states, stopped_metrics, stopped = read_run(recovered, INTERRUPTED_STEP)
            check_training(config, recipe, case, stopped_states, stopped_metrics)
            assert not (recovered / 'result.json').exists()
            if case == 'd-variance':
                faults(recovered)
            run(f'{case}-resumed', recovered, case)
            got_states, metrics, restored = read_run(recovered, STEPS)
            check_training(config, recipe, case, got_states, metrics)
            compare_exact(comparable(want_states), comparable(got_states), case)
            test_losses = [json.loads((path / 'result.json').read_text())['test_at_best_val']
                           for path in (straight, recovered)]
            compare_exact(*test_losses, f'{case} held-out test')
            before = footprint(recovered)
            run(f'{case}-reopened', recovered, case)
            assert before == footprint(recovered), f'{case} changed files on completed reopen'
            proof['checks'][case] = dict(straight=final, stopped=stopped, resumed=restored, totals=totals,
                                         files=before)
        assert proof['commands'].keys() == EXITS.keys() and proof['checks'].keys() == CHECKS
        assert source_record(archive, args.source_sha256) == source
        proof['status'] = 'complete'
    finally:
        write_json(output / 'proof.json', proof)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_rank':
        spec, logs, directory, label, case, rank = sys.argv[2:]
        child(Path(spec), Path(logs), Path(directory), label, case, int(rank))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=('gloo', 'nccl'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--source-archive', type=Path)
    parser.add_argument('--source-sha256')
    args = parser.parse_args()
    if (args.source_archive is None) != (args.source_sha256 is None):
        parser.error('--source-archive and --source-sha256 must be supplied together')
    verify(args)


if __name__ == '__main__':
    main()
