"""Exercise checkpoint publication with two real Gloo processes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dust
from dust import DUST, average_ranks, make_model, recipe, train
from allocation import Allocator
from checkpoint import load_state, read_distributed_state, save_state, validate_distributed_history
from run_metrics import TrainingLog, validate_completed_result
from toy import TOY_CONFIG, toy_data, toy_recipe


POOLED_STATISTICS = {
    'writer': dict(variance=25 / 8, signal=5 / 8, cosine=5 / (14 * 21) ** 0.5, draws=8),
}


def run_ranks(directory, action, exits=(0, 0)):
    processes = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            for rank in range(2):
                command = [sys.executable, '-IB', __file__, str(directory), action, str(rank)]
                processes.append(subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            futures = [executor.submit(process.communicate, timeout=40) for process in processes]
            outcomes = [(future.result()[0], process.returncode) for process, future in zip(processes, futures)]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    assert [code for _, code in outcomes] == list(exits), outcomes
    return [output for output, _ in outcomes]


def test_coherent_checkpoint_generation(tmp_path):
    run_ranks(tmp_path, 'generation')
    before = footprint(tmp_path)
    logs = run_ranks(tmp_path, 'crash', exits=(1, 23))
    assert 'RuntimeError' in logs[0] and ('peer' in logs[0] or 'Timed out' in logs[0])
    after = footprint(tmp_path)
    assert {name: after[name] for name in before} == before
    run_ranks(tmp_path, 'recover')


def test_pooled_split_statistics(tmp_path):
    run_ranks(tmp_path, 'statistics')


def test_verifier_pooled_split_statistics(tmp_path):
    run_ranks(tmp_path, 'verifier-statistics')


@pytest.mark.parametrize('section', ['file', 'generator', 'model', 'optimizer', 'allocator'])
def test_public_checkpoint_rejects_before_restoring_either_rank(tmp_path, section):
    run_ranks(tmp_path, f'load-{section}')


@pytest.mark.parametrize('mode', ['descriptor', 'supplied'])
def test_public_checkpoint_rejects_incompatible_optimizer(tmp_path, mode):
    run_ranks(tmp_path, f'optimizer-{mode}')


@pytest.mark.parametrize('population', [256, 1024])
def test_stock_recipe_rejects_two_ranks(population):
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    with pytest.raises(ValueError, match='Population/chunk size is incompatible with this GPU count'):
        DUST(model, recipe('1M', population), world=2)


def test_train_reopens_only_valid_distributed_state(tmp_path):
    run_ranks(tmp_path, 'train')
    output = tmp_path / 'training'
    before = footprint(output)
    run_ranks(tmp_path, 'resume')
    assert footprint(output) == before

    descriptor = output / 'state.pt.distributed.json'
    descriptor_original = descriptor.read_bytes()
    record = json.loads(descriptor.read_text())
    entry = record['files'][1]
    payload = output / entry['name']
    original = payload.read_bytes()

    def rejects(section):
        rejected = footprint(output)
        run_ranks(tmp_path, f'reject-{section}')
        assert footprint(output) == rejected

    payload.unlink()
    rejects('missing')
    payload.write_bytes(original)
    descriptor.write_text('}')
    rejects('descriptor')
    descriptor.write_text(json.dumps({**record, 'world': 4}))
    rejects('world')
    descriptor.unlink()
    for rank, file in enumerate(record['files']):
        os.link(output / file['name'], output / f'state.pt.rank{rank}')
    rejects('legacy')
    for rank in range(2):
        (output / f'state.pt.rank{rank}').unlink()
    descriptor.write_bytes(descriptor_original)
    metrics = output / 'metrics.jsonl'
    raw_metrics = metrics.read_bytes()
    first, tail = raw_metrics.split(b'\n', maxsplit=1)
    metrics.write_bytes(json.dumps({**json.loads(first), 'val_loss': 100.0}).encode() + b'\n' + tail)
    rejects('metrics')
    metrics.write_bytes(raw_metrics)

    for section in ('identity', 'model', 'optimizer', 'generator', 'history', 'shared',
                    'phase-shape', 'phase-name', 'phase-value'):
        state = torch.load(payload, weights_only=True)
        if section == 'identity':
            state['rank'] = 0
        if section == 'model':
            state['model']['resid_lambdas'] = torch.zeros(1)
        if section == 'optimizer':
            state['optimizer']['state'].pop(next(iter(state['optimizer']['state'])))
        if section == 'generator':
            state['generator'] = torch.zeros(1, dtype=torch.uint8)
        if section == 'history':
            state['extra']['history'] = []
        if section == 'shared':
            state['model']['resid_lambdas'] += 1
        if section == 'phase-shape':
            state['extra']['history'][1]['phase_seconds'] = 'garbled'
        if section == 'phase-name':
            state['extra']['history'][1]['phase_seconds']['unknown'] = 1.0
        if section == 'phase-value':
            state['extra']['history'][1]['phase_seconds']['head'] = -1.0
        torch.save(state, payload)
        entry['sha256'] = sha256(payload.read_bytes()).hexdigest()
        descriptor.write_text(json.dumps(record))
        rejects(section)
        payload.write_bytes(original)
    descriptor.write_bytes(descriptor_original)


@pytest.fixture(scope='module')
def completed_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp('completed-distributed')
    run_ranks(directory, 'train')
    return directory / 'training'


@pytest.mark.parametrize('section', ['timing', 'timing-value', 'timing-history', 'checkpoint-duration',
                                    'test-loss', 'short-result'])
def test_completed_resume_rejects_corrupt_result(tmp_path, completed_run, section):
    output = tmp_path / 'training'
    shutil.copytree(completed_run, output)
    path = output / 'result.json'
    result = json.loads(path.read_text())
    if section == 'short-result':
        result = {'history': result['history'][:1]}
    elif section == 'test-loss':
        result['test_at_best_val'] = -1.0
    elif section == 'timing':
        result['timing'] = {}
    elif section == 'timing-value':
        result['timing']['elapsed_seconds'] = float('inf')
    elif section == 'checkpoint-duration':
        timing = result['timing']
        timing['totals']['checkpoint_seconds'] = timing['elapsed_seconds']
    else:
        result['timing']['host_median_ms'] += 1
    path.write_text(json.dumps(result))
    before = footprint(output)
    run_ranks(tmp_path, 'reject-result')
    assert footprint(output) == before


@pytest.mark.parametrize('section', ['elapsed-reversal', 'short-row', 'late-row', 'duration-sum',
                                    'peak-memory', 'allocation-duration'])
def test_completed_resume_rejects_inconsistent_timing(tmp_path, completed_run, section):
    output = tmp_path / 'training'
    shutil.copytree(completed_run, output)
    descriptor = output / 'state.pt.distributed.json'
    record = json.loads(descriptor.read_text())
    path = output / 'result.json'
    result = json.loads(path.read_text())
    for entry in record['files'] if section == 'allocation-duration' else record['files'][1:]:
        payload = output / entry['name']
        state = torch.load(payload, weights_only=True)
        history, log = state['extra']['history'], state['extra']['log']
        if section == 'elapsed-reversal':
            history[2]['elapsed_seconds'] = 0.0
        elif section == 'short-row':
            history[2]['elapsed_seconds'] = history[1]['elapsed_seconds'] + history[2]['step_host_ms'] / 2000
        elif section == 'late-row':
            history[-1]['elapsed_seconds'] = log['elapsed'] + 1.0
        elif section == 'duration-sum':
            log['totals']['checkpoint_seconds'] = log['elapsed']
        elif section == 'peak-memory':
            log['meters']['peak_memory_bytes'] = 2 ** 20
        elif section == 'allocation-duration':
            log['totals']['allocation_seconds'] = result['timing']['elapsed_seconds']
        torch.save(state, payload)
        entry['sha256'] = sha256(payload.read_bytes()).hexdigest()
    descriptor.write_text(json.dumps(record))
    if section == 'allocation-duration':
        result['timing']['totals']['allocation_seconds'] = log['totals']['allocation_seconds']
        path.write_text(json.dumps(result))
    before = footprint(output)
    action = ('log-timing' if section in ('duration-sum', 'allocation-duration') else
              'peak-memory' if section == 'peak-memory' else 'local-timing')
    run_ranks(tmp_path, f'reject-{action}')
    assert footprint(output) == before


@pytest.mark.parametrize(('field', 'invalid'), [
    ('elapsed_seconds', -1.0),
    ('train_seconds', 'garbled'),
    ('train_seconds', 1_000_000.0),
    ('gpu_hours', float('nan')),
    ('peak_memory_gib', float('inf')),
])
def test_completed_resume_rejects_corrupt_rank_local_timing(tmp_path, completed_run, field, invalid):
    output = tmp_path / 'training'
    shutil.copytree(completed_run, output)
    descriptor = output / 'state.pt.distributed.json'
    record = json.loads(descriptor.read_text())
    entry = record['files'][1]
    payload = output / entry['name']
    state = torch.load(payload, weights_only=True)
    state['extra']['history'][1][field] = invalid
    torch.save(state, payload)
    entry['sha256'] = sha256(payload.read_bytes()).hexdigest()
    descriptor.write_text(json.dumps(record))

    before = footprint(output)
    run_ranks(tmp_path, 'reject-local-timing')
    assert footprint(output) == before


def test_resume_finalizes_a_committed_extension(tmp_path):
    run_ranks(tmp_path, 'train-short')
    result = tmp_path / 'training' / 'result.json'
    earlier = result.read_bytes()
    assert len(json.loads(earlier)['history']) == 3
    run_ranks(tmp_path, 'extend-interrupted', exits=(77, 77))
    assert result.read_bytes() == earlier
    invalid = json.loads(earlier)
    invalid['timing']['totals']['allocation_seconds'] = invalid['timing']['elapsed_seconds']
    result.write_text(json.dumps(invalid))
    before = footprint(result.parent)
    run_ranks(tmp_path, 'reject-result')
    assert footprint(result.parent) == before
    result.write_bytes(earlier)
    run_ranks(tmp_path, 'finalize')
    assert len(json.loads(result.read_bytes())['history']) == 4


@pytest.fixture
def gpu_shaped_timing(completed_run):
    descriptor = json.loads((completed_run / 'state.pt.distributed.json').read_text())
    state = torch.load(completed_run / descriptor['files'][0]['name'], weights_only=True)
    extra = state['extra']
    log, history = extra['log'], extra['history']
    for step, elapsed in enumerate((0.25 - 1e-8, 1.5, 6.0), start=1):
        history[step].update(step_host_ms=250.0, step_gpu_ms=125.0, peak_memory_gib=float(step),
                             elapsed_seconds=elapsed, train_seconds=step / 4, gpu_hours=step / 2 / 3600)
    log['elapsed'] = 8.5
    log['totals'].update(train_seconds=0.75, eval_seconds=1.0, probe_seconds=0.25,
                         checkpoint_seconds=0.5, allocation_seconds=0.75 + 1e-8)
    log['meters'].update(step_host_ms=[250.0] * 3, step_gpu_ms=[125.0] * 3, peak_memory_bytes=3 * 2 ** 30)
    clock = TrainingLog(None, world=2)
    clock.load_state_dict(log)
    result = json.loads((completed_run / 'result.json').read_text())
    result.update(history=history, timing=clock.summary())
    result['timing']['elapsed_seconds'] = 9.0
    result['timing']['totals']['checkpoint_seconds'] = 1.5
    return extra, clock, result


@pytest.mark.parametrize('fault', ['none', 'mixed-samples', 'missing-peak', 'decreasing-peak', 'peak-meter'])
def test_checkpoint_gpu_shaped_timing(gpu_shaped_timing, fault):
    extra, clock, _ = gpu_shaped_timing
    history, meters = extra['history'], extra['log']['meters']
    if fault == 'none':
        validate_distributed_history(extra, 3, clock)
        return
    if fault == 'mixed-samples':
        del history[2]['step_gpu_ms'], history[2]['peak_memory_gib']
        meters['step_gpu_ms'].pop(1)
    elif fault == 'missing-peak':
        del history[2]['peak_memory_gib']
    elif fault == 'decreasing-peak':
        history[2]['peak_memory_gib'] = 0.5
    elif fault == 'peak-meter':
        meters['peak_memory_bytes'] += 1
    with pytest.raises(ValueError, match='GPU samples|peak memory'):
        validate_distributed_history(extra, 3, clock)


def test_completed_result_bounds_final_checkpoint_from_last_row(gpu_shaped_timing):
    extra, _, result = gpu_shaped_timing
    validate_completed_result(result, extra, world=2, test_enabled=True)
    result['timing']['totals']['checkpoint_seconds'] = 4.5
    with pytest.raises(ValueError, match='Completed result timing'):
        validate_completed_result(result, extra, world=2, test_enabled=True)


def footprint(directory):
    return {path.name: (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in directory.iterdir() if path.is_file()}


def training(directory, rank, action):
    settings = toy_recipe(scale=8)
    settings = replace(settings, local=dict.fromkeys(settings.local, 4))
    steps = 2 if action == 'train-short' else 3
    kwargs = dict(steps=steps, eval_interval=2, rank=rank, world=2, batch_size=2, checkpoint_interval=1,
                  allocation=dict(policy='variance', interval=1, rate=1.0), multiplex='hadamard',
                  echo=lambda _: None)

    def fit(resume):
        return train(TOY_CONFIG, settings, *toy_data(steps=3, batch=2, held_out=2),
                     directory / 'training', resume=resume, **kwargs)

    if action.startswith('reject-'):
        section = action.removeprefix('reject-')
        message = dict(identity='rank or descriptor', model='model tensors', optimizer='optimizer momentum',
                       generator='RNG', history='history', shared='disagree', missing='FileNotFoundError',
                       descriptor='JSONDecodeError', world='world=4', legacy='Legacy rank files',
                       metrics='history differs from metrics.jsonl', result='Completed result',
                       **{'local-timing': 'history timing', 'log-timing': 'log timing',
                          'peak-memory': 'peak memory'},
                       **dict.fromkeys(('phase-shape', 'phase-name', 'phase-value'), 'phase_seconds'))[section]
        with pytest.raises(ValueError, match=message):
            fit(resume=True)
    elif action == 'extend-interrupted':
        save = dust.save_state

        def stop_after_commit(*args, **kwargs):
            save(*args, **kwargs)
            os._exit(77)

        with patch.object(dust, 'save_state', stop_after_commit):
            fit(resume=True)
    elif action == 'finalize':
        with patch.object(DUST, 'step', side_effect=AssertionError('Unexpected training update')):
            fit(resume=True)
    else:
        result = fit(resume=action == 'resume')
        if rank == 0:
            assert len(result['history']) == steps + 1


def stats(rank):
    estimator = DUST.__new__(DUST)
    estimator.world = 2
    estimator.nvtx_phases = False
    a, b = [(torch.tensor([1., 2.]), torch.tensor([2., 0.])),
            (torch.tensor([3., 0.]), torch.tensor([1., 4.]))][rank]
    estimator.split = {'writer': (torch.stack(((a - b).square().sum(), a.dot(b), a.dot(a), b.dot(b))), 4)}
    assert estimator.split_statistics() == POOLED_STATISTICS
    torch.testing.assert_close(average_ranks(torch.tensor([1. + 2 * rank, 4. + 2 * rank])), torch.tensor([2., 5.]))


def verifier_stats(rank):
    path = Path(__file__).resolve().parents[1] / 'results/distributed-validation-verification/verify_distributed.py'
    spec = spec_from_file_location('verify_distributed', path)
    verifier = module_from_spec(spec)
    spec.loader.exec_module(verifier)
    assert verifier.known_statistics(torch.device('cpu'), rank) == dict(stats=POOLED_STATISTICS, vector_mean=[2., 5.])


def public_restore(directory, rank, section):
    output = directory / 'generic'
    if rank == 0:
        output.mkdir()
    torch.distributed.barrier()
    base = output / 'state.pt'
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.8)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    estimator = SimpleNamespace(generator=torch.Generator().manual_seed(42 + rank))
    allocator = None
    if section == 'allocator':
        settings = toy_recipe(scale=8)
        estimator.settings = replace(settings, local=dict.fromkeys(settings.local, 4))
        allocator = Allocator(estimator.settings, world=2)
        estimator.settings = allocator.recipe(estimator.settings)
    kwargs = dict(model=model, optimizer=optimizer, estimator=estimator, rank=rank, world=2)
    saved_generator = estimator.generator.get_state()
    saved_cpu_rng = torch.get_rng_state()
    save_state(base, step=3, **kwargs, settings=getattr(estimator, 'settings', None),
               allocator_state=allocator.state_dict() if allocator else None)

    state = None
    if section == 'file':
        if rank == 1:
            descriptor = output / 'state.pt.distributed.json'
            record = json.loads(descriptor.read_text())
            entry = record['files'][rank]
            path = output / entry['name']
            invalid = torch.load(path, weights_only=True)
            invalid['generator'] = torch.zeros(1, dtype=torch.uint8)
            torch.save(invalid, path)
            entry['sha256'] = sha256(path.read_bytes()).hexdigest()
            descriptor.write_text(json.dumps(record))
        torch.distributed.barrier()
    else:
        state = read_distributed_state(base, rank=rank, world=2)
        if rank == 1:
            if section == 'generator':
                state['generator'] = torch.zeros(1, dtype=torch.uint8)
            elif section == 'model':
                state['model']['weight'] = torch.zeros(3)
            elif section == 'optimizer':
                state['optimizer']['state'][0]['momentum_buffer'] = torch.zeros(3)
            else:
                state['allocator_state']['counts'].pop(next(iter(allocator.counts)))

    model.weight.data.fill_(9)
    optimizer.param_groups[0]['lr'] = 0.9
    optimizer.state[model.weight]['momentum_buffer'].fill_(11)
    estimator.generator.manual_seed(143)
    torch.manual_seed(246)
    generator, cpu_rng = estimator.generator.get_state(), torch.get_rng_state()
    before = footprint(output)
    if allocator:
        unit = next(iter(allocator.counts))
        allocator.variance, allocator.signal = {unit: 1.0}, {unit: 2.0}
        estimator.settings = replace(estimator.settings, embedding=estimator.settings.embedding + 4)
    allocator_before = allocator.state_dict() if allocator else None
    settings_before = getattr(estimator, 'settings', None)
    error = None
    try:
        load_state(base, **kwargs, state=state, allocator=allocator)
    except (ValueError, RuntimeError) as failure:
        error = failure
    assert (model.weight.item(), optimizer.param_groups[0]['lr'],
            optimizer.state[model.weight]['momentum_buffer'].item(),
            torch.equal(estimator.generator.get_state(), generator),
            torch.equal(torch.get_rng_state(), cpu_rng)) == (9.0, 0.9, 11.0, True, True), repr(error)
    assert getattr(estimator, 'settings', None) == settings_before
    assert (allocator.state_dict() if allocator else None) == allocator_before
    assert isinstance(error, ValueError) and 'rank 1' in str(error), repr(error)
    assert footprint(output) == before
    if section == 'file':
        return

    valid = read_distributed_state(base, rank=rank, world=2)
    assert load_state(base, **kwargs, state=valid, allocator=allocator) == (3, valid['allocator_state'], None)
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 2.8))
    assert optimizer.state[model.weight]['momentum_buffer'].item() == 1.0
    assert optimizer.param_groups[0]['lr'] == 0.2
    assert torch.equal(estimator.generator.get_state(), saved_generator)
    assert torch.equal(torch.get_rng_state(), saved_cpu_rng)
    if allocator:
        assert allocator.state_dict() == valid['allocator_state']
        assert estimator.settings.embedding == valid['settings']['embedding']


def incompatible_optimizer(directory, rank, mode):
    base = directory / 'state.pt'
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(3)
    estimator = SimpleNamespace(generator=torch.Generator().manual_seed(64 + rank))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.27, momentum=0.8)
    options = dict(model=model, estimator=estimator, rank=rank, world=2)
    expected_generator, expected_cpu = estimator.generator.get_state(), torch.get_rng_state()
    save_state(base, optimizer=optimizer, step=3, **options)
    state = read_distributed_state(base, rank=rank, world=2) if mode == 'supplied' else None
    optimizer = (torch.optim.Adam(model.parameters(), lr=0.52) if rank == 1
                 else torch.optim.SGD(model.parameters(), lr=0.52, momentum=0.2))
    model.weight.data.fill_(9)
    estimator.generator.manual_seed(80 + rank)
    torch.manual_seed(132 + rank)
    generator, cpu_rng = estimator.generator.get_state(), torch.get_rng_state()
    optimizer_before = optimizer.state_dict()
    before = footprint(directory)
    try:
        with pytest.raises(ValueError, match=r'rank 1:.*optimizer parameter groups'):
            load_state(base, optimizer=optimizer, state=state, **options)
    finally:
        assert model.weight.item() == 9.0
        assert optimizer.state_dict() == optimizer_before
        assert torch.equal(estimator.generator.get_state(), generator)
        assert torch.equal(torch.get_rng_state(), cpu_rng)
        assert footprint(directory) == before

    optimizer = torch.optim.SGD(model.parameters(), lr=0.52, momentum=0.2)
    assert load_state(base, optimizer=optimizer, state=state, **options) == (3, None, None)
    assert model.weight.item() == 3.0
    assert not optimizer.state
    assert optimizer.param_groups[0]['lr'] == 0.27
    assert optimizer.param_groups[0]['momentum'] == 0.8
    assert torch.equal(estimator.generator.get_state(), expected_generator)
    assert torch.equal(torch.get_rng_state(), expected_cpu)


def generations(directory, rank, action):
    base = directory / 'state.pt'
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.8)
    estimator = SimpleNamespace(generator=torch.Generator().manual_seed(42 + rank))
    kwargs = dict(model=model, optimizer=optimizer, estimator=estimator, rank=rank, world=2)
    if action == 'recover':
        assert load_state(base, **kwargs)[0] == 3
        assert model.weight.item() == 3
        return
    if action == 'crash':
        if rank == 1:
            torch.save = lambda *args, **kwargs: os._exit(23)
        save_state(base, step=4, settings=toy_recipe(), **kwargs)
        return

    save_state(base, step=1, settings=toy_recipe(), **kwargs)
    expected_rng = estimator.generator.get_state().clone()
    model.weight.data.fill_(2 + rank)
    with pytest.raises(ValueError, match='disagree'):
        save_state(base, step=2, **kwargs)
    model.weight.data.fill_(2)
    with pytest.raises(ValueError, match='disagree'):
        save_state(base, step=2 + rank, **kwargs)
    estimator.generator.manual_seed(100)
    assert load_state(base, **kwargs)[0] == 1
    assert model.weight.item() == 1
    assert torch.equal(estimator.generator.get_state(), expected_rng)

    descriptor = directory / 'state.pt.distributed.json'
    before = descriptor.read_bytes()
    for writer, target, method in ((1, torch, 'save'), (0, Path, 'replace')):
        original = getattr(target, method)

        def fail_at_stage(*args, **kwargs):
            if rank == writer and (target is torch or args[1] == descriptor):
                raise OSError('injected write failure')
            return original(*args, **kwargs)

        with patch.object(target, method, fail_at_stage):
            with pytest.raises(ValueError, match='injected write failure'):
                save_state(base, step=2, **kwargs)
        assert descriptor.read_bytes() == before
        assert load_state(base, **kwargs)[0] == 1

    model.weight.data.fill_(3)
    save_state(base, step=3, **kwargs)
    assert descriptor.read_bytes() != before
    assert load_state(base, **kwargs)[0] == 3
    assert model.weight.item() == 3


if __name__ == '__main__':
    directory, action, rank = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method=(directory / f'{action}.rendezvous').as_uri(),
                                         rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        if action == 'statistics':
            stats(rank)
        elif action == 'verifier-statistics':
            verifier_stats(rank)
        elif action in ('generation', 'crash', 'recover'):
            generations(directory, rank, action)
        elif action.startswith('load-'):
            public_restore(directory, rank, action.removeprefix('load-'))
        elif action.startswith('optimizer-'):
            incompatible_optimizer(directory, rank, action.removeprefix('optimizer-'))
        else:
            training(directory, rank, action)
    finally:
        torch.distributed.destroy_process_group()
