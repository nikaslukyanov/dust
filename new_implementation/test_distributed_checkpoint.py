"""Exercise checkpoint publication with two real Gloo processes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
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
from checkpoint import load_state, read_distributed_state, save_state
from toy import TOY_CONFIG, toy_data, toy_recipe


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


@pytest.mark.parametrize('section', ['file', 'generator', 'model', 'optimizer', 'allocator'])
def test_public_checkpoint_rejects_before_restoring_either_rank(tmp_path, section):
    run_ranks(tmp_path, f'load-{section}')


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


@pytest.mark.parametrize('section', ['timing', 'timing-value', 'timing-history', 'test-loss', 'short-result'])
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
    else:
        result['timing']['host_median_ms'] += 1
    path.write_text(json.dumps(result))
    before = footprint(output)
    run_ranks(tmp_path, 'reject-result')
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
    run_ranks(tmp_path, 'finalize')
    assert len(json.loads(result.read_bytes())['history']) == 4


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
                       **{'local-timing': 'history timing'},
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
    a, b = [(torch.tensor([1., 2.]), torch.tensor([2., 0.])),
            (torch.tensor([3., 0.]), torch.tensor([1., 4.]))][rank]
    estimator.split = {'writer': (torch.stack(((a - b).square().sum(), a.dot(b), a.dot(a), b.dot(b))), 4)}
    assert estimator.split_statistics() == {
        'writer': dict(variance=25 / 8, signal=5 / 8, cosine=5 / (14 * 21) ** 0.5, draws=8),
    }
    torch.testing.assert_close(average_ranks(torch.tensor([1. + 2 * rank, 4. + 2 * rank])), torch.tensor([2., 5.]))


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
        elif action in ('generation', 'crash', 'recover'):
            generations(directory, rank, action)
        elif action.startswith('load-'):
            public_restore(directory, rank, action.removeprefix('load-'))
        else:
            training(directory, rank, action)
    finally:
        torch.distributed.destroy_process_group()
