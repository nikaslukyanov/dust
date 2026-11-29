"""Exercise checkpoint publication with two real Gloo processes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dust import DUST, average_ranks, train
from checkpoint import load_state, save_state
from toy import TOY_CONFIG, toy_data, toy_recipe


def run_ranks(directory, action):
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
    assert [code for _, code in outcomes] == [0, 0], outcomes


def test_coherent_checkpoint_generation(tmp_path):
    run_ranks(tmp_path, 'generation')


def test_pooled_split_statistics(tmp_path):
    run_ranks(tmp_path, 'statistics')


def test_train_reopens_only_valid_distributed_state(tmp_path):
    run_ranks(tmp_path, 'train')
    output = tmp_path / 'training'
    before = footprint(output)
    run_ranks(tmp_path, 'resume')
    assert footprint(output) == before

    descriptor = output / 'state.pt.distributed.json'
    record = json.loads(descriptor.read_text())
    entry = record['files'][1]
    payload = output / entry['name']
    original = payload.read_bytes()
    descriptor_original = descriptor.read_bytes()
    for section in ('identity', 'model', 'optimizer', 'generator', 'history', 'shared'):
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
        torch.save(state, payload)
        entry['sha256'] = sha256(payload.read_bytes()).hexdigest()
        descriptor.write_text(json.dumps(record))
        rejected = footprint(output)
        run_ranks(tmp_path, f'reject-{section}')
        assert footprint(output) == rejected
        payload.write_bytes(original)
    descriptor.write_bytes(descriptor_original)


def footprint(directory):
    return {path.name: (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in directory.iterdir() if path.is_file()}


def training(directory, rank, action):
    settings = toy_recipe(scale=8)
    settings = replace(settings, local=dict.fromkeys(settings.local, 4))
    kwargs = dict(steps=3, eval_interval=2, rank=rank, world=2, batch_size=2, checkpoint_interval=1,
                  allocation=dict(policy='variance', interval=1, rate=1.0), multiplex='hadamard',
                  echo=lambda _: None)

    def fit(resume):
        return train(TOY_CONFIG, settings, *toy_data(steps=3, batch=2, held_out=2),
                     directory / 'training', resume=resume, **kwargs)

    if action.startswith('reject-'):
        section = action.removeprefix('reject-')
        message = dict(identity='rank or descriptor', model='model tensors', optimizer='optimizer momentum',
                       generator='RNG', history='history', shared='disagree')[section]
        with pytest.raises(ValueError, match=message):
            fit(resume=True)
    else:
        result = fit(resume=action == 'resume')
        if rank == 0:
            assert len(result['history']) == 4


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


def generations(directory, rank):
    base = directory / 'state.pt'
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    estimator = SimpleNamespace(generator=torch.Generator().manual_seed(42 + rank))
    kwargs = dict(model=model, optimizer=optimizer, estimator=estimator, rank=rank, world=2)

    save_state(base, step=1, **kwargs)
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
        elif action == 'generation':
            generations(directory, rank)
        else:
            training(directory, rank, action)
    finally:
        torch.distributed.destroy_process_group()
