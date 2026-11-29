import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import torch

evidence = Path(__file__).resolve().parent
output = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else evidence / 'public-cli-verified'
output.mkdir()
base = [sys.executable, '-B', 'dust.py', '--toy', '--device', 'cpu', '--toy-scale', '4']
timing = {'phase_seconds', 'step_host_ms', 'train_seconds', 'gpu_hours', 'elapsed_seconds'}


def run(label, code, steps, *options, name=None, interrupt=False, checkpoint=1):
    directory = output / (name or label)
    command = base + ['--multiplex', code, '--steps', str(steps), '--output', str(directory),
                      '--checkpoint-interval', str(checkpoint), *options]
    print(shlex.join(command), flush=True)
    with (output / f'{label}.log').open('wb') as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT
    ) as process:
        if interrupt:
            deadline = time.monotonic() + 90
            while not (directory / 'state.pt').is_file():
                assert process.poll() is None, label
                if time.monotonic() > deadline:
                    process.terminate()
                    raise TimeoutError(label)
                time.sleep(0.005)
            process.terminate()
            assert process.wait(timeout=10) < 0, label
        else:
            assert process.wait(timeout=120) == 0, label
    return directory


def state(directory):
    return torch.load(directory / 'state.pt', map_location='cpu', weights_only=False)


def rows(directory):
    return [
        {key: value for key, value in json.loads(line).items() if key not in timing}
        for line in (directory / 'metrics.jsonl').read_text().splitlines()
    ]


def compare(first, second, state_keys):
    a, b = state(first), state(second)
    for key in state_keys:
        if key == 'allocator_state':
            assert a[key] == b[key]
        else:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert rows(first) == rows(second)
    torch.testing.assert_close(
        torch.load(first / 'best.pt', weights_only=True),
        torch.load(second / 'best.pt', weights_only=True),
        rtol=0, atol=0,
    )
    keys = ('best_val', 'best_step', 'test_at_best_val')
    results = [json.loads((directory / 'result.json').read_text()) for directory in (first, second)]
    assert all(results[0][key] == results[1][key] for key in keys)


common_keys = ('model', 'optimizer', 'generator', 'torch_rng', 'settings', 'step')
for kind in ('hadamard', 'rademacher'):
    fixed = run(f'{kind}-c', kind, 2)
    measured = run(f'{kind}-d-measure', kind, 2, '--adaptive', '--allocation-interval', '0')
    compare(fixed, measured, common_keys)
    assert rows(fixed)[1]['population'] == 136
    assert 'coded.0' in state(measured)['allocator_state']['variance']
    meta = json.loads((measured / 'config.json').read_text())['adaptive_multiplexing']
    assert meta['code_kind'] == kind and meta['requested_recipe'] == meta['effective_recipe']
    print(f'{kind}: fixed C and measure-only D match at K136', flush=True)

for policy, budget in (('variance', 'draws'), ('agreement', 'flops')):
    flags = ['--adaptive', '--allocation-policy', policy, '--allocation-budget', budget,
             '--allocation-objective', 'gradient', '--allocation-interval', '1']
    straight = run(f'{policy}-straight', 'hadamard', 3, *flags)
    decision = next(row['step'] for row in rows(straight)[:-1] if 'allocation_noise' in row)
    interrupted = run(f'{policy}-interrupted', 'hadamard', 3, *flags, interrupt=True, checkpoint=decision)
    first = state(interrupted)
    assert first['step'] == decision and 'allocation_noise' in first['extra']['history'][-1]
    assert not (interrupted / 'result.json').exists()
    with (interrupted / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps({'step': decision + 1, 'stale': True}) + '\n')
    resumed = run(f'{policy}-resumed', 'hadamard', 3, *flags, '--resume', name=interrupted.name, checkpoint=decision)
    compare(straight, resumed, (*common_keys, 'allocator_state'))
    assert rows(resumed)[decision + 1]['allocation']['writers'] == first['settings']['writers']
    assert [row['step'] for row in rows(resumed) if 'val_loss' in row] == [0, 1, 3]
    before = (resumed / 'state.pt').read_bytes()
    run(f'{policy}-complete', 'hadamard', 3, *flags, '--resume', name=interrupted.name, checkpoint=decision)
    assert (resumed / 'state.pt').read_bytes() == before
    compare(straight, resumed, (*common_keys, 'allocator_state'))
    print(f'{policy}/{budget}: interrupted at the step-{decision} decision, resumed to step 3, and reopened completed run',
          flush=True)
