import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'new_implementation')]
from ab_experiment import run_seed, write_json
from sigma_experiment import verified_frozen_summary

OUT = ROOT / 'runs/independent-ironman'
GPU = 'NVIDIA GeForce RTX 3090'
runtime = dict(device='cuda:0', gpu=GPU, gpus=1, bf16_supported=True,
               torch='2.10.0+cu128', cuda='12.8')
violations = []


def write_digest(path, value):
    write_json(path, value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


for key, value in [('gpus', True), ('gpus', 1.0), ('bf16_supported', 1)]:
    observed = dict(runtime, **{key: value})
    with TemporaryDirectory(dir=OUT) as temp:
        output = Path(temp)
        existing_seed = output / 'seed-42'
        existing_seed.mkdir()
        write_json(existing_seed / 'runtime.json', observed)
        try:
            run_seed(output, {'cases': [], 'sigma_evidence': {'expected_gpu': GPU}},
                     {'seed': 42, 'path': 'seed-42', 'order': []},
                     (torch.zeros((2, 4)), None, None), runtime)
        except ValueError as error:
            assert 'incompatible runtime' in str(error), error
        else:
            violations.append(f'seed resume accepted {key}={value!r}')

        common = dict(mode='cuda', expected_gpu=GPU, runtime=runtime)
        experiment_sha = write_digest(output / 'experiment.json', dict(common, runtime=observed))
        selection_sha = write_digest(output / 'selection.json', dict(cases={}))
        protocol_sha = write_digest(output / 'protocol.json', dict(
            cases={}, common=common, selection_sha256=selection_sha, experiment_sha256=experiment_sha,
        ))
        write_json(output / 'protocol-lock.json', {'protocol_sha256': protocol_sha})
        try:
            verified_frozen_summary(output)
        except ValueError as error:
            assert 'Locked GPU identity or runtime differs from calibration' in str(error), error
        except KeyError as error:
            assert error.args == ('artifacts',), error
            violations.append(f'frozen verifier accepted startup {key}={value!r} and reached missing artifacts')
        else:
            raise AssertionError('Incomplete evidence returned a report')

if violations:
    raise AssertionError('\n'.join(violations))
print('The seed resume and frozen verifier reject aliased runtime capability fields.')
