"""Verify the completed Ironman smoke in a fresh CPU-only Python process."""

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

import torch


COMMIT = '0fbdb2694367eb5e3341922e46157183173435f0'
DRIVER = '2e1e42990e5bf0274af4c0e91cb7f22c52a4bb66072f95ee8e0f78f7dd50787d'
GPU = 'NVIDIA GeForce RTX 3090'
STATE_FIELDS = ('model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'sigma')
UPDATE_FIELDS = ('step', 'train_loss', 'val_loss', 'sigma', 'draws', 'flops',
                 'flops_executed', 'forward_equivalents', 'population', 'direct_forwards')
INITIAL_FIELDS = ('step', 'val_loss')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensor_bytes(tensor):
    require(tensor.device.type == 'cpu' and tensor.layout == torch.strided, 'expected dense CPU tensor')
    return memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def compare(left, right, path):
    """Compare typed checkpoint trees and return the count of compared tensor leaves."""
    require(type(left) is type(right), f'{path}: type differs')
    if isinstance(left, torch.Tensor):
        require(left.dtype == right.dtype, f'{path}: dtype differs')
        require(left.shape == right.shape, f'{path}: shape differs')
        require(tensor_bytes(left) == tensor_bytes(right), f'{path}: tensor bytes differ')
        return 1
    if isinstance(left, dict):
        require(left.keys() == right.keys(), f'{path}: mapping keys differ')
        return sum(compare(value, right[key], f'{path}.{key}') for key, value in left.items())
    if isinstance(left, (list, tuple)):
        require(len(left) == len(right), f'{path}: sequence length differs')
        return sum(compare(a, b, f'{path}[{i}]') for i, (a, b) in enumerate(zip(left, right)))
    if isinstance(left, float):
        require(struct.pack('!d', left) == struct.pack('!d', right), f'{path}: float bytes differ')
        return 0
    require(type(left) in (int, bool, str, type(None)), f'{path}: unsupported leaf type {type(left)}')
    require(left == right, f'{path}: value differs')
    return 0


def sampling_controls():
    positive = torch.tensor([0.0, 4.5])
    samples = [
        ('signed_tensor_zero', positive, torch.tensor([-0.0, 4.5]), 'tensor bytes differ'),
        ('nested_optimizer', {'optimizer': [{'momentum': positive}]},
         {'optimizer': [{'momentum': torch.tensor([0.0, 5.0])}]},
         'optimizer[0].momentum: tensor bytes differ'),
        ('dtype', positive, positive.double(), 'dtype differs'),
        ('shape', positive, positive.reshape(1, 2), 'shape differs'),
        ('signed_scalar_zero', 0.0, -0.0, 'float bytes differ'),
        ('controller_value', {'position': 2}, {'position': 1}, 'position: value differs'),
        ('missing_key', {'state': positive}, {}, 'mapping keys differ'),
        ('list_type', [positive], (positive,), 'type differs'),
        ('list_length', [positive], [], 'sequence length differs'),
    ]
    rejected = {}
    for name, left, right, message in samples:
        try:
            compare(left, right, name)
        except ValueError as error:
            require(str(error).endswith(message), f'{name}: unexpected failure {error}')
            rejected[name] = str(error)
        else:
            raise ValueError(f'{name}: accepted a changed value')
    supported = (positive, positive.to(torch.bfloat16), torch.tensor(3), torch.empty(0))
    require(compare(supported, tuple(x.clone() for x in supported), 'unchanged') == 4,
            'unchanged tensor count')
    return rejected


def read_json(path):
    return json.loads(path.read_text())


def file_digest(path):
    with path.open('rb') as content:
        return hashlib.file_digest(content, 'sha256').hexdigest()


def model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def history(rows, *, metrics=False):
    require([row['step'] for row in rows] == [0, 1, 2], 'history must cover steps 0, 1, 2')
    fields = INITIAL_FIELDS + (('draws', 'flops', 'flops_executed') if metrics else ())
    if metrics:
        require(all(rows[0][field] == 0 for field in fields[2:]), 'initial accounting is nonzero')
    return [{field: row[field] for field in (INITIAL_FIELDS if index == 0 else UPDATE_FIELDS)}
            for index, row in enumerate(rows)]


def check_provenance(root, source, setup, smoke, receipt):
    runtime = {'device': 'cuda:0', 'gpu': GPU, 'gpus': 1, 'torch': '2.10.0+cu128',
               'cuda': '12.8', 'compute_capability': [8, 6], 'deterministic_algorithms': True,
               'deterministic_warn_only': False, 'cublas_workspace_config': ':4096:8'}
    compare({key: receipt['runtime'][key] for key in runtime}, runtime, 'recorded GPU runtime')
    compare([receipt['status'], receipt['scope'], receipt['toy'], receipt['expected_gpu'],
             receipt['gpu'], receipt['device'], receipt['torch'], receipt['cuda']],
            ['native-pass', 'engineering correctness', False, GPU, GPU, 'cuda:0', runtime['torch'], '12.8'],
            'native smoke receipt')
    require(receipt['argv'][1:] == ['--source', str(source), '--data-dir', str(root / 'data'),
                                    '--output', str(smoke), '--deterministic'], 'unexpected native launch arguments')
    exit_file = setup / 'smoke-0fbdb26.exit'
    log = setup / 'smoke-0fbdb26.log'
    require(exit_file.read_text().strip() == '0' and log.stat().st_size == 0, 'native exit receipt or log differs')
    driver = setup / 'ironman_sigma_smoke.py'
    require(file_digest(driver) == receipt['script_sha256'] == DRIVER, 'driver SHA-256 differs')
    launch = source.parent / 'launch.json'
    require(read_json(launch)['commit'] == COMMIT and read_json(launch)['expected_gpu'] == GPU,
            'launch provenance differs')
    identity = receipt['source']
    compare(identity, receipt['source_after'], 'source before/after')
    require(identity['commit'] == COMMIT and identity['launch_sha256'] == file_digest(launch),
            'pinned commit or launch digest differs')
    require(len(identity['files']) == 33, 'missing pinned source file hashes')
    for name, expected in identity['files'].items():
        require(file_digest(source / name) == expected, f'staged {name} differs from native source receipt')
    draft = source / 'tasks/p1-protocol-ironman.json'
    require(file_digest(draft) == receipt['draft_sha256'], 'protocol draft differs')

    dataset = root / 'data' / 'train_1M.pt'
    manifest = dataset.with_name('manifest.json')
    tokenizer = source / 'tokenizer/tokenizer.json'
    data = receipt['data']
    index = read_json(manifest)
    require(file_digest(manifest) == data['manifest_sha256'], 'data manifest differs')
    require(file_digest(tokenizer) == index['tokenizer_sha256'] == data['tokenizer_sha256'],
            'tokenizer differs')
    require(file_digest(dataset) == index['files'][dataset.name]['sha256'] == data['files'][dataset.name]
            == read_json(draft)['data_file_sha256'], 'training dataset differs')
    require(data['validation_role'] == 'development training rows 16-23; smoke only',
            'smoke validation provenance differs')

    equivalence = receipt['stock_equivalence']
    stock = equivalence['stock']
    compare(equivalence, dict(stock=stock, fixed=stock, adaptive=stock), 'native equivalence receipt')
    require(set(stock) == {'gradient_sha256', 'generator_sha256', 'valid', 'loss'}
            and all(re.fullmatch('[0-9a-f]{64}', stock[key])
                    for key in ('gradient_sha256', 'generator_sha256'))
            and stock['valid'] == 8 * 2048 and 0 < stock['loss'] < 20, 'malformed native equivalence receipt')
    return dataset, [exit_file, log, driver, launch, draft, dataset, manifest, tokenizer]


def verify(root):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
            and not torch.cuda.is_initialized(), 'verification requires all GPUs hidden')
    torch.set_num_threads(2)
    controls = sampling_controls()
    source = root / 'runs/p0-p1-ironman/release-0fbdb26/source'
    smoke = root / 'runs/p0-p1-ironman/smoke-0fbdb26'
    setup = smoke.parent / 'setup'
    receipt = read_json(smoke / 'smoke.json')
    data, auxiliaries = check_provenance(root, source, setup, smoke, receipt)

    straight, resumed = (smoke / name for name in ('straight', 'resumed'))
    folders = (straight, resumed)
    left, right = (torch.load(folder / 'state.pt', map_location='cpu', weights_only=True)
                   for folder in folders)
    for state in (left, right):
        compare([state['step'], state['rank'], state['world']], [2, 0, 1], 'checkpoint position')
        require(len(state['cuda_rng']) == 1 and state['optimizer']['state'], 'missing update state or CUDA RNG')
        require(state['sigma']['controller']['position'] == 2
                and len(state['sigma']['controller']['blocks']) == 8, 'missing final EMA controller state')

    counts = {key: compare(left[key], right[key], key) for key in STATE_FIELDS}
    left_extra, right_extra = left['extra'], right['extra']
    counts['extra.best_state'] = compare(left_extra['best_state'], right_extra['best_state'], 'extra.best_state')
    for key in ('fingerprint', 'best', 'best_step', 'accounting_version'):
        compare(left_extra[key], right_extra[key], f'extra.{key}')
    compare(left['settings'], right['settings'], 'saved recipe')
    fingerprint = left_extra['fingerprint']
    compare(fingerprint['recipe'], receipt['recipe'], 'recipe provenance')
    compare(left['settings'], receipt['recipe'], 'checkpoint recipe provenance')
    compare(fingerprint['sigma'], left['sigma']['config'], 'controller config provenance')
    expected = dict(batch_size=8, seed=42, world=1, fast=False, test_enabled=False,
                    allocation=None, multiplex=None, suffix=True)
    compare({key: fingerprint[key] for key in expected}, expected, 'fingerprint compatibility')
    require(fingerprint['sigma']['kind'] == 'ema', 'checkpoint does not use adaptive sigma')
    rows = torch.load(data, map_location='cpu', weights_only=True)
    require(rows.ndim == 2 and rows.shape[1] == 2049 and rows.shape[0] >= 24, 'unexpected smoke dataset shape')
    digest = hashlib.sha256()
    for sample in (rows[:16], rows[16:24]):
        digest.update(tensor_bytes(sample.long()))
    require(digest.hexdigest() == fingerprint['data_sha256'], 'training/validation tensor hash differs')

    trajectory = history(left_extra['history'])
    compare(trajectory, history(right_extra['history']), 'checkpoint deterministic history')
    for folder, extra in zip(folders, (left_extra, right_extra)):
        weights = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        counts[f'{folder.name}/best.pt'] = compare(weights, extra['best_state'], f'{folder.name}/best.pt')
        del weights
        result = read_json(folder / 'result.json')
        log = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
        compare(history(result['history']), trajectory, f'{folder.name}/result.json history')
        compare(history(log, metrics=True), trajectory, f'{folder.name}/metrics.jsonl history')
        compare([result['best_step'], result['best_val']], [extra['best_step'], extra['best']],
                f'{folder.name}/result.json best selection')

    final_digest = model_digest(left['model'])
    require(final_digest == receipt['resume']['final_weights_sha256'], 'final model receipt digest differs')
    best_digest = model_digest(left_extra['best_state'])
    artifacts = sorted(path for path in smoke.rglob('*') if path.is_file())
    expected_paths = {'smoke.json'} | {f'{folder.name}/{name}' for folder in folders
                                     for name in ('best.pt', 'state.pt', 'metrics.jsonl', 'result.json')}
    require({path.relative_to(smoke).as_posix() for path in artifacts} == expected_paths,
            'unexpected files in completed smoke directory')
    native_files = {str(path.relative_to(root)): {'sha256': file_digest(path), 'bytes': path.stat().st_size}
                    for path in artifacts + auxiliaries}
    print(json.dumps(dict(verdict='PASS', source_commit=COMMIT, native_runtime=receipt['runtime'],
                          verifier_runtime=dict(torch=torch.__version__, cuda_visible_devices=''),
                          before_after_source_files=len(receipt['source']['files']),
                          stock_equivalence=receipt['stock_equivalence'], step=left['step'],
                          final_weights_sha256=final_digest, selected_weights_sha256=best_digest,
                          selected_step=left_extra['best_step'], tensor_leaves=counts,
                          fingerprint=fingerprint, deterministic_history=trajectory,
                          mutation_controls=controls, native_files=native_files), indent=2, allow_nan=False))


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
