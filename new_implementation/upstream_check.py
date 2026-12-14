"""Compare the original fused DUST.step with the current estimate/apply on two batches."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
UPSTREAM = 'b20f7c03eac630b6441ba6f254128c1761dc45ad'
UPSTREAM_HASHES = {
    'dust.py': '0a745dbe41c41f5b92f01ed5a51692086c168817ebc3975e1c64eb3e6c182569',
    'model.py': '80515433dcf4850a317b0a57fadf6db28071b0790c9a24719d51d0fbe6c88377',
}
SEED = 42
BATCH_SIZE = 8


def stage_upstream(source, staged):
    blobs = {name: (source / name).read_bytes() for name in UPSTREAM_HASHES}
    for name, expected in UPSTREAM_HASHES.items():
        actual = hashlib.sha256(blobs[name]).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} does not match upstream {UPSTREAM}. Expected SHA-256 {expected}, got {actual}.')
    staged.mkdir()
    for name, blob in blobs.items():
        (staged / name).write_bytes(blob)


def split_batches(rows):
    return [(batch[:, :-1].contiguous(), batch[:, 1:].contiguous()) for batch in rows.split(BATCH_SIZE)]


def toy_batches(steps, *, mask_labels=True):
    import torch

    rows = torch.randint(0, 64, (steps * BATCH_SIZE, 65), generator=torch.Generator().manual_seed(0))
    batches = split_batches(rows)
    if mask_labels:
        for step, (_, labels) in enumerate(batches, 1):
            labels[0, -step:] = -1
    return batches


def first_difference(reference, candidate, path=''):
    if reference == candidate:
        return None
    if isinstance(reference, dict) and isinstance(candidate, dict) and reference.keys() == candidate.keys():
        fields = ((f'{path}.{key}' if path else key, reference[key], candidate[key]) for key in reference)
    elif isinstance(reference, list) and isinstance(candidate, list) and len(reference) == len(candidate):
        fields = ((f'{path}[{index}]', left, right) for index, (left, right) in enumerate(zip(reference, candidate)))
    else:
        return path or '<root>'
    for field, left, right in fields:
        difference = first_difference(left, right, field)
        if difference is not None:
            return difference
    return None


def tensor_records(tensors):
    import torch

    records = {}
    for name, tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise FloatingPointError(f'Non-finite tensor {name}')
        buffer = value.reshape(-1).view(torch.uint8).numpy()
        records[name] = dict(dtype=str(value.dtype), shape=list(value.shape), sha256=hashlib.sha256(buffer).hexdigest())
    return records


def rng_record(estimator, device):
    import torch

    states = {'perturbation': estimator.generator.get_state(), 'cpu': torch.get_rng_state()}
    if device.type == 'cuda':
        states['cuda'] = torch.cuda.get_rng_state(device)
    return tensor_records(states.items())


def run_worker(source, mode, inputs, output, *, device, toy, gpu_name='NVIDIA L40S'):
    result = output / f'{mode}.json'
    log_path = output / f'{mode}.log'
    command = [sys.executable, '-IB', str(SCRIPT), '--worker', str(source.resolve()), mode, str(inputs.resolve()),
               str(result.resolve()), device, 'toy' if toy else 'fineweb', gpu_name]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with log_path.open('w') as log:
        run = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f'{mode} worker exited with code {run.returncode}. See {log_path}.')
    return json.loads(result.read_text())


def native_gpu(device, expected):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the FineWeb check.')
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    if gpu != expected or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f'Expected {expected} with native bfloat16 support. Found {gpu}.')
    return gpu


def worker(source, mode, inputs, output, device_name, profile, gpu_name='NVIDIA L40S'):
    import torch

    source = Path(source)
    sys.path.insert(0, str(source))
    import dust
    import model

    for module in (dust, model):
        if Path(module.__file__).resolve() != source / f'{module.__name__}.py':
            raise RuntimeError(f'Unexpected source for {module.__name__}: {module.__file__}')

    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if device_name == 'cuda' else 'cpu')
    runtime = dict(device=str(device), python=platform.python_version(), torch=torch.__version__,
                   deterministic=torch.are_deterministic_algorithms_enabled(),
                   warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                   matmul_precision=torch.get_float32_matmul_precision(),
                   cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    if device.type == 'cuda':
        gpu = native_gpu(device, gpu_name)
        runtime.update(gpu=gpu, expected_gpu=gpu_name, cuda=torch.version.cuda)

    if profile == 'toy':
        config = model.GPTConfig(sequence_len=64, n_layer=4, n_head=4, n_kv_head=4, n_embd=64)
        settings = dust.Recipe(writers=[4, 4, 2, 2], hidden=[4, 4, 2, 2], hubs=[2, 2, 2, 4], embedding=2, head=64,
                               local=dict(q=2, v=2, gate=2, k=2, ve=2), nrep=2, lr=0.25, momentum=0.95)
    else:
        config, settings = model.GPTConfig(), dust.recipe('1M', 256)

    network = dust.make_model(config, device, SEED)
    optimizer = dust.make_optimizer(network, settings)
    options = {} if mode == 'upstream' else dict(suffix=mode == 'suffix')
    estimator = dust.DUST(network, settings, SEED, **options)
    runtime['dtype'] = str(estimator.dtype)
    parameters = dict(network.named_parameters())
    names = {parameter: name for name, parameter in parameters.items()}

    try:
        if optimizer.state:
            raise RuntimeError('Expected empty SGD state before the first update.')
        groups = [{**group, 'params': [names[p] for p in group['params']]} for group in optimizer.param_groups]
        initial = dict(weights=tensor_records(parameters.items()), buffers=tensor_records(network.named_buffers()),
                       optimizer=dict(state=dict(optimizer.state), param_groups=groups),
                       rng=rng_record(estimator, device))
        steps = []
        batches = torch.load(inputs, map_location=device, weights_only=True)
        for index, (x, y) in enumerate(batches, 1):
            if mode == 'upstream':
                loss = estimator.step(x, y, optimizer)
            else:
                gradients, valid_tokens, loss = estimator.estimate(x, y)
                estimator.apply(gradients, valid_tokens, optimizer)
                del gradients
            if not math.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at update {index}')
            print(f'Update {index}/{len(batches)} loss {loss}', flush=True)
            steps.append(dict(
                loss=loss,
                gradients=tensor_records((name, parameter.grad) for name, parameter in parameters.items()),
                weights=tensor_records(parameters.items()),
                momentum=tensor_records((name, optimizer.state[parameter]['momentum_buffer'])
                                        for name, parameter in parameters.items()),
                rng=rng_record(estimator, device),
            ))
    finally:
        estimator.close()

    trajectory = dict(model=asdict(config), recipe=asdict(settings), local_order=list(settings.local),
                      initial=initial, steps=steps)
    implementation = 'DUST.step' if mode == 'upstream' else 'DUST.estimate + DUST.apply'
    Path(output).write_text(json.dumps(dict(implementation=implementation, runtime=runtime, trajectory=trajectory),
                                       indent=2, allow_nan=False) + '\n')


def compare(args, device, output):
    report = dict(status='FAIL', upstream=dict(commit=UPSTREAM, sha256=UPSTREAM_HASHES),
                  candidate=dict(commit=args.candidate_commit), device=device, expected_gpu=args.gpu_name, seed=SEED,
                  slurm_job_id=os.getenv('SLURM_JOB_ID'))
    try:
        original_source = output / 'upstream-source'
        stage_upstream(args.upstream_source, original_source)

        import torch

        sys.path.insert(0, str(ROOT))
        from dust import data_hash, file_hash, load_sequences

        report['candidate']['sha256'] = {name: file_hash(ROOT / name) for name in UPSTREAM_HASHES}
        if args.toy:
            batches = toy_batches(2)
        else:
            data_path = args.data_dir / 'train_1M.pt'
            report.update(data_file=str(data_path.resolve()), tokens='1M', population=256)
            batches = split_batches(load_sequences(data_path, 2 * BATCH_SIZE))
        batch_hashes = [data_hash(x, y) for x, y in batches]
        if batch_hashes[0] == batch_hashes[1]:
            raise ValueError('The two update batches must differ.')
        report.update(batch_shape=list(batches[0][0].shape), batch_sha256=batch_hashes,
                      data_sha256=data_hash(*(tensor for batch in batches for tensor in batch)))
        inputs = output / 'inputs.pt'
        torch.save(batches, inputs)

        report['runs'] = {}
        runs = {}
        for source, mode in ((original_source, 'upstream'), (ROOT, 'split')):
            print(f'Running {mode} on {device}...', flush=True)
            run = run_worker(source, mode, inputs, output, device=device, toy=args.toy, gpu_name=args.gpu_name)
            runs[mode] = run
            report['runs'][mode] = dict(implementation=run['implementation'], runtime=run['runtime'],
                                        losses=[step['loss'] for step in run['trajectory']['steps']])
        original, split = runs['upstream'], runs['split']
        for field in ('model', 'recipe', 'local_order'):
            report[field] = split['trajectory'][field]
        difference = first_difference(original['trajectory'], split['trajectory'])
        if difference is None:
            difference = first_difference(original['runtime'], split['runtime'], 'runtime')
        report['first_difference'] = difference
        if difference is None:
            report['status'] = 'PASS'
        else:
            report['error'] = f'First difference at {difference}'
    except (OSError, ValueError, RuntimeError) as error:
        report['error'] = str(error)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-source', required=True, type=Path, help='Directory with b20f7c0 dust.py and model.py.')
    parser.add_argument('--output', required=True, type=Path, help='New directory for the report and child artifacts.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'), help='Directory containing train_1M.pt.')
    parser.add_argument('--candidate-commit', help='Commit of the candidate source archive. Required on CUDA.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), help='Defaults to CUDA, or CPU with --toy.')
    parser.add_argument('--gpu-name', default='NVIDIA L40S', help='Exact expected CUDA GPU name.')
    parser.add_argument('--toy', action='store_true', help='Compare two masked-label batches on CPU in float32.')
    args = parser.parse_args()
    device = args.device or ('cpu' if args.toy else 'cuda')
    if args.toy != (device == 'cpu'):
        parser.error('Use --toy for CPU or omit --toy for the FineWeb CUDA check.')
    if device == 'cuda' and not args.candidate_commit:
        parser.error('--candidate-commit is required on CUDA.')
    output = args.output.resolve()
    try:
        output.mkdir(parents=True)
    except OSError as error:
        print(f'Cannot create output directory {output}. {error}', file=sys.stderr)
        return 1

    report = compare(args, device, output)
    result = output / 'result.json'
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if 'error' in report:
        print(report['error'], file=sys.stderr)
    print(f"{report['status']} {result}")
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(*sys.argv[2:])
    else:
        sys.exit(main())
