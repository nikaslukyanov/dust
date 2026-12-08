"""Measure exact agreement at initialization with the unchanged population-256 estimator."""

import argparse
from dataclasses import asdict
from itertools import combinations
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch


SOURCE_COMMIT = '583ad6a1ae8392e17fa55c55e903759a42894098'
DATA_SHA256 = 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'
EXPECTED_GPU = 'NVIDIA GeForce RTX 3090'
MODEL_SEED = 42
PERTURBATION_SEED = 17
EMA = dict(kind='ema', decay=0.5, low=0.35, high=0.65,
           update_interval=1, minimum_valid_observations=1)


def compare_tensor_maps(left, right):
    from checkpoint import tensor_map_sha256

    if left.keys() != right.keys():
        raise ValueError('Compared tensor maps have different names')
    tensors = {}
    for name, a in sorted(left.items()):
        b = right[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'{name}: compared tensors have different shape or dtype')
        a_hash = tensor_map_sha256({name: a})
        b_hash = tensor_map_sha256({name: b})
        different = int(torch.count_nonzero(a != b))
        max_abs_diff = l2_diff = 0.0
        if different:
            delta = a.to(torch.float64) - b
            max_abs_diff = float(delta.abs().max())
            l2_diff = float(torch.linalg.vector_norm(delta))
        tensors[name] = dict(
            shape=list(a.shape), dtype=str(a.dtype), exact=different == 0,
            bitwise_equal=a_hash == b_hash, left_sha256=a_hash, right_sha256=b_hash,
            different_values=different, max_abs_diff=max_abs_diff if math.isfinite(max_abs_diff) else None,
            l2_diff=l2_diff if math.isfinite(l2_diff) else None,
        )
    return dict(exact=all(row['exact'] for row in tensors.values()),
                bitwise_equal=all(row['bitwise_equal'] for row in tensors.values()),
                tensors=tensors)


def runtime_flags(mode, device):
    if mode == 'deterministic':
        torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    cuda = torch.backends.cuda
    cudnn = torch.backends.cudnn
    return dict(
        mode=mode, device=str(device), python=platform.python_version(), torch=str(torch.__version__),
        cuda_build=torch.version.cuda, torch_threads=torch.get_num_threads(),
        default_dtype=str(torch.get_default_dtype()),
        environment={name: os.getenv(name) for name in (
            'CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        )},
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fill_uninitialized_memory=torch.utils.deterministic.fill_uninitialized_memory,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=cuda.matmul.allow_tf32,
        allow_bf16_reduced_precision_reduction=cuda.matmul.allow_bf16_reduced_precision_reduction,
        allow_fp16_reduced_precision_reduction=cuda.matmul.allow_fp16_reduced_precision_reduction,
        sdpa=dict(flash=cuda.flash_sdp_enabled(), memory_efficient=cuda.mem_efficient_sdp_enabled(),
                  math=cuda.math_sdp_enabled(), cudnn=cuda.cudnn_sdp_enabled()),
        cudnn=dict(enabled=cudnn.enabled, deterministic=cudnn.deterministic,
                   benchmark=cudnn.benchmark, allow_tf32=cudnn.allow_tf32),
    )


def validate_cuda(runtime):
    if runtime['torch'] != '2.10.0+cu128' or runtime['cuda_build'] != '12.8':
        raise RuntimeError('Expected torch 2.10.0+cu128')
    deterministic = runtime['mode'] == 'deterministic'
    workspace = runtime['environment']['CUBLAS_WORKSPACE_CONFIG']
    if workspace != (':4096:8' if deterministic else None):
        raise RuntimeError('Start Python with CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic mode or unset it for default mode')
    if runtime['deterministic_algorithms'] != deterministic or runtime['deterministic_warn_only']:
        raise RuntimeError('Unexpected deterministic algorithm flags')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible CUDA device')
    gpu = torch.cuda.get_device_properties(0)
    runtime.update(gpu=gpu.name, capability=[gpu.major, gpu.minor], total_memory=gpu.total_memory,
                   gpu_uuid=str(getattr(gpu, 'uuid', None)), bf16_supported=torch.cuda.is_bf16_supported())
    if gpu.name != EXPECTED_GPU or not runtime['bf16_supported']:
        raise RuntimeError(f'Expected one BF16-capable {EXPECTED_GPU}, found {gpu.name}')


def run_case(estimator, x, y, *, replay=False):
    embedding_inputs = {}
    reassemble = estimator.reassemble

    def observe_embedding(site, error):
        gradient = reassemble(site, error)
        if isinstance(estimator.modules[site], torch.nn.Embedding):
            embedding_inputs[site] = (estimator.inputs[site], error)
        return gradient

    estimator.reassemble = observe_embedding
    try:
        rng_before = estimator.generator.get_state()
        sigma_state_before = estimator.sigma_state_dict()
        gradients, valid, loss = estimator.estimate(x, y)
        rng_after = estimator.generator.get_state()
        replays = {
            site + '.weight': reassemble(site, error).cpu()
            for site, (_, error) in embedding_inputs.items()
        } if replay else {}
        raw = dict(
            gradients={name: tensor.cpu() for name, tensor in gradients.items()},
            clean_loss={'per_token': estimator.clean_loss.cpu()},
            embeddings={
                site + '.weight': {'indices': indices.cpu(), 'errors': errors.cpu()}
                for site, (indices, errors) in embedding_inputs.items()
            },
            rng_before=rng_before.cpu(), rng_after=rng_after.cpu(), embedding_replay=replays,
        )
        state = dict(
            loss=float(loss), valid_tokens=int(valid), estimate_dtype=str(estimator.dtype),
            sigma_state_before=sigma_state_before, sigma_state_after=estimator.sigma_state_dict(),
            sigma_records=estimator.pending_sigma_record,
        )
        return raw, state
    finally:
        estimator.close()


def compare_cases(output, left, right):
    a, b = [torch.load(output / case['tensor_file'], map_location='cpu', weights_only=True, mmap=True)
            for case in (left, right)]
    gradients = compare_tensor_maps(a['gradients'], b['gradients'])
    clean_loss = compare_tensor_maps(a['clean_loss'], b['clean_loss'])
    embeddings = {
        part: compare_tensor_maps({name: tensor[part] for name, tensor in a['embeddings'].items()},
                                  {name: tensor[part] for name, tensor in b['embeddings'].items()})
        for part in ('indices', 'errors')
    }
    loss_equal = left['loss'] == right['loss']
    valid_equal = left['valid_tokens'] == right['valid_tokens']
    rng_before_equal = torch.equal(a['rng_before'], b['rng_before'])
    rng_after_equal = torch.equal(a['rng_after'], b['rng_after'])
    equivalent = (gradients['exact'] and gradients['bitwise_equal'] and clean_loss['exact']
                  and clean_loss['bitwise_equal'] and loss_equal and valid_equal
                  and rng_before_equal and rng_after_equal)
    return dict(gradients=gradients, clean_loss=clean_loss, embedding_inputs=embeddings,
                loss_equal=loss_equal, valid_equal=valid_equal, rng_before_equal=rng_before_equal,
                rng_after_equal=rng_after_equal, bitwise_equivalent=equivalent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, help='Path to pinned train_1M.pt')
    parser.add_argument('--mode', choices=('default', 'deterministic'), default='default')
    parser.add_argument('--toy', action='store_true')
    args = parser.parse_args()
    if not args.toy and args.data is None:
        parser.error('--data is required for a native probe')
    root = args.source.resolve()
    sys.path[:0] = [str(root), str(root / 'new_implementation'), str(root / 'scripts')]
    import dust
    import gpu_diagnostics as diagnostics
    import model as model_module
    from checkpoint import tensor_map_sha256
    from toy import TOY_CONFIG, toy_recipe, toy_sequences
    from verify_data import sha256

    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / 'attribution.json'
    provenance = dict(schema_version=1, kind='exact-gradient-attribution', toy=args.toy,
                      status='running', argv=sys.argv, script_sha256=sha256(Path(__file__)),
                      requested_mode=args.mode, model_seed=MODEL_SEED, perturbation_seed=PERTURBATION_SEED,
                      cases={})
    state_hash = lambda model: diagnostics.model_state_hash(model, include_nonpersistent_buffers=True)
    source_identity = lambda: diagnostics.source_identity(extra_files=diagnostics.QUALITY_COMPARISON_FILES)

    def publish():
        diagnostics.write_json(report_path, provenance)

    try:
        provenance['source_before'] = source_identity()
        device = torch.device('cpu' if args.toy else 'cuda:0')
        if args.toy:
            torch.set_num_threads(1)
        provenance['runtime'] = runtime_flags(args.mode, device)
        config = TOY_CONFIG if args.toy else model_module.GPTConfig()
        settings = toy_recipe() if args.toy else dust.recipe('1M', 256)
        if args.toy:
            rows = toy_sequences(1, MODEL_SEED)
            data = dict(role='synthetic training fixture')
        else:
            validate_cuda(provenance['runtime'])
            if provenance['source_before']['commit'] != SOURCE_COMMIT:
                raise ValueError(f'Expected source commit {SOURCE_COMMIT}')
            subprocess.run(['git', '-C', str(root), 'diff', '--exit-code', SOURCE_COMMIT, '--',
                            *provenance['source_before']['files']], check=True)
            data = dict(role='development training prefix', file=str(args.data.resolve()),
                        sha256=sha256(args.data))
            if data['sha256'] != DATA_SHA256:
                raise ValueError('Unexpected train_1M.pt SHA-256')
            rows = dust.load_sequences(args.data, 8, config.sequence_len, offset=0)
        x_cpu, y_cpu = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        provenance.update(
            data=dict(**data, first_row=0, row_count=len(rows), source_shape=list(rows.shape),
                      input_shape=list(x_cpu.shape), dtype=str(rows.dtype),
                      token_ids_repeated=x_cpu.numel() - x_cpu.unique().numel(),
                      batch_sha256=tensor_map_sha256({'x': x_cpu, 'y': y_cpu})),
            recipe=asdict(settings), config=asdict(config), fast=model_module.FAST,
        )
        torch.save({'x': x_cpu, 'y': y_cpu}, args.output / 'batch.pt')
        x, y = x_cpu.to(device), y_cpu.to(device)
        model = dust.make_model(config, device, MODEL_SEED)
        provenance['model_sha256_before'] = state_hash(model)
        provenance['model_training'] = model.training
        names = set(dict(model.named_parameters()))
        cases = dict(stock_a=None, fixed_0_2=dict(kind='fixed', scales=[0.2] * config.n_layer),
                     ema_initial_0_2=EMA, stock_b=None)
        publish()
        for name, sigma in cases.items():
            print(f'Measuring {name}', flush=True)
            estimator = dust.DUST(model, settings, seed=PERTURBATION_SEED, sigma=sigma)
            raw, case = run_case(estimator, x, y, replay=name == 'stock_b')
            del estimator
            if raw['gradients'].keys() != names or case['valid_tokens'] != y_cpu.numel():
                raise RuntimeError(f'Unexpected gradient names or valid-token count in {name}')
            tensor_file = args.output / f'{name}.pt'
            torch.save(raw, tensor_file)
            case.update(
                tensor_file=tensor_file.name, file_sha256=sha256(tensor_file), sigma=sigma,
                gradient_sha256=tensor_map_sha256(raw['gradients']),
                rng_sha256_before=tensor_map_sha256({'state': raw['rng_before']}),
                rng_sha256_after=tensor_map_sha256({'state': raw['rng_after']}),
                model_sha256_after=state_hash(model),
            )
            provenance['cases'][name] = case
            publish()
            if case['model_sha256_after'] != provenance['model_sha256_before']:
                raise RuntimeError(f'Model state changed after {name}')
            if name == 'stock_b':
                replays = raw['embedding_replay']
                replay_comparison = compare_tensor_maps({key: raw['gradients'][key] for key in replays}, replays)
                provenance['embedding_replay'] = replay_comparison['tensors']
            del raw
        provenance['model_sha256_after'] = provenance['cases']['stock_b']['model_sha256_after']
        provenance['model_unchanged'] = True
        provenance['comparisons'] = {
            f'{a}_vs_{b}': compare_cases(args.output, provenance['cases'][a], provenance['cases'][b])
            for a, b in combinations(cases, 2)
        }
        provenance['pairs_bitwise_equivalent'] = all(
            pair['bitwise_equivalent'] for pair in provenance['comparisons'].values()
        )
        provenance['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        provenance.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        provenance['source_after'] = source_identity()
        if provenance['source_after'] != provenance.get('source_before'):
            provenance.update(status='failed', error='Source identity changed during the probe')
            publish()
            raise RuntimeError(provenance['error'])
        publish()


if __name__ == '__main__':
    main()
