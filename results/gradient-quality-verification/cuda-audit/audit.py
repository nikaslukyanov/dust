"""Audit frozen gradient equivalence and FP32 reference restoration on one L40S."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
if '--toy' in sys.argv[1:]:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True

import torch

MODEL_SEED = 42
ESTIMATE_SEED = 0
REFERENCE_CHUNK = 1
MASKED_TAIL = 5


def finite(value):
    return value if math.isfinite(value) else None


def copy_named(tensors):
    return {name: value.detach().to(device='cpu', copy=True).contiguous()
            for name, value in tensors.items()}


def compare_tensor(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return dict(passed=False, bytes_equal=False, max_abs_diff=None,
                    expected_shape=list(expected.shape), actual_shape=list(actual.shape),
                    expected_dtype=str(expected.dtype), actual_dtype=str(actual.dtype))
    same_bytes = torch.equal(expected.reshape(-1).view(torch.uint8),
                             actual.reshape(-1).view(torch.uint8))
    is_finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
    difference = None
    if is_finite:
        difference = 0.0 if same_bytes else finite((expected.double() - actual.double()).abs().max().item())
    return dict(passed=same_bytes and is_finite, bytes_equal=same_bytes,
                finite=is_finite, max_abs_diff=difference)


def compare_named(expected, actual):
    names_match = expected.keys() == actual.keys()
    tensors = {name: compare_tensor(expected[name], actual[name])
               for name in sorted(expected.keys() & actual.keys())}
    differences = [comparison['max_abs_diff'] for comparison in tensors.values()]
    return dict(passed=names_match and all(item['passed'] for item in tensors.values()),
                max_abs_diff=max(differences, default=0.0) if names_match and None not in differences else None,
                missing=sorted(expected.keys() - actual.keys()),
                extra=sorted(actual.keys() - expected.keys()), tensors=tensors)


def compare_outputs(baseline, found):
    expected, expected_loss = baseline
    actual, actual_loss = found
    losses_finite = math.isfinite(expected_loss) and math.isfinite(actual_loss)
    same_bytes = struct.pack('!d', expected_loss) == struct.pack('!d', actual_loss)
    loss = dict(passed=losses_finite and same_bytes, bytes_equal=same_bytes,
                max_abs_diff=finite(abs(expected_loss - actual_loss)) if losses_finite else None)
    gradients = compare_named(expected, actual)
    return dict(passed=loss['passed'] and gradients['passed'], loss=loss, named_mean_gradients=gradients)


def execution_state(device):
    return dict(grad_enabled=torch.is_grad_enabled(), inference_enabled=torch.is_inference_mode_enabled(),
                autocast_enabled=torch.is_autocast_enabled(device.type),
                autocast_dtype=str(torch.get_autocast_dtype(device.type)),
                autocast_cache_enabled=torch.is_autocast_cache_enabled(),
                matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def parameter_state(model):
    return {name: (parameter.dtype, parameter.data_ptr(), parameter.requires_grad, parameter.grad is None)
            for name, parameter in model.named_parameters()}


def audit(args, result):
    from ab_experiment import actual_runtime
    from dust import DUST, GPTConfig, data_hash, make_model, recipe
    from gpu_diagnostics import frozen_rows, model_state_hash, source_identity
    from gradient_check import estimate_gradients, reference_gradients
    from toy import TOY_CONFIG, toy_recipe

    result['stage'] = 'source'
    result['source'] = dict(path=str(args.source), **source_identity())
    result['stage'] = 'runtime'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision('high')
    result['runtime'].update(actual_runtime(args.toy))
    device = torch.device(result['runtime']['device'])
    if device.type == 'cuda':
        result['runtime']['native_bf16'] = torch.cuda.is_bf16_supported(including_emulation=False)
        if not result['runtime']['native_bf16']:
            raise RuntimeError('The CUDA audit requires native BF16')
        torch.backends.cudnn.allow_tf32 = True
    result['runtime'].update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                             deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                             execution=execution_state(device))

    result['stage'] = 'data'
    config, settings = (TOY_CONFIG, toy_recipe()) if args.toy else (GPTConfig(), recipe('1M', 256))
    result['config'] = asdict(config)
    result['recipe'] = dict(kind='toy' if args.toy else '1M', population=None if args.toy else 256,
                            settings=asdict(settings))
    rows, result['data'] = frozen_rows(args, dict(
        config=dict(batch_size=8, sequence_len=config.sequence_len), data_dir=args.data_dir,
    ))
    x = rows[:, :-1].contiguous()
    y = rows[:, 1:].clone(memory_format=torch.contiguous_format)
    y[0, -MASKED_TAIL:] = -1
    valid = int(y.ne(-1).sum())
    result['data'].update(directory=str(args.data_dir) if args.data_dir else None,
                          input_sha256=data_hash(x), target_sha256=data_hash(y),
                          mask=dict(row=0, start_column=y.shape[1] - MASKED_TAIL,
                                    count=MASKED_TAIL, ignore_index=-1),
                          valid_targets=valid)
    x, y = x.to(device), y.to(device)

    result['stage'] = 'model'
    model = make_model(config, device, MODEL_SEED).eval()
    initial_sha = model_state_hash(model)
    initial_weights = copy_named(model.state_dict())
    if any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError('The initial model must be frozen')
    initial_parameters = parameter_state(model)
    result['model'] = dict(sha256=initial_sha,
                           parameter_dtypes={name: str(state[0]) for name, state in initial_parameters.items()})

    def frozen_state():
        state_sha = model_state_hash(model)
        same_bytes = state_sha == initial_sha
        parameters = parameter_state(model)
        restored = parameters == initial_parameters
        difference = 0.0 if same_bytes else compare_named(initial_weights, copy_named(model.state_dict()))['max_abs_diff']
        return dict(passed=same_bytes and restored, sha256=state_sha, bytes_equal=same_bytes,
                    max_abs_diff=difference, parameter_state_restored=restored)

    def reference(label, baseline=None, ambient=False):
        result['stage'] = label
        active = {}
        outer = execution_state(device)
        grad_scope = torch.no_grad() if ambient else nullcontext()
        autocast = torch.autocast(device.type, dtype=torch.bfloat16) if ambient else nullcontext()
        with grad_scope, autocast:
            before = execution_state(device)
            gradients, loss = reference_gradients(model, x, y, precision='fp32', chunk=REFERENCE_CHUNK,
                                                   precision_settings=active)
            after = execution_state(device)
        expected = dict(valid_targets=valid, autocast_enabled=False, float32_matmul_precision='highest',
                        cuda_matmul_allow_tf32=False if x.is_cuda else None,
                        cudnn_allow_tf32=False if x.is_cuda else None)
        active_ok = active == expected
        ambient_ok = (before['autocast_enabled'] == ambient and before['grad_enabled'] == (not ambient)
                      and (not ambient or before['autocast_dtype'] == 'torch.bfloat16')
                      and not before['inference_enabled'] and before['matmul_precision'] == 'high')
        outer_restored = execution_state(device) == outer
        restored = before == after and outer_restored
        frozen = frozen_state()
        found = copy_named(gradients), loss
        comparison = compare_outputs(found if baseline is None else baseline, found)
        result['checks'][label] = dict(
            passed=active_ok and ambient_ok and restored and frozen['passed'] and comparison['passed']
            and gradients.keys() == initial_parameters.keys(),
            loss=finite(loss), active_precision=dict(passed=active_ok, expected=expected, observed=active),
            ambient=dict(passed=ambient_ok and restored, before=before, after=after, outer_restored=outer_restored),
            frozen_state=frozen, gradient_names_match_model=gradients.keys() == initial_parameters.keys(),
            **({'comparison_to_baseline': comparison} if baseline is not None else {}),
        )
        return found

    reference_baseline = reference('reference_normal_before_hooks')
    reference('reference_ambient_bf16_no_grad', reference_baseline, ambient=True)

    result['stage'] = 'estimator_hooks'
    estimator = DUST(model, settings, seed=MODEL_SEED)
    result['estimator_dtype'] = str(estimator.dtype)
    estimate_baseline, rng_baseline = None, None
    try:
        for label, inference in (('estimate_no_grad_first', False), ('estimate_no_grad_reseeded', False),
                                 ('estimate_scoped_inference', True)):
            result['stage'] = label
            outer = execution_state(device)
            scope = torch.inference_mode() if inference else torch.no_grad()
            with scope:
                scoped = execution_state(device)
                gradients, loss = estimate_gradients(estimator, x, y, seed=ESTIMATE_SEED)
            restored = execution_state(device) == outer
            scope_ok = scoped['inference_enabled'] == inference and not scoped['grad_enabled']
            frozen = frozen_state()
            found = copy_named(gradients), loss
            rng = estimator.generator.get_state()
            names_ok = gradients.keys() == initial_parameters.keys()
            dtype_ok = estimator.dtype == (torch.bfloat16 if x.is_cuda else torch.float32)
            check = result['checks'][label] = dict(
                passed=scope_ok and restored and frozen['passed'] and names_ok and dtype_ok and math.isfinite(loss),
                loss=finite(loss), scoped=scoped, scope_restored=restored, frozen_state=frozen,
                gradient_names_match_model=names_ok, estimator_dtype_ok=dtype_ok,
                perturbation_rng_sha256=data_hash(rng),
            )
            if estimate_baseline is None:
                estimate_baseline, rng_baseline = found, rng
            else:
                comparison = compare_outputs(estimate_baseline, found)
                rng_comparison = compare_tensor(rng_baseline, rng)
                check.update(comparison_to_baseline=comparison, perturbation_rng=rng_comparison,
                             passed=check['passed'] and comparison['passed'] and rng_comparison['passed'])
            del gradients
    finally:
        estimator.close()
    del estimator

    reference('reference_normal_after_inference', reference_baseline)
    result['stage'] = 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New JSON file path.')
    parser.add_argument('--toy', action='store_true', help='Run the same checks with masked CPU toy data.')
    parser.set_defaults(seed=MODEL_SEED)
    args = parser.parse_args()
    if args.toy == (args.data_dir is not None):
        parser.error('Provide --data-dir for CUDA or --toy for CPU.')
    args.source = args.source.resolve()
    args.data_dir = args.data_dir.resolve() if args.data_dir else None
    sys.path[:0] = [str(args.source), str(args.source / 'scripts')]
    result = dict(
        schema_version=1, status='running', stage='imports', mode='cpu-toy' if args.toy else 'cuda-l40s',
        script=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        argv=[sys.executable, *sys.argv], cwd=str(Path.cwd()), source_path=str(args.source),
        model_seed=MODEL_SEED, estimate_seed=ESTIMATE_SEED, reference_chunk=REFERENCE_CHUNK,
        runtime=dict(torch=str(torch.__version__), build_cuda=torch.version.cuda,
                     environment={name: os.environ.get(name) for name in
                                  ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES',
                                   'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}),
        checks={},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    try:
        audit(args, result)
        result['status'] = 'passed' if all(check['passed'] for check in result['checks'].values()) else 'failed'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
        print(f'{result["stage"]}: {type(error).__name__}: {error}', file=sys.stderr)
    pending = args.output.with_name(args.output.name + '.tmp')
    with pending.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    pending.replace(args.output)
    print(f'{result["status"]}: {args.output}')
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
