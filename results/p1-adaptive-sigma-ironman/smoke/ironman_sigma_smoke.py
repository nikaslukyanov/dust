"""Verify exact stock equivalence and checkpoint resume in a deterministic smoke."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args()
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if not args.toy:
        if args.data_dir is None or not args.deterministic:
            parser.error('The native engineering smoke requires --data-dir and --deterministic')
        if workspace != ':4096:8':
            parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    root = args.source.resolve()
    sys.path[:0] = [str(root), str(root / 'new_implementation'), str(root / 'scripts')]
    import torch
    from ab_experiment import actual_runtime
    import dust
    from checkpoint import tensor_map_sha256
    import gpu_diagnostics as diagnostics
    from model import GPTConfig
    from toy import TOY_CONFIG, toy_data, toy_recipe
    from verify_data import sha256, verify_data

    draft_path = root / 'tasks/p1-protocol-ironman.json'
    draft = json.loads(draft_path.read_text())
    expected_gpu = None if args.toy else draft['expected_gpu']
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision('high')
    runtime = actual_runtime(args.toy, pilot=True, expected_gpu=expected_gpu)
    runtime['cublas_workspace_config'] = workspace
    device = torch.device(runtime['device'])
    config = TOY_CONFIG if args.toy else GPTConfig()
    settings = toy_recipe() if args.toy else dust.recipe('1M', 256)
    batch = 1 if args.toy else 8
    if args.toy:
        training, validation, _ = toy_data(2, batch=batch, held_out=batch, seed=42)
        data_identity = dict(mode='synthetic-engineering-smoke')
    else:
        data_identity = verify_data(args.data_dir, root / 'tokenizer/tokenizer.json', ['train_1M.pt'])
        assert data_identity['files']['train_1M.pt'] == draft['data_file_sha256']
        rows = dust.load_sequences(args.data_dir / 'train_1M.pt', 3 * batch)
        training, validation = rows[:2 * batch], rows[2 * batch:3 * batch]
        data_identity['validation_role'] = 'development training rows 16-23; smoke only'
    source = diagnostics.source_identity(extra_files=diagnostics.QUALITY_COMPARISON_FILES)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='running', toy=args.toy, scope='engineering correctness', source=source, data=data_identity,
                   recipe=asdict(settings), device=str(device), torch=runtime['torch'],
                   cuda=runtime.get('cuda'), gpu=runtime.get('gpu'), expected_gpu=expected_gpu, runtime=runtime,
                   draft_sha256=sha256(draft_path),
                   script_sha256=sha256(Path(__file__)), argv=sys.argv)
    report = args.output / 'smoke.json'

    def publish():
        report.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            assert left.dtype == right.dtype and left.shape == right.shape
            assert torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                               right.contiguous().reshape(-1).view(torch.uint8))
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right, strict=True):
                equal(a, b)
        else:
            assert left == right

    ema = dict(kind='ema', decay=0.5, low=0.35, high=0.65,
               update_interval=1, minimum_valid_observations=1)
    cases = dict(stock=None, fixed=dict(kind='fixed', scales=[0.2] * config.n_layer), adaptive=ema)
    started = time.monotonic()
    publish()
    try:
        model = dust.make_model(config, device, 42)
        weights_before = diagnostics.model_state_hash(model)
        x, y = (part.contiguous().to(device) for part in
                (training[:batch, :-1], training[:batch, 1:]))
        equivalence = {}
        for name, sigma in cases.items():
            estimator = dust.DUST(model, settings, seed=17, sigma=sigma)
            try:
                gradients, valid, loss = estimator.estimate(x, y)
                equivalence[name] = dict(gradient_sha256=tensor_map_sha256(gradients),
                                         generator_sha256=tensor_map_sha256({'state': estimator.generator.get_state()}),
                                         valid=int(valid), loss=float(loss))
                del gradients
            finally:
                estimator.close()
        receipt['stock_equivalence'] = equivalence
        publish()
        assert equivalence['stock'] == equivalence['fixed'] == equivalence['adaptive']
        assert diagnostics.model_state_hash(model) == weights_before
        del model, x, y
        options = dict(steps=2, eval_interval=1, seed=42, device=device, batch_size=batch,
                       checkpoint_interval=1, sigma=ema, echo=lambda _: None)
        straight, resumed = (args.output / name for name in ('straight', 'resumed'))
        dust.train(config, settings, training, validation, None, straight, **options)
        dust.train(config, settings, training, validation, None, resumed, **dict(options, steps=1))
        dust.train(config, settings, training, validation, None, resumed, resume=True, **options)
        states = [torch.load(path / 'state.pt', weights_only=False, map_location='cpu')
                  for path in (straight, resumed)]
        assert all(state['step'] == 2 for state in states)
        checked = ('model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'sigma')
        for key in checked:
            equal(states[0][key], states[1][key])
        equal(states[0]['extra']['best_state'], states[1]['extra']['best_state'])
        for path, state in zip((straight, resumed), states, strict=True):
            weights = torch.load(path / 'best.pt', weights_only=True, map_location='cpu')
            equal(weights, state['extra']['best_state'])
        for a, b in zip(states[0]['extra']['history'], states[1]['extra']['history'], strict=True):
            for key in ('step', 'train_loss', 'val_loss', 'sigma', 'draws', 'flops', 'flops_executed'):
                equal(a.get(key), b.get(key))
        receipt['resume'] = dict(equal_state_fields=list(checked), tensor_equality='byte-for-byte',
                                 selected_weights_equal=True,
                                 deterministic_history_equal=True,
                                 final_weights_sha256=tensor_map_sha256(states[0]['model']))
        receipt['timing'] = json.loads((straight / 'result.json').read_text())['timing']
        receipt['source_after'] = diagnostics.source_identity(extra_files=diagnostics.QUALITY_COMPARISON_FILES)
        assert receipt['source'] == receipt['source_after']
        receipt['status'] = 'cpu-plumbing-pass' if args.toy else 'native-pass'
    except BaseException as error:
        receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - started
        publish()


if __name__ == '__main__':
    main()
