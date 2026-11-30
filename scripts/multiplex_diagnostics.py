"""Compare two-group DUST estimators on one frozen batch per model state."""
import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
from itertools import groupby, product
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

if __name__ == '__main__':
    if '--toy' in sys.argv[1:]:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if '--dry-run' in sys.argv[1:]:
        sys.dont_write_bytecode = True

import torch

STARTUP_MODULES = frozenset(sys.modules) if __name__ == '__main__' else frozenset()
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation'), str(ROOT / 'scripts')]
cache_prefix, dont_write_bytecode = sys.pycache_prefix, sys.dont_write_bytecode
# Python's bytecode cache mirror cannot exist beneath a regular file.
sys.pycache_prefix = str(SCRIPT)
sys.dont_write_bytecode = True
try:
    from gpu_diagnostics import TRAIN_FILE, error_details, frozen_rows, model_state_hash, source_identity
    from ab_experiment import actual_runtime, validate_seeds, write_json
    from dust import GPTConfig, data_hash, make_model
    from multiplex_experiment import METHODS, run_frozen_comparison, work_counts
    from multiplexing import KINDS, code_length
    from toy import TOY_BATCH, TOY_CONFIG
    from verify_data import sha256, verify_data
finally:
    sys.pycache_prefix, sys.dont_write_bytecode = cache_prefix, dont_write_bytecode

SOURCE_FILES = ('scripts/multiplex_diagnostics.py', 'new_implementation/multiplex_experiment.py')


def checked_archive(source):
    if source['launch_sha256'] is None:
        raise RuntimeError('Use a Git checkout or a source directory beside launch.json and source.tar')
    launch_bytes = (ROOT.parent / 'launch.json').read_bytes()
    launch = json.loads(launch_bytes)
    commit = source['commit']
    if launch.get('commit') != commit or hashlib.sha256(launch_bytes).hexdigest() != source['launch_sha256']:
        raise RuntimeError('launch.json changed during source verification')
    archive_bytes = (ROOT.parent / 'source.tar').read_bytes()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    if archive_sha256 != launch.get('source_archive_sha256'):
        raise RuntimeError('source.tar does not match launch.json source_archive_sha256')
    with tarfile.open(fileobj=BytesIO(archive_bytes), mode='r:') as archive:
        archive_commit = archive.pax_headers.get('comment', '')
        if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', archive_commit) or archive_commit != commit:
            raise RuntimeError('source.tar Git commit does not match launch.json commit')
        for name, digest in source['files'].items():
            try:
                member = archive.getmember(name)
            except KeyError as error:
                raise RuntimeError(f'source.tar is missing {name}') from error
            if not member.isfile():
                raise RuntimeError(f'source.tar must contain a regular file for {name}')
            with archive.extractfile(member) as content:
                if hashlib.sha256(content.read()).hexdigest() != digest:
                    raise RuntimeError(f'Diagnostic source differs from source.tar: {name}')
    return archive_sha256


def checked_source(*, extra_files=(), startup_modules=STARTUP_MODULES):
    source = source_identity(extra_files=(*SOURCE_FILES, *extra_files))
    project_paths = [Path(name) for name in source['files'] if name.endswith('.py')]
    preloaded = startup_modules.intersection(path.stem for path in project_paths)
    if preloaded:
        names = ', '.join(sorted(preloaded))
        raise RuntimeError(f'Project modules loaded before the diagnostic CLI started: {names}')
    for path in project_paths:
        module = sys.modules.get(path.stem)
        if module is None:
            continue
        origin = getattr(getattr(module, '__spec__', None), 'origin', None)
        if origin is None or Path(origin).resolve() != ROOT / path:
            raise RuntimeError(f'Loaded {path.stem} from {origin}, expected {ROOT / path}')

    if (ROOT / '.git').exists():
        commit = source['commit']
        for name, digest in source['files'].items():
            blob = subprocess.run(['git', '-C', str(ROOT), 'cat-file', 'blob', f'{commit}:{name}'],
                                  capture_output=True)
            if blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != digest:
                raise RuntimeError(f'Diagnostic source differs from HEAD {commit}: {name}')
    else:
        source['source_archive_sha256'] = checked_archive(source)
    return source


def frozen_input_parser(description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True, help='New directory for manifest and result JSON.')
    parser.add_argument('--toy', action='store_true', help='Use the synthetic CPU model and batch.')
    parser.add_argument('--data-dir', type=Path, help='Prepared FineWeb directory (default: data).')
    parser.add_argument('--checkpoint', type=Path, action='append', default=[],
                        help='Model state dict. Repeat to compare several.')
    parser.add_argument('--include-initialized', action='store_true', help='Include seeded weights alongside checkpoints.')
    parser.add_argument('--seed', type=int, default=42, help='Model initialization and synthetic batch seed.')
    parser.add_argument('--dry-run', action='store_true', help='Print the planned cells without creating files.')
    return parser


def comparison_parser(description, methods, *, passes, seeds):
    parser = frozen_input_parser(description)
    parser.add_argument('--layers', nargs='+', type=int, default=[0])
    parser.add_argument('--sigmas', nargs='+', type=float, default=[0.2])
    parser.add_argument('--nrep', nargs='+', type=int, choices=(1, 2, 4, 8, 16), default=[2])
    parser.add_argument('--passes', type=int, default=passes)
    parser.add_argument('--methods', nargs='+', choices=methods, default=list(methods))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(seeds), help='Paired perturbation seeds.')
    parser.add_argument('--warmup', type=int, default=3, help='Discarded estimates per cell.')
    parser.add_argument('--reference-chunk', type=int, default=1, help='Sequences per FP32 backward pass.')
    return parser


def validate_frozen_inputs(args):
    config, batch = (TOY_CONFIG, TOY_BATCH) if args.toy else (GPTConfig(), 8)
    args.checkpoint = [path.resolve() for path in args.checkpoint]
    validate_seeds([args.seed])
    if args.toy and args.data_dir:
        raise ValueError('--data-dir requires the FineWeb CUDA diagnostic')
    if len(set(args.checkpoint)) != len(args.checkpoint):
        raise ValueError('--checkpoint values must be unique')
    for path in args.checkpoint:
        if not path.is_file():
            raise ValueError(f'Checkpoint does not exist: {path}')
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f'Choose a new output directory: {args.output}')
    return config, batch


def validate_comparison_args(args, *, extra_fields=()):
    config, batch = validate_frozen_inputs(args)
    validate_seeds(args.seeds)
    if len(args.seeds) < 5:
        raise ValueError('--seeds needs at least five perturbation seeds')
    for field in ('layers', 'sigmas', 'nrep', 'methods', *extra_fields):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            raise ValueError(f'--{field} values must be unique')
    if min(args.layers) < 0 or max(args.layers) >= config.n_layer:
        raise ValueError(f'--layers must be in 0 through {config.n_layer - 1}')
    if any(not math.isfinite(sigma) or sigma <= 0 for sigma in args.sigmas):
        raise ValueError('--sigmas must be finite and positive')
    if args.warmup < 3:
        raise ValueError('--warmup needs at least three discarded estimates')
    if not 1 <= args.reference_chunk <= batch:
        raise ValueError(f'--reference-chunk must be between 1 and {batch}')
    return config, batch


def parse_args(argv):
    parser = comparison_parser(__doc__, METHODS, passes=16, seeds=range(100, 105))
    args = parser.parse_args(argv)
    try:
        config, batch = validate_comparison_args(args)
        for nrep in args.nrep:
            divisor = 2 * nrep if 'separate/2' in args.methods else nrep
            if args.passes <= 0 or args.passes % divisor:
                raise ValueError(f'--passes must be positive and divisible by {divisor} for nrep {nrep}')
            order = code_length(2)
            if any(method in KINDS for method in args.methods) and args.passes % order:
                raise ValueError(f'--passes must be divisible by the code length {order}')
    except ValueError as error:
        parser.error(str(error))
    return args, config, batch


def checkpoint_paths(args):
    checkpoints = [str(path) for path in args.checkpoint]
    if args.include_initialized or not checkpoints:
        checkpoints.insert(0, None)
    return checkpoints


def comparison_manifest(args, config, batch, cells):
    return dict(
        schema_version=1, mode='cpu-toy' if args.toy else 'l40s', config=dict(**asdict(config), batch_size=batch),
        data_dir=None if args.toy else str((args.data_dir or Path('data')).resolve()),
        seed=args.seed, seeds=args.seeds, warmup=args.warmup, reference_chunk=args.reference_chunk,
        estimate_precision='fp32' if args.toy else 'bf16 autocast',
        estimate_float32_matmul_precision='highest' if args.toy else 'high',
        timing_scope='Estimate timing includes reseeding, direct or coded errors, reassembly, and normalization. '
                     'Capture, reference, quality statistics, and warm-ups are accounted for separately. '
                     'Host time ends before the final CUDA timing synchronization. CUDA event time can include idle gaps.',
        work_scope='Suffix FLOPs cover block and head matmuls for one estimate. Clean capture covers these matmuls '
                   'for a full forward. Noise, decoding, reassembly, and other operations are outside the FLOP counts.',
        cells=cells,
    )


def comparison_plan(args, config, batch):
    cells = [
        dict(checkpoint=checkpoint, nrep=nrep, layer=layer, sigma=sigma, passes=args.passes, method=method,
             work=work_counts(config, batch, layer, nrep, args.passes, method))
        for checkpoint, nrep, layer, sigma, method
        in product(checkpoint_paths(args), args.nrep, args.layers, args.sigmas, args.methods)
    ]
    return comparison_manifest(args, config, batch, cells)


def compare_checkpoint(args, config, x, y, cells, state, persist, run_comparison=run_frozen_comparison):
    path = cells[0]['checkpoint']
    model = make_model(config, x.device, args.seed).eval()
    if path is not None:
        path = Path(path)
        state['checkpoint'] = dict(path=str(path), sha256=sha256(path))
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        if sha256(path) != state['checkpoint']['sha256']:
            raise RuntimeError(f'Checkpoint changed during loading: {path}')
    state['model_state_sha256'] = model_state_hash(model, include_nonpersistent_buffers=True)
    try:
        run_comparison(model, x, y, cells, state, seeds=args.seeds, warmup=args.warmup,
                       reference_chunk=args.reference_chunk, persist=persist)
    finally:
        state['model_state_sha256_after'] = model_state_hash(model, include_nonpersistent_buffers=True)
        if state['model_state_sha256_after'] != state['model_state_sha256']:
            raise RuntimeError('Frozen model parameters or buffers changed')


def run(args, config, plan, argv, *, script=SCRIPT, verify_source=checked_source, run_comparison=run_frozen_comparison):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest_path, result_path = output / 'manifest.json', output / 'result.json'
    manifest = dict(**plan, reproduction_argv=[sys.executable, str(script), *argv],
                    cwd=str(Path.cwd()))
    result = dict(schema_version=1, status='partial', frozen_states=[],
                  cells=[dict(**cell, status='pending', samples=[]) for cell in plan['cells']])

    def persist():
        write_json(result_path, result)

    write_json(manifest_path, manifest)
    persist()
    precision = torch.get_float32_matmul_precision()
    try:
        manifest['source'] = verify_source()
        manifest['runtime'] = actual_runtime(args.toy)
        torch.set_float32_matmul_precision(plan['estimate_float32_matmul_precision'])
        manifest['runtime'].update(
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
        )
        rows, manifest['data'] = frozen_rows(args, plan)
        if not args.toy:
            verified = verify_data(Path(plan['data_dir']), ROOT / 'tokenizer/tokenizer.json', (TRAIN_FILE,))
            if any(value != manifest['data'][key] for key, value in verified.items()):
                raise RuntimeError('FineWeb data changed during loading')
        device = torch.device(manifest['runtime']['device'])
        x, y = rows[:, :-1].contiguous().to(device), rows[:, 1:].contiguous().to(device)
        manifest['data']['inputs_targets_sha256'] = data_hash(x, y)
        write_json(manifest_path, manifest)
        for _, cells in groupby(result['cells'], lambda cell: cell['checkpoint']):
            state = dict(checkpoint=None, batch_sha256=manifest['data']['tensor_sha256'])
            result['frozen_states'].append(state)
            with torch.random.fork_rng(devices=[device] if x.is_cuda else []):
                compare_checkpoint(args, config, x, y, list(cells), state, persist, run_comparison)
            state['inputs_targets_sha256_after'] = data_hash(x, y)
            if state['inputs_targets_sha256_after'] != manifest['data']['inputs_targets_sha256']:
                raise RuntimeError('Frozen batch changed')
            persist()
        result['source_after'] = verify_source()
        if result['source_after'] != manifest['source']:
            raise RuntimeError('Diagnostic source changed during the run')
        if any(cell['status'] != 'complete' for cell in result['cells']):
            raise RuntimeError('Incomplete comparison matrix')
        result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=error_details(error))
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        write_json(manifest_path, manifest)
    finally:
        torch.set_float32_matmul_precision(precision)
    persist()
    return 0 if result['status'] == 'complete' else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, config, batch = parse_args(argv)
    plan = comparison_plan(args, config, batch)
    if args.dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    try:
        return run(args, config, plan, argv)
    except OSError as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
