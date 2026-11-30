"""Calibrate and compare nine frozen DUST estimators on disjoint perturbation seeds."""
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    if '--toy' in sys.argv[1:]:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if '--dry-run' in sys.argv[1:]:
        sys.dont_write_bytecode = True

import torch  # noqa: F401, E402 (snapshot startup modules after torch initializes)

STARTUP_MODULES = frozenset(sys.modules) if __name__ == '__main__' else frozenset()
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation'), str(ROOT / 'scripts')]
cache_prefix, dont_write_bytecode = sys.pycache_prefix, sys.dont_write_bytecode
sys.pycache_prefix, sys.dont_write_bytecode = str(SCRIPT), True
try:
    from ab_experiment import validate_seeds
    from adaptive_multiplex_experiment import ALLOCATION, METHODS, initial_recipe, recipe_work, run_frozen_pilot
    from multiplex_diagnostics import (
        checked_source, checkpoint_paths, comparison_manifest, frozen_input_parser, run, validate_frozen_inputs,
    )
finally:
    sys.pycache_prefix, sys.dont_write_bytecode = cache_prefix, dont_write_bytecode

SOURCE_FILES = ('scripts/adaptive_multiplex_diagnostics.py', 'new_implementation/adaptive_multiplex_experiment.py')


def parse_args(argv):
    parser = frozen_input_parser(__doc__)
    parser.add_argument('--calibration-seeds', nargs='+', type=int, default=list(range(300, 308)))
    parser.add_argument('--evaluation-seeds', nargs='+', type=int, default=list(range(400, 408)))
    parser.add_argument('--warmup-seeds', nargs=3, type=int, default=[490, 491, 492])
    args = parser.parse_args(argv)
    try:
        config, batch = validate_frozen_inputs(args)
        if len(args.checkpoint) > 1:
            raise ValueError('The pilot accepts at most one checkpoint')
        streams = (args.calibration_seeds, args.evaluation_seeds, args.warmup_seeds)
        for seeds in streams:
            validate_seeds(seeds)
        if any(len(seeds) < 5 for seeds in streams[:2]):
            raise ValueError('Calibration and evaluation each need at least five seeds')
        if len(set().union(*streams)) != sum(map(len, streams)):
            raise ValueError('Calibration, evaluation and warm-up seeds must be disjoint')
    except ValueError as error:
        parser.error(str(error))
    args.seeds = args.evaluation_seeds
    args.warmup = len(args.warmup_seeds)
    args.reference_chunk = 1
    return args, config, batch


def comparison_plan(args, config, batch):
    initial = initial_recipe(args.toy)
    cells = [
        dict(checkpoint=checkpoint, method=name, code=method.code, policy=method.policy,
             controls=method.controls, initial_recipe=asdict(initial),
             initial_work=recipe_work(initial, config, batch, method.code))
        for checkpoint in checkpoint_paths(args)
        for name, method in METHODS.items()
    ]
    adaptive = sum(cell['policy'] is not None for cell in cells)
    return dict(
        comparison_manifest(args, config, batch, cells),
        diagnostic='frozen_adaptive_multiplexing',
        calibration_seeds=args.calibration_seeds, evaluation_seeds=args.evaluation_seeds,
        warmup_seeds=args.warmup_seeds, allocation=ALLOCATION,
        estimate_counts=dict(calibration=adaptive * len(args.calibration_seeds),
                             evaluation=len(cells) * len(args.evaluation_seeds),
                             warmup=(adaptive + len(cells)) * args.warmup),
        timing_scope=dict(
            calibration='Retained calibration includes split estimation, readout and allocator observation and update. '
                        'Calibration warm-ups include split estimation and skip allocator observation.',
            evaluation='Each sample includes reseeding, the clean pass, replay, gradient normalization and copies. '
                       'Estimator construction, reference, scoring, calibration and warm-ups are outside these samples.',
            clocks='Host time ends before final CUDA timing synchronization. CUDA event time can include idle gaps.',
        ),
        memory_scope=dict(
            reference='Reference CUDA allocations include resident model and batch and the one-sequence FP32 backward.',
            evaluation='Estimate CUDA allocations include model, batch, retained reference and live estimator tensors. '
                       'Reported sample peaks exclude warm-ups and quality scoring.',
            calibration='Calibration CUDA allocations include model, batch and the current estimator cache.',
        ),
        work_scope='Analytic FLOPs for the recipe used by each sample, with needed and dense-executed attention. '
                   'Includes one clean pass and counts shared writer and hidden replay once. '
                   'Draws include all groups. Population and direct forwards cover the direct-loss groups. '
                   'Split measurement, allocator logic and reference backward are outside the FLOP counts.',
        metric_scope='Signed cosine and norms compare full gradient groups and individual matrices. '
                     'Layer-type means weight matrices equally. Bias and variance are finite-seed estimates. '
                     'Paired differences are method minus baseline within each evaluation seed. '
                     'Each frozen model state is a separate descriptive condition.',
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, config, batch = parse_args(argv)
    plan = comparison_plan(args, config, batch)
    if args.dry_run:
        plan['reproduction_argv'] = [sys.executable, str(SCRIPT), *(arg for arg in argv if arg != '--dry-run')]
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    verify_source = partial(checked_source, extra_files=SOURCE_FILES, startup_modules=STARTUP_MODULES)
    compare = partial(run_frozen_pilot, calibration_seeds=tuple(args.calibration_seeds),
                      warmup_seeds=tuple(args.warmup_seeds))
    try:
        return run(args, config, plan, argv, script=SCRIPT, verify_source=verify_source, run_comparison=compare)
    except OSError as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
