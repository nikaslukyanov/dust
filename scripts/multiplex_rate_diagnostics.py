"""Compare three-group multiplexing code rates on frozen model states and batches."""
from dataclasses import asdict
from functools import partial
from itertools import product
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
    from multiplex_diagnostics import (
        checked_source, checkpoint_paths, comparison_manifest, comparison_parser, run, validate_comparison_args,
    )
    from multiplex_rate_experiment import (
        DEFAULT_METHODS, GROUPINGS, SCHEMES, code_prediction, method_order, rate_groups, rate_work_counts,
        run_frozen_rates, validate_rate_passes,
    )
finally:
    sys.pycache_prefix, sys.dont_write_bytecode = cache_prefix, dont_write_bytecode

SOURCE_FILES = ('scripts/multiplex_rate_diagnostics.py', 'new_implementation/multiplex_rate_experiment.py')


def parse_args(argv):
    parser = comparison_parser(__doc__, tuple(SCHEMES), passes=24, seeds=range(200, 208))
    parser.add_argument('--groupings', nargs='+', choices=tuple(GROUPINGS), default=list(GROUPINGS))
    parser.set_defaults(methods=list(DEFAULT_METHODS))
    args = parser.parse_args(argv)
    try:
        config, batch = validate_comparison_args(args, extra_fields=('groupings',))
        for grouping, layer in product(args.groupings, args.layers):
            rate_groups(grouping, layer, config.n_layer)
        for method, nrep in product(args.methods, args.nrep):
            validate_rate_passes(nrep, args.passes, method)
    except ValueError as error:
        parser.error(str(error))
    return args, config, batch


def comparison_plan(args, config, batch):
    cells = []
    for checkpoint, nrep, layer, sigma, grouping in product(
        checkpoint_paths(args), args.nrep, args.layers, args.sigmas, args.groupings,
    ):
        groups = rate_groups(grouping, layer, config.n_layer)
        for method in args.methods:
            cells.append(dict(
                checkpoint=checkpoint, nrep=nrep, layer=layer, sigma=sigma, grouping=grouping,
                groups=[asdict(group) for group in groups], passes=args.passes, method=method,
                work=rate_work_counts(config, batch, groups, nrep, args.passes, method),
            ))
    plan = comparison_manifest(args, config, batch, cells)
    plan.update(
        diagnostic='multiplex_code_rates',
        method_order=method_order(args.methods, args.seeds, args.warmup),
        code_triple_products={method: code_prediction(method, 3) for method in args.methods},
        estimate_counts=dict(retained=len(cells) * len(args.seeds), warmup=len(cells) * args.warmup),
    )
    return plan


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, config, batch = parse_args(argv)
    plan = comparison_plan(args, config, batch)
    if args.dry_run:
        plan['reproduction_argv'] = [sys.executable, str(SCRIPT), *(arg for arg in argv if arg != '--dry-run')]
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    verify_source = partial(checked_source, extra_files=SOURCE_FILES, startup_modules=STARTUP_MODULES)
    try:
        return run(args, config, plan, argv, script=SCRIPT, verify_source=verify_source, run_comparison=run_frozen_rates)
    except OSError as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
