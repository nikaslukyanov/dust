"""Profile DUST estimates and check their gradient quality on a frozen model."""
import argparse
from collections import Counter
from dataclasses import asdict
from itertools import chain, repeat
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

if __name__ == '__main__':
    if '--toy' in sys.argv[1:]:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if '--dry-run' in sys.argv[1:]:
        sys.dont_write_bytecode = True

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ab_experiment import actual_runtime, source_commit, validate_seeds, write_json  # noqa: E402
from ab_results import fingerprint  # noqa: E402
from dust import (  # noqa: E402
    DUST, REWARD_BASELINES, GPTConfig, Recipe, atomic_write_text, data_hash, load_sequences, make_model, recipe,
)
from accounting import RunMeters, analytic_cost, measure  # noqa: E402
from calibration import CASES, SDPA_BACKENDS, calibration_workload, compare_capture  # noqa: E402
from checkpoint import tensor_map_sha256  # noqa: E402
from gradient_check import estimate_gradients, reference_gradients  # noqa: E402
from multiplexing import KINDS  # noqa: E402
from new_implementation.native_gpu import diagnostic_hardware, expected_gpu_for  # noqa: E402
from profiling import profile_estimate  # noqa: E402
from quality_metrics import (  # noqa: E402
    MatrixStatistics, compare_gradients, fit_quality_curves, grouped_statistics, summarize_matrix_samples,
)
from roofline import ATTENTION_KERNELS, L40S, mfu  # noqa: E402
from sigma_control import SigmaConfig  # noqa: E402
from toy import TOY_BATCH, TOY_CONFIG, toy_recipe, toy_sequences  # noqa: E402
from verify_data import sha256, verify_data  # noqa: E402

TRAIN_FILE = 'train_1M.pt'
TOY_ROW_COUNT = 256
POPULATIONS = (256, 1024, 4096, 16384)
SOURCE_FILES = (
    'dust.py', 'model.py', 'requirements.txt', 'scripts/diagnostics_gpu.sbatch',
    *(f'scripts/{name}.py' for name in
      ('ab_experiment', 'ab_results', 'campaign_matrix', 'check_baseline_results', 'gpu_diagnostics', 'launch_ab',
       'launch_diagnostics', 'summarize_trace', 'verify_data')),
    *(f'new_implementation/{name}.py' for name in
      ('accounting', 'allocation', 'calibration', 'checkpoint', 'gradient_check', 'groups',
       'multiplexing', 'profiling', 'quality_metrics', 'roofline', 'run_metrics', 'schedule', 'toy',
       'trace_summary', 'tracking', 'sigma_control', 'learned_baseline', 'cuda_cutoff', 'native_gpu')),
)
CALIBRATION_COMMANDS = ('calibrate', 'capture-nsys')
QUALITY_COMPARISON_FILES = ('new_implementation/quality_protocol.py', 'scripts/compare_quality.py')
NSYS_SOURCE_FILES = ('new_implementation/nsys_trace.py', 'scripts/nsys_calibration.py', 'scripts/launch_nsys.py')


def parse_args(argv, *, launcher=False, paired=False):
    description = 'Submit a frozen-model diagnostic on one Insomnia L40S.' if launcher else __doc__
    if paired:
        description = 'Pair ordinary DUST calibration with an Nsight Systems estimate capture.'
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    if paired:
        parser.set_defaults(command='calibrate')
        parser.add_argument('--nsys', type=Path, default=Path('/usr/local/cuda-12.3/bin/nsys'))
        commands = {'calibrate': parser}
    else:
        subparsers = parser.add_subparsers(dest='command', required=True)
        names = ('profile', 'quality', 'calibrate')
        if not launcher:
            names += ('capture-nsys',)
        commands = {name: subparsers.add_parser(name, allow_abbrev=False) for name in names}
    for name, command in commands.items():
        command.add_argument('--output', type=Path, required=True)
        if launcher or paired or name == 'capture-nsys':
            command.set_defaults(toy=False)
        else:
            command.add_argument('--toy', action='store_true', help='Run on CPU with synthetic tokens.')
        command.add_argument('--seed', type=int, default=42, help='Model seed and base profile RNG seed.')
        command.add_argument('--data-dir', type=Path, help='Prepared data directory (default: data).')
        command.add_argument('--checkpoint', type=Path, help='Load a model state dict, such as best.pt.')
        command.add_argument('--dry-run', action='store_true', help='Print the plan without creating files.')
        if name != 'quality':
            command.add_argument('--warmup', type=int, default=3)
            command.add_argument('--repeats', type=int, default=5)
        if name in CALIBRATION_COMMANDS:
            command.add_argument('--case', choices=CASES, required=True)
    if 'profile' in commands:
        commands['profile'].add_argument('--active', type=int, default=1)
        quality = commands['quality']
        quality.add_argument('--recipe-tokens', choices=('1M', '10M'), default='1M',
                             help='Training budget of the shipped GPU recipes (default: 1M).')
        quality.add_argument('--populations', type=int, nargs='+', choices=POPULATIONS)
        quality.add_argument('--scales', type=int, nargs='+', help='Positive toy recipe scales (default: 1 2).')
        quality.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                             help='Distinct unsigned 32-bit perturbation seeds (default: 0 1 2).')
        quality.add_argument('--sigma-json', type=json.loads, help='Hidden activation sigma configuration.')
        quality.add_argument('--batch-offset', type=int, default=0,
                             help='First row of the frozen batch (default: 0).')
        quality.add_argument('--reference-chunk', type=int, default=1)
        quality.add_argument('--warmup', type=int, default=1, help='Discarded estimates per recipe (default: 1).')
        quality.add_argument('--reward-baseline', choices=[b for b in REWARD_BASELINES if b != 'prior'], default='mean',
                             help='Direct-draw reward baseline (default: mean, the stock chunk centering).')
        quality.add_argument('--antithetic', action='store_true', help='Antithetic direct draws (a, -a).')
    args = parser.parse_args(argv)
    try:
        validate_seeds([args.seed])
        if args.toy and args.data_dir is not None:
            raise ValueError('--data-dir is only for GPU diagnostics')
        if args.command == 'profile':
            if args.warmup < 0 or args.repeats < 1 or args.active < 1:
                raise ValueError('--warmup must be non-negative and --repeats and --active must be positive')
        elif args.command in CALIBRATION_COMMANDS:
            if args.warmup < 0:
                raise ValueError('--warmup must be non-negative')
            if args.repeats < 1:
                raise ValueError('--repeats must be positive')
        else:
            SigmaConfig.parse(args.sigma_json, (TOY_CONFIG if args.toy else GPTConfig()).n_layer)
            if args.toy and args.recipe_tokens == '10M':
                raise ValueError('--recipe-tokens 10M requires GPU diagnostics')
            if args.toy and args.populations is not None:
                raise ValueError('--populations is only for GPU diagnostics. Use --scales with --toy.')
            if not args.toy and args.scales is not None:
                raise ValueError('--scales requires --toy')
            args.populations = args.populations or list(POPULATIONS)
            args.scales = args.scales or [1, 2]
            if len(set(args.populations)) != len(args.populations):
                raise ValueError('--populations must be unique')
            if min(args.scales) < 1 or len(set(args.scales)) != len(args.scales):
                raise ValueError('--scales must be positive and unique')
            if len(args.seeds) < 2:
                raise ValueError('--seeds needs at least two perturbation seeds')
            try:
                validate_seeds(args.seeds)
            except ValueError as error:
                raise ValueError(f'--seeds: {error}') from error
            if max(args.seeds) >= 2**32:
                raise ValueError('--seeds must be unsigned 32-bit integers')
            if args.warmup < 0:
                raise ValueError('--warmup must be non-negative')
            if args.batch_offset < 0 or (args.toy and args.batch_offset + TOY_BATCH > TOY_ROW_COUNT):
                raise ValueError('--batch-offset is outside the valid row range')
            if not 1 <= args.reference_chunk <= 8:
                raise ValueError('--reference-chunk must be between 1 and 8')
    except ValueError as error:
        parser.error(str(error))
    return args


def diagnostic_plan(args, *, expected_gpu=None):
    config, batch = (TOY_CONFIG, TOY_BATCH) if args.toy else (GPTConfig(), 8)
    label = 'scale' if args.toy else 'population'
    calibrating = args.command in CALIBRATION_COMMANDS
    recipe_tokens = args.recipe_tokens if args.command == 'quality' else '1M'
    if args.command == 'profile' or calibrating:
        sizes = [2 if calibrating else 1] if args.toy else [256]
        options = dict(case=args.case, warmup=args.warmup, repeats=args.repeats) if calibrating else dict(
            warmup=args.warmup, repeats=args.repeats, active=args.active)
        rng = dict(initial_seed=args.seed + 3, reseed_before_estimate=False)
    else:
        sizes = args.scales if args.toy else args.populations
        options = {f'{label}s': sizes, 'seeds': args.seeds, 'reference_chunk': args.reference_chunk,
                   'warmup': args.warmup, 'batch_offset': args.batch_offset}
        if recipe_tokens == '10M':
            options['recipe_tokens'] = recipe_tokens
        if args.reward_baseline != 'mean':  # only when changed, so stock plans are unchanged
            options['reward_baseline'] = args.reward_baseline
        if args.antithetic:
            options['antithetic'] = True
        rng = dict(seed_argument='--seeds', reseed_before_estimate=True,
                   warmup_seed=args.seeds[0] if args.warmup else None)
    execution = dict(suffix=True, world=1, multiplex=None, precision='fp32' if args.toy else 'bf16',
                     float32_matmul_precision='high', perturbation_rng=rng)
    if calibrating:
        variant = dict(split=args.case == 'split', multiplex=args.case if args.case in KINDS else None)
        collector = 'kineto' if args.command == 'calibrate' else 'nsight-systems'
        execution.update(**variant, collector=collector, active=1, scope='estimate')
    workloads = []
    for size in sizes:
        settings = toy_recipe(scale=size) if args.toy else recipe(recipe_tokens, size)
        if calibrating:
            workload = calibration_workload(settings, config, batch, align=not args.toy and args.case != 'stock',
                                            **variant)
            workloads.append({label: size, **workload})
            continue
        cost = analytic_cost(settings, config, batch=batch).as_dict()
        if args.command == 'quality':
            executed = analytic_cost(settings, config, batch=batch, count='executed')
            cost.update(flops_clean_forward_executed=executed.flops_clean_forward,
                        forward_equivalents_executed=executed.forward_equivalents)
        workloads.append({label: size, 'recipe': asdict(settings), 'analytic_cost': cost})
    if args.command == 'quality':
        execution.update(
            inference_mode=True, fast=False, treatment=args.sigma_json or dict(kind='stock'),
            estimator=dict(world=execution['world'], suffix=execution['suffix'],
                           multiplex=execution['multiplex'], antithetic=args.antithetic, local_horizon=0),
        )
        if args.reward_baseline != 'mean':  # only when changed, like the options
            execution['estimator']['reward_baseline'] = args.reward_baseline
        if args.antithetic or args.reward_baseline != 'mean':
            execution['treatment'] = dict(kind='direct-rewards', antithetic=args.antithetic,
                                          reward_baseline=args.reward_baseline)
        execution['reference'] = dict(precision='fp32', float32_matmul_precision='highest',
                                      chunk=args.reference_chunk)
    return dict(
        schema_version=2, command=args.command, **diagnostic_hardware(args.toy, expected_gpu),
        config=dict(**asdict(config), batch_size=batch), seed=args.seed, options=options,
        data_dir=None if args.toy else str((args.data_dir or Path('data')).resolve()),
        checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
        execution=execution, recipes=workloads,
    )


def diagnostic_arguments(plan):
    arguments = ['--seed', str(plan['seed'])]
    if plan['checkpoint']:
        arguments.extend(['--checkpoint', plan['checkpoint']])
    treatment = plan['execution'].get('treatment')
    if treatment is not None and treatment != {'kind': 'stock'}:
        arguments.extend(['--sigma-json', json.dumps(treatment, separators=(',', ':'))])
    for name, value in plan['options'].items():
        if value is True:
            arguments.append(f'--{name.replace("_", "-")}')
            continue
        if name == 'batch_offset' and value == 0:
            continue
        values = value if isinstance(value, list) else [value]
        arguments.extend([f'--{name.replace("_", "-")}', *map(str, values)])
    return arguments


def source_identity(*, extra_files=()):
    commit = source_commit()
    launch = ROOT.parent / 'launch.json'
    staged = commit is None and ROOT.name == 'source' and launch.is_file()
    if staged:
        commit = json.loads(launch.read_text())['commit']
    return dict(commit=commit, files={name: sha256(ROOT / name) for name in (*SOURCE_FILES, *extra_files)},
                launch_sha256=sha256(launch) if staged else None)


def frozen_rows(args, plan, *, toy_seed=None):
    batch = plan['config']['batch_size']
    quality = plan.get('command') == 'quality'
    offset = plan.get('options', {}).get('batch_offset', 0)
    if args.toy:
        seed = args.seed if toy_seed is None else toy_seed
        stock_prefix = toy_sequences(batch, seed)
        rows = stock_prefix
        identity = dict(source='toy rule', seed=seed)
        if quality:
            identity['tail_seed'] = seed + 1
            if offset:
                tail = toy_sequences(TOY_ROW_COUNT - batch, identity['tail_seed'])
                rows = torch.cat((stock_prefix, tail))[offset:offset + batch]
    else:
        directory = Path(plan['data_dir'])
        identity = verify_data(directory, ROOT / 'tokenizer/tokenizer.json', (TRAIN_FILE,))
        rows = load_sequences(directory / TRAIN_FILE, batch, plan['config']['sequence_len'], offset=offset)
        identity.update(source=TRAIN_FILE, first_row=offset, row_count=batch)
    if quality:
        identity.update(first_row=offset, row_count=batch,
                        input_target_sha256=data_hash(rows[:, :-1], rows[:, 1:]))
    return rows, dict(**identity, tensor_sha256=data_hash(rows), shape=list(rows.shape), dtype=str(rows.dtype))


def model_state_hash(model, *, include_nonpersistent_buffers=False):
    state = model.state_dict()
    if include_nonpersistent_buffers:
        for name, buffer in model.named_buffers():
            state.setdefault(name, buffer)
    return tensor_map_sha256(state)


def reserve_output(output, manifest):
    output.mkdir(parents=True, exist_ok=True)
    claim = output / '.starting'
    try:
        claim.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f'{output}: output directory is nonempty') from None
    try:
        if any(path != claim for path in output.iterdir()):
            raise ValueError(f'{output}: output directory is nonempty')
        write_json(output / 'manifest.json', manifest)
    finally:
        claim.unlink()


def _cpu_subtree(event):
    pending = [event]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(current.cpu_children)


def sdpa_evidence(averages, events, *, include_links=False):
    names = ('scaled_dot_product', '_efficient_attention', '_flash_attention', '_cudnn_attention')
    operators = {
        event.key: event.count for event in averages
        if event.key.startswith('aten::') and any(name in event.key for name in names)
    }
    backends = sorted({SDPA_BACKENDS[key] for key in operators.keys() & SDPA_BACKENDS.keys()})
    kernel_terms = ('attention', 'fmha')
    kernels = Counter(event.key for event in events if event.device_type == torch.autograd.DeviceType.CUDA
                      and any(term in event.key.lower() for term in kernel_terms))
    report = dict(operators=operators, observed_backends=backends or ['unknown'],
                  trace_kernel_name_matches=dict(kernels), trace_kernel_name_filter=kernel_terms)
    if include_links:
        device_names = {event.key for event in events if event.device_type == torch.autograd.DeviceType.CUDA
                        and not event.key.startswith(('Memcpy', 'Memset'))}
        cpu_events = [event for event in events if event.device_type == torch.autograd.DeviceType.CPU]
        backend_events = {id(event): event for event in cpu_events if event.key in SDPA_BACKENDS}
        linked, linked_names, linked_ids = Counter(), {}, set()
        for identity, event in backend_events.items():
            backend = SDPA_BACKENDS[event.key]
            found = {kernel.name for child in _cpu_subtree(event) for kernel in child.kernels
                     if kernel.duration > 0 and kernel.name in device_names}
            if found:
                linked_ids.add(identity)
                linked[backend] += 1
                linked_names.setdefault(backend, Counter()).update(found)

        descendants = [[id(child) for child in _cpu_subtree(event) if id(child) in backend_events]
                       for event in cpu_events if event.key == 'aten::scaled_dot_product_attention']
        owners = Counter(identity for matches in descendants for identity in matches)
        covered, failures = Counter(), Counter()
        for matches in descendants:
            if len(matches) != 1:
                failures['multiple_backend_descendants' if matches else 'missing_backend_descendant'] += 1
                continue
            identity, = matches
            backend = SDPA_BACKENDS[backend_events[identity].key]
            if owners[identity] != 1:
                failures['shared_backend_descendant'] += 1
            elif backend not in ATTENTION_KERNELS:
                failures['unsupported_backend'] += 1
            elif identity not in linked_ids:
                failures['missing_linked_cuda_kernels'] += 1
            else:
                covered[backend] += 1
        report.update(linked_backend_calls=dict(linked), linked_device_names=linked_names,
                      root_coverage=dict(public_calls=len(descendants), by_backend=dict(covered),
                                         failures=dict(failures),
                                         orphan_backend_calls=len(backend_events.keys() - owners.keys())))
    return report


def ordinary_timing(meters, is_cuda):
    timing = meters.summary()
    timing.pop('likely_launch_bound')
    timing.pop('gpu_hours')
    timing.pop('wall_seconds')
    peak_memory = timing.pop('peak_memory_gib')
    timing.update(host_ms=meters.step_host_ms[meters.warmup:],
                  cuda_event_ms=meters.step_gpu_ms[meters.warmup:],
                  peak_memory_gib_including_warmup=peak_memory if is_cuda else None,
                  scope='Estimate only. Host time ends before the final timing synchronization. '
                        'CUDA event elapsed time can include idle gaps.')
    return timing


def validate_estimate(gradients, clean_loss):
    if not math.isfinite(clean_loss):
        raise FloatingPointError('Non-finite clean loss in profile estimate')
    if not torch.stack([torch.isfinite(gradient).all() for gradient in gradients.values()]).all():
        raise FloatingPointError('Non-finite gradients in profile estimate')


def run_profile(args, model, x, y, workload, result):
    is_cuda = x.is_cuda
    profile = result['profile'] = {}
    estimator = DUST(model, Recipe(**workload['recipe']), seed=args.seed)
    try:
        meters = RunMeters(warmup=args.warmup)
        for _ in range(args.warmup + args.repeats):
            with measure(meters):
                estimator.estimate(x, y)
        timing = ordinary_timing(meters, is_cuda)
        profile['ordinary_timing'] = timing
        cost = workload['analytic_cost']
        gpu_seconds = timing.get('gpu_median_ms', 0) / 1000
        if gpu_seconds:
            mfu_reason = None
        else:
            mfu_reason = 'No positive CUDA event median' if is_cuda else 'CUDA timing unavailable on CPU'
        profile['mfu'] = dict(
            needed=mfu(cost['flops_total'], gpu_seconds) if gpu_seconds else None,
            executed=mfu(cost['flops_total_executed'], gpu_seconds) if gpu_seconds else None,
            reason=mfu_reason,
            dense_bf16_peak_flops_per_second=L40S.bf16_flops,
            scope='Analytic FLOPs divided by the ordinary CUDA event median and L40S dense BF16 peak. '
                  'Excludes apply, optimizer, and data. Hardware utilization was not measured.',
        )
        estimator.phase_seconds = {}
        try:
            gradients, _, clean_loss = estimator.estimate(x, y)
            profile['synchronized_phase_timing'] = dict(
                seconds=estimator.phase_seconds,
                scope='One separate estimate. CUDA synchronization at phase boundaries changes execution.',
            )
        finally:
            estimator.phase_seconds = None
        validate_estimate(gradients, clean_loss)
        del gradients

        write_json(args.output / 'result.json', result)
        table_path = args.output / 'profile.txt'
        trace_path = args.output / 'trace.json'
        pending = trace_path.with_suffix('.json.tmp')
        table, prof = profile_estimate(
            estimator, x, y, warmup=0, active=args.active, trace_path=pending,
            sort_by='self_device_time_total' if is_cuda else 'self_cpu_time_total',
            record_shapes=False, profile_memory=False,
        )
        pending.replace(trace_path)
        result['artifacts']['trace'] = trace_path.name
        atomic_write_text(table_path, table)
        result['artifacts']['table'] = table_path.name
        averages = prof.key_averages()
        device_spans = {
            event.key: event.device_time_total for event in averages
            if event.device_type == torch.autograd.DeviceType.CUDA and event.key.startswith('dust/')
        } if is_cuda else {}
        profile['profiler'] = dict(
            active=args.active, record_shapes=False, profile_memory=False,
            phases={
                event.key.removeprefix('dust/'): dict(
                    count=event.count, cpu_total_us=event.cpu_time_total,
                    device_span_us=device_spans.get(event.key),
                )
                for event in averages
                if event.device_type == torch.autograd.DeviceType.CPU and event.key.startswith('dust/')
            },
            scope='Inclusive CPU annotation durations and elapsed CUDA annotation spans summed over '
                  'active estimates. CUDA spans include idle gaps and profiler overhead. '
                  'Kernel busy time requires a separate measurement.',
            table_caveat='PyTorch 2.10 can count device work more than once in inclusive device '
                         'totals from the raw table.',
            sdpa=sdpa_evidence(averages, prof.events() if is_cuda else ()),
        )
    finally:
        estimator.close()


def calibration_estimator(args, model, plan):
    workload, = plan['recipes']
    execution = plan['execution']
    estimator = DUST(model, Recipe(**workload['recipe']), seed=args.seed,
                     suffix=execution['suffix'], multiplex=execution['multiplex'])
    estimator.measure_split = execution['split']
    return estimator


def capture_nsys_estimate(estimator, x, y):
    torch.cuda.synchronize(estimator.device)
    torch.cuda.profiler.start()
    previous = estimator.nvtx_phases
    estimator.nvtx_phases = True
    try:
        with estimator.nvtx_range('estimate'):
            estimate = estimator.estimate(x, y)
            with estimator.nvtx_range('capture_drain'):
                torch.cuda.synchronize(estimator.device)
        return estimate
    finally:
        estimator.nvtx_phases = previous
        torch.cuda.profiler.stop()


def run_nsys_capture(args, model, x, y, plan, result):
    estimator = calibration_estimator(args, model, plan)
    capture = result['capture_nsys'] = dict(replayed_estimates=args.warmup + args.repeats)
    try:
        for _ in range(capture['replayed_estimates']):
            estimator.estimate(x, y)
        capture['pre_capture_rng_sha256'] = data_hash(estimator.generator.get_state())
        gradients, tokens, clean_loss = capture_nsys_estimate(estimator, x, y)
        validate_estimate(gradients, clean_loss)
        capture.update(clean_loss=clean_loss, valid_tokens=int(tokens), estimate_validated=True)
    finally:
        estimator.close()


def run_calibration(args, model, x, y, plan, result):
    workload, = plan['recipes']
    is_cuda = x.is_cuda
    calibration = result['calibration'] = dict(collector='kineto', active=1, record_shapes=False, profile_memory=False)
    estimator = calibration_estimator(args, model, plan)
    trace_path = args.output / 'trace.json'
    result_path = args.output / 'result.json'
    try:
        meters = RunMeters(warmup=args.warmup)
        samples = args.warmup + args.repeats
        for sample in range(samples):
            with measure(meters):
                gradients, _, clean_loss = estimator.estimate(x, y)
            if sample == samples - 1:
                validate_estimate(gradients, clean_loss)
            del gradients

        timing = ordinary_timing(meters, is_cuda)
        for clock in ('host', 'cuda_event'):
            values = timing[f'{clock}_ms']
            timing[f'{clock}_range_ms'] = [min(values), max(values)] if values else None
        calibration['ordinary_timing'] = timing
        calibration['pre_capture_rng_sha256'] = data_hash(estimator.generator.get_state())
        write_json(result_path, result)
        try:
            table, prof = profile_estimate(
                estimator, x, y, warmup=0, active=1, trace_path=trace_path, drained=True,
                sort_by='self_device_time_total' if is_cuda else 'self_cpu_time_total',
                record_shapes=False, profile_memory=False,
            )
        finally:
            if trace_path.exists():
                result['artifacts']['trace'] = trace_path.name
        table_path = args.output / 'profile.txt'
        atomic_write_text(table_path, table)
        result['artifacts']['table'] = table_path.name
        averages = prof.key_averages()
        calibration['annotation_cpu_total_us'] = {
            event.key.removeprefix('dust/'): event.cpu_time_total
            for event in averages
            if event.device_type == torch.autograd.DeviceType.CPU and event.key.startswith('dust/')
        }
        sdpa = calibration['sdpa'] = sdpa_evidence(averages, prof.events() if is_cuda else (), include_links=True)
        del averages, prof
    finally:
        estimator.close()

    write_json(result_path, result)
    summary_path = args.output / 'trace-summary.json'
    reduce_argv = [sys.executable, '-S', str(ROOT / 'scripts/summarize_trace.py'),
                   '--kineto', str(trace_path), '--output', str(summary_path)]
    completed = subprocess.run(reduce_argv, check=False, capture_output=True, text=True)
    calibration['trace_reducer'] = dict(argv=reduce_argv, returncode=completed.returncode,
                                       stdout=completed.stdout, stderr=completed.stderr)
    if summary_path.exists():
        result['artifacts']['trace_summary'] = summary_path.name
    if completed.returncode:
        raise RuntimeError(f'Kineto trace reduction failed with exit status {completed.returncode}')

    summary = json.loads(summary_path.read_text())
    comparison = compare_capture(summary, timing, sdpa, workload, is_cuda=is_cuda)
    comparison['annotation_cpu_total_us'] = calibration['annotation_cpu_total_us']
    seconds = timing.get('gpu_median_ms', 0) / 1000 if is_cuda else 0
    comparison['model_mfu'] = dict(
        **{count: mfu(cost['flops_total'], seconds) if seconds else None
           for count, cost in workload['analytic_cost'].items()},
        dense_bf16_peak_flops_per_second=L40S.bf16_flops,
        scope='Analytic FLOPs normalized by ordinary CUDA event median and L40S dense BF16 peak.',
    )
    comparison['input_sha256'] = {
        'manifest.json': sha256(args.output / 'manifest.json'),
        trace_path.name: summary['input']['sha256'],
        table_path.name: sha256(table_path), summary_path.name: sha256(summary_path),
    }
    comparison_path = args.output / 'comparison.json'
    write_json(comparison_path, comparison)
    result['artifacts']['comparison'] = comparison_path.name
    calibration.update(comparison_status=comparison['status'], comparison_reason=comparison['reason'])
    return not is_cuda or comparison['status'] == 'complete'


def summarize_quality(samples):
    def summary(values):
        values = list(values)
        if any(value is None for value in values):
            return dict(mean=None, sample_sd=None)
        return dict(mean=mean(values), sample_sd=stdev(values))

    return dict(
        clean_loss=summary(sample['clean_loss'] for sample in samples),
        per_group={
            group: {
                metric: summary(sample['per_group'][group][metric] for sample in samples)
                for metric in metrics
            }
            for group, metrics in samples[0]['per_group'].items()
        },
    )


def error_details(error):
    return dict(type=type(error).__name__, message=str(error))


def cuda_memory(device, resident_bytes):
    if resident_bytes is None:
        return None
    return dict(resident_bytes=resident_bytes, peak_allocated_bytes=torch.cuda.max_memory_allocated(device))


def quality_estimator(args, model, population, execution):
    return DUST(model, Recipe(**population['recipe']), seed=args.seed, sigma=execution['treatment'],
                **execution['estimator'])


def measure_estimate(estimator, x, y, seed, meters):
    with measure(meters), torch.inference_mode():
        return estimate_gradients(estimator, x, y, seed=seed)


def quality_sample(estimator, x, y, seed, meters, *, stats=None, history_state=None, history_sha256=None):
    if history_state is not None:
        estimator.load_sigma_state_dict(history_state)
        if fingerprint(estimator.sigma_state_dict()) != history_sha256:
            raise ValueError('Restored controller history differs from its sealed hash')
    elif history_sha256 is not None:
        raise ValueError('No controller state supplied for the sealed history')
    resident = torch.cuda.memory_allocated(x.device) if x.is_cuda else None
    try:
        estimate, loss = measure_estimate(estimator, x, y, seed, meters)
        if stats is None:
            return None
        memory = cuda_memory(x.device, resident)
        metrics = compare_gradients(stats.reference, estimate)
        if not math.isfinite(loss) or any(
            value is not None and not math.isfinite(value)
            for group in metrics['per_group'].values() for value in group.values()
        ):
            raise FloatingPointError(f'Non-finite estimate metrics at perturbation seed {seed}')
        stats.add(estimate)
        sample = dict(seed=seed, clean_loss=loss, host_ms=meters.step_host_ms[-1],
                      cuda_event_ms=meters.step_gpu_ms[-1] if x.is_cuda else None, cuda_memory=memory, **metrics)
        if estimator.sigma_config is not None:
            sample['sigma'] = estimator.pending_sigma_record
        if history_sha256 is not None:
            sample['history_state_sha256'] = history_sha256
        return sample
    finally:
        estimator.discard_sigma()


def estimator_work(population):
    settings, cost = Recipe(**population['recipe']), population['analytic_cost']
    scalar_calls = 2 * cost['draws']['scalars']
    return dict(total_draws=cost['total_draws'],
                loss_forward_calls=1 + scalar_calls + cost['direct_forwards'] // settings.nrep,
                full_loss_forward_calls=1 + scalar_calls + settings.embedding // settings.nrep,
                extra_treatment_forward_calls=0)


def finish_population(population, stats, meters):
    samples = population['samples']
    distribution = meters.summary()
    timing = {f'{key}_ms': distribution.get(f'{key}_ms')
              for key in ('host_median', 'host_p10', 'host_p90', 'gpu_median', 'gpu_p10', 'gpu_p90')}
    statistics = stats.summary()
    population.update(
        status='complete', timing=timing, estimator_work=estimator_work(population),
        matrix_statistics={name: values for name, values in statistics.items() if stats.reference[name].ndim == 2},
        group_statistics=grouped_statistics(statistics),
        summary={**summarize_quality(samples), **summarize_matrix_samples(samples)},
    )


def run_population(args, model, x, y, reference, population, execution):
    stats = MatrixStatistics(reference, matrices_only=False)
    meters = RunMeters(warmup=args.warmup)
    estimator = quality_estimator(args, model, population, execution)
    try:
        seeds = chain(repeat(args.seeds[0], args.warmup), args.seeds)
        for step, seed in enumerate(seeds):
            sample = quality_sample(estimator, x, y, seed, meters, stats=stats if step >= args.warmup else None)
            if sample is not None:
                population['samples'].append(sample)
        finish_population(population, stats, meters)
    finally:
        estimator.close()


def quality_header(args, plan):
    return dict(
        reference=dict(plan['execution']['reference']),
        timing=dict(
            warmup=args.warmup,
            scope='Each estimate includes reseeding, normalization, and gradient clones. '
                  'Warm-ups, the reference, comparison, and statistics are excluded from the distribution. '
                  'Host time ends before the final timing synchronization. CUDA event time can include idle gaps.',
            memory_scope='CUDA allocated memory. The reference window includes model and batch residency. '
                         'Measured estimate windows include the model, batch, retained reference gradients, '
                         'and any estimator cache already resident before the estimate. Warm-ups are excluded.',
        ),
        metric_convention=dict(
            per_group='Cosine and errors from the concatenated gradients within each draw group. '
                      'A block uses only tensors associated with its index. '
                      'MSE is squared error divided by coordinates. Relative error divides by the reference norm. '
                      'Cosines with either norm zero and ratios with zero reference norm are null.',
            estimator_work='Counts per successful estimate, from the completed stock recipe. '
                           'One call can evaluate multiple draws. Head slab and attention-internal work '
                           'is included in draw and FLOP accounting.',
            per_layer_type='Arithmetic mean of defined matrix cosines, with equal matrix weight. '
                           'The mlp series pools input and output matrices with the same weighting. '
                           'Sample standard deviation is across perturbation seeds.',
            matrix_statistics='Empirical bias is the norm of the difference between the seed mean and the reference. '
                              'It includes finite-seed sampling error. Variance uses the sample denominator.',
        ),
        populations=[dict(**workload, status='pending', samples=[]) for workload in plan['recipes']],
    )


def quality_reference(model, x, y, quality, chunk):
    resident = None
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
        resident = torch.cuda.memory_allocated(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
    reference, loss = reference_gradients(model, x, y, precision='fp32', chunk=chunk,
                                          precision_settings=quality['reference'])
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite FP32 reference loss')
    quality['reference'].update(loss=loss, cuda_memory=cuda_memory(x.device, resident))
    return reference


def run_quality(args, model, x, y, plan, result):
    quality = result['quality'] = quality_header(args, plan)
    result_path = args.output / 'result.json'
    write_json(result_path, result)
    reference = quality_reference(model, x, y, quality, args.reference_chunk)
    for population in quality['populations']:
        population['status'] = 'running'
        write_json(result_path, result)
        try:
            run_population(args, model, x, y, reference, population, plan['execution'])
        except torch.cuda.OutOfMemoryError as error:
            population.update(status='unavailable', error=error_details(error))
            label = f'toy scale {population["scale"]}' if args.toy else f'population {population["population"]}'
            print(f'{label} unavailable: {error}', file=sys.stderr)
        except (Exception, KeyboardInterrupt) as error:
            population.update(status='failed', error=error_details(error))
            raise
        if population['status'] == 'unavailable' and x.is_cuda:
            torch.cuda.empty_cache()
        write_json(result_path, result)
    quality['fit_by_layer_type'] = fit_quality_curves(reference, quality['populations'])
    return all(population['status'] == 'complete' for population in quality['populations'])


def diagnostic_runtime(toy, plan):
    if toy != (expected_gpu_for(plan) is None):
        raise ValueError('Diagnostic mode and GPU identity differ')
    runtime = actual_runtime(toy, expected_gpu=plan.get('expected_gpu'))
    torch.set_float32_matmul_precision(plan['execution']['float32_matmul_precision'])
    return dict(
        **runtime, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn=dict(enabled=torch.backends.cudnn.enabled, deterministic=torch.backends.cudnn.deterministic,
                   benchmark=torch.backends.cudnn.benchmark, allow_tf32=torch.backends.cudnn.allow_tf32),
    )


def frozen_model(args, plan, device, *, manifest=None):
    config = TOY_CONFIG if args.toy else GPTConfig()
    model = make_model(config, device, args.seed).eval()
    state = dict(sha256=None, initialization='checkpoint' if plan['checkpoint'] else 'seeded',
                 model_seed=args.seed, checkpoint=None,
                 scope='Model state dict in sorted key order with dtype and shape.')
    if manifest is not None:
        manifest['model_state'] = state
    if plan['checkpoint']:
        path = Path(plan['checkpoint'])
        state['checkpoint'] = dict(path=str(path), sha256=sha256(path))
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    state['sha256'] = model_state_hash(model)
    return model, state


def batch_after(data, rows, x, y):
    identity = dict(first_row=data['first_row'], row_count=data['row_count'], tensor_sha256=data_hash(rows),
                    input_target_sha256=data_hash(x, y), shape=list(rows.shape), dtype=str(rows.dtype))
    if any(data[key] != value for key, value in identity.items()):
        raise RuntimeError('Frozen input or targets changed during quality evaluation')
    return identity


def write_quality_receipt(output, result):
    write_json(output / 'receipt.json', dict(schema_version=1, manifest_sha256=result['manifest_sha256'],
                                             result_sha256=sha256(output / 'result.json')))


def run(args, plan, argv):
    manifest = dict(**plan, reproduction_argv=[sys.executable, str(Path(__file__).resolve()), *argv],
                    cwd=str(Path.cwd()))
    reserve_output(args.output, manifest)
    manifest_path = args.output / 'manifest.json'
    result_path = args.output / 'result.json'
    result = dict(schema_version=plan['schema_version'], command=args.command, status='partial',
                  reason='Run is in progress or was interrupted.',
                  artifacts=dict(manifest=manifest_path.name, result=result_path.name))
    write_json(result_path, result)
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        extra = NSYS_SOURCE_FILES if args.command in CALIBRATION_COMMANDS else ()
        if args.command == 'quality':
            extra = QUALITY_COMPARISON_FILES
        manifest['source'] = source_identity(extra_files=extra)
        manifest['runtime'] = diagnostic_runtime(args.toy, plan)
        rows, manifest['data'] = frozen_rows(args, plan)
        device = torch.device(manifest['runtime']['device'])
        model, state = frozen_model(args, plan, device, manifest=manifest)
        write_json(manifest_path, manifest)
        x = rows[:, :-1].contiguous().to(device)
        y = rows[:, 1:].contiguous().to(device)
        if args.command == 'quality':
            result['artifacts']['receipt'] = 'receipt.json'
            result['manifest_sha256'] = sha256(manifest_path)
        complete = True
        if args.command == 'profile':
            run_profile(args, model, x, y, plan['recipes'][0], result)
        elif args.command == 'calibrate':
            complete = run_calibration(args, model, x, y, plan, result)
        elif args.command == 'capture-nsys':
            run_nsys_capture(args, model, x, y, plan, result)
        else:
            complete = run_quality(args, model, x, y, plan, result)
        result['model_state_sha256_after'] = model_state_hash(model)
        if result['model_state_sha256_after'] != state['sha256']:
            raise RuntimeError('Frozen model state changed')
        if args.command == 'quality':
            result['source_after'] = source_identity(extra_files=extra)
            if result['source_after'] != manifest['source']:
                raise RuntimeError('Diagnostic source changed during quality evaluation')
            result['batch_after'] = batch_after(manifest['data'], rows, x, y)
        reason = None
        if not complete:
            reason = (result['calibration']['comparison_reason'] if args.command == 'calibrate'
                      else 'At least one requested recipe was unavailable.')
        result.update(status='complete' if complete else 'partial', reason=reason)
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', reason='Diagnostic raised an exception.', error=error_details(error))
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        write_json(manifest_path, manifest)
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
    write_json(result_path, result)
    if args.command == 'quality' and result['status'] == 'complete':
        write_quality_receipt(args.output, result)
    return 0 if result['status'] == 'complete' else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    plan = diagnostic_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    try:
        return run(args, plan, argv)
    except (OSError, ValueError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
