"""Validate A/B run records and aggregate within-seed comparisons."""
import hashlib
import json
import math
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import pickle

import torch

from campaign_matrix import P1_SIGMA, TEN_MILLION_CONTROLS
from check_baseline_results import distribution

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dust import GPTConfig, Recipe, adaptive_multiplexing_metadata, make_optimizer  # noqa: E402
from accounting import RunMeters, validate_checkpoint_accounting  # noqa: E402
from allocation import Allocator, unit_counts, with_counts  # noqa: E402
from checkpoint import (  # noqa: E402
    campaign_checkpoint_identity, check_tensors, file_hash, read_metrics_prefix, validate_training_state,
)
from model import GPT  # noqa: E402
from multiplexing import code_length  # noqa: E402
from run_metrics import (  # noqa: E402
    allocation, backprop_update_cost, duration_fits, dust_update_cost, timing_totals_fit, validate_completed_result,
)


from cuda_cutoff import CAP_FIELDS, CAP_FILE, ValidationCutoff  # noqa: E402
from sigma_control import SigmaConfig, SigmaController, fixed_records  # noqa: E402


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_records(folder, last_step=None):
    """Read all records, or only the prefix committed in a checkpoint."""
    path = folder / 'metrics.jsonl'
    if last_step is not None:
        return read_metrics_prefix(path, last_step)[0]
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check_history(history, records):
    expected = [{'step': 0, 'val_loss': records[0]['val_loss']}, *records[1:]]
    if history != expected:
        raise ValueError('history differs from metrics.jsonl')


def number(record, key, *, positive=False):
    value = record[key]
    if (type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max
            or (positive and value <= 0)):
        raise ValueError(f'invalid {key}: {value!r}')
    return value


def check_totals(record, totals):
    for key, total in totals.items():
        value = number(record, key)
        if (value != total if type(total) is int else not math.isclose(value, total, rel_tol=1e-12)):
            raise ValueError(f'step {record.get("step", "final")} has inconsistent {key}')


def case_allocator(case, start):
    options = case['allocation']
    if options is None:
        return None
    order = code_length(2) if case.get('multiplex') is not None else None
    parameters = {key: value for key, value in options.items() if key not in ('budget', 'objective')}
    return Allocator(start, code_order=order, **parameters)


def dust_config(metadata):
    case = metadata['case']
    if case['allocation'] is None or case.get('multiplex') is None:
        return metadata
    start = Recipe(**case['requested_recipe'])
    return dict(metadata, **adaptive_multiplexing_metadata(
        case_allocator(case, start), start, case['multiplex'], case['allocation']['objective'],
    ))


def check_allocation(previous, new, allocator, step):
    if allocator is None or not allocator.interval or (step - 1) % allocator.interval:
        raise ValueError(f'unexpected allocation change at step {step}')
    physical = unit_counts(new, hubs=allocator.policy == 'agreement')
    counts = {unit: physical[spec.members[0]] for unit, spec in allocator.units.items()}
    tied = {member: counts[unit] for member, unit in allocator.member_unit.items()}
    if fingerprint(asdict(with_counts(previous, tied))) != fingerprint(asdict(new)):
        raise ValueError(f'step {step} changes draws outside the allocation layout')
    if any(type(count) is not int or count < allocator.units[unit].minimum
           or count % allocator.units[unit].quantum for unit, count in counts.items()):
        raise ValueError(f'step {step} violates the allocation minimum or quantum')
    if sum(count * allocator.units[unit].cost for unit, count in counts.items()) != allocator.budget:
        raise ValueError(f'step {step} changes draws outside the policy budget')


def check_allocation_measurements(row, allocator):
    noise = 'allocation_noise' in row
    if noise != ('allocation_agreement' in row):
        raise ValueError(f'step {row["step"]} has an incomplete allocation decision')
    if not noise:
        return False
    step = row['step']
    if not step or allocator is None or not allocator.interval or step % allocator.interval:
        raise ValueError(f'unexpected allocation decision at step {step}')
    units = allocator.units.keys()
    for measure, maximum in (('noise', sys.float_info.max), ('agreement', 1)):
        values = row[f'allocation_{measure}']
        if not isinstance(values, dict) or values.keys() != units or any(
            type(value) not in (int, float) or not 0 <= value <= maximum for value in values.values()
        ):
            raise ValueError(f'step {step} has invalid allocation {measure}')
    return True


def check_records(records, case, settings, last_step, *, validation_only=False):
    if [row['step'] for row in records] != list(range(last_step + 1)):
        raise ValueError(f'expected complete metrics through step {last_step}')
    config = GPTConfig(**settings['model'])
    active = Recipe(**case['initial_recipe'])
    update_cost = partial(dust_update_cost, config=config, batch=settings['batch_size'],
                          multiplex=case.get('multiplex') is not None)
    cost = update_cost(active)
    totals = dict.fromkeys(('flops', 'flops_executed', 'forward_equivalents', 'draws', 'train_seconds'), 0)
    check_totals(records[0], totals)
    number(records[0], 'val_loss')
    changes = []
    elapsed = 0
    allocator = case_allocator(case, active)
    if validation_only and 'elapsed_seconds' in records[0]:
        raise ValueError('step 0 must omit elapsed_seconds')
    decision = validation_only and check_allocation_measurements(records[0], allocator)
    for row in records[1:]:
        step = row['step']
        evaluates = step == 1 or step % settings['evaluation_interval'] == 0 or step == settings['steps']
        if ('val_loss' in row) != evaluates:
            raise ValueError(f'step {step} does not match the evaluation schedule')
        if evaluates:
            number(row, 'val_loss')
        number(row, 'train_loss')
        totals['train_seconds'] += number(row, 'step_host_ms', positive=True) / 1000
        if settings['mode'] == 'l40s':
            number(row, 'step_gpu_ms', positive=True)
        elif 'step_gpu_ms' in row:
            raise ValueError('CPU toy run contains GPU timing')
        changed = False
        if 'allocation' in row:
            new = replace(active, **row['allocation'])
            if row['allocation'] != allocation(new):
                raise ValueError(f'step {step} has an incomplete allocation')
            if step == 1:
                if fingerprint(asdict(new)) != fingerprint(asdict(active)):
                    raise ValueError('step 1 does not use the expected initial allocation')
            else:
                check_allocation(active, new, allocator, step)
            changed = new != active
            active = new
            cost = update_cost(active)
            changes.append(dict(step=step, **row['allocation']))
        elif step == 1:
            raise ValueError('step 1 is missing the initial allocation')
        for key in ('flops', 'flops_executed', 'forward_equivalents', 'draws'):
            totals[key] += cost[key]
        check_totals(row, dict(totals, population=cost['population'], direct_forwards=cost['direct_forwards']))
        if validation_only:
            current_elapsed = number(row, 'elapsed_seconds')
            if current_elapsed < max(elapsed, totals['train_seconds']):
                raise ValueError(f'step {step} has invalid elapsed_seconds')
            elapsed = current_elapsed
            if changed != decision:
                raise ValueError(f'step {step} allocation disagrees with the previous decision')
            decision = check_allocation_measurements(row, allocator)
    return changes, totals


def check_best(records, step, value):
    best = min((row for row in records if 'val_loss' in row), key=lambda row: row['val_loss'])
    if type(step) is not int or step != best['step'] or value != best['val_loss']:
        raise ValueError('does not select the first best validation checkpoint')


def check_next_recipe(state, case, last_row, last_allocation):
    base = Recipe(**case['initial_recipe'])
    allocator, saved = case_allocator(case, base), state['allocator_state']
    decision = 'allocation_noise' in last_row
    if allocator is None:
        if saved is not None:
            raise ValueError('fixed checkpoint has allocator state')
        expected = base
    else:
        allocator.validate_state(saved)
        allocator.load_state_dict(saved)
        expected = allocator.recipe(base)
        if decision and (last_row['allocation_noise'] != allocator.sigmas()
                         or last_row['allocation_agreement'] != allocator.agreement()):
            raise ValueError('checkpoint has an invalid allocation decision')

    previous = {**asdict(base), **last_allocation}
    if fingerprint(state['settings']) != fingerprint(asdict(expected)) or (asdict(expected) != previous) != decision:
        raise ValueError('checkpoint has invalid settings for the next step')


def check_sigma_progress(records, case, settings, state=None):
    config = SigmaConfig.parse(case['sigma'], settings['model']['n_layer'])
    draws = case['initial_recipe']['hidden']
    controller = SigmaController(config, draws) if config is not None and config.kind == 'ema' else None
    fixed = [asdict(block) for block in fixed_records(config.scales, draws)] if config and config.kind == 'fixed' else None
    cutoff = ValidationCutoff(settings['gpu_time_cap_seconds'], settings['mode'] == 'l40s')
    for row in records:
        charge = {'step': row['step']}
        if 'step_gpu_ms' in row:
            charge['step_gpu_ms'] = row['step_gpu_ms']
        cutoff.record(charge)
        if charge['cumulative_gpu_seconds'] != row['cumulative_gpu_seconds']:
            raise ValueError('Cumulative CUDA time differs from the recorded updates')
        if cutoff.eligible(row):
            cutoff.select(row, None)
        if not row['step']:
            continue
        observed = row.get('sigma')
        expected = fixed
        if controller is not None:
            if not isinstance(observed, list) or len(observed) != len(draws):
                raise ValueError('Expected one sigma observation per hidden block')
            valid_tokens = observed[0]['valid_count'] // draws[0]
            if not 0 <= valid_tokens <= settings['batch_size'] * settings['model']['sequence_len']:
                raise ValueError('Invalid valid-token count for a sigma update')
            counts = [block['zero_count'] for block in observed]
            if any(type(zero) is not int or not 0 <= zero <= valid_tokens * count
                   for zero, count in zip(counts, draws, strict=True)):
                raise ValueError('Invalid raw sigma counts')
            controller.stage(counts, valid_tokens)
            controller.commit()
            expected = controller.state_dict()['blocks']
        if fingerprint(observed) != fingerprint(expected):
            raise ValueError('Sigma history differs from the configured transitions')
    if state is not None:
        expected = None if config is None else dict(config=config.to_json(),
                                                    controller=controller.state_dict() if controller else None)
        if fingerprint(state.get('sigma')) != fingerprint(expected):
            raise ValueError('Checkpoint sigma state differs from committed history')
        saved = state['extra']['cutoff']
        if saved['ms'] != cutoff.milliseconds or saved['selection'] != cutoff.selection:
            raise ValueError('Checkpoint cutoff state differs from committed history')
        if (saved['weights'] is None) != (cutoff.selection is None):
            raise ValueError('Checkpoint cutoff weights are missing or unexpected')
        if cutoff.selection is not None:
            check_tensors(saved['weights'], state['model'], 'cutoff weights')
            if cutoff.selection['step'] == state['step'] and any(
                not torch.equal(value, state['model'][name]) for name, value in saved['weights'].items()
            ):
                raise ValueError('Checkpoint cutoff weights differ from the selected update')
    return cutoff.report()


def check_checkpoint_progress(state, records, changes, totals, case, settings):
    last_allocation = {key: value for key, value in changes[-1].items() if key != 'step'}
    extra = state['extra']
    check_best(records, extra['best_step'], number(extra, 'best'))
    log = extra['log']
    if log['last_allocation'] != last_allocation:
        raise ValueError('checkpoint log has the wrong last allocation')
    saved_totals = log['totals']
    check_totals(saved_totals, totals)
    check_totals(saved_totals, dict(probe_seconds=0))
    for key in ('eval_seconds', 'checkpoint_seconds', 'allocation_seconds'):
        if not 0 <= number(saved_totals, key) <= number(log, 'elapsed'):
            raise ValueError(f'checkpoint log has invalid {key}')
    check_decision_time(saved_totals, totals, case)
    if number(log, 'elapsed') < records[-1]['elapsed_seconds']:
        raise ValueError('checkpoint elapsed time precedes the last record')
    meters = log['meters']
    if (meters['warmup'] != settings['warmup_steps']
            or meters['step_host_ms'] != [row['step_host_ms'] for row in records[1:]]
            or meters['step_gpu_ms'] != [row['step_gpu_ms'] for row in records[1:] if 'step_gpu_ms' in row]
            or meters['eval_seconds'] != []
            or type(meters['peak_memory_bytes']) is not int or meters['peak_memory_bytes'] < 0):
        raise ValueError('checkpoint log meters differ from metrics.jsonl')
    check_next_recipe(state, case, records[-1], last_allocation)
    if 'sigma' in case:
        check_sigma_progress(records, case, settings, state)


def check_decision_time(saved_totals, totals, case):
    decision = number(saved_totals, 'allocation_seconds', positive=case['allocation'] is not None)
    if decision > totals['train_seconds'] or (case['allocation'] is None and decision != 0):
        raise ValueError('invalid allocation decision time')


def summarize_metrics(records, result, warmup):
    final = records[-1]
    meters = RunMeters(warmup=warmup)
    for record in records:
        if record['step']:
            meters.record_step(record['step_host_ms'], record.get('step_gpu_ms'))
    timing = meters.summary()
    return dict(
        best_val=result['best_val'], best_step=result['best_step'],
        **({'test_at_best_val': result['test_at_best_val']} if 'test_at_best_val' in result else {}),
        training_seconds=final['train_seconds'], draws=final['draws'], population=final['population'],
        analytic_needed_flops=final['flops'], analytic_executed_flops=final['flops_executed'],
        allocation_seconds=result['timing']['totals']['allocation_seconds'],
        **{key: timing[key] for key in timing
           if key.endswith(('_median_ms', '_p10_ms', '_p90_ms'))},
    )


def check_checkpoint_identity(extra, metadata, data_sha256, test_sha256=None):
    validate_checkpoint_accounting(extra)
    case, settings = metadata['case'], metadata['settings']
    expected = dict(model=settings['model'], recipe=case['requested_recipe'], seed=metadata['seed'], world=1,
                    suffix=True, batch_size=settings['batch_size'], allocation=case['allocation'],
                    multiplex=case.get('multiplex'), data_sha256=data_sha256)
    if 'sigma' in case:
        expected.update(fast=False, gpu_time_cap_seconds=settings['gpu_time_cap_seconds'])
        if case['sigma'] != {'kind': 'stock'}:
            expected['sigma'] = case['sigma']
    saved = extra['fingerprint']
    if 'test_enabled' in metadata:
        expected.update(campaign_checkpoint_identity(metadata, test_enabled=test_sha256 is not None))
        if test_sha256 is not None:
            expected['test_sha256'] = test_sha256
        matches = fingerprint(saved) == fingerprint(expected)
    else:
        matches = saved == expected
    if not matches:
        raise ValueError('checkpoint configuration or data differs')


def check_cpu_rng(state, seed, name):
    try:
        generator = torch.Generator().set_state(state)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f'invalid checkpoint {name} RNG state') from error
    if generator.initial_seed() != seed or not torch.equal(generator.get_state(), state):
        raise ValueError(f'invalid checkpoint {name} RNG state')


def check_philox_rng(state, seed, name):
    # PyTorch's native CUDA state stores the seed and offset in two 64-bit words.
    if (isinstance(state, torch.Tensor) and state.dtype == torch.uint8 and state.shape == (16,)
            and state.layout == torch.strided and state.is_contiguous()):
        raw = bytes(state.tolist())
        offset = int.from_bytes(raw[8:], 'little', signed=True)
        if int.from_bytes(raw[:8], 'little') == seed and offset >= 0 and offset % 4 == 0:
            return
    raise ValueError(f'invalid checkpoint {name} RNG state')


def check_final_rng(state, metadata):
    seed = metadata['seed']
    check_cpu_rng(state['torch_rng'], seed, 'CPU')
    cuda = state['cuda_rng']
    if metadata['settings']['mode'] == 'cpu-toy':
        if cuda is not None:
            raise ValueError('unexpected checkpoint CUDA RNG state in a CPU run')
        check_cpu_rng(state['generator'], seed + 3, 'perturbation')
    else:
        if not isinstance(cuda, list) or len(cuda) != 1:
            raise ValueError('invalid checkpoint CUDA RNG state list')
        check_philox_rng(cuda[0], seed, 'CUDA')
        check_philox_rng(state['generator'], seed + 3, 'perturbation')


def check_final_checkpoint(folder, metadata, result, records, allocation_history, totals):
    try:
        state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
        weights = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError('unreadable completed DUST checkpoint or best weights') from error

    case, settings, data = metadata['case'], metadata['settings'], metadata['data']
    expected = dict(step=settings['steps'], world=1, rank=0)
    if any(type(state[key]) is not int or state[key] != value for key, value in expected.items()):
        raise ValueError('invalid saved checkpoint step or rank')
    extra = state['extra']
    testing = metadata.get('test_enabled', True)
    check_checkpoint_identity(extra, metadata, data['training_validation_sha256'],
                              data['test']['sha256'] if testing else None)
    check_checkpoint_progress(state, records, allocation_history, totals, case, settings)
    if len(extra['history']) != len(result['history']):
        raise ValueError('Completed result history disagrees with its checkpoint')
    if 'sigma' in case:
        expected = check_sigma_progress(records, case, settings)
        cap_path = folder / CAP_FILE
        if expected['selected'] is not None:
            expected['checkpoint_sha256'] = file_hash(cap_path)
            cap_weights = torch.load(cap_path, map_location='cpu', weights_only=True, mmap=True)
            check_tensors(cap_weights, state['model'], 'published cutoff weights')
            if any(not torch.equal(value, extra['cutoff']['weights'][name]) for name, value in cap_weights.items()):
                raise ValueError('Published cutoff weights differ from committed cutoff weights')
        elif cap_path.exists():
            raise ValueError('CPU campaign must not publish CUDA cutoff weights')
        if result['cuda_cutoff'] != expected:
            raise ValueError('Completed CUDA cutoff differs from committed history')
        result = {key: value for key, value in result.items() if key != 'cuda_cutoff'}
    validate_completed_result(result, extra, world=1, test_enabled=testing)

    model = artifact_model(settings)
    optimizer = make_optimizer(model, Recipe(**case['requested_recipe']))
    validate_training_state(state, model, optimizer)
    check_final_rng(state, metadata)
    check_tensors(weights, model.state_dict(), 'best weights')
    if any(not torch.equal(extra['best_state'][name], value) for name, value in weights.items()):
        raise ValueError('Completed best weights disagree with their checkpoint')
    if result['best_step'] == state['step'] and any(
        not torch.equal(state['model'][name], value) for name, value in weights.items()
    ):
        raise ValueError('Completed model weights disagree with the final best weights')


def validate_result(folder, case, settings, *, test_enabled=True, include_validation_checkpoints=False,
                    checkpoint_metadata=None, report_peak_memory=False):
    result = json.loads((folder / 'result.json').read_text())
    records = read_records(folder)
    history, totals = check_records(records, case, settings, settings['steps'],
                                    validation_only=not test_enabled or checkpoint_metadata is not None)
    check_history(result['history'], records)
    check_best(records, result['best_step'], number(result, 'best_val'))
    if test_enabled:
        number(result, 'test_at_best_val')
    elif 'test_at_best_val' in result:
        raise ValueError('validation-only result contains test_at_best_val')
    timing = result['timing']
    check_totals(timing['totals'], totals)
    check_decision_time(timing['totals'], totals, case)
    elapsed = number(timing, 'elapsed_seconds', positive=True)
    if elapsed < totals['train_seconds']:
        raise ValueError('elapsed time is shorter than training time')
    if checkpoint_metadata is not None:
        check_final_checkpoint(folder, checkpoint_metadata, result, records, history, totals)
    report = dict(metrics=dict(summarize_metrics(records, result, settings['warmup_steps']),
                               elapsed_seconds=elapsed), allocation_history=history)
    if report_peak_memory:
        peak_memory = number(timing, 'peak_memory_gib', positive=settings['mode'] == 'l40s')
        if peak_memory != (records[-1]['peak_memory_gib'] if settings['mode'] == 'l40s' else 0.0):
            raise ValueError('Peak memory differs from metrics.jsonl')
        report['metrics']['peak_memory_gib'] = peak_memory
    if 'sigma' in case:
        report['cuda_cutoff'] = result['cuda_cutoff']
        report['validation_checkpoints'] = [{key: row[key] for key in CAP_FIELDS} for row in records if 'val_loss' in row]
        report['sigma_trajectory'] = [{'step': row['step'], 'blocks': row.get('sigma')} for row in records[1:]]
        report['non_update_seconds'] = {key: timing['totals'][f'{key}_seconds'] for key in ('eval', 'checkpoint')}
        retry = folder / 'retry-work.json'
        report['discarded_retry_work'] = json.loads(retry.read_text()) if retry.exists() else []
        return report
    if include_validation_checkpoints:
        report['validation_checkpoints'] = [
            {key: row[key] for key in ('step', 'val_loss', 'flops_executed')} for row in records if 'val_loss' in row
        ]
    return report


def artifact_model(settings):
    with torch.device('meta'):
        model = GPT(GPTConfig(**settings['model']))
    if settings['mode'] == 'l40s':
        model.transformer.wte.bfloat16()
        model.value_embeds.bfloat16()
    return model


def backprop_config(metadata):
    model = artifact_model(metadata['settings'])
    optimizer = metadata['case']['optimizer']
    embedding = model.transformer.wte.weight
    other_count = sum(parameter.numel() for name, parameter in model.named_parameters()
                      if name != 'transformer.wte.weight')
    return dict(metadata, parameter_groups=[
        dict(**optimizer, parameters=other_count),
        dict(lr=1000.0, momentum=optimizer['momentum'], parameters=embedding.numel()),
    ])


def check_backprop_records(records, settings):
    steps = settings['steps']
    if ([row['step'] for row in records] != list(range(steps + 1))
            or any(type(row['step']) is not int for row in records)):
        raise ValueError(f'expected complete metrics through step {steps}')
    cost = backprop_update_cost(GPTConfig(**settings['model']), settings['batch_size'])
    cumulative = ('flops', 'flops_executed', 'forward_equivalents', 'draws')
    initial = dict.fromkeys((*cumulative, 'train_seconds', 'gpu_hours'), 0)
    if records[0].keys() != initial.keys() | {'step', 'val_loss'}:
        raise ValueError('backprop step 0 has unexpected fields')
    check_totals(records[0], initial)
    number(records[0], 'val_loss')

    fields = initial.keys() | {'step', 'train_loss', 'population', 'elapsed_seconds', 'step_host_ms'}
    cuda = settings['mode'] == 'l40s'
    if cuda:
        fields |= {'step_gpu_ms', 'peak_memory_gib'}
    meters = RunMeters(warmup=settings['warmup_steps'])
    elapsed = seconds = peak = 0.0
    for row in records[1:]:
        step = row['step']
        evaluates = step == 1 or step % settings['evaluation_interval'] == 0 or step == steps
        if ('val_loss' in row) != evaluates:
            raise ValueError(f'step {step} does not match the evaluation schedule')
        if row.keys() != fields | ({'val_loss'} if evaluates else set()):
            raise ValueError(f'backprop step {step} has unexpected fields')
        if evaluates:
            number(row, 'val_loss')
        number(row, 'train_loss')
        host = number(row, 'step_host_ms', positive=True)
        gpu = number(row, 'step_gpu_ms', positive=True) if cuda else None
        meters.record_step(host, gpu)
        seconds += host / 1000
        totals = {key: step * cost[key] for key in cumulative}
        check_totals(row, dict(totals, population=0, train_seconds=seconds, gpu_hours=seconds / 3600))
        current_elapsed = number(row, 'elapsed_seconds')
        if current_elapsed < elapsed or not duration_fits(seconds, current_elapsed):
            raise ValueError(f'step {step} has invalid elapsed_seconds')
        elapsed = current_elapsed
        if cuda:
            memory = number(row, 'peak_memory_gib', positive=True)
            if memory < peak:
                raise ValueError(f'step {step} decreases peak_memory_gib')
            peak = memory
    timing = dict(meters.summary(), peak_memory_gib=peak)
    return dict(totals, train_seconds=seconds), timing


def validate_backprop_result(folder, settings, *, test_enabled):
    result = json.loads((folder / 'result.json').read_text())
    records = read_records(folder)
    totals, expected_timing = check_backprop_records(records, settings)
    fields = {'best_val', 'best_step', 'history', 'timing'} | ({'test_at_best_val'} if test_enabled else set())
    if not isinstance(result, dict) or result.keys() != fields:
        raise ValueError('backprop result has invalid fields, including test_at_best_val policy')
    check_history(result['history'], records)
    check_best(records, result['best_step'], number(result, 'best_val'))
    if test_enabled:
        number(result, 'test_at_best_val')

    timing = result['timing']
    if (not isinstance(timing, dict) or timing.keys() != expected_timing.keys() | {'totals', 'elapsed_seconds'}
            or any(type(timing[key]) is not type(value) or timing[key] != value
                for key, value in expected_timing.items())):
        raise ValueError('backprop timing differs from metrics.jsonl')
    elapsed = number(timing, 'elapsed_seconds', positive=True)
    if not duration_fits(max(records[-1]['elapsed_seconds'], expected_timing['wall_seconds']), elapsed):
        raise ValueError('backprop timing precedes the last training record')
    saved_totals = timing['totals']
    totals.update(probe_seconds=0, checkpoint_seconds=0, allocation_seconds=0)
    if (not isinstance(saved_totals, dict) or saved_totals.keys() != totals.keys() | {'eval_seconds'}
            or not timing_totals_fit(dict(totals, eval_seconds=number(saved_totals, 'eval_seconds', positive=True)),
                                     elapsed)):
        raise ValueError('backprop timing has invalid evaluation time')
    check_totals(saved_totals, totals)

    try:
        weights = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError('unreadable backprop best tensors') from error
    check_tensors(weights, artifact_model(settings).state_dict(), 'backprop best')
    metrics = summarize_metrics(records, result, settings['warmup_steps'])
    return dict(metrics=dict(metrics, elapsed_seconds=elapsed, peak_memory_gib=timing['peak_memory_gib']),
                allocation_history=[])


def metric_columns(rows):
    return {key: distribution([row[key] for row in rows]) for key in rows[0]}


def compare_seeds(seeds, cases):
    comparisons = []
    for case in cases:
        if case['control'] is None:
            continue
        paired = []
        for seed in seeds:
            base = seed['cases'][case['control']]['metrics']
            measured = seed['cases'][case['name']]['metrics']
            delta = {key: measured[key] - base[key] for key in base if key != 'best_step'}
            percent = {key: 100 * (1 - measured[key] / base[key]) for key in delta
                       if key.endswith('_ms') or key in ('training_seconds', 'analytic_needed_flops',
                                                        'analytic_executed_flops')}
            paired.append(dict(seed=seed['seed'], delta=delta, reduction_percent=percent))
        comparisons.append(dict(case=case['name'], control=case['control'],
                                **({'match': case['match']} if 'match' in case else {}), seeds=paired,
                                delta=metric_columns([row['delta'] for row in paired]),
                                reduction_percent=metric_columns([row['reduction_percent'] for row in paired])))
    return comparisons


def summarize_sigma(manifest, seeds):
    from quality_protocol import student_t95

    cap_seconds = manifest['settings']['gpu_time_cap_seconds']
    margin = manifest['sigma_evidence']['training']['validation_margin']
    native = manifest['settings']['mode'] == 'l40s'
    comparisons = []
    for case, control in (('fixed', 'stock'), ('adaptive', 'stock'), ('adaptive', 'fixed')):
        by_seed = []
        for seed in seeds:
            treated, base = (seed['cases'][name] for name in (case, control))
            left, right = treated['cuda_cutoff'], base['cuda_cutoff']
            equal_work = []
            for current, previous in zip(treated['validation_checkpoints'], base['validation_checkpoints'], strict=True):
                if any(current[key] != previous[key] for key in ('step', 'draws', 'flops_executed')):
                    raise ValueError('P1 comparisons require matched observed updates, draws, and executed FLOPs')
                equal_work.append(dict(
                    step=current['step'], draws=current['draws'], flops_executed=current['flops_executed'],
                    delta=current['val_loss'] - previous['val_loss'],
                ))
            by_seed.append(dict(seed=seed['seed'], equal_work=equal_work,
                                cutoff_delta=left['selected']['val_loss'] - right['selected']['val_loss'] if native else None))
        equal_intervals = [dict(step=rows[0]['step'], delta=student_t95([row['delta'] for row in rows]))
                           for rows in zip(*(seed['equal_work'] for seed in by_seed), strict=True)]
        cutoff = student_t95([row['cutoff_delta'] for row in by_seed]) if native else None
        comparisons.append(dict(case=case, control=control, seeds=by_seed, equal_work=equal_intervals,
                                cutoff_delta=cutoff, noninferior=cutoff['ci95'][1] <= margin if native else None))
    return dict(cuda_status='available' if native else 'cuda-unavailable', cap_seconds=cap_seconds,
                validation_margin=margin, comparisons=comparisons)


def summarize_campaign(manifest, seeds):
    controls = {}
    if manifest.get('matrix') == P1_SIGMA:
        controls = dict(sigma_training=summarize_sigma(manifest, seeds))
    elif manifest.get('matrix') in TEN_MILLION_CONTROLS:
        controls = dict(tokens=manifest['tokens'], steps=manifest['settings']['steps'],
                        test_enabled=manifest['test_enabled'], checkpoint_selection='first-minimum-validation')
    return dict(
        **controls,
        **({'matrix': manifest['matrix']} if 'matrix' in manifest else {}),
        mode=manifest['settings']['mode'], warmup_steps=manifest['settings']['warmup_steps'],
        source=manifest['source'], data=manifest['data'], runtime=seeds[0]['runtime'], seeds=seeds,
        cases={case['name']: metric_columns([seed['cases'][case['name']]['metrics'] for seed in seeds])
               for case in manifest['cases']},
        comparisons=compare_seeds(seeds, [*manifest['cases'], *manifest.get('extra_comparisons', ())]),
    )
