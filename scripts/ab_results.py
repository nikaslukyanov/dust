"""Validate A/B run records and aggregate within-seed comparisons."""
import json
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
import pickle

import torch

from campaign_matrix import TEN_MILLION_CONTROLS
from check_baseline_results import distribution

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dust import GPTConfig, Recipe  # noqa: E402
from accounting import RunMeters, validate_checkpoint_accounting  # noqa: E402
from allocation import unit_counts, with_counts  # noqa: E402
from checkpoint import campaign_checkpoint_identity, check_tensors, read_metrics_prefix  # noqa: E402
from model import GPT  # noqa: E402
from run_metrics import (  # noqa: E402
    allocation, backprop_update_cost, duration_fits, dust_update_cost, timing_totals_fit, validate_completed_result,
)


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


def check_allocation(previous, new, options, step):
    if not options or not options['interval'] or (step - 1) % options['interval']:
        raise ValueError(f'unexpected allocation change at step {step}')
    hubs = options['policy'] == 'agreement'
    before, after = unit_counts(previous, hubs), unit_counts(new, hubs)
    if with_counts(previous, after) != new or sum(after.values()) != sum(before.values()):
        raise ValueError(f'step {step} changes draws outside the policy budget')
    if any(type(count) is not int or count < options['minimum'] or count % new.nrep for count in after.values()):
        raise ValueError(f'step {step} violates the allocation minimum or quantum')


def check_allocation_measurements(row, active, options):
    noise = 'allocation_noise' in row
    if noise != ('allocation_agreement' in row):
        raise ValueError(f'step {row["step"]} has an incomplete allocation decision')
    if not noise:
        return False
    step = row['step']
    if not step or not options or not options['interval'] or step % options['interval']:
        raise ValueError(f'unexpected allocation decision at step {step}')
    units = unit_counts(active, options['policy'] == 'agreement').keys()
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
    options = case['allocation']
    if validation_only and 'elapsed_seconds' in records[0]:
        raise ValueError('step 0 must omit elapsed_seconds')
    decision = validation_only and check_allocation_measurements(records[0], active, options)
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
                if new != active:
                    raise ValueError('step 1 does not use the expected initial allocation')
            else:
                check_allocation(active, new, options, step)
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
            decision = check_allocation_measurements(row, active, options)
    return changes, totals


def check_best(records, step, value):
    best = min((row for row in records if 'val_loss' in row), key=lambda row: row['val_loss'])
    if type(step) is not int or step != best['step'] or value != best['val_loss']:
        raise ValueError('does not select the first best validation checkpoint')


def check_checkpoint_log(extra, records, last_allocation, totals, case, settings):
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


def dust_checkpoint_configuration(metadata):
    case, settings = metadata['case'], metadata['settings']
    return dict(model=settings['model'], recipe=case['requested_recipe'], seed=metadata['seed'], world=1,
                suffix=True, batch_size=settings['batch_size'], allocation=case['allocation'],
                multiplex=case.get('multiplex'))


def check_final_checkpoint(folder, metadata, result, records, history, totals):
    try:
        state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
        weights = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError('unreadable completed DUST checkpoint or best weights') from error

    settings = metadata['settings']
    expected = dict(step=settings['steps'], world=1, rank=0)
    if any(type(state[key]) is not int or state[key] != value for key, value in expected.items()):
        raise ValueError('invalid saved checkpoint step or rank')
    extra = state['extra']
    validate_checkpoint_accounting(extra)
    identity = dict(dust_checkpoint_configuration(metadata),
                    **campaign_checkpoint_identity(metadata, test_enabled=True),
                    test_sha256=metadata['data']['test']['sha256'])
    saved = extra['fingerprint']
    if not identity.keys() <= saved.keys() or any(
        type(saved[key]) is not type(value) or saved[key] != value for key, value in identity.items()
    ):
        raise ValueError('checkpoint configuration or data differs')
    last_allocation = {key: value for key, value in history[-1].items() if key != 'step'}
    check_checkpoint_log(extra, records, last_allocation, totals, metadata['case'], settings)
    validate_completed_result(result, extra, world=1, test_enabled=True)

    check_tensors(weights, artifact_model(settings).state_dict(), 'best weights')
    saved_best = extra['best_state']
    if not isinstance(saved_best, dict) or weights.keys() != saved_best.keys() or any(
        not isinstance(saved_best[name], torch.Tensor) or saved_best[name].dtype != value.dtype
        or saved_best[name].layout != value.layout or not torch.equal(saved_best[name], value)
        for name, value in weights.items()
    ):
        raise ValueError('Completed best weights disagree with their checkpoint')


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


def summarize_campaign(manifest, seeds):
    controls = {}
    if manifest.get('matrix') in TEN_MILLION_CONTROLS:
        controls = dict(tokens=manifest['tokens'], steps=manifest['settings']['steps'],
                        test_enabled=manifest['test_enabled'], checkpoint_selection='first-minimum-validation')
    return dict(
        **controls,
        **({'matrix': manifest['matrix']} if 'matrix' in manifest else {}),
        mode=manifest['settings']['mode'], warmup_steps=manifest['settings']['warmup_steps'],
        source=manifest['source'], data=manifest['data'], runtime=seeds[0]['runtime'], seeds=seeds,
        cases={case['name']: metric_columns([seed['cases'][case['name']]['metrics'] for seed in seeds])
               for case in manifest['cases']},
        comparisons=compare_seeds(seeds, manifest['cases']),
    )
