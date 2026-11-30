"""Validate A/B run records and aggregate within-seed comparisons."""
import json
import math
from dataclasses import replace
from functools import partial
from pathlib import Path

from check_baseline_results import distribution

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dust import GPTConfig, Recipe  # noqa: E402
from accounting import RunMeters  # noqa: E402
from allocation import unit_counts, with_counts  # noqa: E402
from checkpoint import read_metrics_prefix  # noqa: E402
from run_metrics import allocation, dust_update_cost  # noqa: E402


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


def validate_result(folder, case, settings, *, test_enabled=True, include_validation_checkpoints=False):
    result = json.loads((folder / 'result.json').read_text())
    records = read_records(folder)
    history, totals = check_records(records, case, settings, settings['steps'], validation_only=not test_enabled)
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
    report = dict(metrics=dict(summarize_metrics(records, result, settings['warmup_steps']),
                               elapsed_seconds=elapsed), allocation_history=history)
    if include_validation_checkpoints:
        report['validation_checkpoints'] = [
            {key: row[key] for key in ('step', 'val_loss', 'flops_executed')} for row in records if 'val_loss' in row
        ]
    return report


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
    return dict(
        **({'matrix': manifest['matrix']} if 'matrix' in manifest else {}),
        mode=manifest['settings']['mode'], warmup_steps=manifest['settings']['warmup_steps'],
        source=manifest['source'], data=manifest['data'], runtime=seeds[0]['runtime'], seeds=seeds,
        cases={case['name']: metric_columns([seed['cases'][case['name']]['metrics'] for seed in seeds])
               for case in manifest['cases']},
        comparisons=compare_seeds(seeds, manifest['cases']),
    )
