"""Calibrate draw allocations, then compare frozen recipes on held-out perturbation seeds."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from statistics import mean

import torch

from accounting import RunMeters, measure
from allocation import unit_of
from dust import DUST, Recipe, make_allocator, make_optimizer, recipe
from gradient_check import compare, estimate_gradients
from multiplex_experiment import _timing_summary, strict_matrix_reference
from multiplexing import code_length
from quality_metrics import MatrixStatistics, _seed_summary, compare_matrices
from run_metrics import dust_update_cost
from toy import toy_recipe


@dataclass(frozen=True)
class Method:
    code: str | None = None
    policy: str | None = None
    controls: tuple[str, ...] = ()


METHODS = {
    'A': Method(),
    'B-variance': Method(policy='variance', controls=('A',)),
    'B-agreement': Method(policy='agreement', controls=('A',)),
    'C-hadamard': Method(code='hadamard'),
    'C-rademacher': Method(code='rademacher'),
    'D-hadamard-variance': Method('hadamard', 'variance', ('C-hadamard', 'B-variance')),
    'D-hadamard-agreement': Method('hadamard', 'agreement', ('C-hadamard', 'B-agreement')),
    'D-rademacher-variance': Method('rademacher', 'variance', ('C-rademacher', 'B-variance')),
    'D-rademacher-agreement': Method('rademacher', 'agreement', ('C-rademacher', 'B-agreement')),
}
ALLOCATION = dict(budget='draws', objective='update', interval=4, ema=0.7, rate=0.5)
CLOCKS = ('host_ms', 'cuda_event_ms')
QUALITY_FIELDS = ('per_group', 'per_matrix', 'per_layer_type')
NORM_FIELDS = ('ref_norm', 'est_norm', 'rel_norm')
COST_FIELDS = ('flops', 'flops_executed', 'forward_equivalents', 'draws', 'direct_forwards',
               'direct_forward_calls', 'shared_suffix_rows', 'shared_forward_calls')


def initial_recipe(toy):
    if toy:
        return toy_recipe(scale=4)
    writers = [28, 24, 12, 8, 8, 8, 8, 8]
    return replace(recipe('1M', 256), writers=writers, hidden=writers.copy(),
                   hubs=[6, 6, 6, 4, 4, 4, 4, 4], embedding=10)


def recipe_work(settings, config, batch, code):
    work = dust_update_cost(settings, config, batch=batch, multiplex=code is not None)
    shared = sum(settings.writers) if code else 0
    return dict(**work, direct_forward_calls=work['direct_forwards'] // settings.nrep,
                shared_suffix_rows=shared, shared_forward_calls=shared // settings.nrep)


def _checked_work(candidate, cell, config, batch):
    work = recipe_work(candidate, config, batch, cell['code'])
    for field in ('draws', 'population'):
        if work[field] != cell['initial_work'][field]:
            raise RuntimeError(f'{cell["method"]} changed the {field} budget')
    if cell['code']:
        order = code_length(2)
        quantum = math.lcm(order, candidate.nrep)
        if candidate.writers != candidate.hidden or any(
            count % quantum or count < 2 * order for count in candidate.writers
        ):
            raise RuntimeError(f'{cell["method"]} requires two whole code sequences at every block')
    return work


@contextmanager
def _estimator(model, settings, code, *, split=False):
    estimator = DUST(model, settings, multiplex=code)
    estimator.measure_split = split
    try:
        with torch.inference_mode(), torch.autocast(estimator.device.type, enabled=False):
            yield estimator
    finally:
        estimator.close()


def _timing(meters, x, resident):
    return dict(host_ms=meters.step_host_ms[-1],
                cuda_event_ms=meters.step_gpu_ms[-1] if x.is_cuda else None,
                cuda_memory=dict(resident_bytes=resident, peak_allocated_bytes=torch.cuda.max_memory_allocated(x.device))
                if x.is_cuda else None)


def _sum_cost(samples):
    samples = list(samples)
    return dict(estimates=len(samples), **{field: sum(sample['work'][field] for sample in samples)
                                         for field in COST_FIELDS},
                **{clock: sum(sample[clock] for sample in samples) if samples and samples[0][clock] is not None else None
                   for clock in CLOCKS})


def _calibration_cost(calibrations):
    warmups = [sample for calibration in calibrations for sample in calibration['warmups']]
    retained = [sample for calibration in calibrations for sample in calibration['samples']]
    return dict(warmup=_sum_cost(warmups), retained=_sum_cost(retained), total=_sum_cost(warmups + retained))


def _calibrate(model, x, y, cell, initial, seeds, warmup_seeds, persist):
    optimizer = make_optimizer(model, initial)
    allocator = make_allocator(model, optimizer, model.config, initial, batch_size=len(x),
                               policy=cell['policy'], multiplex=cell['code'], **ALLOCATION)
    if allocator.recipe(initial) != initial:
        raise RuntimeError(f'{cell["method"]} redistributed the shared starting recipe')
    calibration = cell['calibration'] = dict(layout=allocator.layout(), update_weights=allocator.weights,
                                            initial_state=allocator.state_dict(), warmups=[], samples=[])
    targets = {name for name, _ in model.named_parameters() if unit_of(name) is not None}
    targets.update(f'o@{layer}' for layer in range(model.config.n_layer))
    meters = RunMeters(warmup=len(warmup_seeds))
    work = cell['initial_work']
    with _estimator(model, initial, cell['code'], split=True) as estimator:
        for seed in warmup_seeds:
            resident = torch.cuda.memory_allocated(x.device) if x.is_cuda else None
            with measure(meters):
                gradients, loss = estimate_gradients(estimator, x, y, seed=seed)
                del gradients
            if not math.isfinite(loss):
                raise FloatingPointError(f'Non-finite calibration warm-up loss at seed {seed}')
            calibration['warmups'].append(dict(seed=seed, work=work, **_timing(meters, x, resident)))
            persist()

        for step, seed in enumerate(seeds, 1):
            used = estimator.settings
            resident = torch.cuda.memory_allocated(x.device) if x.is_cuda else None
            with measure(meters):
                gradients, loss = estimate_gradients(estimator, x, y, seed=seed)
                del gradients
                statistics = estimator.split_statistics()
                if set(statistics) != targets:
                    raise RuntimeError(f'Incomplete split statistics at calibration seed {seed}')
                if not math.isfinite(loss) or any(
                    not math.isfinite(value) for scores in statistics.values() for value in scores.values()
                ):
                    raise FloatingPointError(f'Non-finite split estimate at calibration seed {seed}')
                allocator.observe(statistics)
                changed = allocator.update(step)
            next_recipe = allocator.recipe(initial)
            next_work = _checked_work(next_recipe, cell, model.config, len(x))
            calibration['samples'].append(dict(
                step=step, seed=seed, recipe=asdict(used), split_statistics=statistics,
                allocator_state=allocator.state_dict(), changed=changed, next_recipe=asdict(next_recipe),
                work=work, **_timing(meters, x, resident),
            ))
            estimator.settings, work = next_recipe, next_work
            persist()
    calibration['cost'] = _calibration_cost([calibration])
    return next_recipe


def _calibration_receipt(state, cells, calibration_seeds, warmup_seeds):
    receipt = dict(
        model_state_sha256=state['model_state_sha256'], batch_sha256=state['batch_sha256'],
        checkpoint_sha256=state['checkpoint']['sha256'] if state['checkpoint'] else None,
        calibration_seeds=list(calibration_seeds), warmup_seeds=list(warmup_seeds),
        allocation=ALLOCATION, initial_recipe=cells[0]['initial_recipe'],
        final_recipes={cell['method']: cell['final_recipe'] for cell in cells},
    )
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(**receipt, sha256=digest)


def _quality(reference, gradients, loss, seed):
    if set(gradients) != set(reference):
        raise RuntimeError(f'Incomplete gradient roster at evaluation seed {seed}')
    per_matrix, per_layer_type = compare_matrices(reference, gradients)
    for layer_type, scores in per_layer_type.items():
        matrices = [matrix for matrix in per_matrix.values() if matrix['layer_type'] == layer_type
                    or (layer_type == 'mlp' and matrix['layer_type'] in ('mlp_in', 'mlp_out'))]
        for metric in NORM_FIELDS:
            values = [matrix[metric] for matrix in matrices if matrix[metric] is not None]
            scores[metric] = mean(values) if values else None
    quality = compare(reference, gradients)
    quality.update(per_matrix=per_matrix, per_layer_type=per_layer_type, clean_loss=loss)
    values = [loss, *quality['overall'].values()]
    for name in QUALITY_FIELDS:
        values.extend(scores[metric] for scores in quality[name].values() for metric in ('cosine', *NORM_FIELDS))
    if any(value is not None and not math.isfinite(value) for value in values):
        raise FloatingPointError(f'Non-finite estimate metrics at evaluation seed {seed}')
    return quality


def _summarize(samples, baseline=None):
    def distribution(value):
        if baseline is None:
            return _seed_summary(value(sample) for sample in samples)
        differences = []
        for sample in samples:
            before, after = value(baseline[sample['seed']]), value(sample)
            differences.append(after - before if after is not None and before is not None else None)
        return _seed_summary(differences)

    summary = {
        field: {
            name: {metric: distribution(lambda sample: sample[field][name][metric])
                   for metric in ('cosine', *NORM_FIELDS)}
            for name in samples[0][field]
        }
        for field in QUALITY_FIELDS
    }
    summary['overall'] = {metric: distribution(lambda sample: sample['overall'][metric])
                          for metric in samples[0]['overall']}
    summary.update({field: distribution(lambda sample: sample[field]) for field in ('clean_loss', *CLOCKS)})
    return summary


def _evaluate_sample(model, x, y, cell, settings, seed, meters):
    resident = torch.cuda.memory_allocated(x.device) if x.is_cuda else None
    with _estimator(model, settings, cell['code']) as estimator:
        with measure(meters):
            gradients, loss = estimate_gradients(estimator, x, y, seed=seed)
        timing = _timing(meters, x, resident)
    return gradients, loss, timing


def _evaluate(model, x, y, cells, reference, seeds, warmup_seeds, persist):
    measurements = {
        cell['method']: (Recipe(**cell['final_recipe']), RunMeters(warmup=len(warmup_seeds)),
                         MatrixStatistics(reference, matrices_only=False))
        for cell in cells
    }
    active = None
    try:
        for phase_seeds, retain in ((warmup_seeds, False), (seeds, True)):
            for ordinal, seed in enumerate(phase_seeds):
                offset = ordinal % len(cells)
                for position, active in enumerate(cells[offset:] + cells[:offset]):
                    settings, meters, stats = measurements[active['method']]
                    gradients, loss, timing = _evaluate_sample(model, x, y, active, settings, seed, meters)
                    if retain:
                        quality = _quality(reference, gradients, loss, seed)
                        stats.add(gradients)
                        active['samples'].append(dict(seed=seed, method_position=position, work=active['work'],
                                                      **quality, **timing))
                    elif not math.isfinite(loss):
                        raise FloatingPointError(f'Non-finite evaluation warm-up loss at seed {seed}')
                    del gradients
                if retain:
                    persist()
        for active in cells:
            _, meters, stats = measurements[active['method']]
            samples = active['samples']
            if [sample['seed'] for sample in samples] != list(seeds):
                raise RuntimeError(f'Incomplete evaluation seed roster for {active["method"]}')
            active.update(status='complete', summary=_summarize(samples), timing=_timing_summary(meters),
                          gradient_statistics=stats.summary())
    except (Exception, KeyboardInterrupt) as error:
        if active is not None:
            active.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
        raise


def _comparisons(cells):
    by_method = {cell['method']: cell for cell in cells}
    pairs = []
    for cell in cells:
        for control in METHODS[cell['method']].controls:
            other = by_method[control]
            quality = _summarize(cell['samples'], {sample['seed']: sample for sample in other['samples']})
            timing = {clock: quality.pop(clock) for clock in CLOCKS}
            recipes = cell['final_recipe'], other['final_recipe']
            delta = {field: [a - b for a, b in zip(recipes[0][field], recipes[1][field])]
                     for field in ('writers', 'hidden', 'hubs')}
            delta['embedding'] = recipes[0]['embedding'] - recipes[1]['embedding']
            pairs.append(dict(method=cell['method'], baseline=control, quality_delta=quality, timing_delta=timing,
                              recipe_delta=delta, work_delta={key: cell['work'][key] - other['work'][key]
                                                            for key in (*COST_FIELDS, 'population')}))
    return pairs


def run_frozen_pilot(model, x, y, cells, state, *, seeds, warmup, reference_chunk, persist,
                     calibration_seeds, warmup_seeds):
    if [cell['method'] for cell in cells] != list(METHODS):
        raise RuntimeError('Incomplete pilot method roster')
    if warmup != len(warmup_seeds):
        raise RuntimeError('Incomplete pilot warm-up seed roster')
    initial = Recipe(**cells[0]['initial_recipe'])
    for cell in cells:
        if cell['initial_recipe'] != cells[0]['initial_recipe']:
            raise RuntimeError('Pilot methods need the same initial recipe')
        if _checked_work(initial, cell, model.config, len(x)) != cell['initial_work']:
            raise RuntimeError(f'{cell["method"]} has inconsistent starting work')
        cell.update(status='partial', calibration=None)
        final = initial
        if cell['policy']:
            final = _calibrate(model, x, y, cell, initial, calibration_seeds, warmup_seeds, persist)
            if [sample['seed'] for sample in cell['calibration']['samples']] != list(calibration_seeds):
                raise RuntimeError(f'Incomplete calibration seed roster for {cell["method"]}')
        cell.update(final_recipe=asdict(final), work=_checked_work(final, cell, model.config, len(x)))
        persist()

    state['calibration_cost'] = _calibration_cost([cell['calibration'] for cell in cells if cell['calibration']])
    state['calibration_receipt'] = _calibration_receipt(state, cells, calibration_seeds, warmup_seeds)
    persist()

    meters = RunMeters(warmup=0)
    resident = torch.cuda.memory_allocated(x.device) if x.is_cuda else None
    with measure(meters):
        reference, metadata = strict_matrix_reference(model, x, y, dict(model.named_parameters()), reference_chunk)
    state['reference'] = dict(**metadata, **_timing(meters, x, resident))
    persist()
    _evaluate(model, x, y, cells, reference, seeds, warmup_seeds, persist)
    state['paired_comparisons'] = _comparisons(cells)
