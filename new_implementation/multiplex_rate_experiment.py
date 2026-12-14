"""Frozen three-group estimates, their targets, and the suffix work they use."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby
import math
from statistics import mean

import torch

from accounting import RunMeters, measure
from dust import DUST
from gradient_check import reseed
from multiplex_experiment import (
    _forward_flops, _timing_summary, experiment_recipe, frozen_capture, strict_matrix_reference,
)
from multiplexing import codebook, triple_products
from quality_metrics import MatrixStatistics, _seed_summary, compare_tensor


ATTENTION_OUT = 'transformer.h.{layer}.attn.c_proj'
MLP_OUT = 'transformer.h.{layer}.mlp.c_proj'
MLP_IN = 'transformer.h.{layer}.mlp.c_fc'
WRITERS = (ATTENTION_OUT, MLP_OUT)
GROUPINGS = {
    'three-matrices': (
        ('attn_out', 0, (ATTENTION_OUT,)), ('mlp_out', 0, (MLP_OUT,)), ('hidden', 0, (MLP_IN,)),
    ),
    'writer-hidden-hub': (
        ('writers', 0, WRITERS), ('hidden', 0, (MLP_IN,)), ('hub', 0, ('o@{layer}',)),
    ),
    'adjacent-writers': (
        ('writers', 0, WRITERS), ('hidden', 0, (MLP_IN,)), ('next_writers', 1, WRITERS),
    ),
}
ROW_MATCHED = 'separate/3'


@dataclass(frozen=True)
class Group:
    name: str
    start: int
    sites: tuple[str, ...]


@dataclass(frozen=True)
class Scheme:
    kind: str
    order: int | None = None
    columns: tuple[int, ...] | None = None
    draw_divisor: int = 1
    reward_baseline: str = 'mean'  # separate draws: DUST.direct_errors' reward baseline (P2)
    antithetic: bool = False  # separate draws in (a, -a) pairs


# E1 (BC_GPU_PLAN.md): 'running/3', 'clean/3' and 'antithetic/3' are the row-matched separate controls
# with P2's reward baselines and with antithetic pairs. Chunk centering at nrep 2 keeps one direction
# per two rows, so 'separate/3' is the weakest plain control; a code must beat 'running/3' to pay off.
SCHEMES = {
    'separate': Scheme('separate'),
    ROW_MATCHED: Scheme('separate', draw_divisor=3),
    'running': Scheme('separate', reward_baseline='running'),
    'running/3': Scheme('separate', draw_divisor=3, reward_baseline='running'),
    'clean/3': Scheme('separate', draw_divisor=3, reward_baseline='clean'),
    'antithetic/3': Scheme('separate', draw_divisor=3, antithetic=True),
    'joint': Scheme('joint'),
    'hadamard-4': Scheme('hadamard', order=4, columns=(1, 2, 3)),
    'hadamard-8': Scheme('hadamard', order=8, columns=(1, 2, 4)),
    'rademacher-4': Scheme('rademacher', order=4),
    'rademacher-8': Scheme('rademacher', order=8),
}
# The CLI default: the methods of the original code-rate pilot. The E1 controls are opt-in (--methods).
DEFAULT_METHODS = ('separate', ROW_MATCHED, 'joint', 'hadamard-4', 'hadamard-8', 'rademacher-4', 'rademacher-8')


def rate_groups(grouping, layer, n_layer):
    groups = tuple(
        Group(name, layer + offset, tuple(site.format(layer=layer + offset) for site in sites))
        for name, offset, sites in GROUPINGS[grouping]
    )
    if any(not 0 <= group.start < n_layer for group in groups):
        raise ValueError(f'{grouping} at block {layer} needs all its sites in blocks 0 through {n_layer - 1}')
    return groups


def validate_rate_passes(nrep, passes, method):
    scheme = SCHEMES[method]
    divisor = scheme.draw_divisor * nrep
    if passes <= 0 or passes % divisor:
        raise ValueError(f'{method} needs positive --passes divisible by {divisor} for nrep {nrep}')
    order = scheme.order
    if order and (passes % order or (order % nrep and nrep % order)):
        raise ValueError(f'{method} needs whole order-{order} sequences compatible with nrep {nrep}')
    if scheme.antithetic and nrep % 2:
        raise ValueError(f'{method} needs an even nrep')


def code_details(method, group_count):
    scheme = SCHEMES[method]
    if scheme.order is None:
        return None
    return dict(kind=scheme.kind, order=scheme.order, columns=scheme.columns, rate=group_count / scheme.order)


def code_prediction(method, group_count):
    scheme = SCHEMES[method]
    if scheme.order is None:
        return None
    if scheme.kind == 'hadamard':
        code = codebook(group_count, order=scheme.order, columns=scheme.columns)
        return dict(basis='exact', triple_products=triple_products(code).int().tolist())
    zero = torch.zeros(group_count, group_count, group_count, dtype=torch.int)
    return dict(basis='iid_symmetric_sign_expectation', triple_products=zero.tolist())


def _sites(groups):
    return tuple(site for group in groups for site in group.sites)


def _target_name(site):
    return site if site.startswith('o@') else site + '.weight'


def _target_kind(name):
    return 'activation_error' if name.startswith('o@') else 'parameter_gradient'


def rate_work_counts(config, batch, groups, nrep, passes, method):
    """Account for one estimate. Separate groups each resume at their own block."""
    validate_rate_passes(nrep, passes, method)
    scheme = SCHEMES[method]
    draws = passes // scheme.draw_divisor
    order = scheme.order
    directions = draws // order if order else draws
    starts = Counter(group.start for group in groups) if scheme.kind == 'separate' else {min(g.start for g in groups): 1}
    work_by_start = {}
    suffix_flops = Counter()
    for start, count in sorted(starts.items()):
        rows = count * draws
        flops = {kind: cost * rows for kind, cost in _forward_flops(config, batch, start).items()}
        work_by_start[start] = dict(logical_suffix_rows=rows, batched_suffix_calls=rows // nrep, suffix_flops=flops)
        suffix_flops.update(flops)
    suffix_rows = draws * sum(starts.values())
    random = scheme.kind == 'rademacher'
    center = order or nrep
    shrinkage = 1.0 if scheme.kind == 'hadamard' or center == 1 else (center - 1) / center
    # Usable directions after centering: chunk centering loses one per chunk, a baseline independent of
    # the draw (running, clean) none, antithetic pairs give one central difference per pair, a code
    # sequence one per group.
    if order:
        effective = directions
    elif scheme.antithetic:
        effective = draws // 2
    elif scheme.reward_baseline != 'mean':
        effective = draws
    else:
        effective = draws // nrep * (nrep - 1) if nrep > 1 else draws
    return dict(
        logical_suffix_rows=suffix_rows,
        batched_suffix_calls=suffix_rows // nrep,
        shared_suffix_calls=0 if scheme.kind == 'separate' else suffix_rows // nrep,
        suffix_sequence_rows=suffix_rows * batch,
        suffix_flops=dict(suffix_flops),
        work_by_start=work_by_start,
        code=code_details(method, len(groups)),
        per_group={
            group.name: dict(
                applied_draw_rows=draws,
                independent_gaussian_directions=directions,
                independent_gaussian_site_fields=directions * len(group.sites),
                independent_code_sequences=directions if order else 0,
                effective_directions=effective,
                random_code_sequences=directions if random else 0,
                centering_shrinkage=shrinkage,
                centering_shrinkage_basis='ideal_iid_sign_expectation' if random else 'exact',
            )
            for group in groups
        },
    )


@torch.no_grad()
def estimate_rates(estimator, groups, method, passes, sigma, valid):
    scheme = SCHEMES[method]
    validate_rate_passes(estimator.settings.nrep, passes, method)
    start = min(group.start for group in groups)
    if scheme.kind == 'separate':
        draws = passes // scheme.draw_divisor
        saved = estimator.reward_baseline, estimator.antithetic
        estimator.reward_baseline, estimator.antithetic = scheme.reward_baseline, scheme.antithetic
        try:
            errors = {
                site: error
                for group in groups
                for site, error in estimator.direct_errors(group.sites, draws, sigma, group.start).items()
            }
        finally:
            estimator.reward_baseline, estimator.antithetic = saved
    elif scheme.kind == 'joint':
        errors = estimator.direct_errors(_sites(groups), passes, sigma, start)
    else:
        coded = [(group.sites, sigma) for group in groups]
        errors = estimator.multiplexed_errors(coded, passes, start, scheme.kind,
                                             order=scheme.order, columns=scheme.columns)
    return {
        _target_name(site): (error if site.startswith('o@') else estimator.reassemble(site, error)) / valid
        for site, error in errors.items()
    }


def strict_rate_reference(model, x, y, sites, chunk):
    """Read matrix gradients and hub input derivatives from the same FP32 backward passes."""
    names = [_target_name(site) for site in sites if not site.startswith('o@')]
    chunks = {site: [] for site in sites if site.startswith('o@')}
    with ExitStack() as hooks:
        for site, values in chunks.items():
            module = model.get_submodule(ATTENTION_OUT.format(layer=int(site[2:])))

            def capture_input(module, inputs, values=values):
                handle = inputs[0].register_hook(lambda gradient: values.append(gradient.detach()))
                hooks.callback(handle.remove)

            hooks.callback(module.register_forward_pre_hook(capture_input).remove)
        reference, settings = strict_matrix_reference(model, x, y, names, chunk)
    for site, values in chunks.items():
        hub = torch.cat(values, dim=0) / settings['valid_targets']
        if hub.shape != (*x.shape, model.config.n_embd) or not torch.isfinite(hub).all():
            raise FloatingPointError(f'Invalid FP32 hub reference for {site}')
        reference[site] = hub
    return reference, settings


def method_order(methods, seeds, warmup):
    schedule = []
    for warm, selected_seeds in ((True, [seeds[0]] * warmup), (False, seeds)):
        for ordinal, seed in enumerate(selected_seeds):
            offset = ordinal % len(methods)
            schedule.append(dict(warmup=warm, ordinal=ordinal, seed=seed, methods=methods[offset:] + methods[:offset]))
    return schedule


def sample_quality(reference, estimates, groups):
    targets = {}
    for name, target in reference.items():
        estimate = estimates[name]
        if target.shape != estimate.shape:
            raise ValueError(f'Mismatched estimate shape for {name}: {estimate.shape}, expected {target.shape}')
        scores = compare_tensor(target, estimate)
        if any(value is not None and not math.isfinite(value) for value in scores.values()):
            raise FloatingPointError(f'Non-finite comparison for {name}')
        targets[name] = dict(kind=_target_kind(name), **scores)

    def average(names):
        values = [targets[name]['cosine'] for name in names if targets[name]['cosine'] is not None]
        return dict(cosine=mean(values) if values else None, defined_targets=len(values), total_targets=len(names))

    kinds = {}
    for name, target in targets.items():
        kinds.setdefault(target['kind'], []).append(name)
    return dict(per_target=targets,
                per_group={group.name: average([_target_name(site) for site in group.sites]) for group in groups},
                per_kind={kind: average(names) for kind, names in kinds.items()})


def _paired_delta(values, baseline):
    return _seed_summary(a - b if a is not None and b is not None else None for a, b in zip(values, baseline))


def _summarize(samples, control=None):
    summary = {}
    for field in ('per_target', 'per_group', 'per_kind'):
        summary[field] = {}
        for name in samples[0][field]:
            metrics = ('cosine',)
            if field == 'per_target' and control is None:
                metrics += ('ref_norm', 'est_norm', 'rel_norm')
            scores = {}
            for metric in metrics:
                values = [sample[field][name][metric] for sample in samples]
                if control is not None:
                    baseline = (control[sample['seed']][field][name][metric] for sample in samples)
                    scores[metric] = _paired_delta(values, baseline)
                else:
                    scores[metric] = _seed_summary(values)
            summary[field][name] = scores
    return summary


def _measure_rates(estimator, cells, groups, reference, seeds, warmup, valid, persist):
    measurements = {cell['method']: (cell, RunMeters(warmup=warmup), MatrixStatistics(reference, matrices_only=False))
                    for cell in cells}
    active = None
    try:
        for row in method_order(list(measurements), seeds, warmup):
            seed = row['seed']
            for position, method in enumerate(row['methods']):
                active, meters, stats = measurements[method]
                with measure(meters):
                    reseed(estimator, seed)
                    estimates = estimate_rates(estimator, groups, method, active['passes'], active['sigma'], valid)
                if not row['warmup']:
                    scores = sample_quality(reference, estimates, groups)
                    stats.add(estimates)
                    active['samples'].append(dict(
                        seed=seed, method_position=position, host_ms=meters.step_host_ms[-1],
                        cuda_event_ms=meters.step_gpu_ms[-1] if meters.step_gpu_ms else None, **scores,
                    ))
                del estimates
            if not row['warmup']:
                persist()

        control = None
        if ROW_MATCHED in measurements:
            control = {sample['seed']: sample for sample in measurements[ROW_MATCHED][0]['samples']}
        for active, meters, stats in measurements.values():
            samples = active['samples']
            paired = None
            if control is not None:
                timings = {
                    clock: _paired_delta((sample[clock] for sample in samples),
                                         (control[sample['seed']][clock] for sample in samples))
                    for clock in ('host_ms', 'cuda_event_ms')
                }
                paired = dict(baseline=ROW_MATCHED, cosine_delta=_summarize(samples, control), timing_delta_ms=timings)
            active.update(status='complete', timing=_timing_summary(meters),
                          target_statistics=stats.summary(), summary=_summarize(samples), paired_summary=paired)
    except (Exception, KeyboardInterrupt) as error:
        if active is not None:
            active.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
        raise


def run_frozen_rates(model, x, y, cells, state, *, seeds, warmup, reference_chunk, persist):
    def match(cell):
        return cell['nrep'], cell['layer'], cell['sigma'], cell['grouping']

    groupings = {(cell['layer'], cell['grouping']): rate_groups(cell['grouping'], cell['layer'], model.config.n_layer)
                 for cell in cells}
    sites = list(dict.fromkeys(site for groups in groupings.values() for site in _sites(groups)))
    reference, state['reference'] = strict_rate_reference(model, x, y, sites, reference_chunk)
    descriptions = {
        name: dict(kind=_target_kind(name), shape=list(value.shape), dtype=str(value.dtype))
        for name, value in reference.items()
    }
    valid = state['reference']['valid_targets']
    estimator = DUST(model, experiment_recipe(cells[0]['nrep'], model.config.n_layer))
    try:
        with torch.inference_mode(), torch.autocast(x.device.type, enabled=False):
            state['capture'] = frozen_capture(estimator, x, y)
            for (nrep, layer, _, grouping), matching in groupby(cells, match):
                matched = list(matching)
                estimator.settings = experiment_recipe(nrep, model.config.n_layer)
                groups = groupings[layer, grouping]
                names = [_target_name(site) for site in _sites(groups)]
                selected = {name: reference[name] for name in names}
                for cell in matched:
                    cell.update(status='partial', reference=state['reference'],
                                targets={name: descriptions[name] for name in names},
                                checkpoint_sha256=state['checkpoint']['sha256'] if state['checkpoint'] else None,
                                model_state_sha256=state['model_state_sha256'], batch_sha256=state['batch_sha256'])
                persist()
                _measure_rates(estimator, matched, groups, selected, seeds, warmup, valid, persist)
                persist()
    finally:
        estimator.close()
