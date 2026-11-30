"""Verify the native L40S frozen adaptive multiplexing pilot."""

import hashlib
import json
import math
import re
from collections import defaultdict
from statistics import mean, stdev


CLOCKS = ('host_ms', 'cuda_event_ms')
WORK = ('flops', 'flops_executed', 'forward_equivalents', 'draws', 'direct_forwards',
        'direct_forward_calls', 'shared_suffix_rows', 'shared_forward_calls')


COMMIT = 'b28ea442e4fd0f8f215326ecd81a228eab2e215f'
ALLOCATION = dict(budget='draws', objective='update', interval=4, ema=.7, rate=.5)
METHODS = {
    'A': (None, None, []),
    'B-variance': (None, 'variance', ['A']),
    'B-agreement': (None, 'agreement', ['A']),
    'C-hadamard': ('hadamard', None, []),
    'C-rademacher': ('rademacher', None, []),
    'D-hadamard-variance': ('hadamard', 'variance', ['C-hadamard', 'B-variance']),
    'D-hadamard-agreement': ('hadamard', 'agreement', ['C-hadamard', 'B-agreement']),
    'D-rademacher-variance': ('rademacher', 'variance', ['C-rademacher', 'B-variance']),
    'D-rademacher-agreement': ('rademacher', 'agreement', ['C-rademacher', 'B-agreement']),
}
COUNTS = ('writers', 'hidden', 'hubs', 'embedding')
METRICS = ('cosine', 'ref_norm', 'est_norm', 'rel_norm')
QUALITY = ('per_group', 'per_matrix', 'per_layer_type')
OVERALL = ('mean_group_cosine', 'min_group_cosine')
SCALARS = ('resid_lambdas', 'x0_lambdas')


class VerificationError(ValueError):
    pass


def require(condition, label):
    if not condition:
        raise VerificationError(f'Unexpected {label}')


def seed_stats(values, baseline=None):
    if baseline is not None:
        values = (left - right if left is not None and right is not None else None
                  for left, right in zip(values, baseline, strict=True))
    defined = [value for value in values if value is not None]
    count = len(defined)
    return dict(n=count, mean=mean(defined) if count else None,
                sample_sd=stdev(defined) if count > 1 else None)


def distribution(values):
    ordered = sorted(values)
    result = {}
    for name, q in (('min', 0), ('p10', .1), ('median', .5), ('p90', .9), ('max', 1)):
        index = (len(ordered) - 1) * q
        left, right = math.floor(index), math.ceil(index)
        result[f'{name}_ms'] = ordered[left] + (ordered[right] - ordered[left]) * (index - left)
    return result


def value_layers(layers):
    return range((layers - 1) % 2, layers, 2)


def recipe_work(settings, config, code):
    layers, batch, length, width = (config[key] for key in ('n_layer', 'batch_size', 'sequence_len', 'n_embd'))
    kv = config['n_kv_head'] * (width // config['n_head'])
    vocab = (config['vocab_size'] + 63) // 64 * 64
    tokens = batch * length
    head = 2 * tokens * width * vocab
    projections = 2 * tokens * width * (10 * width + 2 * kv)
    population = sum(settings['writers'] + settings['hidden'] + settings['hubs'], settings['embedding'])
    shared = sum(settings['writers']) if code else 0
    local = [sum(count for group, count in settings['local'].items()
                 if group not in ('gate', 've') or layer in value_layers(layers)) for layer in range(layers)]
    replay = [writer + hub + (0 if code else hidden)
              for writer, hidden, hub in zip(settings['writers'], settings['hidden'], settings['hubs'], strict=True)]
    pattern = config['window_pattern']
    windows = [length if layer == layers - 1 or pattern[layer % len(pattern)] == 'L' else length // 2
               for layer in range(layers)]

    totals = []
    for pairs in ([sum(min(query, window) + 1 for query in range(length)) for window in windows],
                  [length**2] * layers):
        attention = [4 * batch * width * count for count in pairs]
        blocks = [projections + flop for flop in attention]
        clean = head + sum(blocks)
        direct = sum(count * (head + sum(blocks[layer:])) for layer, count in enumerate(replay))
        local_flops = sum((count + 3 + 2 * (layer in value_layers(layers))) * flop
                          for layer, (count, flop) in enumerate(zip(local, attention, strict=True)))
        slab_flops = settings['head'] * 2 * tokens * width * 256
        totals.append((1 + 16 + settings['embedding']) * clean + direct + local_flops + slab_flops)
        if len(totals) == 1:
            clean_needed = clean
    direct_forwards = population - shared
    nrep = settings['nrep']
    return dict(flops=totals[0], flops_executed=totals[1], forward_equivalents=totals[0] / clean_needed,
                draws=population + settings['head'] + sum(local) + 8, population=population,
                direct_forwards=direct_forwards, direct_forward_calls=direct_forwards // nrep,
                shared_suffix_rows=shared, shared_forward_calls=shared // nrep)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def matches(actual, expected, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f'{label} fields')
        for key, value in expected.items():
            matches(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f'{label} length')
        for index, (before, after) in enumerate(zip(actual, expected, strict=True)):
            matches(before, after, f'{label}[{index}]')
    elif number(expected):
        require(number(actual) and (
            actual == expected if type(expected) is int else math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12)
        ), label)
    else:
        require(type(actual) is type(expected) and actual == expected, label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def timing_record(record, native):
    require(number(record['host_ms']) and record['host_ms'] > 0, 'host timing')
    event, memory = record['cuda_event_ms'], record['cuda_memory']
    if not native:
        require(event is None and memory is None, 'CPU timing or memory')
        return
    require(number(event) and event > 0, 'CUDA event timing')
    require(memory.keys() == {'resident_bytes', 'peak_allocated_bytes'}
            and all(type(value) is int for value in memory.values())
            and 0 < memory['resident_bytes'] <= memory['peak_allocated_bytes'], 'CUDA memory')


def matrix_layout(config):
    layers, width = config['n_layer'], config['n_embd']
    kv = config['n_kv_head'] * (width // config['n_head'])
    vocab = (config['vocab_size'] + 63) // 64 * 64
    matrices = {
        'lm_head.weight': ('head', 'head', None, width * vocab),
        'transformer.wte.weight': ('embedding', 'embedding', None, width * vocab),
    }
    sites = {
        'attn.c_q': ('q', 'q', width * width),
        'attn.c_k': ('k', 'k', width * kv),
        'attn.c_v': ('v', 'v', width * kv),
        'attn.c_proj': ('attn_out', 'writers', width * width),
        'mlp.c_fc': ('mlp_in', 'hidden', 4 * width * width),
        'mlp.c_proj': ('mlp_out', 'writers', 4 * width * width),
    }
    for layer in range(layers):
        for suffix, (kind, group, size) in sites.items():
            matrices[f'transformer.h.{layer}.{suffix}.weight'] = (kind, group, layer, size)
        if layer in value_layers(layers):
            matrices[f'transformer.h.{layer}.attn.ve_gate.weight'] = ('gate', 'gate', layer, 32 * config['n_kv_head'])
            matrices[f'value_embeds.{layer}.weight'] = ('ve', 've', layer, vocab * kv)
    return dict(sorted(matrices.items()))


def verify_quality(sample, matrices, ref_norms):
    per_matrix = sample['per_matrix']
    require(per_matrix.keys() == matrices.keys(), 'per_matrix roster')
    types, groups = defaultdict(list), defaultdict(list)
    for name, (kind, group, layer, _) in matrices.items():
        row = per_matrix[name]
        require(row.keys() == {'layer', 'layer_type', *METRICS}
                and row['layer_type'] == kind and row['layer'] == layer, f'matrix metadata at {name}')
        ref, est = row['ref_norm'], row['est_norm']
        require(number(ref) and ref >= 0 and number(est) and est >= 0, f'matrix norms at {name}')
        cosine = row['cosine']
        if ref and est:
            require(number(cosine) and -1 <= cosine <= 1, f'matrix cosine at {name}')
        else:
            require(cosine is None, f'undefined matrix cosine at {name}')
        matches(ref, ref_norms.setdefault(name, ref), f'frozen matrix reference norm at {name}')
        matches(row['rel_norm'], est / ref if ref else None, f'matrix relative norm at {name}')
        types[kind].append(row)
        groups[group].append(row)
    types['mlp'] = types['mlp_in'] + types['mlp_out']

    expected = {}
    for kind, rows in types.items():
        defined = {metric: [row[metric] for row in rows if row[metric] is not None] for metric in METRICS}
        expected[kind] = {metric: mean(values) if values else None for metric, values in defined.items()}
        expected[kind].update(defined_matrices=len(defined['cosine']), total_matrices=len(rows))
    matches(sample['per_layer_type'], expected, 'per_layer_type average')

    per_group = sample['per_group']
    require(per_group.keys() == {*groups, 'scalars'}, 'per_group roster')
    for name, row in per_group.items():
        require(row.keys() == set(METRICS) and all(number(n) for n in row.values()), f'group metrics at {name}')
        ref, est, cos = (row[key] for key in ('ref_norm', 'est_norm', 'cosine'))
        require(ref >= 0 and est >= 0 and abs(cos) <= 1 + 1e-12, f'group norms or cosine at {name}')
        require(math.isclose(row['rel_norm'], est / max(ref, 1e-20), rel_tol=2e-7, abs_tol=1e-12),
                f'group relative norm at {name}')
        matches(ref, ref_norms.setdefault(f'group.{name}', ref), f'frozen group reference norm at {name}')
        if name == 'scalars':
            continue
        rows = groups[name]
        norm_r, norm_e = (math.hypot(*(member[key] for member in rows)) for key in ('ref_norm', 'est_norm'))
        dot = math.fsum((member['cosine'] or 0) * member['ref_norm'] * member['est_norm'] for member in rows)
        require(math.isclose(ref, norm_r, rel_tol=2e-3, abs_tol=1e-15)
                and math.isclose(est, norm_e, rel_tol=2e-3, abs_tol=1e-15), f'concatenated norms at {name}')
        require(math.isclose(cos, dot / (max(norm_r, 1e-20) * max(norm_e, 1e-20)),
                             rel_tol=1e-10, abs_tol=2e-12), f'concatenated cosine at {name}')
    cosines = [row['cosine'] for row in per_group.values()]
    matches(sample['overall'], dict(mean_group_cosine=mean(cosines), min_group_cosine=min(cosines)), 'group summaries')
    require(number(sample['clean_loss']) and sample['clean_loss'] > 0, 'clean loss')


def verify_uncertainty(records, samples, matrices, layers):
    coordinates = {name: layout[3] for name, layout in matrices.items()}
    coordinates.update({name: layers for name in SCALARS})
    require(records.keys() == coordinates.keys(), 'gradient statistics roster')
    count = len(samples)
    scalar_bias_sq, scalar_trace = 0.0, 0.0
    for name, size in coordinates.items():
        record = records[name]
        require(record.keys() == {'seed_count', 'coordinates', 'empirical_bias_norm',
                                  'sample_variance_per_coordinate', 'standard_error_norm'}
                and (record['seed_count'], record['coordinates']) == (count, size), f'gradient dimensions for {name}')
        bias, variance, error = (record[key] for key in ('empirical_bias_norm', 'sample_variance_per_coordinate',
                                                        'standard_error_norm'))
        require(all(number(value) and value >= 0 for value in (bias, variance, error)), f'uncertainty at {name}')
        trace = variance * size
        matches(error, math.sqrt(trace / count), f'standard error identity at {name}')
        if name in matrices:
            rows = [row['per_matrix'][name] for row in samples]
            verify_moments(rows, bias**2, trace, name, tolerance=1e-10)
        else:
            scalar_bias_sq += bias**2
            scalar_trace += trace
    verify_moments([row['per_group']['scalars'] for row in samples],
                   scalar_bias_sq, scalar_trace, 'scalars', tolerance=1e-6)


def verify_moments(rows, bias_sq, trace, name, *, tolerance):
    count = len(rows)
    energy = mean(row['est_norm']**2 for row in rows)
    mean_est_sq = energy - trace * (count - 1) / count
    ref_sq = rows[0]['ref_norm']**2
    cross = mean((row['cosine'] or 0) * row['est_norm'] * row['ref_norm'] for row in rows)
    limit = tolerance * max(energy, ref_sq, 1e-14)
    require(mean_est_sq >= -limit, f'variance identity at {name}')
    require(abs(bias_sq - math.fsum((mean_est_sq, ref_sq, -2 * cross))) <= limit,
            'scalar bias identity' if name == 'scalars' else f'bias identity at {name}')


def quality_summary(samples, baseline=None):
    controls = {sample['seed']: sample for sample in baseline} if baseline is not None else None

    def summarize(*path):
        def value(sample):
            for key in path:
                sample = sample[key]
            return sample

        return seed_stats((value(sample) for sample in samples),
                          (value(controls[sample['seed']]) for sample in samples) if controls is not None else None)

    return {
        **{field: {name: {metric: summarize(field, name, metric) for metric in METRICS}
                   for name in samples[0][field]} for field in QUALITY},
        'overall': {key: summarize('overall', key) for key in OVERALL},
        **{key: summarize(key) for key in ('clean_loss', *CLOCKS)},
    }


def checked_work(recipe, cell, config, initial_work):
    initial = cell['initial_recipe']
    unchanged = recipe.keys() == initial.keys() and all(recipe[key] == initial[key] for key in initial if key not in COUNTS)
    require(unchanged, 'recipe settings')
    nrep = initial['nrep']
    for group in COUNTS[:-1]:
        require(len(recipe[group]) == config['n_layer'], f'{group} recipe length')
    for value in [*recipe['writers'], *recipe['hidden'], *recipe['hubs'], recipe['embedding']]:
        require(type(value) is int and value >= 2 * nrep and value % nrep == 0, 'recipe minimum or quantum')
    if cell['code']:
        require(recipe['writers'] == recipe['hidden']
                and all(value >= 8 and value % 4 == 0 for value in recipe['writers']), 'coded draw lattice')
    if cell['policy'] != 'agreement':
        require(recipe['hubs'] == initial['hubs'], 'fixed hub draws')
    work = recipe_work(recipe, config, cell['code'])
    require(all(work[key] == initial_work[key] for key in ('draws', 'population')), 'recipe draw budget')
    return work


def calibration_cost(records):
    warmups = [row for record in records for row in record['warmups']]
    samples = [row for record in records for row in record['samples']]
    return {
        scope: dict(estimates=len(rows), **{key: math.fsum(row['work'][key] for row in rows) if key == 'forward_equivalents'
                                         else sum(row['work'][key] for row in rows) for key in WORK},
                    **{clock: math.fsum(row[clock] for row in rows) if rows and rows[0][clock] is not None else None
                       for clock in CLOCKS})
        for scope, rows in (('warmup', warmups), ('retained', samples), ('total', warmups + samples))
    }


def verify_calibration(cell, manifest, matrices, initial_work, native):
    record = cell['calibration']
    initial, final = cell['initial_recipe'], cell['final_recipe']
    if cell['policy'] is None:
        require(record is None and initial == final, 'fixed recipe or calibration')
        return [], None

    config = manifest['config']
    warmups, samples = record['warmups'], record['samples']
    require([row['seed'] for row in warmups] == manifest['warmup_seeds'], 'calibration warm-up seeds')
    require([row['seed'] for row in samples] == manifest['calibration_seeds'], 'calibration seed roster')
    for row in warmups:
        timing_record(row, native)
        matches(row['work'], initial_work, 'calibration warm-up work')

    targets = {name: (group, layer) for name, (_, group, layer, _) in matrices.items()
               if group in ('writers', 'hidden', 'embedding')}
    targets.update({f'o@{layer}': ('hubs', layer) for layer in range(config['n_layer'])})
    weights = {name: initial['lr'] for name in matrices}
    weights.update({name: .3 for name in matrices if name.startswith('value_embeds.')})
    weights.update({name: .03 for name in SCALARS})
    weights['transformer.wte.weight'] = 1000.0
    matches(record['update_weights'], weights, 'calibration update weights')

    previous, changes = initial, []
    for step, row in enumerate(samples, 1):
        timing_record(row, native)
        require(row['step'] == step, 'calibration step')
        matches(row['recipe'], previous, 'calibration recipe continuity')
        matches(row['work'], checked_work(previous, cell, config, initial_work), 'calibration sample work')
        split = row['split_statistics']
        require(split.keys() == targets.keys(), 'split statistics roster')
        for name, scores in split.items():
            group, layer = targets[name]
            count = previous[group] if layer is None else previous[group][layer]
            quantum = 4 if cell['code'] and group in ('writers', 'hidden') else previous['nrep']
            require(scores.keys() == {'variance', 'signal', 'cosine', 'draws'}
                    and all(number(value) for value in scores.values())
                    and scores['variance'] >= 0 and abs(scores['cosine']) <= 1 + 1e-6
                    and scores['draws'] == count // (2 * quantum) * (2 * quantum), f'split statistics at {name}')
        following = row['next_recipe']
        changed = following != previous
        require(row['changed'] is changed and (not changed or step % ALLOCATION['interval'] == 0), 'next recipe change')
        checked_work(following, cell, config, initial_work)
        if changed:
            changes.append(step)
        previous = following
    matches(previous, final, 'final calibration recipe')
    cost = calibration_cost([record])
    matches(record['cost'], cost, 'calibration cost')
    return changes, cost


def verify_cell(cell, manifest, matrices, ref_norms, native):
    require(cell['status'] == 'complete' and 'error' not in cell, 'complete cell')
    config = manifest['config']
    initial = cell['initial_recipe']
    initial_work = recipe_work(initial, config, cell['code'])
    matches(cell['initial_work'], checked_work(initial, cell, config, initial_work), 'initial work')
    final_work = checked_work(cell['final_recipe'], cell, config, initial_work)
    matches(cell['work'], final_work, 'final work')
    updates, cost = verify_calibration(cell, manifest, matrices, initial_work, native)

    samples = cell['samples']
    require([row['seed'] for row in samples] == manifest['evaluation_seeds'], 'evaluation seed roster')
    index = list(METHODS).index(cell['method'])
    for position, row in enumerate(samples):
        require(row['method_position'] == (index - position) % len(METHODS), 'method position')
        timing_record(row, native)
        matches(row['work'], final_work, 'evaluation work')
        verify_quality(row, matrices, ref_norms)
    verify_uncertainty(cell['gradient_statistics'], samples, matrices, config['n_layer'])
    quality = quality_summary(samples)
    matches(cell['summary'], quality, 'quality summary')
    timing = dict(warmup_discarded=len(manifest['warmup_seeds']),
                  host=distribution(row['host_ms'] for row in samples),
                  cuda_event=distribution(row['cuda_event_ms'] for row in samples) if native else None)
    matches(cell['timing'], timing, 'ordinary timing')
    return dict(method=cell['method'], work=final_work, final_recipe=cell['final_recipe'], quality=quality,
                timing=timing, calibration_updates=updates, calibration_cost=cost)


def compare_cells(cells):
    comparisons = []
    for method, cell in cells.items():
        for baseline in METHODS[method][2]:
            control = cells[baseline]
            quality = quality_summary(cell['samples'], control['samples'])
            recipes = cell['final_recipe'], control['final_recipe']
            recipe_delta = {key: [a - b for a, b in zip(recipes[0][key], recipes[1][key], strict=True)]
                            for key in COUNTS[:-1]}
            recipe_delta['embedding'] = recipes[0]['embedding'] - recipes[1]['embedding']
            comparisons.append(dict(method=method, baseline=baseline,
                                    timing_delta={clock: quality.pop(clock) for clock in CLOCKS},
                                    quality_delta=quality, recipe_delta=recipe_delta,
                                    work_delta={key: cell['work'][key] - control['work'][key]
                                                for key in (*WORK, 'population')}))
    return comparisons


def verify_state(state, checkpoint, cells, manifest, native):
    checkpoint_digest = state['checkpoint']['sha256'] if checkpoint else None
    if checkpoint:
        require(state['checkpoint']['path'] == checkpoint and is_digest(checkpoint_digest), 'checkpoint receipt')
    else:
        require(state['checkpoint'] is None, 'initialized checkpoint')
    data = manifest['data']
    model = state['model_state_sha256']
    require(is_digest(model) and state['model_state_sha256_after'] == model
            and state['batch_sha256'] == data['tensor_sha256']
            and state['inputs_targets_sha256_after'] == data['inputs_targets_sha256'], 'frozen model or batch identity')
    receipt = dict(model_state_sha256=model, batch_sha256=data['tensor_sha256'], checkpoint_sha256=checkpoint_digest,
                   calibration_seeds=manifest['calibration_seeds'], warmup_seeds=manifest['warmup_seeds'],
                   allocation=ALLOCATION, initial_recipe=cells['A']['initial_recipe'],
                   final_recipes={name: cell['final_recipe'] for name, cell in cells.items()})
    receipt['sha256'] = sha(json.dumps(receipt, sort_keys=True, allow_nan=False).encode())
    matches(state['calibration_receipt'], receipt, 'calibration receipt')

    reference = state['reference']
    config = manifest['config']
    expected = dict(precision='fp32', chunk=1, valid_targets=config['batch_size'] * config['sequence_len'],
                    autocast_enabled=False, float32_matmul_precision='highest',
                    cuda_matmul_allow_tf32=False if native else None, cudnn_allow_tf32=False if native else None)
    matches({key: reference[key] for key in expected}, expected, 'strict reference precision or shape')
    require(number(reference['loss']) and reference['loss'] > 0, 'reference loss')
    timing_record(reference, native)
    cost = calibration_cost([cell['calibration'] for cell in cells.values() if cell['calibration'] is not None])
    matches(state['calibration_cost'], cost, 'state calibration cost')
    pairs = compare_cells(cells)
    matches(state['paired_comparisons'], pairs, 'paired comparisons')
    return dict(checkpoint=state['checkpoint'], model_state_sha256=model, batch_sha256=state['batch_sha256'],
                reference=reference, calibration_receipt_sha256=receipt['sha256'], calibration_cost=cost,
                comparisons=pairs)


def audit_records(manifest, result):
    require(result['status'] == 'complete' and 'error' not in result, 'complete result')
    require(result['schema_version'] == manifest['schema_version'] == 1
            and manifest['diagnostic'] == 'frozen_adaptive_multiplexing', 'diagnostic schema')
    require(manifest['source']['commit'] == COMMIT and result['source_after'] == manifest['source'], 'source identity')
    calibration, evaluation, warmup = (manifest[f'{phase}_seeds'] for phase in ('calibration', 'evaluation', 'warmup'))
    seeds = calibration + evaluation + warmup
    require(len(calibration) >= 5 and len(evaluation) >= 5 and len(warmup) == 3 and len(set(seeds)) == len(seeds)
            and all(type(seed) is int and seed >= 0 for seed in seeds), 'disjoint seed streams')
    require(manifest['seeds'] == evaluation and manifest['warmup'] == len(warmup)
            and manifest['reference_chunk'] == 1 and manifest['allocation'] == ALLOCATION, 'frozen experiment plan')
    native = manifest['mode'] == 'l40s'
    require((manifest['mode'], manifest['estimate_precision'], manifest['estimate_float32_matmul_precision'])
            == (('l40s', 'bf16 autocast', 'high') if native else ('cpu-toy', 'fp32', 'highest')), 'estimate precision')
    config = manifest['config']
    matrices = matrix_layout(config)
    planned, recorded = manifest['cells'], result['cells']
    checkpoints = list(dict.fromkeys(cell['checkpoint'] for cell in planned))
    roster = [(checkpoint, method) for checkpoint in checkpoints for method in METHODS]
    require(checkpoints and len(checkpoints) <= 2 and checkpoints[0] is None, 'checkpoint roster')
    for cells in (planned, recorded):
        require([(cell['checkpoint'], cell['method']) for cell in cells] == roster, 'cell roster')
        for cell in cells:
            require((cell['code'], cell['policy'], cell['controls']) == METHODS[cell['method']]
                    and cell['initial_recipe'] == planned[0]['initial_recipe'], 'method or shared initial recipe')
    adaptive = 6 * len(checkpoints)
    counts = dict(calibration=adaptive * len(calibration), evaluation=len(roster) * len(evaluation),
                  warmup=(adaptive + len(roster)) * len(warmup))
    matches(manifest['estimate_counts'], counts, 'estimate counts')
    require(len(result['frozen_states']) == len(checkpoints), 'frozen state roster')
    require(is_digest(manifest['data']['tensor_sha256']) and is_digest(manifest['data']['inputs_targets_sha256']),
            'batch digests')
    states = []
    for index, (state, checkpoint) in enumerate(zip(result['frozen_states'], checkpoints, strict=True)):
        start = index * len(METHODS)
        stop = start + len(METHODS)
        cells = {cell['method']: cell for cell in recorded[start:stop]}
        ref_norms, derived = {}, []
        for plan, cell in zip(planned[start:stop], cells.values(), strict=True):
            matches(plan, {key: cell[key] for key in plan}, 'planned cell')
            try:
                derived.append(verify_cell(cell, manifest, matrices, ref_norms, native))
            except VerificationError as error:
                raise VerificationError(f'{checkpoint or "initialized"} {cell["method"]}: {error}') from error
        require(len({row['clean_loss'] for cell in cells.values() for row in cell['samples']}) == 1,
                'frozen clean loss')
        states.append(dict(verify_state(state, checkpoint, cells, manifest, native), cells=derived))
    return dict(estimate_counts=counts, initial_recipe=planned[0]['initial_recipe'], states=states)
