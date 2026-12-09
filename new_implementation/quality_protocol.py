from dataclasses import dataclass
import math
import re
from statistics import mean, stdev

from new_implementation.native_gpu import expected_gpu_for, is_native, validate_cuda_runtime


# NIST EDA Handbook table 1.3.6.7.2, column 0.975, degrees of freedom 1 through 30.
_T_95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
_BATCH_FIELDS = ('first_row', 'row_count', 'tensor_sha256', 'input_target_sha256', 'shape', 'dtype')
_METRIC_DIRECTION = dict(cosine=1, mse=-1, squared_error=-1, relative_error=-1, relative_squared_error=-1)
_WORK_FIELDS = ('total_draws', 'loss_forward_calls', 'full_loss_forward_calls', 'extra_treatment_forward_calls')


@dataclass(frozen=True)
class QualityRun:
    case: str
    checkpoint: str
    batch: str
    manifest: dict
    result: dict


def _without(mapping, *fields):
    return {key: value for key, value in mapping.items() if key not in fields}


def _hex(value, length=64):
    return isinstance(value, str) and len(value) == length and re.fullmatch('[0-9a-f]+', value) is not None


def _number(value, label, minimum=0):
    if value is None:
        raise ValueError(f'{label}: expected a defined value')
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f'{label}: expected a finite number >= {minimum}')
    return value


def _validate_matrix_errors(name, row):
    squared_error = _number(row['squared_error'], f'{name}.squared_error')
    ref_norm = _number(row['ref_norm'], f'{name}.ref_norm')
    coordinates = row['coordinates']
    if type(coordinates) is not int or coordinates < 1:
        raise ValueError(f'{name}.coordinates: expected a positive integer')
    relative_squared = squared_error / ref_norm / ref_norm if ref_norm else None
    expected = dict(relative_squared_error=relative_squared,
                    relative_error=math.sqrt(relative_squared) if relative_squared is not None else None,
                    mse=squared_error / coordinates)
    for field, value in expected.items():
        actual = row[field]
        if value is None:
            if actual is not None:
                raise ValueError(f'{name}.{field}: expected null for zero reference norm')
        elif not math.isclose(_number(actual, f'{name}.{field}'), value, rel_tol=1e-12):
            raise ValueError(f'{name}.{field}: inconsistent with raw matrix error statistics')


def _seeds(values):
    return (isinstance(values, list) and len(values) > 0
            and all(type(seed) is int and 0 <= seed < 2**32 for seed in values)
            and len(set(values)) == len(values))


def _ranges(batches):
    intervals = []
    for batch in batches:
        start, count = batch['first_row'], batch['row_count']
        if type(start) is not int or start < 0 or type(count) is not int or count < 1:
            raise ValueError('Invalid batch row range')
        intervals.append((start, start + count))
    return intervals


def _require_disjoint(intervals):
    ordered = sorted(intervals)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Batch row ranges overlap')


def quality_identity(manifest):
    """Extract the locked identity fields from one single-recipe quality manifest."""
    if manifest['schema_version'] != 2 or manifest['command'] != 'quality':
        raise ValueError('Expected a schema-2 quality manifest')
    source = manifest['source']
    if (not _hex(source['commit'], 40) or not source['files']
            or not all(_hex(digest) for digest in source['files'].values())):
        raise ValueError('Quality manifest requires a source commit and file hashes')
    data, state = manifest['data'], manifest['model_state']
    options = manifest['options']
    if (manifest['seed'] != state['model_seed'] or options['batch_offset'] != data['first_row']
            or len(manifest['recipes']) != 1):
        raise ValueError('Inconsistent quality manifest seed, row offset, or recipe')
    if 'expected_gpu' in manifest:
        validate_cuda_runtime(manifest['runtime'], expected_gpu_for(manifest))
    return dict(
        common=dict(
            mode=manifest['mode'], source={key: source[key] for key in ('commit', 'files')},
            runtime=_without(manifest['runtime'], 'cuda_visible_devices'), config=manifest['config'],
            execution=_without(manifest['execution'], 'treatment'), data=_without(data, *_BATCH_FIELDS),
            **({'expected_gpu': manifest['expected_gpu']} if 'expected_gpu' in manifest else {}),
        ),
        checkpoint=dict(
            model_seed=state['model_seed'], model_sha256=state['sha256'],
            checkpoint_sha256=state['checkpoint']['sha256'] if state['checkpoint'] is not None else None,
            options=_without(options, 'seeds', 'batch_offset'), recipe=manifest['recipes'][0],
        ),
        batch={key: data[key] for key in _BATCH_FIELDS},
        treatment=manifest['execution']['treatment'],
    )


def validate_protocol(protocol):
    if protocol['schema_version'] != 1 or protocol['ci'] != 'student-t-95':
        raise ValueError('Expected quality protocol schema 1 with student-t-95 intervals')
    seeds = protocol['seeds']
    if not _seeds(seeds) or len(seeds) > len(_T_95) + 1:
        raise ValueError('Expected 1 to 31 distinct unsigned 32-bit perturbation seeds')
    controls = protocol['controls']
    labels = [protocol['treatment'], *controls]
    if len(controls) != 2 or len(set(labels)) != 3 or set(labels) != protocol['cases'].keys():
        raise ValueError('Expected two controls and one treatment with declared case settings')
    primary = protocol['primary']
    groups = primary['groups']
    if (primary['scope'] not in ('per_group', 'per_layer_type', 'per_matrix') or primary['metric'] not in _METRIC_DIRECTION
            or not groups or len(groups) != len(set(groups))):
        raise ValueError('Expected a supported primary metric and a unique list of groups')
    _number(primary['minimum_improvement'], 'minimum_improvement')
    _number(protocol['max_cuda_cost_ratio'], 'max_cuda_cost_ratio', minimum=1)
    _number(protocol['training']['gpu_time_cap_seconds'], 'gpu_time_cap_seconds', minimum=1e-12)
    _number(protocol['training']['validation_margin'], 'validation_margin')
    common = protocol['common']
    gpu = expected_gpu_for(common)
    runtime = common['runtime']
    if 'expected_gpu' in common:
        validate_cuda_runtime(runtime, gpu)
        if common['execution']['precision'] != 'bf16':
            raise ValueError('Native CUDA estimates require BF16 precision')
    elif common['mode'] == 'l40s' and (runtime['device'] != 'cuda:0' or 'L40S' not in runtime['gpu']):
        raise ValueError('Native cost requires one L40S')
    elif gpu is None and runtime['device'] != 'cpu':
        raise ValueError('CPU diagnostic mode requires a CPU runtime')
    reserved = protocol['reserved_batches']
    history_ranges = _ranges(reserved['controller_history'])
    reserved_ranges = _ranges(reserved['calibration']) + history_ranges
    checkpoints = protocol['checkpoints']
    model_hashes = {point['identity']['model_sha256'] for point in checkpoints.values()}
    if len(model_hashes) != len(checkpoints) or len(checkpoints) < 2:
        raise ValueError('Expected at least two distinct checkpoint model identities')
    kinds = set()
    for point in checkpoints.values():
        identity = point['identity']
        checkpoint_sha = identity['checkpoint_sha256']
        kinds.add(checkpoint_sha is None)
        if not _hex(identity['model_sha256']) or (checkpoint_sha is not None and not _hex(checkpoint_sha)):
            raise ValueError('Invalid model or checkpoint hash')
        batches = point['batches']
        batch_hashes = {batch['tensor_sha256'] for batch in batches.values()}
        if (len(batches) < 2 or len(batch_hashes) != len(batches) or not all(map(_hex, batch_hashes))
                or not all(_hex(batch['input_target_sha256']) for batch in batches.values())):
            raise ValueError('Expected at least two distinct held-out batch hashes per checkpoint')
        _require_disjoint(reserved_ranges + _ranges(batches.values()))
        for case, histories in point['histories'].items():
            if case not in labels or histories.keys() - batches.keys():
                raise ValueError('Controller history has an unexpected case or batch')
            for receipt in histories.values():
                history = receipt['identity']
                batches_used = history['batches']
                if (not _hex(receipt['state_sha256']) or not _seeds(history['seeds']) or len(history['seeds']) != len(batches_used)
                        or set(history['seeds']) & set(seeds)
                        or not set(_ranges(batches_used)) <= set(history_ranges)
                        or not all(_hex(batch['tensor_sha256']) for batch in batches_used)):
                    raise ValueError('Invalid controller history batches or seeds')
    if kinds != {True, False}:
        raise ValueError('Expected both an initialization and a loaded checkpoint')


def _read_samples(protocol, run):
    point = protocol['checkpoints'][run.checkpoint]
    identity = quality_identity(run.manifest)
    for key, expected in (
        ('common', protocol['common']), ('checkpoint', point['identity']),
        ('batch', point['batches'][run.batch]), ('treatment', protocol['cases'][run.case]),
    ):
        if identity[key] != expected:
            raise ValueError(f'{key} identity differs from the protocol')
    result, seeds = run.result, protocol['seeds']
    if (result['schema_version'] != 2 or result['command'] != 'quality' or result['status'] != 'complete'
            or result['model_state_sha256_after'] != identity['checkpoint']['model_sha256']):
        raise ValueError('Expected a complete frozen quality result for the manifest model')
    if result['source_after'] != run.manifest['source']:
        raise ValueError('Diagnostic source changed')
    if result['batch_after'] != identity['batch']:
        raise ValueError('Frozen batch identity changed')
    population, = result['quality']['populations']
    if population['status'] != 'complete' or any(
        population[key] != value for key, value in identity['checkpoint']['recipe'].items()
    ):
        raise ValueError('Expected a complete result population with the locked recipe and accounting')
    samples = population['samples']
    observed_seeds = [sample['seed'] for sample in samples]
    if not _seeds(observed_seeds) or observed_seeds != seeds or run.manifest['options']['seeds'] != seeds:
        raise ValueError('Result or manifest seeds differ from the roster')
    work = population['estimator_work']
    if (any(type(work[key]) is not int or work[key] < 0 for key in _WORK_FIELDS)
            or work['total_draws'] != population['analytic_cost']['total_draws']
            or not 0 < work['full_loss_forward_calls'] <= work['loss_forward_calls']):
        raise ValueError('Invalid estimator work')
    history = result['quality'].get('history')
    expected_history = point['histories'].get(run.case, {}).get(run.batch)
    state_sha = history['state_sha256'] if history is not None else None
    if (history != expected_history
            or any(sample.get('history_state_sha256') != state_sha for sample in samples)):
        raise ValueError('Controller history identity or restored history state differs')

    primary, native = protocol['primary'], is_native(protocol['common']['mode'])
    values = {}
    for sample in samples:
        for name, row in sample['per_matrix'].items():
            _validate_matrix_errors(name, row)
        field = primary['metric']
        groups = sample[primary['scope']]
        metrics = [_number(groups[group][field], f'{group}.{field}', -1 if field == 'cosine' else 0)
                   for group in primary['groups']]
        if field == 'cosine' and max(metrics) > 1:
            raise ValueError('Cosine must be within [-1, 1]')
        host = _number(sample['host_ms'], 'host_ms', minimum=1e-12)
        cuda = sample['cuda_event_ms']
        if native:
            cuda = _number(cuda, 'cuda_event_ms', minimum=1e-12)
        elif cuda is not None:
            raise ValueError('CPU runs must have null CUDA time')
        values[sample['seed']] = dict(quality=mean(metrics), host_ms=host, cuda_event_ms=cuda)
    return values, tuple(work[field] for field in _WORK_FIELDS[:-1])


def student_t95(values):
    n = len(values)
    average = mean(values)
    sample_sd = stdev(values) if n > 1 else None
    radius = _T_95[n - 2] * sample_sd / math.sqrt(n) if n > 1 else None
    return dict(n=n, mean=average, sample_sd=sample_sd,
                ci95=[average - radius, average + radius] if radius is not None else None)


def _cost_ratio(batches, field):
    return sum(row['treatment'][field] for row in batches.values()) / sum(
        row['control'][field] for row in batches.values()
    )


def _comparison(protocol, values, checkpoint, control):
    native = is_native(protocol['common']['mode'])
    treatment = protocol['treatment']
    direction = _METRIC_DIRECTION[protocol['primary']['metric']]
    seed_rows = []
    for seed in protocol['seeds']:
        batches = {}
        for batch in protocol['checkpoints'][checkpoint]['batches']:
            baseline = values[control, checkpoint, batch][seed]
            candidate = values[treatment, checkpoint, batch][seed]
            batches[batch] = dict(
                improvement=direction * (candidate['quality'] - baseline['quality']),
                host_cost_ratio=candidate['host_ms'] / baseline['host_ms'],
                cuda_cost_ratio=candidate['cuda_event_ms'] / baseline['cuda_event_ms'] if native else None,
                control=baseline, treatment=candidate,
            )
        seed_rows.append(dict(
            seed=seed, batches=batches,
            improvement=mean(row['improvement'] for row in batches.values()),
            host_cost_ratio=_cost_ratio(batches, 'host_ms'),
            cuda_cost_ratio=_cost_ratio(batches, 'cuda_event_ms') if native else None,
        ))
    improvement = student_t95([row['improvement'] for row in seed_rows])
    cost = student_t95([row['cuda_cost_ratio'] for row in seed_rows]) if native else None
    decision = 'inconclusive'
    if native and len(seed_rows) >= 3:
        quality_low, quality_high = improvement['ci95']
        cost_low, cost_high = cost['ci95']
        threshold = protocol['primary']['minimum_improvement']
        cost_limit = protocol['max_cuda_cost_ratio']
        if quality_high <= threshold or cost_low > cost_limit:
            decision = 'fail'
        elif quality_low > threshold and cost_high <= cost_limit:
            decision = 'pass'
    return dict(checkpoint=checkpoint, control=control, treatment=treatment, decision=decision,
                improvement=improvement, cuda_cost_ratio=cost, paired_by_seed=seed_rows)


def compare_quality(protocol, runs):
    """Pair case artifacts, average batches within each seed, and apply the checkpoint-wise gate."""
    validate_protocol(protocol)
    expected = {(case, checkpoint, batch) for case in protocol['cases']
                for checkpoint, point in protocol['checkpoints'].items() for batch in point['batches']}
    values, work = {}, {}
    for run in runs:
        key = run.case, run.checkpoint, run.batch
        if key in values:
            raise ValueError(f'Duplicate case/checkpoint/batch entry {key}')
        if key not in expected:
            raise ValueError(f'Unexpected case/checkpoint/batch entry {key}')
        try:
            values[key], budget = _read_samples(protocol, run)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{key}: {error}') from error
        cell = run.checkpoint, run.batch
        if work.setdefault(cell, budget) != budget:
            raise ValueError(f'{key}: estimator work differs within the pair')
    if expected != values.keys():
        raise ValueError(f'Missing run roster entries: {sorted(expected - values.keys())}')
    comparisons = [_comparison(protocol, values, checkpoint, control)
                   for checkpoint in protocol['checkpoints'] for control in protocol['controls']]
    decisions = {row['decision'] for row in comparisons}
    decision = 'fail' if 'fail' in decisions else 'pass' if decisions == {'pass'} else 'inconclusive'
    return dict(schema_version=1, decision=decision, comparisons=comparisons)


def select_validation_checkpoint(checkpoints, gpu_time_cap_seconds):
    """Return the earliest best evaluated checkpoint within a common cumulative GPU time cap."""
    _number(gpu_time_cap_seconds, 'gpu_time_cap_seconds', minimum=1e-12)
    by_step = {}
    for row in checkpoints:
        step = row['step']
        if type(step) is not int or step < 0:
            raise ValueError('Invalid validation step')
        if step in by_step:
            raise ValueError(f'Duplicate validation step {step}')
        _number(row['val_loss'], 'val_loss')
        _number(row['cumulative_gpu_seconds'], 'cumulative_gpu_seconds')
        by_step[step] = row
    ordered = [by_step[step] for step in sorted(by_step)]
    times = [row['cumulative_gpu_seconds'] for row in ordered]
    if times != sorted(times):
        raise ValueError('Cumulative GPU time must be nondecreasing')
    eligible = [row for row in ordered if row['cumulative_gpu_seconds'] <= gpu_time_cap_seconds]
    return min(eligible, key=lambda row: row['val_loss'], default=None)
