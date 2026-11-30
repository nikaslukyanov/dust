"""Verify the native L40S higher code-rate pilot and reproduce its summary."""

import argparse
from collections import Counter
import gzip
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import tarfile


INVENTORY_SHA = '925f671f6483cfa92b732a65c076e4b4180c9d0fe99d308c6056b68016e90192'
COMMIT = '4c0f9481b89b026498045158f89de0259f72e5a4'
SOURCE_SHA = '08339845bce86c44685196855c7c4073d113507cd88076ab507d876a81d95dd6'
JOB = '14176900'
BATCH = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/code-rates-4c0f948-20261130'
ENVIRONMENT = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/b-pilot-source-b2b9e7c'
CHECKPOINT = dict(
    path='/insomnia001/home/pts2125/hpml/dust/runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt',
    sha256='cb38f3c9d6a05e572968cf263447d382e8206f2b9c82b76b955ca46de3416e1d',
)
STATES = {'initialized': None, '1m-backprop': CHECKPOINT}
MODEL_HASHES = {
    'initialized': '082c876131cde9bfca2655b34032e302544999c7f9c3860d8e3ed63e66b089c5',
    '1m-backprop': 'f9524203cc59404d53d3763e0bab9d84d79bc9c14219f7aa7f9319e06c9330ff',
}
CONFIG = dict(
    sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
    n_embd=512, window_pattern='SSSL', batch_size=8,
)
DATA = dict(
    manifest_sha256='72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215',
    tokenizer_sha256='a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7',
    files={'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'},
    source='train_1M.pt', first_row=0, row_count=8,
    tensor_sha256='1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951',
    shape=[8, 2049], dtype='torch.int64',
    inputs_targets_sha256='e797916a6ed23d40ec23fc63b0658961035154839906d274bd71af9d4e681909',
)
RUNTIME = dict(
    device='cuda:0', python='3.11.5', torch='2.10.0+cu128', system='Linux', architecture='x86_64',
    torch_threads=11, gpu='NVIDIA L40S', gpu_memory_bytes=47_803_596_800, compute_capability=[8, 9],
    cuda='12.8', cuda_visible_devices='0', float32_matmul_precision='high', deterministic_algorithms=False,
    cuda_matmul_allow_tf32=True, cudnn_allow_tf32=True, cudnn_deterministic=False, cudnn_benchmark=False,
)
LAYER, NREP, PASSES, SIGMA = 3, 2, 24, 0.2
SEEDS = list(range(200, 208))
WARMUP = 3
BASELINE = 'separate/3'
METHODS = ('separate', BASELINE, 'joint', 'hadamard-4', 'hadamard-8', 'rademacher-4', 'rademacher-8')
CODES = {
    'hadamard-4': ('hadamard', 4, [1, 2, 3]),
    'hadamard-8': ('hadamard', 8, [1, 2, 4]),
    'rademacher-4': ('rademacher', 4, None),
    'rademacher-8': ('rademacher', 8, None),
}
ATTN = 'attn.c_proj'
MLP_OUT = 'mlp.c_proj'
MLP_IN = 'mlp.c_fc'
GROUPINGS = {
    'three-matrices': (('attn_out', 3, ATTN), ('mlp_out', 3, MLP_OUT), ('hidden', 3, MLP_IN)),
    'writer-hidden-hub': (('writers', 3, ATTN, MLP_OUT), ('hidden', 3, MLP_IN), ('hub', 3, 'hub')),
    'adjacent-writers': (('writers', 3, ATTN, MLP_OUT), ('hidden', 3, MLP_IN), ('next_writers', 4, ATTN, MLP_OUT)),
}
TARGET_SHAPES = {ATTN: [512, 512], MLP_OUT: [512, 2048], MLP_IN: [2048, 512], 'hub': [8, 2048, 512]}
CLOCKS = {'host': 'host_ms', 'cuda_event': 'cuda_event_ms'}
PERCENTILES = {'min': 0, 'p10': .1, 'median': .5, 'p90': .9, 'max': 1}
CELL_FIELDS = ('checkpoint', 'nrep', 'layer', 'sigma', 'grouping', 'passes', 'method')
QUALITY_METRICS = ('cosine', 'ref_norm', 'est_norm', 'rel_norm')


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def close(actual, expected, label, *, rel_tol=1e-10, abs_tol=1e-12):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
            f'Unexpected {label}: {actual!r}, expected {expected!r}')


def metric_stats(values):
    return dict(n=len(values), mean=mean(values), sample_sd=stdev(values))


def verify_metric(record, expected, label):
    require(record.keys() == expected.keys() and record['n'] == expected['n'], f'Unexpected summary n at {label}')
    close(record['mean'], expected['mean'], f'mean at {label}')
    close(record['sample_sd'], expected['sample_sd'], f'sample SD at {label}')


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    left, right = math.floor(index), math.ceil(index)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def distribution(values):
    return {f'{name}_ms': percentile(values, q) for name, q in PERCENTILES.items()}


def paired_stats(values, baseline):
    return metric_stats([value - control for value, control in zip(values, baseline, strict=True)])


def suffix_flops(start, rows):
    batch, length, width = CONFIG['batch_size'], CONFIG['sequence_len'], CONFIG['n_embd']
    tokens = batch * length
    head = 2 * tokens * width * CONFIG['vocab_size']
    projections = 24 * tokens * width**2
    needed = executed = head
    for block in range(start, CONFIG['n_layer']):
        window = length if block % 4 == 3 else length // 2
        causal_pairs = sum(min(query, window) + 1 for query in range(length))
        needed += projections + 4 * batch * width * causal_pairs
        executed += projections + 4 * batch * width * length**2
    return dict(needed=needed * rows, dense_executed=executed * rows)


def target_layout(grouping):
    groups, targets, per_group, per_kind = [], {}, {}, {}
    for group, start, *suffixes in GROUPINGS[grouping]:
        sites, members = [], []
        for suffix in suffixes:
            is_hub = suffix == 'hub'
            site = f'o@{start}' if is_hub else f'transformer.h.{start}.{suffix}'
            name = site if is_hub else site + '.weight'
            kind = 'activation_error' if is_hub else 'parameter_gradient'
            sites.append(site)
            targets[name] = dict(kind=kind, shape=TARGET_SHAPES[suffix], dtype='torch.float32')
            members.append(name)
            per_kind.setdefault(kind, []).append(name)
        groups.append(dict(name=group, start=start, sites=sites))
        per_group[group] = members
    return groups, targets, dict(per_group=per_group, per_kind=per_kind)


def expected_work(groups, method):
    draws = PASSES // 3 if method == BASELINE else PASSES
    separate = method in ('separate', BASELINE)
    kind, order, columns = CODES.get(method, (None, None, None))
    random = kind == 'rademacher'
    directions = draws // order if order else draws
    shrinkage = 1 if kind == 'hadamard' else 1 - 1 / (order or NREP)
    starts = Counter(group['start'] for group in groups) if separate else {LAYER: 1}
    rows = draws * sum(starts.values())
    by_start = {
        str(start): dict(logical_suffix_rows=draws * count, batched_suffix_calls=draws * count // NREP,
                         suffix_flops=suffix_flops(start, draws * count))
        for start, count in starts.items()
    }
    return dict(
        logical_suffix_rows=rows, batched_suffix_calls=rows // NREP,
        shared_suffix_calls=0 if separate else rows // NREP, suffix_sequence_rows=rows * CONFIG['batch_size'],
        suffix_flops={name: sum(item['suffix_flops'][name] for item in by_start.values())
                      for name in ('needed', 'dense_executed')},
        work_by_start=by_start, code=dict(kind=kind, order=order, columns=columns, rate=len(groups) / order) if order else None,
        per_group={
            group['name']: dict(
                applied_draw_rows=draws, independent_gaussian_directions=directions,
                independent_gaussian_site_fields=directions * len(group['sites']),
                independent_code_sequences=directions if order else 0,
                random_code_sequences=directions if random else 0,
                centering_shrinkage=shrinkage,
                centering_shrinkage_basis='ideal_iid_sign_expectation' if random else 'exact',
            )
            for group in groups
        },
    )


def expected_code_predictions():
    predictions = dict.fromkeys(METHODS)
    for method, (kind, order, columns) in CODES.items():
        basis = 'exact' if kind == 'hadamard' else 'iid_symmetric_sign_expectation'
        averages = [[[0 for _ in range(3)] for _ in range(3)] for _ in range(3)]
        if columns:
            signs = [[(-1)**((row & column).bit_count()) for column in columns] for row in range(order)]
            for a, b, c in product(range(3), repeat=3):
                averages[a][b][c] = sum(row[a] * row[b] * row[c] for row in signs) // order
        predictions[method] = dict(basis=basis, triple_products=averages)
    return predictions


def expected_schedule():
    schedule = []
    for warmup, seeds in ((True, [SEEDS[0]] * WARMUP), (False, SEEDS)):
        for ordinal, seed in enumerate(seeds):
            offset = ordinal % len(METHODS)
            rotated = list(METHODS[offset:] + METHODS[:offset])
            schedule.append(dict(warmup=warmup, ordinal=ordinal, seed=seed, methods=rotated))
    return schedule


def verify_frozen_state(state, label):
    require(state['checkpoint'] == STATES[label], f'Unexpected frozen checkpoint for {label}')
    require(state['model_state_sha256'] == state['model_state_sha256_after'] == MODEL_HASHES[label],
            f'Unexpected frozen model identity for {label}')
    require(state['batch_sha256'] == DATA['tensor_sha256']
            and state['inputs_targets_sha256_after'] == DATA['inputs_targets_sha256'],
            f'Unexpected frozen batch identity for {label}')
    reference = state['reference']
    require(reference == dict(
        loss=reference['loss'], precision='fp32', chunk=1, valid_targets=16_384,
        autocast_enabled=False, float32_matmul_precision='highest',
        cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False,
    ) and 0 < reference['loss'] < math.inf, f'Unexpected reference precision or loss for {label}')
    capture = state['capture']
    require(capture['batched_forward_calls'] == 1 and capture['sequence_rows'] == CONFIG['batch_size']
            and capture['full_forward_flops'] == suffix_flops(0, 1), f'Unexpected capture work for {label}')
    require(all(0 < capture[key] < math.inf for key in ('loss', *CLOCKS.values())),
            f'Unexpected capture loss or timing for {label}')


def verify_sample(sample, method, targets, aggregates, reference_norms):
    seed = sample['seed']
    require(sample['method_position'] == (METHODS.index(method) - SEEDS.index(seed)) % len(METHODS),
            f'Unexpected method position at seed {seed}')
    require(all(type(sample[key]) in (int, float) and 0 < sample[key] < math.inf for key in CLOCKS.values()),
            f'Unexpected sample timing at seed {seed}')
    rows = sample['per_target']
    require(rows.keys() == targets.keys(), f'Unexpected sample targets at seed {seed}')
    for name, row in rows.items():
        require(row['kind'] == targets[name]['kind'], f'Unexpected target kind at {name}')
        cosine, ref, estimate = (row[key] for key in QUALITY_METRICS[:3])
        require(-1 <= cosine <= 1 and 0 < ref < math.inf and 0 < estimate < math.inf,
                f'Unexpected target cosine or norm at {name}')
        close(ref, reference_norms.setdefault(name, ref), f'frozen reference norm at {name}')
        close(row['rel_norm'], estimate / ref, f'relative norm at {name}')
    for field, memberships in aggregates.items():
        require(sample[field].keys() == memberships.keys(), f'Unexpected {field} roster')
        for name, members in memberships.items():
            row = sample[field][name]
            require(row['defined_targets'] == row['total_targets'] == len(members),
                    f'Unexpected {field} target count at {name}')
            close(row['cosine'], mean(rows[member]['cosine'] for member in members), f'{field} cosine at {name}')


def verify_target_statistics(record, rows, coordinates, name):
    n = len(rows)
    require(record['seed_count'] == n and record['coordinates'] == coordinates, f'Unexpected coordinates at {name}')
    bias, variance, error = (record[key] for key in ('empirical_bias_norm', 'sample_variance_per_coordinate',
                                                     'standard_error_norm'))
    require(all(0 <= value < math.inf for value in (bias, variance, error)),
            f'Unexpected bias, variance or standard error at {name}')
    trace = variance * coordinates
    close(error, math.sqrt(trace / n), f'standard error identity at {name}')
    mean_estimate_norm_sq = mean(row['est_norm']**2 for row in rows) - trace * (n - 1) / n
    require(mean_estimate_norm_sq >= 0, f'Negative squared norm of mean estimate at {name}')
    ref = rows[0]['ref_norm']
    mean_dot = mean(row['cosine'] * row['est_norm'] * row['ref_norm'] for row in rows)
    bias_sq = math.fsum((mean_estimate_norm_sq, ref**2, -2 * mean_dot))
    close(bias**2, bias_sq, f'bias identity at {name}', rel_tol=1e-8, abs_tol=1e-14)


def quality_summary(samples, baseline=None):
    summary = {}
    for field in ('per_target', 'per_group', 'per_kind'):
        summary[field] = {}
        metrics = QUALITY_METRICS if field == 'per_target' and baseline is None else ('cosine',)
        for name in samples[0][field]:
            scores = {}
            for metric in metrics:
                values = [row[field][name][metric] for row in samples]
                if baseline is None:
                    scores[metric] = metric_stats(values)
                else:
                    scores[metric] = paired_stats(values, (row[field][name][metric] for row in baseline))
            summary[field][name] = scores
    return summary


def verify_quality_summary(record, expected, label):
    require(record.keys() == expected.keys(), f'Unexpected fields at {label}')
    for field, targets in expected.items():
        require(record[field].keys() == targets.keys(), f'Unexpected {field} summaries at {label}')
        for name, metrics in targets.items():
            require(record[field][name].keys() == metrics.keys(), f'Unexpected {field} metrics at {name}')
            for metric, values in metrics.items():
                verify_metric(record[field][name][metric], values, f'{label} {field} {name}.{metric}')


def verify_cell(cell, state, reference_norms):
    require(cell['status'] == 'complete' and 'error' not in cell, 'Expected a complete cell')
    checkpoint = state['checkpoint']
    require(cell['reference'] == state['reference'] and cell['batch_sha256'] == state['batch_sha256']
            and cell['model_state_sha256'] == state['model_state_sha256']
            and cell['checkpoint_sha256'] == (checkpoint['sha256'] if checkpoint else None),
            'Unexpected cell input identity')
    groups, targets, aggregates = target_layout(cell['grouping'])
    require(cell['groups'] == groups, 'Unexpected group layout')
    require(cell['targets'] == targets, 'Unexpected target shapes or kinds')
    work = expected_work(groups, cell['method'])
    require(cell['work'] == work, 'Unexpected suffix work or direction counts')
    samples = cell['samples']
    require([row['seed'] for row in samples] == SEEDS, 'Unexpected sample seeds')
    for sample in samples:
        verify_sample(sample, cell['method'], targets, aggregates, reference_norms)
    statistics = cell['target_statistics']
    require(statistics.keys() == targets.keys(), 'Unexpected target statistics roster')
    for name, target in targets.items():
        verify_target_statistics(statistics[name], [row['per_target'][name] for row in samples],
                                 math.prod(target['shape']), name)
    summary = quality_summary(samples)
    verify_quality_summary(cell['summary'], summary, 'quality')

    timing = {clock: distribution([row[key] for row in samples]) for clock, key in CLOCKS.items()}
    recorded = cell['timing']
    require(recorded['warmup_discarded'] == WARMUP, 'Unexpected discarded warm-ups')
    for clock, values in timing.items():
        require(recorded[clock].keys() == values.keys(), f'Unexpected timing percentiles for {clock}')
        for key, value in values.items():
            close(recorded[clock][key], value, f'timing percentile {clock}.{key}')
    return dict(grouping=cell['grouping'], method=cell['method'], work=work, quality=summary, timing=timing)


def contrast(method, baseline):
    rows, controls = method['samples'], baseline['samples']
    return dict(
        baseline=baseline['method'], cosine_delta=quality_summary(rows, controls),
        timing_delta_ms={clock: paired_stats((row[clock] for row in rows), (row[clock] for row in controls))
                         for clock in CLOCKS.values()},
    )


def verify_native_contrast(record, calculated):
    require(record.keys() == calculated.keys() and record['baseline'] == BASELINE, 'Unexpected paired baseline')
    verify_quality_summary(record['cosine_delta'], calculated['cosine_delta'], 'paired cosine')
    require(record['timing_delta_ms'].keys() == calculated['timing_delta_ms'].keys(), 'Unexpected paired timing roster')
    for key, expected in calculated['timing_delta_ms'].items():
        verify_metric(record['timing_delta_ms'][key], expected, f'paired timing {key}')


def audit_records(manifest, result):
    require(result['status'] == 'complete' and 'error' not in result, 'Expected a complete result')
    require(result['schema_version'] == manifest['schema_version'] == 1
            and manifest['diagnostic'] == 'multiplex_code_rates', 'Unexpected native schema')
    require(manifest['source']['commit'] == COMMIT and result['source_after'] == manifest['source'],
            'Unexpected source identity before or after diagnostics')
    require(manifest['mode'] == 'l40s' and manifest['config'] == CONFIG and manifest['data'] == DATA,
            'Unexpected model configuration or input data')
    require((manifest['seed'], manifest['seeds'], manifest['warmup'], manifest['reference_chunk'])
            == (42, SEEDS, WARMUP, 1), 'Unexpected frozen pilot design')
    require(manifest['runtime'] == RUNTIME and manifest['estimate_precision'] == 'bf16 autocast'
            and manifest['estimate_float32_matmul_precision'] == 'high', 'Unexpected estimate runtime or precision')
    require(manifest['method_order'] == expected_schedule(), 'Unexpected warm-up or retained method schedule')
    require(manifest['code_triple_products'] == expected_code_predictions(), 'Unexpected code triple products')

    checkpoints = [state['path'] if state else None for state in STATES.values()]
    expected = list(product(checkpoints, (NREP,), (LAYER,), (SIGMA,), GROUPINGS, (PASSES,), METHODS))
    for record in (manifest, result):
        require([tuple(cell[key] for key in CELL_FIELDS) for cell in record['cells']] == expected,
                'Unexpected cell roster')
    require(manifest['estimate_counts'] == dict(retained=len(expected) * len(SEEDS), warmup=len(expected) * WARMUP),
            'Unexpected retained or warm-up count')
    require(len(result['frozen_states']) == len(STATES), 'Unexpected frozen state roster')

    states = dict(zip(STATES, result['frozen_states'], strict=True))
    state_labels = dict(zip(checkpoints, STATES, strict=True))
    for label, state in states.items():
        verify_frozen_state(state, label)

    cells, conditions = [], {}
    reference_norms = {label: {} for label in states}
    for planned, cell in zip(manifest['cells'], result['cells'], strict=True):
        label, grouping, method = state_labels[cell['checkpoint']], cell['grouping'], cell['method']
        try:
            require(planned['groups'] == cell['groups'] and planned['work'] == cell['work'],
                    'Unexpected planned group layout or suffix work')
            checked = verify_cell(cell, states[label], reference_norms[label])
        except VerificationError as error:
            raise VerificationError(f'{label}, {grouping}, {method}: {error}') from error
        cells.append(dict(state=label, **checked))
        conditions.setdefault((label, grouping), {})[method] = cell

    contrasts = []
    for (state, grouping), methods in conditions.items():
        control = methods[BASELINE]
        for method, cell in methods.items():
            calculated = contrast(cell, control)
            verify_native_contrast(cell['paired_summary'], calculated)
            if method != BASELINE:
                contrasts.append(dict(state=state, grouping=grouping, method=method, origin='native', **calculated))
        contrasts.append(dict(state=state, grouping=grouping, method='hadamard-8', origin='derived',
                              **contrast(methods['hadamard-8'], methods['hadamard-4'])))
    return cells, contrasts


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_originals(root):
    inventory_path = root / 'inventory.json'
    require(not inventory_path.is_symlink(), 'Publisher inventory is a symlink')
    payload = inventory_path.read_bytes()
    require(sha(payload) == INVENTORY_SHA, 'Unexpected publisher inventory SHA-256')
    inventory = json.loads(payload)
    compressed = {'source.tar', 'diagnostics/result.json', 'nvidia-smi.txt'}
    stored_names = {name: name + '.gz' if name in compressed else name for name in inventory}
    roster = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file() or path.is_symlink()}
    require(roster == {'inventory.json', *stored_names.values()}, 'Unexpected archive member roster')
    originals = {}
    for name, stored_name in stored_names.items():
        path = root / stored_name
        require(not path.is_symlink(), f'Archive member is a symlink at {stored_name}')
        record = inventory[name]
        payload = path.read_bytes()
        if name in compressed:
            require(sha(payload) == record['compressed_sha256'], f'SHA-256 differs at {stored_name}')
            payload = gzip.decompress(payload)
        require(len(payload) == record['size'] and sha(payload) == record['sha256'],
                f'Original size or SHA-256 differs at {name}')
        originals[name] = payload
    return originals


def verify_source(originals, manifest):
    source = manifest['source']
    inputs = {}
    for line in originals['inputs.sha256'].decode().splitlines():
        digest, name = line.split('  ', 1)
        inputs[name] = digest
    require(inputs == {
        'source.tar': SOURCE_SHA, 'diagnostics.sbatch': sha(originals['diagnostics.sbatch']),
        'launch.json': sha(originals['launch.json']),
    }, 'Unexpected batch input digests')
    source_tar = originals['source.tar']
    require(source['launch_sha256'] == inputs['launch.json']
            and source['source_archive_sha256'] == sha(source_tar) == SOURCE_SHA, 'Source snapshot digest differs')
    with tarfile.open(fileobj=io.BytesIO(source_tar), mode='r:') as archive:
        require(archive.pax_headers.get('comment') == source['commit'] == COMMIT, 'Unexpected Git archive commit')
        require(len(source['files']) == 31, 'Unexpected source file roster')
        for name, digest in {**source['files'], 'tokenizer/tokenizer.json': DATA['tokenizer_sha256']}.items():
            member = archive.getmember(name)
            require(member.isfile(), f'Source member is not a regular file at {name}')
            with archive.extractfile(member) as stream:
                require(sha(stream.read()) == digest, f'Source member SHA-256 differs at {name}')


def verify_launch(originals, manifest):
    launch = json.loads(originals['launch.json'])
    require((launch['commit'], launch['source_archive_sha256'], launch['output'], launch['checkpoint_sha256'])
            == (COMMIT, SOURCE_SHA, BATCH, CHECKPOINT['sha256']), 'Unexpected launch identity')
    python = f'{ENVIRONMENT}/.venv/baseline-cu128/bin/python'
    script = f'{BATCH}/source/scripts/multiplex_rate_diagnostics.py'
    argv = [
        python, script, '--data-dir', manifest['data_dir'], '--include-initialized', '--checkpoint',
        CHECKPOINT['path'], '--seed', '42', '--layers', str(LAYER), '--sigmas', str(SIGMA),
        '--nrep', str(NREP), '--passes', str(PASSES), '--seeds', *map(str, SEEDS),
        '--reference-chunk', '1', '--warmup', str(WARMUP), '--output', f'{BATCH}/diagnostics',
    ]
    require(manifest['data_dir'].startswith(f'/tmp/dust-code-rates-{JOB}-')
            and manifest['reproduction_argv'] == argv and manifest['cwd'] == f'{BATCH}/source',
            'Unexpected native diagnostic command')
    require(launch['command'] == [python, '-IB', script, '--data-dir', '$scratch', *argv[4:]],
            'Unexpected launch command')
    require(launch['sbatch_argv'] == [
        'sbatch', '--parsable', f'--output={BATCH}/job-%j.log', f'{BATCH}/diagnostics.sbatch',
        BATCH, ENVIRONMENT, CHECKPOINT['path'],
    ], 'Unexpected Slurm submission command')
    dry_run = json.loads(originals['native-dry-run.json'])
    dry_argv = [*argv[:3], f'{ENVIRONMENT}/data', *argv[4:]]
    require(dry_run == {
        **{key: value for key, value in manifest.items() if key not in ('source', 'cwd', 'runtime', 'data')},
        'data_dir': f'{ENVIRONMENT}/data', 'reproduction_argv': dry_argv,
    } and not originals['native-dry-run.stderr'], 'Unexpected native dry-run plan')
    test_only = originals['slurm-test-only.txt'].decode()
    require(test_only.startswith('sbatch: Job 14176899 to start at ') and test_only.endswith(' in partition short\n'),
            'Unexpected Slurm feasibility receipt')
    require(originals['submission.txt'].decode().strip() == JOB, 'Unexpected Slurm submission ID')
    require(json.loads(originals['submission.json']) == dict(
        status='submitted', job=int(JOB), source_commit=COMMIT, source_archive_sha256=SOURCE_SHA, batch=BATCH,
        cells=42, retained_estimates=336, warmup_estimates=126, gpu='one L40S', time_limit='00:30:00',
    ), 'Unexpected Slurm submission receipt')


def verify_job(originals):
    header, row = originals['sacct.txt'].decode().splitlines()
    require(header == 'JobID|JobName|State|ExitCode|Elapsed|Start|End|NodeList|AllocTRES',
            'Unexpected Slurm accounting schema')
    job, name, status, code, elapsed, start, end, node, allocation = row.split('|')
    require((job, name, status, code, elapsed, node) == (JOB, 'dust-code-rates', 'COMPLETED', '0:0', '00:05:27', 'ins057')
            and {'gres/gpu:l40s=1', 'gres/gpu=1', 'node=1'} <= set(allocation.split(',')),
            'Expected a completed one-L40S job')
    require(originals['environment.txt'].decode().splitlines()[:3] == [
        f'Slurm job {JOB}', 'Allocated CPU threads 11', node,
    ], 'Unexpected job environment receipt')
    smi = originals['nvidia-smi.txt'].decode()
    require('NVIDIA L40S' in smi and 'Driver Version: 550.54.14' in smi, 'Unexpected GPU or driver receipt')
    staged = ['source.tar: OK', 'diagnostics.sbatch: OK', 'launch.json: OK']
    require(originals['staging.txt'].decode().splitlines() == staged, 'Missing staging input checks')
    require(originals[f'job-{JOB}.log'].decode().splitlines() == [*staged, f"{CHECKPOINT['path']}: OK"],
            'Missing job-side input checks')
    _, _, nsys, overlap_job = originals['host-overlap.txt'].decode().splitlines()
    nsys_job, nsys_status, nsys_code, nsys_start, nsys_end, _, nsys_node, nsys_allocation = nsys.split('|')
    require(overlap_job.split('|') == [JOB, status, code, start, end, elapsed, node, allocation]
            and (nsys_job, nsys_status, nsys_code, nsys_node) == ('14176898', 'COMPLETED', '0:0', node)
            and nsys_start <= start <= end <= nsys_end and 'gres/gpu:l40s=1' in nsys_allocation.split(','),
            'Unexpected shared host accounting')
    return dict(node=node, elapsed=elapsed, start=start, end=end, concurrent_job_id=nsys_job)


def verify_archive(root):
    originals = read_originals(root)
    manifest = json.loads(originals['diagnostics/manifest.json'])
    result = json.loads(originals['diagnostics/result.json'])
    verify_source(originals, manifest)
    verify_launch(originals, manifest)
    job = verify_job(originals)
    cells, contrasts = audit_records(manifest, result)
    return dict(
        schema_version=1, status='pass', job_id=JOB, job=job, source_commit=COMMIT, source_archive_sha256=SOURCE_SHA,
        audit=dict(cells=len(cells), retained_estimates=sum(len(cell['samples']) for cell in result['cells']),
                   discarded_warmups=len(cells) * WARMUP, source_files=len(manifest['source']['files'])),
        parameters=dict(layer=LAYER, nrep=NREP, sigma=SIGMA, passes=PASSES, seeds=SEEDS, warmups_per_cell=WARMUP),
        data=manifest['data'], runtime=manifest['runtime'],
        states=dict(zip(STATES, result['frozen_states'], strict=True)),
        code_triple_products=expected_code_predictions(),
        cells=cells, contrasts=contrasts,
    )


def main():
    if sys.version_info < (3, 11):
        print('Verification requires Python 3.11 or newer.', file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', type=Path, default=Path(__file__).resolve().parent / 'archive')
    args = parser.parse_args()
    try:
        report = verify_archive(args.archive)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, tarfile.TarError) as error:
        print(f'Verification failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
