"""Audit the frozen multiplexing pilot from its original L40S job artifacts."""

import argparse
import gzip
import hashlib
import io
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import tarfile


INVENTORY_SHA = '9657df61afc2b6ee32587cd34e6917b132055e4967a2c0cd3ec81207c7e42b1c'
COMMIT = '7fe199a512d0dfa36e6db272b3702de81992343a'
JOB = '14168436'
REPO = '/insomnia001/home/pts2125/hpml/dust'
BATCH = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/c-diagnostics-7fe199a-20261129'
CHECKPOINT = dict(
    path=f'{REPO}/runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt',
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
NREPS = (2, 8)
LAYERS = (0, 3, 6)
SIGMAS = (0.1, 0.2, 0.4)
METHODS = ('separate', 'separate/2', 'joint', 'hadamard', 'rademacher')
SEEDS = list(range(100, 116))
WARMUP = 3
PASSES = 16
CELL_FIELDS = ('checkpoint', 'nrep', 'layer', 'sigma', 'passes', 'method')
MATRICES = {
    'attn_out': ('attn.c_proj', 262_144),
    'mlp_in': ('mlp.c_fc', 1_048_576),
    'mlp_out': ('mlp.c_proj', 1_048_576),
}
GROUPS = {
    'writers': ('attn_out', 'mlp_out'), 'hidden': ('mlp_in',), 'layer': tuple(MATRICES),
}
LAYER_TYPES = {**{kind: (kind,) for kind in MATRICES}, 'mlp': ('mlp_in', 'mlp_out')}
CLOCKS = {'host': 'host_ms', 'cuda_event': 'cuda_event_ms'}
PERCENTILES = {'min': 0, 'p10': .1, 'median': .5, 'p90': .9, 'max': 1}
COMPRESSED = {'diagnostics/result.json', 'source.tar'}
LOCAL_RECEIPTS = {'remote-inventory.json', 'slurm-accounting.txt'}


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_lines(payload):
    return {name: digest for digest, name in (line.split('  ', 1) for line in payload.decode().splitlines())}


def read_originals(root):
    inventory_path = root / 'inventory.sha256'
    require(not inventory_path.is_symlink(), 'Publisher inventory is a symlink')
    inventory = inventory_path.read_bytes()
    require(sha(inventory) == INVENTORY_SHA, 'Unexpected publisher inventory SHA-256')
    files = digest_lines(inventory)
    roster = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file() or path.is_symlink()}
    require(roster == {'inventory.sha256', *files}, 'Unexpected archive member roster')

    originals = {}
    for name, digest in files.items():
        path = root / name
        require(not path.is_symlink(), f'Archive member is a symlink at {name}')
        payload = path.read_bytes()
        require(sha(payload) == digest, f'Archive member SHA-256 differs at {name}')
        if name.removesuffix('.gz') in COMPRESSED:
            name = name.removesuffix('.gz')
            payload = gzip.decompress(payload)
        originals[name] = payload

    remote = json.loads(originals['remote-inventory.json'])
    require(remote.keys() == originals.keys() - LOCAL_RECEIPTS, 'Unexpected native artifact roster')
    for name, identity in remote.items():
        payload = originals[name]
        require(identity == dict(sha256=sha(payload), size=len(payload)), f'Native artifact bytes differ at {name}')
    return originals


def verify_receipts(originals, manifest):
    source = manifest['source']
    launch = json.loads(originals['launch.json'])
    require((launch['commit'], launch['source_archive_sha256'], launch['output'])
            == (COMMIT, source['source_archive_sha256'], BATCH), 'Unexpected launch identity')
    require(launch['checkpoint'] == CHECKPOINT, 'Unexpected launch checkpoint')
    require((launch['cells'], launch['retained_estimates'], launch['warmup_estimates']) == (180, 2880, 540),
            'Unexpected launch estimate counts')
    require(digest_lines(originals['inputs.sha256']) == {
        name: sha(originals[name]) for name in ('source.tar', 'launch.json', 'diagnostics.sbatch')
    }, 'Unexpected batch input digests')
    require(source['launch_sha256'] == sha(originals['launch.json'])
            and source['source_archive_sha256'] == sha(originals['source.tar']), 'Source snapshot digest differs')

    with tarfile.open(fileobj=io.BytesIO(originals['source.tar']), mode='r:') as archive:
        require(archive.pax_headers.get('comment') == source['commit'] == COMMIT, 'Unexpected Git archive commit')
        require(len(source['files']) == 22, 'Unexpected diagnostic source roster')
        for name, digest in {**source['files'], 'tokenizer/tokenizer.json': DATA['tokenizer_sha256']}.items():
            member = archive.getmember(name)
            require(member.isfile(), f'Source member is not a regular file at {name}')
            with archive.extractfile(member) as stream:
                require(sha(stream.read()) == digest, f'Source member SHA-256 differs at {name}')

    command = launch['command'].copy()
    require(command.pop(1) == '-IB' and command.count('$scratch') == 1
            and command[command.index('$scratch') - 1] == '--data-dir', 'Unexpected launch shell command')
    command[command.index('$scratch')] = manifest['data_dir']
    require(command == manifest['reproduction_argv'] and manifest['cwd'] == f'{BATCH}/source',
            'Executed diagnostic command differs from launch')
    require(launch['sbatch_argv'] == [
        'sbatch', '--parsable', f'--output={BATCH}/job-%j.log', f'{BATCH}/diagnostics.sbatch',
        BATCH, REPO, CHECKPOINT['path'],
    ], 'Unexpected Slurm submission command')
    require(originals['submission.txt'].decode().strip() == JOB, 'Unexpected Slurm submission ID')
    rows = [line.split('|') for line in originals['slurm-accounting.txt'].decode().splitlines()]
    jobs = [row for row in rows if row[0].split('.')[0] == JOB]
    require([row[0] for row in jobs] == [JOB, f'{JOB}.batch', f'{JOB}.extern'], 'Unexpected Slurm job roster')
    for row in jobs:
        require(row[1:4] == ['COMPLETED', '0:0', '00:25:39'] and row[6:8] == ['ins059', '12']
                and 'gres/gpu:l40s=1' in row[8].split(','), 'Expected a completed L40S Slurm job')
    require(originals['environment.txt'].decode().splitlines()[:3] == [
        f'Slurm job {JOB}', 'Allocated CPU threads 11', 'ins059',
    ], 'Unexpected job environment receipt')
    smi = originals['nvidia-smi.txt'].decode()
    require('NVIDIA L40S' in smi and 'Driver Version: 550.54.14' in smi, 'Unexpected GPU or driver receipt')
    require(originals[f'job-{JOB}.log'].decode().splitlines() == [
        'source.tar: OK', 'launch.json: OK', 'diagnostics.sbatch: OK', f"{CHECKPOINT['path']}: OK",
    ], 'Missing job-side input checks')


def suffix_flops(layer, rows):
    batch, length, width = CONFIG['batch_size'], CONFIG['sequence_len'], CONFIG['n_embd']
    tokens = batch * length
    head = 2 * tokens * width * CONFIG['vocab_size']
    projections = 24 * tokens * width**2
    needed = executed = head
    for block in range(layer, CONFIG['n_layer']):
        window = length if block % 4 == 3 else length // 2
        causal_pairs = sum(min(query, window) + 1 for query in range(length))
        needed += projections + 4 * batch * width * causal_pairs
        executed += projections + 4 * batch * width * length**2
    return dict(needed=needed * rows, dense_executed=executed * rows)


def expected_work(layer, nrep, method):
    draws = 8 if method == 'separate/2' else 16
    rows = 2 * draws if method in ('separate', 'separate/2') else draws
    order = 4 if method in ('hadamard', 'rademacher') else None
    directions = draws // order if order else draws
    shrinkage = {'hadamard': 1, 'rademacher': .75}.get(method, 1 - 1 / nrep)
    return dict(
        logical_suffix_rows=rows, batched_suffix_calls=rows // nrep, suffix_sequence_rows=rows * CONFIG['batch_size'],
        suffix_flops=suffix_flops(layer, rows), code_length=order,
        per_group={
            group: dict(
                applied_draw_rows=draws, independent_gaussian_directions=directions,
                independent_gaussian_site_fields=directions * len(GROUPS[group]),
                independent_code_sequences=directions if order else 0,
                random_code_sequences=directions if method == 'rademacher' else 0,
                centering_shrinkage=shrinkage,
                centering_shrinkage_basis='ideal_iid_sign_expectation' if method == 'rademacher' else 'exact',
            )
            for group in ('writers', 'hidden')
        },
    )


def close(actual, expected, label, *, rel_tol=1e-10, abs_tol=1e-12):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
            f'Unexpected {label}: {actual!r}, expected {expected!r}')


def metric_stats(values):
    return dict(n=len(values), mean=mean(values), sample_sd=stdev(values))


def verify_metric(record, values, label):
    expected = metric_stats(values)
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


def verify_frozen_state(state, label):
    checkpoint = STATES[label]
    require(state['checkpoint'] == checkpoint, f'Unexpected frozen checkpoint for {label}')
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
    ) and math.isfinite(reference['loss']) and reference['loss'] > 0, f'Unexpected reference precision or loss for {label}')
    capture = state['capture']
    require(capture['batched_forward_calls'] == 1 and capture['sequence_rows'] == CONFIG['batch_size']
            and capture['full_forward_flops'] == suffix_flops(0, 1), f'Unexpected capture work for {label}')
    require(all(math.isfinite(capture[key]) and capture[key] > 0 for key in ('loss', *CLOCKS.values())),
            f'Unexpected capture loss or timing for {label}')


def verify_aggregates(sample, field, groups, matrices):
    recorded = sample[field]
    require(recorded.keys() == groups.keys(), f'Unexpected {field} roster')
    for name, kinds in groups.items():
        values = [matrices[kind]['cosine'] for kind in kinds]
        row = recorded[name]
        require(row['defined_matrices'] == row['total_matrices'] == len(values), f'Unexpected {field} count at {name}')
        close(row['cosine'], mean(values), f'group cosine at {field}.{name}')


def verify_sample(sample, layer, method, names, ref_norms):
    seed = sample['seed']
    require(sample['method_position'] == (METHODS.index(method) - SEEDS.index(seed)) % len(METHODS),
            f'Unexpected method position at seed {seed}')
    require(all(type(sample[key]) in (int, float) and math.isfinite(sample[key]) and sample[key] > 0
                for key in CLOCKS.values()), f'Unexpected sample timing at seed {seed}')
    require(sample['per_matrix'].keys() == set(names.values()), f'Unexpected matrix roster at seed {seed}')
    matrices = {kind: sample['per_matrix'][name] for kind, name in names.items()}
    for kind, row in matrices.items():
        name = names[kind]
        require(row['layer'] == layer and row['layer_type'] == kind, f'Unexpected matrix coordinates at {name}')
        cosine, ref, estimate = (row[key] for key in ('cosine', 'ref_norm', 'est_norm'))
        require(-1 <= cosine <= 1 and 0 < ref < math.inf and 0 < estimate < math.inf,
                f'Unexpected matrix cosine or norm at {name}')
        close(ref, ref_norms.setdefault(name, ref), f'frozen reference norm at {name}')
        close(row['rel_norm'], estimate / ref, f'relative norm at {name}')
    verify_aggregates(sample, 'per_group', GROUPS, matrices)
    verify_aggregates(sample, 'per_layer_type', LAYER_TYPES, matrices)
    legacy = sample['legacy_concatenated_group_cosine']
    require(legacy.keys() == {'writers', 'hidden'}, 'Unexpected concatenated group roster')
    for group in legacy:
        rows = [matrices[kind] for kind in GROUPS[group]]
        dot = math.fsum(row['cosine'] * row['ref_norm'] * row['est_norm'] for row in rows)
        norm = math.hypot(*(row['ref_norm'] for row in rows)) * math.hypot(*(row['est_norm'] for row in rows))
        close(legacy[group], dot / norm, f'concatenated group cosine at {group}')


def verify_matrix_statistics(record, rows, coordinates, name):
    n = len(rows)
    require(record['seed_count'] == n and record['coordinates'] == coordinates, f'Unexpected matrix coordinates at {name}')
    bias, variance, error = (record[key] for key in ('empirical_bias_norm', 'sample_variance_per_coordinate',
                                                     'standard_error_norm'))
    require(all(math.isfinite(value) and value >= 0 for value in (bias, variance, error)),
            f'Unexpected bias, variance or standard error at {name}')
    # The variance trace links the mean squared sample norm to the squared norm of the mean.
    trace = variance * coordinates
    close(error, math.sqrt(trace / n), f'standard error identity at {name}')
    mean_estimate_norm_sq = mean(row['est_norm']**2 for row in rows) - trace * (n - 1) / n
    require(mean_estimate_norm_sq >= 0, f'Negative squared norm of mean estimate at {name}')
    ref = rows[0]['ref_norm']
    mean_dot = mean(row['cosine'] * row['est_norm'] * row['ref_norm'] for row in rows)
    bias_sq = math.fsum((mean_estimate_norm_sq, ref**2, -2 * mean_dot))
    close(bias**2, bias_sq, f'bias identity at {name}', rel_tol=1e-8, abs_tol=1e-14)


def verify_cell_summaries(cell, names):
    samples, summary, timing = (cell[key] for key in ('samples', 'summary', 'timing'))
    statistics = cell['matrix_statistics']
    require(statistics.keys() == set(names.values()), 'Unexpected matrix statistics roster')
    require(summary['per_group'].keys() == GROUPS.keys(), 'Unexpected group summary roster')
    for group in GROUPS:
        record = summary['per_group'][group]
        require(record['n'] == len(samples), f'Unexpected group summary n at {group}')
        close(record['cosine'], mean(sample['per_group'][group]['cosine'] for sample in samples),
              f'group summary cosine at {group}')
    for field, keys, metrics in (
        ('per_matrix', set(names.values()), {'cosine', 'ref_norm', 'est_norm', 'rel_norm'}),
        ('per_layer_type', LAYER_TYPES.keys(), {'cosine'}),
    ):
        require(summary[field].keys() == keys, f'Unexpected {field} summary roster')
        for name, records in summary[field].items():
            require(records.keys() == metrics, f'Unexpected summary metric roster at {name}')
            for metric, record in records.items():
                verify_metric(record, [sample[field][name][metric] for sample in samples], f'{name}.{metric}')
    for kind, name in names.items():
        verify_matrix_statistics(statistics[name], [sample['per_matrix'][name] for sample in samples],
                                 MATRICES[kind][1], name)
    require(timing['warmup_discarded'] == WARMUP, 'Unexpected discarded warm-ups')
    for clock, field in CLOCKS.items():
        expected = distribution([sample[field] for sample in samples])
        require(timing[clock].keys() == expected.keys(), f'Unexpected timing percentile roster for {clock}')
        for name, value in expected.items():
            close(timing[clock][name], value, f'timing percentile {clock}.{name}')


def audit_records(manifest, result):
    require(result['status'] == 'complete' and 'error' not in result, 'Expected a complete result')
    require(result['schema_version'] == manifest['schema_version'] == 1, 'Unexpected native schema')
    require(manifest['source']['commit'] == COMMIT and result['source_after'] == manifest['source'],
            'Unexpected source identity before or after diagnostics')
    require(manifest['mode'] == 'l40s' and manifest['config'] == CONFIG and manifest['data'] == DATA,
            'Unexpected model configuration or input data')
    require((manifest['seed'], manifest['seeds'], manifest['warmup'], manifest['reference_chunk'])
            == (42, SEEDS, WARMUP, 1), 'Unexpected frozen pilot design')
    runtime = manifest['runtime']
    require((runtime['device'], runtime['gpu'], runtime['torch'], runtime['cuda'], runtime['float32_matmul_precision'],
             manifest['estimate_precision'], manifest['estimate_float32_matmul_precision'])
            == ('cuda:0', 'NVIDIA L40S', '2.10.0+cu128', '12.8', 'high', 'bf16 autocast', 'high'),
            'Unexpected estimate hardware or precision')
    checkpoints = [state['path'] if state else None for state in STATES.values()]
    expected = list(product(checkpoints, NREPS, LAYERS, SIGMAS, (PASSES,), METHODS))
    for record in (manifest, result):
        require([tuple(cell[key] for key in CELL_FIELDS) for cell in record['cells']] == expected,
                'Unexpected cell roster')
    require(len(result['frozen_states']) == len(STATES), 'Unexpected frozen state roster')
    for label, record in zip(STATES, result['frozen_states']):
        verify_frozen_state(record, label)
    state_index = dict(zip(checkpoints, zip(STATES, result['frozen_states'])))
    ref_norms = {label: {} for label in STATES}
    cells = []
    for planned, cell in zip(manifest['cells'], result['cells']):
        checkpoint, nrep, layer, sigma, passes, method = (cell[key] for key in CELL_FIELDS)
        identity = f'{checkpoint}, nrep={nrep}, block={layer}, sigma={sigma}, {method}'
        label, state = state_index[checkpoint]
        try:
            require(cell['status'] == 'complete' and 'error' not in cell, 'Expected a complete cell')
            require(cell['reference'] == state['reference'] and cell['batch_sha256'] == state['batch_sha256']
                    and cell['model_state_sha256'] == state['model_state_sha256']
                    and cell['checkpoint_sha256'] == (CHECKPOINT['sha256'] if checkpoint else None),
                    'Unexpected cell input identity')
            work = expected_work(layer, nrep, method)
            require(cell['work'] == planned['work'] == work, 'Unexpected suffix work or direction counts')
            require([sample['seed'] for sample in cell['samples']] == SEEDS, 'Unexpected sample seeds')
            names = {kind: f'transformer.h.{layer}.{suffix}.weight' for kind, (suffix, _) in MATRICES.items()}
            for sample in cell['samples']:
                verify_sample(sample, layer, method, names, ref_norms[label])
            verify_cell_summaries(cell, names)
        except VerificationError as error:
            raise VerificationError(f'{identity}: {error}') from error
        cells.append(summarize_cell(cell, label, work))
    return cells


def summarize_cell(cell, state, work):
    samples = [{
        **{key: sample[key] for key in ('seed', 'method_position', *CLOCKS.values())},
        **{f'{group}_cosine': sample['per_group'][group]['cosine'] for group in GROUPS},
    } for sample in cell['samples']]
    fields = (*CLOCKS.values(), *(f'{group}_cosine' for group in GROUPS))
    return dict(
        {key: cell[key] for key in CELL_FIELDS if key != 'checkpoint'}, state=state,
        work=work, samples=samples,
        metrics={key: metric_stats([sample[key] for sample in samples]) for key in fields},
        timing={clock: distribution([sample[key] for sample in samples]) for clock, key in CLOCKS.items()},
    )


def paired_contrasts(cells):
    conditions = {}
    keys = ('state', 'nrep', 'layer', 'sigma', 'passes')
    for cell in cells:
        conditions.setdefault(tuple(cell[key] for key in keys), []).append(cell)
    contrasts = []
    for condition, methods in conditions.items():
        for baseline, method in combinations(methods, 2):
            pairs = list(zip(baseline['samples'], method['samples'], strict=True))
            contrasts.append(dict(
                zip(keys, condition), baseline=baseline['method'], method=method['method'],
                deltas={key: metric_stats([second[key] - first[key] for first, second in pairs])
                        for key in method['metrics']},
            ))
    return contrasts


def verify_archive(root):
    originals = read_originals(root)
    manifest = json.loads(originals['diagnostics/manifest.json'])
    result = json.loads(originals['diagnostics/result.json'])
    verify_receipts(originals, manifest)
    cells = audit_records(manifest, result)
    return dict(
        schema_version=1, status='pass', job_id=JOB, source_commit=COMMIT,
        audit=dict(
            source_files=len(manifest['source']['files']), native_receipts=len(originals) - len(LOCAL_RECEIPTS),
            cells=len(cells), retained_estimates=sum(len(cell['samples']) for cell in cells),
            discarded_warmups=len(cells) * WARMUP,
        ),
        data=manifest['data'], runtime=manifest['runtime'],
        states=dict(zip(STATES, result['frozen_states'])),
        seeds=SEEDS, cells=cells, contrasts=paired_contrasts(cells),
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
