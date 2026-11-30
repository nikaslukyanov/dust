"""Independently recompute the archived f145cd2 three-seed A/B experiment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import tarfile

COMMIT = 'f145cd2c1ff6a127932bb56a5b3b230b73902581'
INVENTORY_SHA256 = '1094a11fbe16953bcb637e4c5168e46f1711b6828ec91fe73eaff370a83e859d'
ARCHIVE_SHA256 = 'f5f0ce3003a1b35433f2acc40fba647e3b7534891174845aa32c0ac6ef0e6747'
CHECKPOINT_AUDIT_SHA256 = '6bc877aabb29b62996bd5a9a8b51a42dc75ae5e4b551f3a25d8f43d0638ab5f9'
SEEDS = (42, 43, 44)
CASES = {
    'fixed': None,
    'adaptive-variance': 'fixed',
    'adaptive-agreement': 'fixed',
    'fixed-variance': None,
    'measure-variance': 'fixed-variance',
    'fixed-agreement': None,
    'measure-agreement': 'fixed-agreement',
}
JOBS = {
    'cpu': (14163884, 14165622, 14166896),
    'failed': (14163885, 14163886, 14163887),
    'replacement': (14165624, 14165626, 14165628),
}
STEPS, WARMUP = 61, 3
PER_LAYER = ('writers', 'hidden', 'hubs')
ALLOCATION = (*PER_LAYER, 'embedding', 'head', 'local', 'nrep')
COSTS = ('draws', 'flops', 'flops_executed', 'forward_equivalents')
CASE_FILES = ('config.json', 'metrics.jsonl', 'result.json')
WEIGHT_FILES = ('best.pt', 'state.pt')
RAW_FILES = {
    'audit.py', 'audit.sbatch', 'campaign-records-identity.json', 'campaign-records.tar.gz',
    'checkpoints.json', 'inputs.sha256', 'job-14166896.log', 'launch.json', 'manifest.json',
    'slurm-accounting.txt', 'submission.txt', 'submit-lines.txt', 'summary.json',
    *(f'recovery/{name}' for name in ('copy-verification.json', 'incident.json', 'job-14165622.log',
                                     'preflight-inputs.sha256', 'preflight-result.json',
                                     'preflight.py', 'preflight.sbatch', 'submission.json')),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def verify_inventory(directory, path, expected, *, expected_sha256=None):
    contents = path.read_bytes()
    if expected_sha256 is not None:
        require(sha256(contents) == expected_sha256, f'{path.name}: inventory checksum differs from the saved campaign')
    entries = {}
    for row in contents.decode().splitlines():
        checksum, name = row.split('  ', 1)
        require(digest(checksum) and name not in entries, f'invalid checksum inventory entry {name}')
        entries[name] = checksum
    require(entries.keys() == expected, f'{path.name}: incomplete or unexpected checksum inventory')
    for name, checksum in entries.items():
        require(sha256((directory / name).read_bytes()) == checksum, f'checksum differs for {name}')


def archive_paths():
    paths = {'environment.ready', 'environment.txt', 'launch.json', 'manifest.json',
             'summary.json', 'setup-14163884.log'}
    for seed, failed, replacement in zip(SEEDS, JOBS['failed'], JOBS['replacement']):
        paths.add(f'seed-{seed}/runtime.json')
        for job in (failed, replacement):
            paths.update({f'seed-{seed}/job-{job}.log', f'seed-{seed}/nvidia-smi-{job}.txt'})
        paths.update(f'seed-{seed}/{case}/{name}' for case in CASES for name in (*CASE_FILES, 'complete.json'))
    return paths


def read_archive(path, expected):
    members = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = member.name
            require(member.isfile() and name in expected and name not in members,
                    f'unexpected, non-regular, or duplicate archive member {name}')
            members[name] = archive.extractfile(member).read()
    require(members.keys() == expected, f'missing archive members {sorted(expected - members.keys())}')
    return members


def read_inputs(directory):
    verify_inventory(directory, directory / 'SHA256SUMS', RAW_FILES, expected_sha256=INVENTORY_SHA256)
    verify_inventory(directory, directory / 'inputs.sha256', {'audit.py', 'audit.sbatch'})
    verify_inventory(directory / 'recovery', directory / 'recovery/preflight-inputs.sha256',
                     {'preflight.py', 'preflight.sbatch'})
    identity = json.loads((directory / 'campaign-records-identity.json').read_bytes())
    archive = directory / 'campaign-records.tar.gz'
    expected = archive_paths()
    require(identity['sha256'] == ARCHIVE_SHA256 == sha256(archive.read_bytes())
            and identity['files'] == len(expected) == 105 and identity['bytes'] == archive.stat().st_size == 877796,
            'archive identity differs from the saved campaign')
    members = read_archive(archive, expected)
    for name in ('launch.json', 'manifest.json', 'summary.json'):
        require(members[name] == (directory / name).read_bytes(), f'archived {name} differs from standalone copy')
    return members


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), f'invalid measurement {value!r}')
    return value


def same_number(actual, expected):
    if type(expected) is int:
        return number(actual) == expected
    return math.isclose(number(actual), expected, rel_tol=1e-12, abs_tol=1e-10)


def compare_summary(actual, expected, path='summary'):
    if type(expected) is dict and type(actual) is dict and actual.keys() == expected.keys():
        for key, value in expected.items():
            compare_summary(actual[key], value, f'{path}.{key}')
    elif type(expected) is list and type(actual) is list and len(actual) == len(expected):
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            compare_summary(actual_item, expected_item, f'{path}[{index}]')
    elif type(expected) in (int, float) and type(actual) in (int, float):
        require(same_number(actual, expected), f'{path}: {actual} != {expected}')
    else:
        require(type(actual) is type(expected) and actual == expected, f'{path} differs')


def selected_checkpoint(records, result):
    best = min((row for row in records if 'val_loss' in row), key=lambda row: number(row['val_loss']))
    selected = {'best_step': best['step'], 'best_val': best['val_loss'],
                'test_at_best_val': number(result['test_at_best_val'])}
    require(all(result[key] == value for key, value in selected.items()),
            'result differs from the first minimum validation checkpoint')
    return selected


def percentile(values, fraction):
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def distribution(columns):
    return {key: dict(n=len(values), mean=statistics.mean(values), sample_std=statistics.stdev(values),
                      minimum=min(values), maximum=max(values))
            for key, values in ((name, [row[name] for row in columns]) for name in columns[0])}


def compare_seeds(seeds, case, control):
    pairs = []
    for seed in seeds:
        a = seed['cases'][case]['metrics']
        b = seed['cases'][control]['metrics']
        delta = {key: a[key] - b[key] for key in b if key != 'best_step'}
        reduction = {key: 100 * (1 - a[key] / b[key]) for key in b
                     if key.endswith('_ms') or key in ('training_seconds', 'analytic_needed_flops',
                                                      'analytic_executed_flops')}
        pairs.append(dict(seed=seed['seed'], delta=delta, reduction_percent=reduction))
    return dict(case=case, control=control, seeds=pairs,
                delta=distribution([pair['delta'] for pair in pairs]),
                reduction_percent=distribution([pair['reduction_percent'] for pair in pairs]))


def update_cost(recipe):
    """Analytic matmul charges for the frozen 8x2048, 8-layer, 512-wide campaign."""
    batch, length, width = 8, 2048, 512
    tokens = batch * length
    local_by_block = [
        sum(count + 1 for name, count in recipe['local'].items() if name not in ('gate', 've') or layer % 2)
        for layer in range(8)
    ]
    direct_by_block = [sum(counts) for counts in zip(*(recipe[name] for name in PER_LAYER))]
    population = sum(direct_by_block) + recipe['embedding']
    head = 2 * tokens * width * 4096
    projection_and_mlp = 2 * tokens * width**2 * (4 + 8)
    short_pairs = sum(min(index + 1, 1025) for index in range(length))
    long_pairs = length * (length + 1) // 2
    window_pattern_pairs = [short_pairs, short_pairs, short_pairs, long_pairs] * 2
    clean_capture_count, scalar_forward_count = 1, 16
    head_slab_cost = head // 16
    totals = []
    for pairs in (window_pattern_pairs, [length**2] * 8):
        attention = [4 * batch * width * count for count in pairs]
        blocks = [projection_and_mlp + cost for cost in attention]
        clean = sum(blocks) + head
        totals.append((clean_capture_count + scalar_forward_count + recipe['embedding']) * clean
                      + recipe['head'] * head_slab_cost
                      + sum(count * (sum(blocks[index:]) + head) for index, count in enumerate(direct_by_block))
                      + sum(count * cost for count, cost in zip(local_by_block, attention)))
        if len(totals) == 1:
            forward_equivalents = totals[0] / clean
    draws = population + recipe['head'] + 8 + sum(local_by_block) - 32
    return dict(draws=draws, flops=totals[0], flops_executed=totals[1],
                forward_equivalents=forward_equivalents, population=population)


def check_recipe(recipe, reference, options, where):
    units = {'writers', 'hidden', 'embedding'}
    if options['policy'] == 'agreement':
        units.add('hubs')
    for key in reference.keys() - units:
        require(recipe[key] == reference[key], f'{where}: changed fixed recipe field {key}')
    for key in PER_LAYER:
        require(len(recipe[key]) == 8, f'{where}: invalid number of {key} layers')
    for key in units:
        counts = recipe[key] if key in PER_LAYER else [recipe[key]]
        require(all(type(count) is int and count >= options['minimum'] and count % recipe['nrep'] == 0
                    for count in counts), f'{where}: invalid count for {key}')
    budget = sum(sum(recipe[key]) for key in PER_LAYER) + recipe['embedding']
    require(budget == 256, f'{where}: changed draw budget')


def check_updates(records, case, where):
    require([row['step'] for row in records] == list(range(STEPS + 1)), f'{where}: incomplete update history')
    recipe = case['initial_recipe']
    options = case['allocation']
    changes, costs = [], []
    samples = {'host': [], 'gpu': []}
    cumulative = dict.fromkeys(COSTS, 0)
    for row in records:
        step = row['step']
        label = f'{where} step {step}'
        require(('val_loss' in row) == (step in (1, STEPS) or step % 2 == 0),
                f'{label}: mismatched validation schedule')
        if step:
            if 'allocation' in row:
                change = row['allocation']
                require(change.keys() == set(ALLOCATION), f'{label}: incomplete allocation')
                new = dict(recipe, **change)
                if step == 1:
                    require(new == recipe, f'{label}: wrong initial recipe')
                else:
                    require(options and options['interval'] and (step - 1) % options['interval'] == 0
                            and new != recipe, f'{label}: unexpected allocation change')
                    check_recipe(new, recipe, options, label)
                changes.append(dict(step=step, **change))
                recipe = new
                cost = update_cost(recipe)
            require(changes, f'{label}: missing initial allocation')
            require(row['population'] == row['direct_forwards'] == cost['population'], f'{label}: population differs')
            number(row['train_loss'])
            for timer in samples:
                sample = number(row[f'step_{timer}_ms'])
                require(sample > 0, f'{label}: nonpositive {timer} time')
                samples[timer].append(sample)
            for key, total in cumulative.items():
                require(same_number(row[key] - records[step - 1][key], cost[key]),
                        f'{label}: {key} delta disagrees with the active recipe')
                cumulative[key] = total + cost[key]
            costs.append(tuple(row[key] for key in COSTS))
        for key, total in cumulative.items():
            require(same_number(row[key], total), f'{label}: inconsistent cumulative {key}')
        seconds = math.fsum(samples['host']) / 1000
        require(same_number(row['train_seconds'], seconds) and same_number(row['gpu_hours'], seconds / 3600),
                f'{label}: inconsistent cumulative training time')
    return recipe, changes, costs, samples, dict(cumulative, train_seconds=seconds)


def verify_case(members, folder, metadata, checkpoint):
    receipt = json.loads(members[f'{folder}/complete.json'])
    require(receipt.keys() == set((*CASE_FILES, *WEIGHT_FILES)), f'{folder}: incomplete completion receipt')
    for name in CASE_FILES:
        require(sha256(members[f'{folder}/{name}']) == receipt[name], f'{folder}: {name} differs from receipt')
    require(json.loads(members[f'{folder}/config.json']) == metadata, f'{folder}: mismatched config')
    for name, key in zip(WEIGHT_FILES, ('best_sha256', 'state_sha256')):
        require(digest(receipt[name]) and receipt[name] == checkpoint[key],
                f'{folder}: remote {name} receipt differs')
    rng = [checkpoint['ordered_data_sha256'], checkpoint['generator_sha256'], checkpoint['torch_rng_sha256'],
           *checkpoint['cuda_rng_sha256']]
    require(len(checkpoint['cuda_rng_sha256']) == 1 and all(map(digest, rng)), f'{folder}: invalid RNG/data receipt')

    records = [json.loads(line) for line in members[f'{folder}/metrics.jsonl'].splitlines()]
    result = json.loads(members[f'{folder}/result.json'])
    recipe, changes, costs, samples, totals = check_updates(records, metadata['case'], folder)
    require(result['history'] == [{'step': 0, 'val_loss': records[0]['val_loss']}, *records[1:]],
            f'{folder}: embedded result history differs')
    metrics = selected_checkpoint(records, result)
    require(all(checkpoint[key] == value for key, value in metrics.items()) and checkpoint['step'] == STEPS
            and checkpoint['next_recipe'] == recipe, f'{folder}: CPU checkpoint audit differs')
    timing = result['timing']
    for key, total in totals.items():
        require(same_number(timing['totals'][key], total), f'{folder}: inconsistent final {key}')
    seconds = totals['train_seconds']
    elapsed = number(timing['elapsed_seconds'])
    allocation_seconds = number(timing['totals']['allocation_seconds'])
    has_allocator = metadata['case']['allocation'] is not None
    require(elapsed >= seconds and 0 <= allocation_seconds <= seconds and (allocation_seconds > 0) == has_allocator,
            f'{folder}: invalid elapsed/allocation seconds')
    metrics.update(training_seconds=seconds, draws=totals['draws'], population=records[-1]['population'],
                   analytic_needed_flops=totals['flops'], analytic_executed_flops=totals['flops_executed'],
                   allocation_seconds=allocation_seconds, elapsed_seconds=elapsed)
    require(timing['steps_kept'] == STEPS - WARMUP and timing['warmup_discarded'] == WARMUP
            and same_number(timing['wall_seconds'], seconds) and same_number(timing['gpu_hours'], seconds / 3600),
            f'{folder}: inconsistent timing summary')
    for timer, values in samples.items():
        for suffix, fraction in (('median', 0.5), ('p10', 0.1), ('p90', 0.9)):
            name = f'{timer}_{suffix}_ms'
            metrics[name] = percentile(values[WARMUP:], fraction)
            require(same_number(timing[name], metrics[name]), f'{folder}: inconsistent {name}')
    return dict(metrics=metrics, allocation_history=changes), costs


def verify_provenance(directory, members, manifest):
    launch = json.loads(members['launch.json'])
    source, data = manifest['source'], manifest['data']
    require(launch == {'commit': COMMIT, 'seeds': list(SEEDS)} and source['commit'] == COMMIT
            and manifest['seeds'] == list(SEEDS), 'wrong training commit or seeds')
    settings = manifest['settings']
    expected_settings = dict(steps=STEPS, warmup_steps=WARMUP, batch_size=8, world=1,
                             evaluation_interval=2, execution='cached-suffix', mode='l40s',
                             training_tokens=999424, train_sequences=488, validation_sequences=544,
                             test_sequences=544,
                             model=dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8,
                                        n_kv_head=8, n_embd=512, window_pattern='SSSL'))
    require(all(settings[key] == value for key, value in expected_settings.items()), 'wrong training settings')

    copied = json.loads((directory / 'recovery/copy-verification.json').read_bytes())
    copied_hashes = {entry['path']: entry['sha256'] for entry in copied['files']}
    require(copied['status'] == 'all files identical' and len(copied_hashes) == len(copied['files'])
            == copied['file_count'] == 409 and sum(entry['bytes'] for entry in copied['files']) == copied['bytes'],
            'incomplete relocation receipt')
    require(len(source['files']) == 18 and all(copied_hashes.get(f'source/{name}') == checksum
            for name, checksum in source['files'].items()), 'source hashes differ from relocation receipt')
    require(copied_hashes['source/tokenizer/tokenizer.json'] == data['tokenizer_sha256'], 'tokenizer hash differs')

    checkpoint_audit = (directory / 'checkpoints.json').read_bytes()
    require(sha256(checkpoint_audit) == CHECKPOINT_AUDIT_SHA256, 'CPU checkpoint audit checksum differs')
    receipt = json.loads(checkpoint_audit)
    require(receipt['status'] == 'pass' and receipt['source'] == source and receipt['data'] == data
            and receipt['summary_sha256'] == sha256(members['summary.json']), 'CPU checkpoint audit identity differs')
    checkpoints = {(row['seed'], row['case']): row for row in receipt['cases']}
    require(len(receipt['cases']) == len(checkpoints) == 21
            and checkpoints.keys() == {(seed, name) for seed in SEEDS for name in CASES},
            'incomplete or duplicate CPU checkpoint receipts')
    require((directory / 'submission.txt').read_text().strip() == str(JOBS['cpu'][-1])
            and 'All 21 full checkpoints verified' in (directory / 'job-14166896.log').read_text(),
            'missing cluster checkpoint audit completion')
    for seed in SEEDS:
        ordered_data = {checkpoints[seed, name]['ordered_data_sha256'] for name in CASES}
        require(len(ordered_data) == 1, f'seed {seed}: ordered FineWeb data hash differs across cases')
    return checkpoints


def resource_accounting(directory, training_seconds):
    jobs = {}
    for line in (directory / 'slurm-accounting.txt').read_text().splitlines():
        job, name, status, exit_code, start, end, seconds, resources, node, partition, qos = line.split('|')
        if not job.isdecimal():
            continue
        job = int(job)
        require(job not in jobs, f'duplicate top-level Slurm job {job}')
        tres = dict(field.split('=') for field in resources.split(','))
        gpus = int(tres.get('gres/gpu', 0))
        require(gpus == int(tres.get('gres/gpu:l40s', 0)), f'non-L40S GPU allocation for job {job}')
        jobs[job] = dict(job=job, name=name, status=status, exit_code=exit_code, start=start, end=end,
                         elapsed_seconds=int(seconds), l40s_gpus=gpus, node=node, partition=partition, qos=qos)

    require(jobs.keys() == {job for group in JOBS.values() for job in group}, 'wrong set of Slurm jobs')
    totals = {}
    for group, ids in JOBS.items():
        allocated_seconds = 0
        for job in ids:
            row = jobs[job]
            expected = ('FAILED', '2:0') if group == 'failed' else ('COMPLETED', '0:0')
            require((row['status'], row['exit_code']) == expected and row['l40s_gpus'] == (group != 'cpu')
                    and row['elapsed_seconds'] > 0, f'unexpected Slurm state or resources for job {job}')
            allocated_seconds += row['elapsed_seconds'] * row['l40s_gpus']
        totals[group] = allocated_seconds
    return dict(jobs=list(jobs.values()), failed_gpu_hours=totals['failed'] / 3600,
                replacement_gpu_hours=totals['replacement'] / 3600,
                allocated_gpu_hours=sum(totals.values()) / 3600, restored_training_gpu_hours=training_seconds / 3600)


def verify_recovery(directory, members, runs):
    recovery = json.loads((directory / 'recovery/preflight-result.json').read_bytes())
    skipped, resumed = [], []
    for run, replacement in zip(runs, JOBS['replacement']):
        seed, path, order = run['seed'], run['path'], run['order']
        log = members[f'{path}/job-{replacement}.log'].decode()
        skips = re.findall(r'^Skipping verified /\S+/seed-\d+/([\w-]+)$', log, re.MULTILINE)
        resumes = re.findall(r'^Resuming /\S+/seed-\d+/([\w-]+) at step (\d+) of 61,', log, re.MULTILINE)
        require(skips == order[:3] and resumes == [(order[3], '10')], f'{path}: unexpected recovery log')
        skipped.extend([seed, name] for name in skips)
        resumed.append((seed, order[3], 10))
    require(skipped == recovery['completed']
            and resumed == [(row['seed'], row['case'], row['saved_step']) for row in recovery['interrupted']]
            and all(row['metric_tail'] == 20 for row in recovery['interrupted']), 'recovery preflight differs from logs')
    return recovery


def verify_campaign(directory):
    members = read_inputs(directory)
    manifest = json.loads(members['manifest.json'])
    checkpoints = verify_provenance(directory, members, manifest)
    campaign_hash = sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode())
    cases = {case['name']: case for case in manifest['cases']}
    names = list(CASES)
    require(len(manifest['cases']) == len(CASES) and list(cases) == names and
            {name: case['control'] for name, case in cases.items()} == CASES, 'wrong case matrix or controls')
    stock = cases['fixed']['requested_recipe']
    require(cases['fixed']['initial_recipe'] == stock and cases['fixed']['allocation'] is None,
            'stock fixed recipe differs')
    for policy in ('variance', 'agreement'):
        adaptive, fixed, measure = (cases[f'{kind}-{policy}'] for kind in ('adaptive', 'fixed', 'measure'))
        initial, options = adaptive['initial_recipe'], adaptive['allocation']
        require(initial == fixed['initial_recipe'] == fixed['requested_recipe'] == measure['initial_recipe']
                and fixed['allocation'] is None and adaptive['requested_recipe'] == measure['requested_recipe'] == stock
                and options['policy'] == policy and options['interval'] == 4
                and measure['allocation'] == dict(options, interval=0), f'{policy}: unmatched starting recipes')
        check_recipe(initial, stock, options, policy)

    seeds = []
    require(len(manifest['runs']) == len(SEEDS), 'wrong number of runs')
    runtime = json.loads(members[f'seed-{SEEDS[0]}/runtime.json'])
    require((runtime['device'], runtime['gpu'], runtime['torch'], runtime['cuda']) ==
            ('cuda:0', 'NVIDIA L40S', '2.10.0+cu128', '12.8'), 'wrong GPU runtime')
    for offset, (seed, run) in enumerate(zip(SEEDS, manifest['runs'])):
        path = f'seed-{seed}'
        order = names[offset:] + names[:offset]
        paths = {name: f'{path}/{name}' for name in names}
        require(run == dict(seed=seed, path=path, order=order, paths=paths), f'{path}: wrong run manifest')
        require(json.loads(members[f'{path}/runtime.json']) == runtime, f'{path}: inconsistent GPU runtime')
        reports, costs = {}, {}
        for name in order:
            metadata = dict(campaign_sha256=campaign_hash, case=cases[name], settings=manifest['settings'],
                            seed=seed, runtime=runtime)
            reports[name], costs[name] = verify_case(members, paths[name], metadata, checkpoints[seed, name])
        for policy in ('variance', 'agreement'):
            fixed, measure = f'fixed-{policy}', f'measure-{policy}'
            require(costs[fixed] == costs[measure] and reports[fixed]['allocation_history']
                    == reports[measure]['allocation_history'], f'{path}: measurement-control cost history differs')
        seeds.append(dict(seed=seed, runtime=runtime, order=order, cases=reports))

    computed = dict(mode='l40s', warmup_steps=WARMUP, source=manifest['source'], data=manifest['data'],
                    runtime=runtime, seeds=seeds,
                    cases={name: distribution([seed['cases'][name]['metrics'] for seed in seeds]) for name in names},
                    comparisons=[compare_seeds(seeds, name, control) for name, control in CASES.items() if control])
    compare_summary(computed, json.loads(members['summary.json']))

    training_seconds = math.fsum(case['metrics']['training_seconds'] for seed in seeds for case in seed['cases'].values())
    return dict(status='pass', archive_sha256=ARCHIVE_SHA256, archive_members=len(members), completed_cases=21,
                updates=len(checkpoints) * STEPS, validation_evaluations=len(checkpoints) * 33,
                checkpoint_audit_sha256=CHECKPOINT_AUDIT_SHA256, verified_cluster_checkpoint_receipts=len(checkpoints),
                resources=resource_accounting(directory, training_seconds),
                recovery=verify_recovery(directory, members, manifest['runs']), summary=computed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        report = verify_campaign(args.directory)
    except (OSError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f'Verification failed: {error}\n')
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
