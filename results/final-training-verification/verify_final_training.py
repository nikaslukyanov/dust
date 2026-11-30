"""Verify the three final training campaigns from their archived scalar evidence."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load_helper(name, path):
    spec = spec_from_file_location(name, HERE.parent / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ab = load_helper('final_training_ab_records', 'ab-three-seed/verify_records.py')
pilot = load_helper('final_training_b_pilot', 'b-pilot/verify_archive.py')
compare = ab.compare_summary
require = ab.require
sha256 = ab.sha256


@dataclass(frozen=True)
class Campaign:
    commit: str
    seeds: tuple[int, ...]
    cases: tuple[str, ...]
    steps: int
    jobs: tuple[int, ...]
    overlaps: tuple[tuple[int, int], ...]
    manifest_sha256: str
    full_tar_sha256: str
    scoped_tar_sha256: str


CAMPAIGNS = {
    'b-selected': Campaign(
        'ff8f98836a046bc36ac4f62dd6cc5a6b8fb21bcf', (42, 43, 44),
        ('b128-tilted-lr0.25-m0.90', 'variance-update-i4-lr0.25-m0.90'), 61,
        (14177358, 14177359, 14177360, 14177361, 14177364),
        ((14177359, 14177318), (14177360, 14177318), (14177361, 14177460)),
        'a248ba22441f340b00626e7844903d3028162c617aaf92e24ad9db251dbca644',
        '69b78debed9d63366d3eb727676cd450c8bc3509c4ed0e5ce9606df7bc35526f',
        '9580c035438d0bd954f4a03467e0c6dd117c09bc5ce7c177daf6df21531351ed',
    ),
    'd-training': Campaign(
        '1ac39b7e5390fb95c14bc2e0f1e85a7f218903ad', (95, 96, 97),
        ('a-fixed', 'b-agreement', 'c-hadamard', 'd-hadamard-agreement'), 16,
        (14177459, 14177460, 14177461, 14177462, 14177467),
        ((14177460, 14177361), (14177461, 14177462)),
        '46a751e99e639e6b22193e8321b0e483815d932370f4f3923905fa6c2a86ac5d',
        '4c8b58ab50e35e28293eab96d187d83bd50ee95185d21ae44ee26ca3cc8d02aa',
        '885fa3ac43ec72f18ef9b0bcd91bf8ad3f143602d4eed0eb65e38b2b4ae29f7c',
    ),
    'controls-10m': Campaign(
        '43ad4c7898ee80d5a01c8423db213b027368029b', (42, 43, 44), ('fixed', 'backprop'), 610,
        (14177062, 14177063, 14177064, 14177065, 14177336),
        ((14177063, 14176925), (14177063, 14177020), (14177063, 14177064)),
        '992f63ecb41e160aa15e0855f9ac238af533533a415deaf372e34f8e1dd1650d',
        'db2067bc0768dccf0afb8d1ce9a90aa5296db1bbc0dfaff43ece031358facc35',
        'e63517a8110e39e92b1c8f6fa3cee980babe4e9434308e7ad9fd9c3a78080e43',
    ),
}
RUNTIME_SHA256 = 'b07953fc7d68e022c9b376ae1732f3ec95248abaec034c72d9acf8df61a9c6e7'
CASE_FILES = ('config.json', 'metrics.jsonl', 'result.json')
WORK = ('draws', 'flops', 'flops_executed', 'forward_equivalents')
AUDIT_CODE = ('results/final-controls-verification/audit.py', 'results/tuning-verification/audit.py')
LIMITATIONS = (
    'The local verifier checks sealed scalar records. Insomnia ran the saved-tensor checks.',
    'Test losses and final allocator durations are recorded values. The archive contains no tensors or per-step '
    'allocator durations.',
    'FLOPs are analytic estimates. Descriptive comparisons pair three seeds on the recorded L40S allocations.',
    'Same-user jobs overlapped on training nodes. The accounting does not establish exclusive host access.',
)


def expected_runs(campaign):
    cases = list(campaign.cases)
    entries = []
    for offset, seed in enumerate(campaign.seeds):
        path = f'seed-{seed}'
        rotation = offset % len(cases)
        entries.append(dict(seed=seed, path=path, order=cases[rotation:] + cases[:rotation],
                            paths={name: f'{path}/{name}' for name in cases}))
    return entries


def check_roster(campaign, runs):
    require(runs == expected_runs(campaign), 'seed/case roster differs from the frozen campaign')


def check_inventory(directory, expected, checksum):
    require(directory.is_dir() and not directory.is_symlink(), 'expected a regular campaign directory')
    paths = list(directory.rglob('*'))
    actual = {path.relative_to(directory).as_posix() for path in paths if not path.is_dir()}
    require(all(not path.is_symlink() and (path.is_file() or path.is_dir()) for path in paths)
            and actual == expected | {'SHA256SUMS'},
            f'{directory.name}: file roster differs from the frozen archive')
    ab.verify_inventory(directory, directory / 'SHA256SUMS', expected, expected_sha256=checksum)


def read_json(raw):
    def finite(value):
        return pilot.number(float(value), 'JSON number', minimum=-float('inf'))

    return json.loads(raw, parse_float=finite, parse_constant=finite)


def backprop_cost(settings):
    """Charge one forward and two forward equivalents for backward."""
    model = settings['model']
    width, length, layers = (model[key] for key in ('n_embd', 'sequence_len', 'n_layer'))
    kv_width = width // model['n_head'] * model['n_kv_head']
    batch = settings['batch_size']
    vocab = 64 * ((model['vocab_size'] + 63) // 64)
    linear = 2 * batch * length * (layers * (10 * width**2 + 2 * width * kv_width) + width * vocab)
    pattern = model['window_pattern']
    windows = [length if pattern[layer % len(pattern)] == 'L' else length // 2 for layer in range(layers)]
    windows[-1] = length
    needed = sum(sum(min(query, window) + 1 for query in range(length)) for window in windows)
    dense = layers * length**2
    return dict(draws=0, population=0, forward_equivalents=3.0,
                flops=3 * (linear + 4 * batch * width * needed),
                flops_executed=3 * (linear + 4 * batch * width * dense))


def dust_cost(recipe, settings, coded):
    if not coded:
        return pilot.update_work(recipe, settings)
    hidden = recipe['hidden']
    require(recipe['writers'] == hidden and all(count % 4 == 0 for count in hidden),
            'coded writer and hidden allocation violates its shared counts or code order')
    # The two coded streams keep separate draws and share their writer suffix forwards.
    shared = pilot.update_work(dict(recipe, hidden=[0] * len(hidden)), settings)
    return dict(shared, draws=shared['draws'] + sum(hidden), population=shared['population'] + sum(hidden))


def allocation_decision(row, recipe, options, coded):
    measure = 'allocation_noise' in row
    require(measure == ('allocation_agreement' in row), 'incomplete allocation decision')
    if not measure:
        return False
    require(options and row['step'] % options['interval'] == 0, 'unexpected allocation decision')
    units = set(pilot.units(recipe, options))
    if coded:
        units = {unit for unit in units if not unit.startswith(('writers.', 'hidden.'))}
        units.update(f'coded.{layer}' for layer in range(len(recipe['writers'])))
    for name, maximum in (('allocation_noise', float('inf')), ('allocation_agreement', 1)):
        require(row[name].keys() == units, 'allocation decision units differ')
        for value in row[name].values():
            pilot.number(value, name, maximum=maximum)
    return True


def summarize_run(records, result, case, settings, *, validation_checkpoints=False, peak_memory=False):
    steps, warmup, interval = (settings[key] for key in ('steps', 'warmup_steps', 'evaluation_interval'))
    require([row['step'] for row in records] == list(range(steps + 1))
            and all(type(row['step']) is int for row in records), 'missing or duplicate training updates')
    validations = [row for row in records if 'val_loss' in row]
    expected_steps = sorted({0, 1, steps, *range(interval, steps, interval)})
    require([row['step'] for row in validations] == expected_steps, 'validation checkpoint schedule differs')
    for row in validations:
        pilot.number(row['val_loss'], 'validation loss')
    require(result['history'] == [dict(step=0, val_loss=records[0]['val_loss']), *records[1:]],
            'result history differs from metrics')
    selection = ab.selected_checkpoint(records, result)
    pilot.number(selection['test_at_best_val'], 'test at best validation')

    totals = dict.fromkeys((*WORK, 'train_seconds'), 0)
    compare({key: records[0][key] for key in (*totals, 'gpu_hours')}, dict(totals, gpu_hours=0), 'initial work')
    options = case['allocation']
    dust = case['method'] == 'dust'
    coded = case.get('multiplex') is not None
    recipe = case['initial_recipe'] if dust else None
    cost = dust_cost(recipe, settings, coded) if dust else backprop_cost(settings)
    changes, clocks = [], dict(host=[], gpu=[])
    elapsed = peak = 0
    decision = False
    for row in records[1:]:
        step = row['step']
        require(('allocation' in row) == (dust and (step == 1 or decision)),
                f'step {step}: allocation differs from preceding decision')
        if 'allocation' in row:
            allocation = row['allocation']
            require(allocation.keys() == set(pilot.ALLOCATION), 'allocation field roster differs')
            new = dict(recipe, **allocation)
            require((new == recipe) == (step == 1), f'step {step}: unexpected allocation recipe')
            if step > 1:
                pilot.check_recipe(recipe, new, options)
                if coded:
                    require(min(new['writers']) >= 2 * options['minimum'], 'coded allocation below group minimum')
            recipe = new
            changes.append(dict(step=step, **allocation))
            cost = dust_cost(recipe, settings, coded)
            require((cost['draws'], cost['population']) == (case['total_draws'], case['direct_k']),
                    'allocation changes draw budget')

        pilot.number(row['train_loss'], 'training loss')
        for clock, values in clocks.items():
            sample = pilot.number(row[f'step_{clock}_ms'], f'{clock} step time')
            require(sample > 0, 'nonpositive step time')
            values.append(sample)
        totals['train_seconds'] += clocks['host'][-1] / 1000
        for work in WORK:
            totals[work] += cost[work]
        for key, total in dict(totals, gpu_hours=totals['train_seconds'] / 3600,
                               population=cost['population']).items():
            compare(row[key], total, f'step {step}.{key}')
        if dust:
            compare(row['direct_forwards'], cost['direct_forwards'], f'step {step}.direct_forwards')
        previous = elapsed
        elapsed = pilot.number(row['elapsed_seconds'], 'elapsed_seconds', minimum=previous)
        require(elapsed >= totals['train_seconds'] or isclose(elapsed, totals['train_seconds'], abs_tol=1e-7),
                'elapsed time is shorter than training time')
        peak = pilot.number(row['peak_memory_gib'], 'peak_memory_gib', minimum=peak)
        decision = allocation_decision(row, recipe, options, coded)

    quantiles = {f'{clock}_{label}_ms': pilot.percentile(samples[warmup:], fraction)
                 for clock, samples in clocks.items()
                 for label, fraction in (('p10', 0.1), ('median', 0.5), ('p90', 0.9))}
    timing = result['timing']
    training = totals['train_seconds']
    scopes = {key: pilot.number(timing['totals'][key], key)
              for key in ('allocation_seconds', 'eval_seconds', 'checkpoint_seconds', 'probe_seconds')}
    allocation_time = scopes['allocation_seconds']
    require(0 <= allocation_time <= training and (allocation_time > 0) == bool(options),
            'invalid allocation time')
    compare(timing['totals'], dict(totals, **scopes), 'timing.totals')
    minimum_elapsed = max(elapsed, training + sum(value for key, value in scopes.items() if key != 'allocation_seconds'))
    entire_run = pilot.number(timing['elapsed_seconds'], 'result elapsed_seconds')
    require(entire_run >= minimum_elapsed or isclose(entire_run, minimum_elapsed, abs_tol=1e-7),
            'result elapsed time precedes measured work')
    expected_timing = dict(quantiles, steps_kept=steps - warmup, warmup_discarded=warmup,
                           wall_seconds=training, gpu_hours=training / 3600, peak_memory_gib=peak)
    compare({key: timing[key] for key in expected_timing}, expected_timing, 'timing')
    metrics = dict(selection, **quantiles, training_seconds=training, draws=totals['draws'],
                   population=cost['population'], analytic_needed_flops=totals['flops'],
                   analytic_executed_flops=totals['flops_executed'], allocation_seconds=allocation_time,
                   elapsed_seconds=entire_run)
    if peak_memory:
        metrics['peak_memory_gib'] = peak
    report = dict(metrics=metrics, allocation_history=changes)
    if validation_checkpoints:
        report['validation_checkpoints'] = [{key: row[key] for key in ('step', 'val_loss', 'flops_executed')}
                                            for row in validations]
    return report


def compare_cases(seeds, cases):
    return [dict(ab.compare_seeds(seeds, case['name'], case['control']),
                 **({'match': case['match']} if 'match' in case else {}))
            for case in cases if case['control'] is not None]


ARCHIVE_INVENTORIES = {
    'b-selected': 'cdfab301548b3e8196e0bbe5cb10e07ac397dfe79b8b5c87d32284dbd12ea369',
    'd-training': '322bd345c346206dbe1e80da145afc42c22c103beb34c33d3f5d3bef84d0e4b7',
    'controls-10m': '6accb0bf8a92ed6a61723a1fa4a018bed4482c12de1123aed277913f3ddb9e42',
}


def archive_files(name, campaign):
    setup, *seed_jobs, receipt = campaign.jobs
    files = {'source.tar.gz', 'sacct.txt', 'launch/launch-plan.json', 'launch/submission.log',
             'campaign/launch.json', 'campaign/manifest.json', 'campaign/summary.json',
             'campaign/environment.ready', 'campaign/environment.txt', f'campaign/setup-{setup}.log'}
    if name == 'controls-10m':
        files.update(f'audit/{file}' for file in ('audit.sbatch', 'inputs.sha256', 'purpose.json',
                                                 'receipt.json', f'job-{receipt}.log', 'submission.txt', *AUDIT_CODE))
    else:
        files.update({'launch/staging.log.gz', 'launch/summary-submission.txt', 'campaign/summary.sbatch',
                      f'campaign/summary-{receipt}.log'})
    for seed, job in zip(campaign.seeds, seed_jobs, strict=True):
        seed_root = f'campaign/seed-{seed}'
        files.update(f'{seed_root}/{file}' for file in
                     ('runtime.json', f'job-{job}.log.gz', f'nvidia-smi-{job}.txt.gz'))
        files.update(f'{seed_root}/{case}/{file}' for case in campaign.cases
                     for file in (*CASE_FILES, 'complete.json'))
    return files


def read_document(path):
    return read_json(path.read_bytes())


def verify_source(root, name, campaign, manifest):
    raw = gzip.decompress((root / 'source.tar.gz').read_bytes())
    require(sha256(raw) == campaign.scoped_tar_sha256, 'scoped source tar checksum differs')
    members, commit = pilot.read_tar(raw, directories=True)
    expected = dict(manifest['source']['files'],
                    **{'tokenizer/tokenizer.json': manifest['data']['tokenizer_sha256']})
    require(commit == manifest['source']['commit'] == campaign.commit
            and {file: sha256(content) for file, content in members.items()} == expected,
            'scoped source archive differs from the frozen Git revision')
    if name == 'controls-10m':
        launch = read_document(root / 'launch/launch-plan.json')
        require(launch['source_archive_sha256'] == campaign.full_tar_sha256
                and launch['source_commit'] == campaign.commit, 'original full source tar identity differs')
    else:
        log = gzip.decompress((root / 'launch/staging.log.gz').read_bytes()).decode().splitlines()
        require(log[-2:] == [campaign.commit, f'{campaign.full_tar_sha256}  -'],
                'original full source tar differs from the launch log')


def verify_scheduler(path, campaign):
    rows = {}
    fields = ('job', 'name', 'state', 'exit_code', 'start', 'end', 'node', 'resources')
    for line in path.read_text().splitlines():
        row = dict(zip(fields, line.split('|'), strict=True))
        job = int(row.pop('job'))
        require(job not in rows, f'duplicate Slurm job {job}')
        rows[job] = dict(job=job, **row)
    require(set(campaign.jobs) <= rows.keys(), 'missing Slurm jobs')
    setup, *seed_jobs, receipt = campaign.jobs
    for job in campaign.jobs:
        row = rows[job]
        require(row['state'] == 'COMPLETED' and row['exit_code'] == '0:0'
                and ('gres/gpu:l40s=1' in row['resources']) == (job in seed_jobs),
                f'Slurm job {job} did not complete with the expected resources')
        require(datetime.fromisoformat(row['end']) >= datetime.fromisoformat(row['start']) and row['node'].startswith('ins'),
                f'invalid Slurm interval or node for job {job}')
    require(all(rows[setup]['end'] <= rows[job]['start'] and rows[job]['end'] <= rows[receipt]['start']
                for job in seed_jobs), 'Slurm setup, training and verification jobs do not follow dependencies')
    overlaps = []
    for job in seed_jobs:
        run = rows[job]
        for other, peer in rows.items():
            if other == job or peer['node'] != run['node'] or 'gres/gpu' not in peer['resources']:
                continue
            start, end = max(run['start'], peer['start']), min(run['end'], peer['end'])
            if start < end:
                overlaps.append(dict(job=job, peer=other, node=run['node'], start=start, end=end))
    require(set(campaign.overlaps) <= {(row['job'], row['peer']) for row in overlaps},
            'missing recorded same-user GPU overlaps')
    return dict(jobs=list(rows.values()), co_resident=overlaps)


def check_case(folder, manifest, case, seed, runtime):
    raw = {name: (folder / name).read_bytes() for name in CASE_FILES}
    seal = read_document(folder / 'complete.json')
    dust = case['method'] == 'dust'
    require(seal.keys() == {*CASE_FILES, 'best.pt'} | ({'state.pt'} if dust else set())
            and all(ab.digest(checksum) for checksum in seal.values()), f'{folder.name}: invalid completion seal')
    require(all(sha256(content) == seal[name] for name, content in raw.items()),
            f'{folder.name}: scalar records differ from the completion seal')
    data = manifest['loaded_data']
    encoded = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    expected = dict(
        campaign_sha256=sha256(encoded), case=case, settings=manifest['settings'], seed=seed,
        runtime=runtime, test_enabled=True, data=dict(data['tensors'], order=data['orders'][str(seed)]),
    )
    extras = set()
    if manifest['matrix'] == 'controls-10m':
        expected['matrix'] = 'controls-10m'
    else:
        expected['data']['training_validation_sha256'] = data['training_validation_sha256'][str(seed)]
    if not dust:
        extras.add('parameter_groups')
    elif case['allocation'] and case.get('multiplex') is not None:
        extras.update(('reward_centering', 'adaptive_multiplexing'))
    metadata = read_json(raw['config.json'])
    require(metadata.keys() == expected.keys() | extras
            and {key: metadata[key] for key in expected} == expected,
            f'{folder.name}: config differs from the frozen seed and case')
    records = [read_json(line) for line in raw['metrics.jsonl'].splitlines()]
    result = read_json(raw['result.json'])
    return dict(seed=seed, case=case['name'], records=records, result=result, config=case, metadata=metadata)


def verify_seed_stdout(root, case_order, runs):
    log = gzip.decompress(root.read_bytes()).decode()
    sections = ('\n' + log).split('\nRunning ')[1:]
    paths = [section.splitlines()[0] for section in sections]
    require([Path(path).name for path in paths] == case_order, 'job stdout case order differs')
    by_case = {run['case']: run for run in runs}
    for path, section in zip(paths, sections, strict=True):
        run = by_case[Path(path).name]
        echoed = [read_json(line) for line in section.splitlines() if line.startswith('{"step":')]
        require(echoed == run['records'], f"{run['case']} stdout metrics differ")
        expected = run['result']
        require(f"Best validation: {expected['best_val']:.4f} (step {expected['best_step']}); "
                f"test: {expected['test_at_best_val']:.4f}" in section, 'job stdout checkpoint selection differs')


def check_native_receipt(root, name, campaign, manifest, summary, runs):
    job = campaign.jobs[-1]
    campaign_dir = root / 'campaign'
    manifest_hash = campaign.manifest_sha256
    summary_hash = sha256((campaign_dir / 'summary.json').read_bytes())
    if name != 'controls-10m':
        log = campaign_dir / f'summary-{job}.log'
        lines = log.read_text().splitlines()
        require((root / 'launch/summary-submission.txt').read_text().strip() == str(job)
                and lines[-2:] == [f'{manifest_hash}  manifest.json', f'{summary_hash}  summary.json']
                and any(line.startswith('Wrote ') and line.endswith('/summary.json') for line in lines),
                'native validation summary receipt differs')
        return dict(job=job, manifest_sha256=manifest_hash, summary_sha256=summary_hash,
                    log_sha256=sha256(log.read_bytes()), completion_seals=completion_seals(campaign_dir, runs))

    audit = root / 'audit'
    log = audit / f'job-{job}.log'
    receipt_bytes = (audit / 'receipt.json').read_bytes()
    receipt_hash = sha256(receipt_bytes)
    receipt = read_json(receipt_bytes)
    lines = log.read_text().splitlines()
    require((audit / 'submission.txt').read_text().strip() == str(job)
            and 'Official six-case summary matches the audited summary' in lines
            and any(line == f'{receipt_hash}  receipt.json' for line in lines)
            and lines[-1].startswith(f'{summary_hash}  ') and lines[-1].endswith('/summary.json'),
            'native controls audit receipt differs')
    purpose = read_document(audit / 'purpose.json')
    require(purpose['audit_source'] == '32b51667ddb9bf77f3c2972b33c58b5894a99a28'
            and purpose['training_source'] == campaign.commit and purpose['dependencies'] == list(campaign.jobs[1:-1]),
            'native controls audit source or dependencies differ')
    ab.verify_inventory(audit, audit / 'inputs.sha256', {'audit.sbatch', *AUDIT_CODE})
    for key in ('source', 'data', 'loaded_data'):
        require(receipt[key] == manifest[key], f'controls audit {key} differs')
    require(receipt['status'] == 'pass' and receipt['summary'] == summary, 'native controls audit did not pass')
    inputs = {'manifest.json', 'launch.json', *(f'seed-{seed}/runtime.json' for seed in campaign.seeds)}
    require(receipt['inputs'].keys() == inputs and
            all(receipt['inputs'][file]['sha256'] == sha256((campaign_dir / file).read_bytes()) for file in inputs),
            'native controls audit input identity differs')

    seals = completion_seals(campaign_dir, runs)
    require(len(receipt['cases']) == len(runs) and {case['path'] for case in receipt['cases']} == seals.keys(),
            'controls audit case roster differs')
    for case in receipt['cases']:
        folder = campaign_dir / case['path']
        require(case['receipt_sha256'] == seals[case['path']]
                and case['checksums'] == read_document(folder / 'complete.json'),
                'controls audit seal differs')
    return dict(job=job, manifest_sha256=manifest_hash, summary_sha256=summary_hash,
                log_sha256=sha256(log.read_bytes()), audit_sha256=receipt_hash, completion_seals=seals)


def completion_seals(campaign_dir, runs):
    paths = [f"seed-{run['seed']}/{run['case']}" for run in runs]
    return {path: sha256((campaign_dir / path / 'complete.json').read_bytes()) for path in paths}


def verify_campaign(root, name, campaign):
    check_inventory(root, archive_files(name, campaign), ARCHIVE_INVENTORIES[name])
    folder = root / 'campaign'
    raw = (folder / 'manifest.json').read_bytes()
    require(sha256(raw) == campaign.manifest_sha256, 'campaign manifest differs from native preparation')
    manifest = read_json(raw)
    settings = manifest['settings']
    require(manifest['matrix'] == name and manifest['seeds'] == list(campaign.seeds)
            and tuple(case['name'] for case in manifest['cases']) == campaign.cases
            and manifest['test_enabled'] is True and settings['steps'] == campaign.steps,
            'training horizon or manifest roster differs')
    check_roster(campaign, manifest['runs'])
    require(read_document(folder / 'launch.json') == dict(commit=campaign.commit, matrix=name,
                                                         seeds=list(campaign.seeds)), 'native launch differs')
    verify_source(root, name, campaign, manifest)
    slurm = verify_scheduler(root / 'sacct.txt', campaign)

    runs, seeds = [], []
    controls = name == 'controls-10m'
    for entry, job in zip(manifest['runs'], campaign.jobs[1:-1], strict=True):
        seed_path = folder / entry['path']
        runtime_bytes = (seed_path / 'runtime.json').read_bytes()
        require(sha256(runtime_bytes) == RUNTIME_SHA256, 'seed runtime differs from the frozen runtime')
        runtime = read_json(runtime_bytes)
        cases, seed_runs = {}, []
        for case in manifest['cases']:
            case_name = case['name']
            case_path = folder / entry['paths'][case_name]
            try:
                run = check_case(case_path, manifest, case, entry['seed'], runtime)
                cases[case_name] = summarize_run(run['records'], run['result'], case, settings,
                                                 validation_checkpoints=name == 'd-training', peak_memory=controls)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{entry['paths'][case_name]}: {error}") from error
            seed_runs.append(run)
        require(len({run['records'][0]['val_loss'] for run in seed_runs}) == 1,
                'paired methods have different initial validation')
        verify_seed_stdout(seed_path / f'job-{job}.log.gz', entry['order'], seed_runs)
        seeds.append(dict(seed=entry['seed'], runtime=runtime, order=entry['order'], cases=cases))
        runs.extend(seed_runs)

    summary = read_document(folder / 'summary.json')
    official_cases = [*manifest['cases'], *manifest.get('extra_comparisons', ())]
    recomputed = dict(
        matrix=name, mode=settings['mode'], warmup_steps=settings['warmup_steps'], source=manifest['source'],
        data=manifest['data'], runtime=seeds[0]['runtime'], seeds=seeds,
        cases={case: pilot.metric_columns([seed['cases'][case]['metrics'] for seed in seeds])
               for case in campaign.cases},
        comparisons=compare_cases(seeds, official_cases),
    )
    if controls:
        recomputed.update(tokens=manifest['tokens'], steps=campaign.steps, test_enabled=True,
                          checkpoint_selection='first-minimum-validation')
    compare(summary, recomputed)
    receipt = check_native_receipt(root, name, campaign, manifest, summary, runs)
    return dict(manifest=manifest, summary=summary, recomputed=recomputed, runs=runs, slurm=slurm,
                receipt=receipt, limitations=LIMITATIONS, inventory_sha256=ARCHIVE_INVENTORIES[name])


def verify(directory=HERE):
    archive = Path(directory) / 'archive'
    require(archive.is_dir() and not archive.is_symlink()
            and {path.name for path in archive.iterdir()} == CAMPAIGNS.keys(), 'final campaign roster is incomplete')
    campaigns = {name: verify_campaign(archive / name, name, campaign) for name, campaign in CAMPAIGNS.items()}
    return dict(campaigns=campaigns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=HERE, help='directory containing the archive')
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.directory), indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
