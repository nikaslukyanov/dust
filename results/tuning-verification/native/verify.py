"""Verify the two archived native tuning campaigns without loading tensors."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
from itertools import product
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / 'b-pilot')]
from verify_archive import (
    MODEL, SETTINGS, STEPS, TOKENIZER, WARMUP, check_next_recipe, check_rng, checksum_index,
    completion, digest, encode, fingerprint, no_test_results, read_stdout, read_tar,
    require, tensor_layout,
)
from tuning_metrics import (
    B_MOMENTA, B_RATES, C_METHODS, C_RATES, b_selection, c_selection, history, paired_loss, summarize,
)


B, C = 'b-optimizer', 'c-retune'
REMOTE = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129'
AUDIT_COMMIT = '334bf93a57f594b14a778321a0ab82bd5ee9893d'
AUDIT_INPUTS = {
    'audit.py': '29f9288457df5621472d6152a5d92aafd2eb2f293f19ed4b6339b57cb3618d47',
    'audit.sbatch': '4b46764e4dcb97d2de71b5a51dc32010e07056425d984b8dc9d9f2cc833bc98d',
}
SUMMARY_SCRIPT = '9275f2edb41b2dc64ee8780db11ecbaf5ed3452ee1ade5cfdb53ba404b2288a6'
DATA = '3f20efb173a993c42c3d598801bdce3bd0417080e14079db29dbb88c785b8717'
RUNTIME = 'd140d5806ac4dd578c3bcd5beba7f8c0bd888790eb30e3d1c7a0d4e7683142f7'
REQUIREMENTS = dict(device='cuda:0', gpu='NVIDIA L40S', gpus=1, precision='bfloat16 autocast',
                    torch='2.10.0', cuda='12.8')
AUDIT_LIMITS = ('CPU audited saved state and selections from recorded validation metrics. '
                'It did not restore CUDA generators, rerun GPU gradients, or evaluate losses.')
CASE_FILES = ('complete.json', 'config.json', 'metrics.jsonl', 'result.json')
DOCS = ('manifest.json', 'summary.json', 'selection.json')
WORK = ('draws', 'population', 'direct_forwards', 'flops', 'flops_executed', 'forward_equivalents')


@dataclass(frozen=True)
class Matrix:
    commit: str
    source_tar: str
    source_files: str
    loaded_data: str
    ordered_data: dict[int, str]
    recipes: str
    batch: str
    setup_job: int
    seed_jobs: dict[int, int]
    summary_job: int
    audit_job: int
    audit_receipt: str
    launch_files: tuple[str, ...]


MATRICES = {
    B: Matrix(
        commit='d67a1a2211524c459c9eced14ca971986ae688b1',
        source_tar='8935f9568ed9edbcaa29abb886cda751fb620071dbba1ea72005262f32759627',
        source_files='b58b565b1a45a569b7736159675877631f731884a23a696b25592943e10f7e05',
        loaded_data='dcb8f0717c81608a06c49d7b63abc1428122d037d518917aec7c104d4afcead3',
        ordered_data={
            91: '68b7fb5f4ddc6407ae4c3ffe5cf02fbdbefc608795755eeae9cabb9fea86f187',
            92: '1feb43194ffac68cc4835372a3136616d22037fcdf7ad5641a0979450881ba85',
        },
        recipes='2a00eb19af9512d9d2a4e90321ad7803e735944046bdd252d00410847dffd01d',
        batch=f'{REMOTE}/b-optimizer-d67a1a2-20261129',
        setup_job=14176892, seed_jobs={91: 14176893, 92: 14176894},
        summary_job=14176937, audit_job=14177024,
        audit_receipt='d1e7f61ed1d26e4ad454f1ddafe1f803833e9a1836993156e3b2d0c19cd16e61',
        launch_files=('local-dry-run.log', 'remote-preflight.log'),
    ),
    C: Matrix(
        commit='3f451c35c90f1a8dfca812758050688f10f08762',
        source_tar='3992481460de29f10b42da26cf4f6a2a103775293c78e42f10cef08b81c09af7',
        source_files='cb5f368fb814d8fb087adaf5c0e1c864d30f1e51fd5a12400933c3e3e5f38076',
        loaded_data='f5c767fbe0bb0356cb95736007d7cd3982851bc14504881fe93830eda8c0a25f',
        ordered_data={
            93: '3a6f3aef640a0729595bd2a1d58576bb90aafbb51e5cb41acee57cccc21340fc',
            94: 'be344fc8db8a8676f4ebda92e323fe757cb521d52df72348e223a9195207a0fd',
        },
        recipes='9be3fd2fb467241e0a66d6633ae4dd8635925b51f21af7fc1e609afd842944f7',
        batch=f'{REMOTE}/c-retune-3f451c3-20261130',
        setup_job=14176921, seed_jobs={93: 14176922, 94: 14176923},
        summary_job=14176938, audit_job=14177025,
        audit_receipt='441ca4d46e6e6cd07c302155eed4657deb1fb8296c8c1110a99c620ee4f10df6',
        launch_files=('native-dry-run.log', 'slurm-test-only.txt', 'stage.sh', 'staging.log'),
    ),
}


def case_names(matrix):
    if matrix == B:
        return [f'{method}-lr{lr:g}-m{momentum:.2f}'
                for lr, momentum, method in product(B_RATES, B_MOMENTA, ('b128-tilted', 'variance-update-i4'))]
    return ['stock-a', *[f'{method}-lr{lr:g}' for lr, method in product(C_RATES, C_METHODS)]]


def expected_files():
    names = {'audit/audit.py', 'audit/audit.sbatch', 'audit/inputs.sha256', 'audit/launch.json',
             'audit/staging.log', 'summary/launch.json', 'summary/summary.sbatch'}
    for matrix, plan in MATRICES.items():
        for group, job in (('summary', plan.summary_job), ('audit', plan.audit_job)):
            names.update((f'{group}/{matrix}-submission.txt', f'{group}/{matrix}-{job}.log'))
        names.add(f'audit/{matrix}.json')
        names.update(f'{matrix}/launch/{file}' for file in
                     ('submission-plan.json', 'submission.log', *plan.launch_files))
        names.update(f'{matrix}/{file}' for file in ('source.tar.gz', 'sacct.txt'))
        root = f'{matrix}/campaign'
        names.update(f'{root}/{file}' for file in (*DOCS, 'launch.json', 'environment.txt', 'environment.ready',
                                                  f'setup-{plan.setup_job}.log'))
        for seed, job in plan.seed_jobs.items():
            seed_dir = f'{root}/seed-{seed}'
            names.update(f'{seed_dir}/{file}' for file in ('runtime.json', '.lock',
                                                           f'job-{job}.log', f'nvidia-smi-{job}.txt'))
            names.update(f'{seed_dir}/{case}/{file}' for case, file in product(case_names(matrix), CASE_FILES))
    return names


def verify_inventory(directory):
    index = directory / 'SHA256SUMS'
    require(index.is_file() and not index.is_symlink(), 'missing archive/SHA256SUMS')
    checksums = checksum_index(index.read_bytes())
    expected = expected_files()
    require(checksums.keys() == expected, f'archive inventory differs: {sorted(checksums.keys() ^ expected)}')
    for name in expected:
        path = directory / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory),
                f'missing or linked archive artifact: {name}')
        require(digest(path.read_bytes()) == checksums[name], f'archive checksum differs: {name}')
    actual = {str(path.relative_to(directory)) for path in directory.rglob('*') if path.is_file()} - {index.name}
    require(actual == expected, f'unexpected archive artifacts: {sorted(actual - expected)}')


def read_json(path):
    def reject(value):
        raise ValueError(f'non-finite JSON number {value}')

    try:
        return json.loads(path.read_bytes(), parse_constant=reject)
    except ValueError as error:
        raise ValueError(f'{path.name}: {error}') from error


def verify_manifest(matrix, plan, root):
    manifest = read_json(root / 'campaign/manifest.json')
    no_test_results(manifest)
    names = case_names(matrix)
    seeds = list(plan.seed_jobs)
    require(read_json(root / 'campaign/launch.json') == dict(commit=plan.commit, seeds=seeds, matrix=matrix)
            and manifest['version'] == 2 and manifest['seeds'] == seeds and manifest['matrix'] == matrix
            and manifest['tokens'] == '1M' and manifest['test_enabled'] is False
            and manifest['summary_path'] == 'summary.json', 'frozen launch or matrix identity differs')
    require(fingerprint(manifest['settings']) == fingerprint(SETTINGS)
            and manifest['runtime_requirements'] == REQUIREMENTS, 'native model or settings differ')
    require(fingerprint(manifest['data']) == DATA and fingerprint(manifest['loaded_data']) == plan.loaded_data,
            'prepared data, loaded tensors or seed permutations differ')
    require([row['name'] for row in manifest['cases']] == names, 'native case roster differs')
    require(fingerprint(manifest['cases']) == plan.recipes, 'native optimizer, allocation or control recipes differ')
    runs = [dict(seed=seed, path=f'seed-{seed}', order=names[i:] + names[:i],
                 paths={name: f'seed-{seed}/{name}' for name in names}) for i, seed in enumerate(seeds)]
    require(manifest['runs'] == runs, 'native seed order or paths differ')

    source = manifest['source']
    require(source['commit'] == plan.commit and fingerprint(source['files']) == plan.source_files,
            'native manifest source identity differs')
    raw = gzip.decompress((root / 'source.tar.gz').read_bytes())
    require(digest(raw) == plan.source_tar, 'original source tar checksum differs')
    members, commit = read_tar(raw, directories=True)
    require(commit == plan.commit, 'source tar Git commit differs')
    for name, checksum in source['files'].items():
        require(digest(members[name]) == checksum, f'archived source bytes differ: {name}')
    require(digest(members['tokenizer/tokenizer.json']) == TOKENIZER == manifest['data']['tokenizer_sha256'],
            'source tokenizer differs from prepared data')
    return manifest


def verify_audit_source(directory):
    launch = read_json(directory / 'launch.json')
    require(launch['reviewed_commit'] == AUDIT_COMMIT and launch['integration_commit'] == 'e863c78'
            and launch['matrices'] == list(MATRICES), 'reviewed auditor launch identity differs')
    checksums = checksum_index((directory / 'inputs.sha256').read_bytes())
    require(checksums == AUDIT_INPUTS == {name: digest((directory / name).read_bytes()) for name in AUDIT_INPUTS},
            'reviewed auditor source or script differs')


def verify_scheduler(directory, matrix, plan):
    root = directory / matrix
    launch = read_json(root / 'launch/submission-plan.json')
    names = case_names(matrix)
    require(launch['status'] == 'submitted' and launch['source_commit'] == plan.commit
            and launch['source_archive_sha256'] == plan.source_tar and launch['batch'] == plan.batch
            and launch['setup_job'] == plan.setup_job
            and launch['seed_jobs'] == {str(seed): job for seed, job in plan.seed_jobs.items()}
            and launch['scope'] == dict(cases_per_seed=len(names), seeds=list(plan.seed_jobs), steps_per_case=STEPS,
                                        test_evaluation=False), 'training submission identity differs')
    source = f'{REMOTE}/{matrix}-source-{plan.commit[:7]}'
    require(launch['source_checkout'] == source
            and launch['launch_argv'][3:] == [f'{source}/scripts/launch_ab.py', '--matrix', matrix,
                                             '--output', plan.batch], 'training launch differs')
    commands = (root / 'launch/submission.log').read_text().splitlines()
    require(len(commands) == 3 and commands[0].endswith(f'{source} {plan.batch} ab-{matrix}')
            and all(f'--dependency=afterok:{plan.setup_job}' in command
                    and command.endswith(f'{source} {plan.batch} {seed}')
                    for seed, command in zip(plan.seed_jobs, commands[1:], strict=True)),
            'training command or setup dependency differs')

    summary_launch = read_json(directory / 'summary/launch.json')
    summaries = [row for row in summary_launch['plans'] if row['matrix'] == matrix]
    require(len(summaries) == 1, 'summary job roster differs')
    summary, = summaries
    require(summary['job'] == plan.summary_job and summary['batch'] == plan.batch
            and summary['source_commit'] == plan.commit and summary['dependencies'] == list(plan.seed_jobs.values())
            and summary['argv'][-2:] == [plan.batch, source]
            and summary_launch['script_sha256'] == SUMMARY_SCRIPT
            and digest((directory / 'summary/summary.sbatch').read_bytes()) == SUMMARY_SCRIPT,
            'summary submission differs')
    for stage, job in (('summary', plan.summary_job), ('audit', plan.audit_job)):
        require((directory / f'{stage}/{matrix}-submission.txt').read_text().strip() == str(job),
                f'{stage} submission job differs')

    roles = {plan.setup_job: 'dust-gpu-env', plan.summary_job: 'dust-tuning-summary',
             plan.audit_job: 'dust-tuning-audit', **dict.fromkeys(plan.seed_jobs.values(), 'dust-ab')}
    result = {}
    with (root / 'sacct.txt').open() as stream:
        for row in csv.DictReader(stream, delimiter='|'):
            job = int(row['JobID'])
            require(job in roles and job not in result and row['JobName'] == roles[job]
                    and row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0',
                    f'unexpected or failed Slurm job: {job}')
            gpu = job in plan.seed_jobs.values()
            require(('gres/gpu:l40s=1' in row['AllocTRES']) == gpu, f'Slurm GPU allocation differs: {job}')
            hours, minutes, seconds = map(int, row['Elapsed'].split(':'))
            result[job] = dict(node=row['NodeList'], elapsed_seconds=3600 * hours + 60 * minutes + seconds,
                               state=row['State'], exit_code=row['ExitCode'])
    require(result.keys() == roles.keys(), 'Slurm job roster differs')
    return result


def verify_case(folder, audit, config, stdout):
    files = {name: (folder / name).read_bytes() for name in CASE_FILES}
    checksums = completion(files)
    saved_config = read_json(folder / 'config.json')
    case, seed = config['case'], config['seed']
    require(fingerprint(saved_config) == fingerprint(config), 'case configuration differs from native manifest')
    rows = [json.loads(line) for line in files['metrics.jsonl'].splitlines()]
    result = read_json(folder / 'result.json')
    no_test_results([config, rows, result, audit])
    report, details, active = history(case, config['settings'], rows, result)
    metrics = report['metrics']
    receipt_hash = digest(files['complete.json'])
    require(audit['checksums'] == checksums and audit['receipt_sha256'] == receipt_hash,
            'CPU audit and case completion receipt differ')
    require(audit['seed'] == seed and audit['case'] == case['name'] and audit['updates'] == STEPS
            and audit['initial_val_loss'] == rows[0]['val_loss']
            and (audit['best_step'], audit['best_val']) == (metrics['best_step'], metrics['best_val']),
            'CPU audit updates or best validation checkpoint differs')
    identity = audit['fingerprint']
    expected = dict(model=MODEL, recipe=case['requested_recipe'], seed=seed, world=1, suffix=True, batch_size=8,
                    allocation=case['allocation'], multiplex=case['multiplex'], test_enabled=False,
                    metadata_sha256=fingerprint(config), data_sha256=identity['data_sha256'])
    require(fingerprint(identity) == fingerprint(expected), 'saved state fingerprint differs')
    require(audit['work'] == {key: rows[-1][key] for key in WORK}, 'CPU audit and final training work differ')
    require(audit['optimizer_momentum_indices'] == list(range(60)), 'optimizer momentum roster differs')
    check_rng(audit['rng'], seed)
    check_next_recipe(audit, rows[-1], active, case['allocation'])
    require(audit['stats'].keys() == checksums.keys() | {'complete.json'}, 'CPU audit file roster differs')
    for name, stat in audit['stats'].items():
        require(stat.keys() == {'bytes', 'inode', 'mtime_ns'} and all(type(x) is int and x > 0 for x in stat.values())
                and (name not in files or stat['bytes'] == len(files[name])), f'CPU audit file stats differ: {name}')
    require(stdout['rows'] == rows and stdout['completion'] ==
            [f"Best validation: {metrics['best_val']:.4f} (step {metrics['best_step']})"],
            'metrics or best validation differs from job stdout')
    report['completion_sha256'] = receipt_hash
    details.update(next_recipe=audit['next_recipe'], checkpoint_hashes={name: checksums[name]
                                                                        for name in ('state.pt', 'best.pt')})
    return report, details


def verify_receipt(directory, matrix, plan, manifest, jobs):
    path = directory / f'audit/{matrix}.json'
    audit = read_json(path)
    require(audit['status'] == 'pass' and audit['matrix'] == matrix and audit['limits'] == AUDIT_LIMITS,
            'native CPU audit did not pass')
    require(all(audit[key] == manifest[key] for key in ('source', 'data', 'loaded_data')),
            'CPU audit source or data differs from campaign')
    require(audit['expected_layout'] == tensor_layout(), 'CPU audit tensor layout differs')
    expected = [run['paths'][case] for run in manifest['runs'] for case in case_names(matrix)]
    require([row['path'] for row in audit['cases']] == expected, 'native CPU audit case roster differs')

    log = (directory / f'audit/{matrix}-{plan.audit_job}.log').read_text().splitlines()
    record = f'{REMOTE}/tuning-audit-{AUDIT_COMMIT[:7]}-20261130/{matrix}.json'
    require(log[:3] == ['audit.py: OK', 'audit.sbatch: OK', jobs[plan.audit_job]['node']]
            and log[3:-2] == [f"Verified checkpoint and receipt for seed {row['seed']} {row['case']}"
                              for row in audit['cases']]
            and log[-2] == f'All {len(expected)} cases verified with receipt at {record}'
            and log[-1] == f'{digest(path.read_bytes())}  {matrix}.json',
            'CPU audit job log does not bind the full receipt')
    return audit


def b_pair_statistics(selection):
    results = {}
    for view in ('primary', 'resource_bound'):
        candidates = selection[view]['candidates']
        fixed = {row['case']: row for row in candidates['fixed']}
        adaptive = {row['case']: row for row in candidates['adaptive']}
        pairs = selection['primary']['matched_optimizer'] if view == 'primary' else []
        pairs = [*pairs, selection[view]['selected_comparison']]
        results[view] = [dict(fixed=pair['fixed'], adaptive=pair['adaptive'],
                              **paired_loss(adaptive[pair['adaptive']], fixed[pair['fixed']])) for pair in pairs]
    return results


def verify_matches(matrix, summary, selection, details):
    if matrix == B:
        budget = selection['search_space']['training_draws']
        require(all(case['draws']['minimum'] == case['draws']['maximum'] == budget for case in summary['cases'].values()),
                'B equal-draw comparison uses different budgets')
        return
    for pair in selection['comparisons']:
        match = pair['match']
        if match == 'direct-draws':
            cases = summary['cases']
            require(all(row['delta']['draws'] == 0 for row in pair['seeds'])
                    and cases[pair['case']]['population'] == cases[pair['control']]['population'],
                    'C direct draws differ')
        elif match == 'suffix-rows-and-modeled-flops':
            require(all(run['cases'][pair['case']]['direct_forwards_per_update'] ==
                        run['cases'][pair['control']]['direct_forwards_per_update'] for run in details),
                    'C direct suffix replay counts differ')
            require(all(row['delta']['analytic_needed_flops'] == row['delta']['analytic_executed_flops'] == 0
                        for row in pair['seeds']), 'C compute control differs')


def verify_matrix(directory, matrix, plan):
    root = directory / matrix
    campaign = root / 'campaign'
    manifest = verify_manifest(matrix, plan, root)
    jobs = verify_scheduler(directory, matrix, plan)
    audit = verify_receipt(directory, matrix, plan, manifest, jobs)
    checkpoints = {row['path']: row for row in audit['cases']}
    hashes = {f'{name.removesuffix(".json")}_sha256': digest((campaign / name).read_bytes()) for name in DOCS}
    seeds, details = [], []
    for run in manifest['runs']:
        seed = run['seed']
        job = plan.seed_jobs[seed]
        seed_dir = campaign / run['path']
        runtime = read_json(seed_dir / 'runtime.json')
        require(fingerprint(runtime) == RUNTIME and runtime == audit['runtime'], f'seed {seed}: GPU runtime differs')
        stdout = read_stdout((seed_dir / f'job-{job}.log').read_bytes())
        require(list(stdout) == run['order'], f'seed {seed}: log case order differs')
        reports, trials = {}, {}
        ordered_data, initial_loss = set(), set()
        for case in manifest['cases']:
            name = case['name']
            path = run['paths'][name]
            checkpoint = checkpoints[path]
            config = dict(campaign_sha256=fingerprint(manifest), case=case, settings=SETTINGS, seed=seed,
                          runtime=runtime, test_enabled=False, data=dict(
                              **manifest['loaded_data']['tensors'], order=manifest['loaded_data']['orders'][str(seed)],
                          ))
            try:
                reports[name], trials[name] = verify_case(campaign / path, checkpoint, config, stdout[name])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{path}: {error}') from error
            ordered_data.add(checkpoint['fingerprint']['data_sha256'])
            initial_loss.add(checkpoint['initial_val_loss'])
        require(ordered_data == {plan.ordered_data[seed]} and len(initial_loss) == 1,
                f'seed {seed}: matched input identity or initial validation differs')
        require(sum(row['metrics']['elapsed_seconds'] for row in reports.values()) <= jobs[job]['elapsed_seconds'],
                f'seed {seed}: individual runs exceed Slurm elapsed time')
        seeds.append(dict(seed=seed, runtime=runtime, order=run['order'], cases=reports))
        details.append(dict(seed=seed, job=job, ordered_data_sha256=ordered_data.pop(), cases=trials))

    summary = summarize(manifest, seeds, hashes['manifest_sha256'])
    original_summary = read_json(campaign / 'summary.json')
    no_test_results(original_summary)
    require(fingerprint(summary) == fingerprint(original_summary), 'recomputed official summary differs')
    recipes = manifest['cases']
    rebuilder = b_selection(recipes, seeds, SETTINGS) if matrix == B else c_selection(recipes, seeds)
    selection = dict(version=1, matrix=matrix, mode='l40s', source=manifest['source'], data=manifest['data'],
                     loaded_data=manifest['loaded_data'], **{key: value for key, value in hashes.items()
                                                             if key != 'selection_sha256'}, **rebuilder)
    original_selection = read_json(campaign / 'selection.json')
    no_test_results(original_selection)
    require(fingerprint(selection) == fingerprint(original_selection), 'recomputed selection differs')
    verify_matches(matrix, summary, selection, details)
    require(all(audit[key] == value for key, value in hashes.items()), 'CPU audit summary or selection hashes differ')
    summary_log = (directory / f'summary/{matrix}-{plan.summary_job}.log').read_text().splitlines()
    require(summary_log == [*(f'Wrote {plan.batch}/{name}' for name in DOCS[1:]),
                            *(f'{hashes[name.removesuffix(".json") + "_sha256"]}  {name}' for name in DOCS)],
            'summary job output hashes differ')
    receipt_hash = digest((directory / f'audit/{matrix}.json').read_bytes())
    require(receipt_hash == plan.audit_receipt, 'original CPU audit receipt digest differs')
    return dict(
        source=manifest['source'], data=manifest['data'], loaded_data=manifest['loaded_data'], **hashes,
        runtime=audit['runtime'], remote_campaign=plan.batch, jobs=jobs,
        checkpoint_audit=dict(job=plan.audit_job, cases=len(audit['cases']), limits=audit['limits'],
                              sha256=receipt_hash,
                              tensor_dtypes=dict(Counter(row['dtype'] for row in audit['expected_layout'].values()))),
        seed_details=details, case_metrics=summary['cases'],
        **(dict(paired_validation=b_pair_statistics(selection)) if matrix == B else {}),
        selection=rebuilder,
    )


def verify(directory):
    archive = directory.resolve() / 'archive'
    verify_inventory(archive)
    verify_audit_source(archive / 'audit')
    results = {}
    for matrix, plan in MATRICES.items():
        try:
            results[matrix] = verify_matrix(archive, matrix, plan)
        except (OSError, KeyError, TypeError, ValueError, EOFError, tarfile.TarError) as error:
            raise ValueError(f'{matrix}: {error}') from error
    return dict(status='pass', updates_per_case=STEPS, warmup_updates=WARMUP, reserved_seeds=[42, 43, 44],
                matrices=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=HERE)
    args = parser.parse_args()
    try:
        sys.stdout.buffer.write(encode(verify(args.directory), sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Verification failed: {error}\n')


if __name__ == '__main__':
    main()
