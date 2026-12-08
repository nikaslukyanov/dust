"""Verify smoke 14308757 and permit at most one frozen submission."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time


JOB = '14308757'
COMMIT = 'c39aa6f2aac8cd5b53a99eb36301d59a6706f73e'
DRAFT = 'tasks/p1-protocol-draft.json'
AUXILIARY_SOURCES = {DRAFT, 'tokenizer/tokenizer.json'}
CASES = ('straight', 'resumed')
STATE_FIELDS = ('model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'sigma')
EMA = dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1, minimum_valid_observations=1)
WAITING = {'PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING'}
SACCT_FIELDS = 'JobIDRaw,State%40,ExitCode,Elapsed,NodeList,ReqTRES%300,AllocTRES%300'
BUNDLE = 'followup/inputs.json'
READER = 'followup/verify_smoke.py'
TRAINING_IDENTITY = 'followup/smoke-training-identity.json'
LAUNCHER = 'launch_frozen.py'


def require(ok, error):
    if not ok:
        raise ValueError(error)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def publish(path, document):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def table(path):
    return {name: sha for sha, name in (line.split() for line in path.read_text().splitlines())}


def checked_files(base, expected):
    checked = {}
    for name, sha in expected.items():
        checked[name] = digest(base / name)
        require(checked[name] == sha, f'Checksum mismatch for {name}')
    return checked


def preflight(base, pin):
    bundle_path = base / BUNDLE
    require(digest(bundle_path) == pin, 'Input bundle checksum mismatch')
    bundle = read(bundle_path)
    require(bundle['smoke_job_id'] == JOB, 'Unexpected smoke job')
    context = read(base / 'context.json')
    checkout, data, smoke, frozen = (Path(context[key]) for key in ('checkout', 'data', 'smoke', 'frozen'))
    require(context['commit'] == COMMIT and context['runtime'] == sys.executable, 'Pinned source or Python differs')
    require(smoke == base / 'smoke' and frozen == base / 'frozen', 'Unexpected smoke or frozen path')
    require(not os.path.lexists(frozen), f'Frozen output already exists at {frozen}')
    sources_path = 'followup/smoke-source.sha256'
    contract = bundle['files']
    fixed = {'context.json', LAUNCHER, READER, TRAINING_IDENTITY, 'followup/promote.py', 'followup/token-identities.json',
             sources_path, 'smoke/launch.json', 'smoke/submission.json', 'smoke/inputs.sha256',
             'smoke/smoke.sbatch', 'smoke/native_sigma_smoke.py'}

    def key(path):
        return str(path.relative_to(base) if path.is_relative_to(base) else path)

    experiment = checkout / 'scripts/sigma_experiment.py'
    data_files = {key(data / name) for name in ('manifest.json', 'train_1M.pt')}
    checkpoints = bundle['checkpoints']
    require(set(checkpoints) == {'checkpoint_1m_sha256', 'checkpoint_10m_sha256'},
            'Expected calibration and evaluation checkpoints')
    required = fixed | data_files | {key(experiment)} | {key(Path(path)) for path in checkpoints.values()}
    require(required <= contract.keys(), f'Missing input hashes for {required - contract.keys()}')
    checked = checked_files(base, contract)

    require(subprocess.run(['git', '-C', str(checkout), 'rev-parse', 'HEAD'],
                           check=True, capture_output=True, text=True).stdout.strip() == COMMIT,
            'Launch checkout commit differs')
    require(not subprocess.run(['git', '-C', str(checkout), 'status', '--porcelain'],
                               check=True, capture_output=True, text=True).stdout,
            'Launch checkout has modifications')
    sources = table(base / sources_path)
    require(len(sources) == 34 and AUXILIARY_SOURCES <= sources.keys() and 'new_implementation/checkpoint.py' in sources,
            'Unexpected smoke source roster')
    checked.update({key(checkout / name): sha for name, sha in checked_files(checkout, sources).items()})
    checked.update({f'smoke/source/{name}': sha for name, sha in checked_files(smoke / 'source', sources).items()})

    launch = read(smoke / 'launch.json')
    submission = read(smoke / 'submission.json')
    command = ['sbatch', '--parsable', f'--output={smoke}/job-%j.log', str(smoke / 'smoke.sbatch'),
               sys.executable, str(smoke), str(data)]
    require(launch['commit'] == COMMIT and launch['data'] == str(data) and
            launch['sbatch_argv'] == submission['argv'] == command and submission['job_id'] == JOB,
            'Pinned smoke launch or submission differs')
    require(launch['inputs'] == table(smoke / 'inputs.sha256') ==
            {name: checked[f'smoke/{name}'] for name in ('native_sigma_smoke.py', 'smoke.sbatch')},
            'Smoke helpers differ from the launch receipt')
    draft = read(checkout / DRAFT)
    token = read(base / 'followup/token-identities.json')
    manifest = read(data / 'manifest.json')
    require(checked[key(data / 'train_1M.pt')] == token['data_file_sha256'] ==
            manifest['files']['train_1M.pt']['sha256'] == draft['data_file_sha256'],
            'Data identities disagree on train_1M.pt')
    require(all(checked[key(Path(path))] == draft[role] for role, path in checkpoints.items()),
            'Checkpoint bytes differ from the locked draft')
    return context, checked, {name: sha for name, sha in sources.items() if name not in AUXILIARY_SOURCES}


def accounting(view, timeout):
    handles = {JOB, f'{JOB}.batch', f'{JOB}.extern'}
    command = ['sacct', '-n', '-P', '-j', JOB, '-o', SACCT_FIELDS]
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=remaining).stdout
        (view / 'sacct.txt').write_text(output)
        rows = {}
        for line in output.splitlines():
            row = line.split('|')
            require(len(row) == 7, f'Malformed Slurm accounting row {line!r}')
            handle, state, exit_code, *_ = row
            if handle in handles:
                require(handle not in rows, f'Duplicate Slurm accounting row for {handle}')
                require(state in WAITING or (state == 'COMPLETED' and exit_code == '0:0'),
                        f'Slurm accounting rejected {handle} {state} {exit_code}')
                rows[handle] = row
        if rows.keys() == handles and all(row[1] == 'COMPLETED' for row in rows.values()):
            return rows
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    raise ValueError('Slurm accounting did not settle to COMPLETED 0:0 within the deadline')


def one_gpu(tres):
    return 'gres/gpu=1' in tres.split(',') and 'node=1' in tres.split(',')


def verify_allocation(view, rows):
    node = (view / 'hostname.txt').read_text().strip()
    require(bool(node) and all(row[4] == node and re.fullmatch(r'(?:\d+-)?\d\d:\d\d:\d\d', row[3])
                               for row in rows.values()), 'Slurm node or elapsed time disagrees with the smoke')
    require(one_gpu(rows[JOB][5]) and one_gpu(rows[JOB][6]), 'Slurm requested or allocated TRES differs')
    start = dict(re.findall(r'(\w+)=(\S*)', (view / 'job-start.txt').read_text()))
    require(all(start.get(key) == expected for key, expected in {
        'JobId': JOB, 'JobState': 'RUNNING', 'Features': 'l40s', 'NodeList': node, 'NumNodes': '1',
        'Requeue': '0', 'Restarts': '0',
    }.items()) and one_gpu(start.get('ReqTRES', '')) and one_gpu(start.get('AllocTRES', '')),
            'Smoke job-start receipt does not show the requested single L40S allocation')


def stage(view, smoke):
    names = ('launch.json', 'submission.json', 'native_sigma_smoke.py', 'smoke.sbatch', 'inputs.sha256',
             f'job-{JOB}.log', 'hostname.txt', 'nvidia-smi.txt', 'nproc.txt', 'uptime.txt', 'job-start.txt',
             'output/smoke.json')
    names += tuple(f'output/{case}/{name}' for case in CASES
                   for name in ('result.json', 'metrics.jsonl', 'state.pt', 'best.pt'))
    for name in names:
        destination = view / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(smoke / name, destination)
    hashes = {name: digest(view / name) for name in (*names, 'sacct.txt')}
    weights = [f'output/{case}/best.pt' for case in CASES]
    (view / 'best.sha256').write_text(''.join(f'{hashes[name]}  {name}\n' for name in weights))
    hashes['best.sha256'] = digest(view / 'best.sha256')
    return hashes


def deterministic_history(history):
    return [
        {key: value for key, value in row.items()
         if not key.endswith(('_ms', '_seconds')) and key not in {'gpu_hours', 'peak_memory_gib'}}
        for row in history
    ]


def compare_persisted(output, checkout, *, native_data_sha256=None):
    import torch

    # The checkout and helper have already been checked against the pinned source.
    sys.path.insert(0, str(checkout / 'new_implementation'))
    try:
        from checkpoint import campaign_checkpoint_identity, tensor_map_sha256
    finally:
        sys.path.pop(0)

    def equal(left, right, name):
        require(type(left) is type(right), f'{name} type differs')
        if isinstance(left, torch.Tensor):
            require(left.dtype == right.dtype and torch.equal(left, right), f'{name} tensor differs')
        elif isinstance(left, dict):
            require(left.keys() == right.keys(), f'{name} keys differ')
            for key in left:
                equal(left[key], right[key], f'{name}.{key}')
        elif isinstance(left, (tuple, list)):
            require(len(left) == len(right), f'{name} length differs')
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                equal(a, b, f'{name}[{index}]')
        else:
            require(left == right, f'{name} value differs')

    def rng(value):
        return isinstance(value, torch.Tensor) and value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0

    report = read(output / 'smoke.json')
    native = native_data_sha256 is not None
    require(report['status'] == ('native-pass' if native else 'cpu-plumbing-pass'),
            'Checkpoint verification environment differs from the smoke report')
    if native:
        require(re.fullmatch(r'[0-9a-f]{64}', native_data_sha256), 'Invalid smoke training-data digest')
        fingerprint = dict(
            model=dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8, n_embd=512,
                       window_pattern='SSSL'),
            recipe=report['recipe'], seed=42, batch_size=8, world=1, suffix=True, data_sha256=native_data_sha256,
            allocation=None, multiplex=None, sigma=EMA, fast=False,
            **campaign_checkpoint_identity(None, test_enabled=False),
        )
    pairs = []
    for case in CASES:
        folder = output / case
        state = torch.load(folder / 'state.pt', weights_only=True, map_location='cpu')
        selected = torch.load(folder / 'best.pt', weights_only=True, map_location='cpu')
        result = read(folder / 'result.json')
        for field, expected in (('step', 2), ('rank', 0), ('world', 1), ('allocator_state', None)):
            equal(state[field], expected, f'{case}.{field}')
        require(rng(state['generator']) and rng(state['torch_rng']), f'{case} missing CPU or generator RNG state')
        if native:
            cuda = state['cuda_rng']
            require(isinstance(cuda, list) and len(cuda) == 1 and rng(cuda[0]), f'{case} missing one CUDA RNG state')
        extra = state['extra']
        history = deterministic_history(extra['history'])
        require([row['step'] for row in history] == [0, 1, 2], f'{case} checkpoint history steps differ')
        equal(history, deterministic_history(result['history']), f'{case}.history and result')
        equal(state['settings'], report['recipe'], f'{case}.recipe')
        equal(extra['fingerprint']['recipe'], state['settings'], f'{case}.fingerprint.recipe')
        equal(extra['fingerprint']['sigma'], EMA, f'{case}.fingerprint.sigma')
        if native:
            equal(extra['fingerprint'], fingerprint, f'{case}.fingerprint')
        equal(state['sigma'], dict(config=EMA, controller=dict(schema_version=1, position=2, blocks=history[-1]['sigma'])),
              f'{case}.sigma and final history')
        equal((extra['best_step'], extra['best']), (result['best_step'], result['best_val']), f'{case}.best selection')
        require(bool(selected) and bool(state['model']), f'{case} model or selected weights are empty')
        equal(selected, extra['best_state'], f'{case}.best.pt and checkpoint best_state')
        require(tensor_map_sha256(state['model']) == report['resume']['final_weights_sha256'],
                f'{case}.model digest differs from the smoke report')
        pairs.append((state, selected, history))
    (left, left_best, left_history), (right, right_best, right_history) = pairs
    for field in STATE_FIELDS:
        equal(left[field], right[field], field)
    for field in ('fingerprint', 'accounting_version'):
        equal(left['extra'][field], right['extra'][field], field)
    equal(left_best, right_best, 'selected weights')
    equal(left_history, right_history, 'deterministic history')
    return dict(equal_state_fields=list(STATE_FIELDS), step=2, deterministic_history_equal=True,
                selected_weights_sha256=tensor_map_sha256(left_best),
                final_weights_sha256=report['resume']['final_weights_sha256'])


def run(base, pin, *, accounting_timeout=30, precheck=False):
    view = base / f'smoke-verification-{JOB}'
    if precheck:
        try:
            require(not os.path.lexists(view), f'Verification directory already exists at {view}')
            _, inputs, _ = preflight(base, pin)
            print(json.dumps(dict(status='pass', smoke_job_id=JOB, input_bundle_sha256=pin, input_sha256=inputs)))
            return 0
        except Exception as error:
            print(error, file=sys.stderr)
            return 1

    try:
        view.mkdir(mode=0o700)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    receipt = dict(status='fail', smoke_job_id=JOB, input_bundle_sha256=pin,
                   followup_job_id=os.environ.get('SLURM_JOB_ID'))
    receipt_path = view / 'receipt.json'
    try:
        rows = accounting(view, accounting_timeout)
        context, inputs, sources = preflight(base, pin)
        checkout, data, smoke, frozen = (Path(context[key]) for key in ('checkout', 'data', 'smoke', 'frozen'))
        receipt['input_sha256'] = inputs
        artifacts = stage(view, smoke)
        receipt['artifact_sha256'] = artifacts
        for name in ('launch.json', 'submission.json', 'native_sigma_smoke.py', 'smoke.sbatch', 'inputs.sha256'):
            require(artifacts[name] == inputs[f'smoke/{name}'], f'Staged {name} differs from the bundle')
        verify_allocation(view, rows)
        report = read(view / 'output/smoke.json')
        require(report['source']['files'] == sources, 'Smoke reported a different source roster or hash')
        training_identity = read(base / TRAINING_IDENTITY)
        receipt['persisted_state'] = compare_persisted(
            view / 'output', checkout, native_data_sha256=training_identity['checkpoint_data_sha256'])
        try:
            with (view / 'independent.json').open('w') as out, redirect_stdout(out):
                reader = runpy.run_path(str(base / READER))
                reader['main'](view, checkout, base / 'followup/token-identities.json', data / 'manifest.json')
        except Exception as error:
            raise ValueError(f'verify_smoke.py failed: {type(error).__name__}: {error}') from error
        artifacts['independent.json'] = digest(view / 'independent.json')
        _, current, _ = preflight(base, pin)
        require(current == inputs and digest(smoke / 'output/smoke.json') == artifacts['output/smoke.json'],
                'Verified inputs changed before launch')
        receipt.update(status='pass', frozen_launch_status='pending')
        publish(receipt_path, receipt)

        command = [sys.executable, '-I', '-B', str(base / LAUNCHER)]
        env = {key: value for key, value in os.environ.items()
               if not key.startswith('SBATCH_') and key not in {'PYTHONOPTIMIZE', 'CUDA_VISIBLE_DEVICES'}}
        launch = subprocess.run(command, env=env, text=True, capture_output=True)
        publish(view / 'frozen-launch.json', dict(argv=command, returncode=launch.returncode,
                                                 stdout=launch.stdout, stderr=launch.stderr))
        launch.check_returncode()
        submission = frozen / 'submission.json'
        job = read(submission)['job_id']
        require(isinstance(job, str) and job.isdecimal(), 'Missing valid frozen submission receipt')
        receipt.update(frozen_launch_status='submitted', frozen_job_id=job,
                       frozen_submission_sha256=digest(submission))
        publish(receipt_path, receipt)
        print(f'Verified smoke {JOB} and submitted frozen comparison {job}')
        return 0
    except Exception as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        if receipt['status'] == 'pass':
            receipt['frozen_launch_status'] = 'failed'
        publish(receipt_path, receipt)
        print(receipt['error'], file=sys.stderr)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle_sha256')
    parser.add_argument('--precheck', action='store_true')
    options = parser.parse_args()
    require(sys.flags.isolated and not sys.flags.optimize, 'Run the pinned interpreter with -I and without optimization')
    if not options.precheck:
        require(os.environ.get('SLURM_JOB_ID', '').isdecimal(), 'Run promotion inside a Slurm job')
    raise SystemExit(run(Path(__file__).resolve().parents[1], options.bundle_sha256, precheck=options.precheck))
