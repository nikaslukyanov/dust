"""Verify the native L40S frozen adaptive multiplexing pilot."""

import argparse
from datetime import datetime
import gzip
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

from audit import ALLOCATION, COMMIT, audit_records, require, sha


JOB = '14176925'
SOURCE_SHA = 'b81c80be28f2e38697d050ef01b761249dc5c93fe20cda7ceaef4a80d097aee7'
SBATCH_SHA = '265b8c10f144fbe39cdfbfda3b4c677bd108445eb9d4fcdfbe4fa680a8a29fe3'
LAUNCH_SHA = '49dd7cae915946d059bff5aa3f084e4d07fd422a5958380fd3a784d2cb708dd3'
SOURCE_FILES_SHA = '5bfa51efaff5e65c23ed03d9860b9a1c72a056c0deaf1d751c94fb925c1e3cf4'
INVENTORY_SHA = '0e06bf0356f717433a4a921c9d04fbab104025b605d51116551e7662f3bd2b55'
BATCH = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/d-frozen-b28ea44-20261130'
ENVIRONMENT = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/b-pilot-source-b2b9e7c'
CHECKPOINT = dict(
    path='/insomnia001/home/pts2125/hpml/dust/runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt',
    sha256='cb38f3c9d6a05e572968cf263447d382e8206f2b9c82b76b955ca46de3416e1d',
)
MODEL_HASHES = (
    '082c876131cde9bfca2655b34032e302544999c7f9c3860d8e3ed63e66b089c5',
    'f9524203cc59404d53d3763e0bab9d84d79bc9c14219f7aa7f9319e06c9330ff',
)
CONFIG = dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
              n_embd=512, window_pattern='SSSL', batch_size=8)
DATA = dict(
    manifest_sha256='72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215',
    tokenizer_sha256='a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7',
    files={'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'},
    source='train_1M.pt', first_row=0, row_count=8, shape=[8, 2049], dtype='torch.int64',
    tensor_sha256='1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951',
    inputs_targets_sha256='e797916a6ed23d40ec23fc63b0658961035154839906d274bd71af9d4e681909',
)
RUNTIME = dict(
    device='cuda:0', python='3.11.5', torch='2.10.0+cu128', system='Linux', architecture='x86_64',
    torch_threads=11, gpu='NVIDIA L40S', gpu_memory_bytes=47_803_596_800, compute_capability=[8, 9],
    cuda='12.8', cuda_visible_devices='0', float32_matmul_precision='high', deterministic_algorithms=False,
    cuda_matmul_allow_tf32=True, cudnn_allow_tf32=True, cudnn_deterministic=False, cudnn_benchmark=False,
)
START_WRITERS = [28, 24, 12, 8, 8, 8, 8, 8]
INITIAL_RECIPE = dict(writers=START_WRITERS, hidden=START_WRITERS, hubs=[6, 6, 6, 4, 4, 4, 4, 4],
                      embedding=10, head=1024, local=dict(q=2, v=20, gate=6, k=12, ve=8),
                      nrep=2, lr=.25, momentum=.95, gamma=.98)
SEEDS = dict(calibration_seeds=list(range(300, 308)), evaluation_seeds=list(range(400, 408)),
             warmup_seeds=[490, 491, 492])
ALLOCATOR_MODULES = ('allocation.py', 'accounting.py', 'groups.py')
LAUNCH_MEMBERS = ('source.tar', 'native-dry-run.json', 'native-dry-run.stderr', 'slurm-test-only.txt',
                  'submission.txt', 'submission.json', 'staging.txt')
EVIDENCE_MEMBERS = ('diagnostics/manifest.json', 'diagnostics/result.json', 'd-frozen-sacct-20261130.txt',
                    'launch.json', 'inputs.sha256', 'diagnostics.sbatch', 'environment.txt',
                    f'job-{JOB}.log', 'nvidia-smi.txt')
COMPRESSED = {'source.tar', 'diagnostics/result.json', 'd-frozen-sacct-20261130.txt', 'nvidia-smi.txt'}


def read_originals(root, inventory_sha=INVENTORY_SHA):
    path = root / 'inventory.json'
    require(not path.is_symlink(), 'inventory symlink')
    inventory_bytes = path.read_bytes()
    require(sha(inventory_bytes) == inventory_sha, 'publisher inventory SHA-256')
    inventory = json.loads(inventory_bytes)
    require(inventory.keys() == {*LAUNCH_MEMBERS, *EVIDENCE_MEMBERS}, 'original inventory roster')
    filenames = {name: name + '.gz' if name in COMPRESSED else name for name in inventory}
    roster = {item.relative_to(root).as_posix() for item in root.rglob('*') if item.is_file() or item.is_symlink()}
    require(roster == {'inventory.json', *filenames.values()}, 'archive member roster')

    originals = {}
    for name, filename in filenames.items():
        item = root / filename
        require(not item.is_symlink(), f'archive symlink at {filename}')
        content = item.read_bytes()
        if name in COMPRESSED:
            require(sha(content) == inventory[name]['compressed_sha256'], f'compressed digest at {filename}')
            content = gzip.decompress(content)
        expected = dict(size=len(content), sha256=sha(content))
        require(all(inventory[name][key] == value for key, value in expected.items()), f'original digest at {name}')
        originals[name] = content
    return originals


def verify_source(originals, manifest):
    source = manifest['source']
    source_bytes = originals['source.tar']
    digests = {name: sha(originals[name]) for name in ('source.tar', 'diagnostics.sbatch', 'launch.json')}
    receipt = [f'{digest}  {name}' for name, digest in digests.items()]
    require(digests == {'source.tar': SOURCE_SHA, 'diagnostics.sbatch': SBATCH_SHA, 'launch.json': LAUNCH_SHA}
            and originals['inputs.sha256'].decode().splitlines() == receipt
            and (source['source_archive_sha256'], source['launch_sha256']) == (SOURCE_SHA, LAUNCH_SHA),
            'source or launch digest')
    files = source['files']
    require(sha(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()) == SOURCE_FILES_SHA,
            'source file roster or hashes')
    allocator_paths = {f'new_implementation/{name}' for name in ALLOCATOR_MODULES}
    modules = {}
    with tarfile.open(fileobj=io.BytesIO(source_bytes), mode='r:') as archive:
        require(archive.pax_headers.get('comment') == source['commit'] == COMMIT, 'Git tar identity')
        for name, digest in {**files, 'tokenizer/tokenizer.json': DATA['tokenizer_sha256']}.items():
            member = archive.getmember(name)
            require(member.isfile(), f'source member type at {name}')
            with archive.extractfile(member) as stream:
                content = stream.read()
            require(sha(content) == digest, f'source member digest at {name}')
            if name in allocator_paths:
                modules[Path(name).name] = content
    return modules


def verify_launch(originals, manifest, result):
    launch = json.loads(originals['launch.json'])
    require((launch['commit'], launch['source_archive_sha256'], launch['output'], launch['checkpoint_sha256'])
            == (COMMIT, SOURCE_SHA, BATCH, CHECKPOINT['sha256']), 'launch identity')
    require((manifest['mode'], manifest['seed'], manifest['data'], manifest['config'], manifest['runtime'])
            == ('l40s', 42, DATA, CONFIG, RUNTIME), 'native runtime, model configuration, or data')
    require(all(manifest[key] == value for key, value in SEEDS.items()), 'native seed streams')
    require(all(cell['initial_recipe'] == INITIAL_RECIPE
                and (cell['initial_work']['population'], cell['initial_work']['draws']) == (256, 1616)
                for cell in manifest['cells']), 'native initial recipe or work counts')
    require([state['checkpoint'] for state in result['frozen_states']] == [None, CHECKPOINT]
            and tuple(state['model_state_sha256'] for state in result['frozen_states']) == MODEL_HASHES, 'native state identities')

    python = f'{ENVIRONMENT}/.venv/baseline-cu128/bin/python'
    script = f'{BATCH}/source/scripts/adaptive_multiplex_diagnostics.py'
    argv = [
        python, script, '--data-dir', manifest['data_dir'], '--include-initialized',
        '--checkpoint', CHECKPOINT['path'], '--seed', '42',
        *(argument for phase, seeds in SEEDS.items()
          for argument in (f'--{phase.replace("_", "-")}', *map(str, seeds))),
        '--output', f'{BATCH}/diagnostics',
    ]
    require(re.fullmatch(f'/tmp/dust-d-frozen-{JOB}-[a-zA-Z0-9]+', manifest['data_dir'])
            and manifest['reproduction_argv'] == argv and manifest['cwd'] == f'{BATCH}/source', 'native command')
    require(launch['command'] == [python, '-IB', script, '--data-dir', '$scratch', *argv[4:]]
            and launch['sbatch_argv'] == [
                'sbatch', '--parsable', f'--output={BATCH}/job-%j.log', f'{BATCH}/diagnostics.sbatch',
                BATCH, ENVIRONMENT, CHECKPOINT['path'],
            ], 'launch command')
    dry_run = json.loads(originals['native-dry-run.json'])
    require(dry_run == {
        **{key: value for key, value in manifest.items() if key not in ('source', 'cwd', 'runtime', 'data')},
        'data_dir': f'{ENVIRONMENT}/data', 'reproduction_argv': [*argv[:3], f'{ENVIRONMENT}/data', *argv[4:]],
    } and not originals['native-dry-run.stderr'], 'native dry-run plan')
    require(re.fullmatch(r'sbatch: Job 14176924 to start at .+ using 8 processors on nodes \w+ in partition short\n',
                         originals['slurm-test-only.txt'].decode()), 'Slurm feasibility receipt')
    require(originals['submission.txt'].decode().strip() == JOB, 'Slurm submission ID')
    submission = json.loads(originals['submission.json'])
    require(submission == dict(
        status='submitted', job=int(JOB), source_commit=COMMIT, source_archive_sha256=SOURCE_SHA, batch=BATCH,
        cells=18, calibration_estimates=96, evaluation_estimates=144, warmup_estimates=90, gpu='one L40S',
        time_limit='01:00:00', gate=submission['gate'],
    ) and bool(submission['gate']), 'Slurm submission receipt')


def verify_job(originals, runtime):
    header, _, *rows = originals['d-frozen-sacct-20261130.txt'].decode().splitlines()
    expect = 'JobID JobName State ExitCode Start End Elapsed NodeList AllocCPUS ReqMem AllocTRES'
    require(header.split() == expect.split(), 'Slurm accounting schema')
    jobs = {row.split()[0]: dict(zip(header.split(), row.split(), strict=True)) for row in rows}
    job, overlap = jobs[JOB], jobs['14177063']
    start, end = (datetime.fromisoformat(job[key]) for key in ('Start', 'End'))
    concurrent_start = datetime.fromisoformat(overlap['Start'])
    require((job['JobName'], job['State'], job['ExitCode'], job['Elapsed'], job['ReqMem'], job['AllocCPUS'])
            == ('dust-d-fr+', 'COMPLETED', '0:0', '00:35:02', '64G', '12')
            and (end - start).total_seconds() == 2102, 'completed Slurm job')
    require(overlap['NodeList'] == job['NodeList'] == 'ins057' and overlap['State'] == 'RUNNING'
            and overlap['End'] == 'Unknown' and start < concurrent_start < end, 'shared host timing')
    require(originals['environment.txt'].decode().splitlines()[:3] == [
        f'Slurm job {JOB}', f'Allocated CPU threads {runtime["torch_threads"]}', job['NodeList'],
    ], 'job environment receipt')
    smi = originals['nvidia-smi.txt'].decode()
    require(smi.count(runtime['gpu']) == 1 and 'Driver Version: 550.54.14' in smi, 'GPU device or driver receipt')
    staged = ['source.tar: OK', 'diagnostics.sbatch: OK', 'launch.json: OK']
    require(originals['staging.txt'].decode().splitlines() == staged
            and originals[f'job-{JOB}.log'].decode().splitlines() == [*staged, f"{CHECKPOINT['path']}: OK"],
            'input and checkpoint receipts')
    return dict(node=job['NodeList'], elapsed=job['Elapsed'], start=job['Start'], end=job['End'],
                concurrent_job_id=overlap['JobID'], shared_host_seconds=(end - concurrent_start).total_seconds())


def replay_allocator(modules, cells):
    require(modules.keys() == set(ALLOCATOR_MODULES), 'frozen allocator source roster')
    options = {key: ALLOCATION[key] for key in ('interval', 'ema', 'rate')}
    adaptive = [{key: cell[key] for key in ('method', 'checkpoint', 'code', 'policy', 'initial_recipe', 'calibration')}
                for cell in cells if cell['policy']]
    with tempfile.TemporaryDirectory(prefix='dust-frozen-replay-') as directory:
        for name, content in modules.items():
            (Path(directory) / name).write_bytes(content)
        replay = Path(__file__).resolve().with_name('replay.py')
        run = subprocess.run([sys.executable, '-IB', str(replay), directory], capture_output=True, text=True,
                             input=json.dumps([adaptive, options], allow_nan=False))
    require(run.returncode == 0, f'allocator replay: {run.stderr.strip()}')


def verify_archive(root, inventory_sha=INVENTORY_SHA):
    originals = read_originals(root, inventory_sha)
    manifest = json.loads(originals['diagnostics/manifest.json'])
    result = json.loads(originals['diagnostics/result.json'])
    modules = verify_source(originals, manifest)
    verify_launch(originals, manifest, result)
    job = verify_job(originals, manifest['runtime'])
    report = audit_records(manifest, result)
    replay_allocator(modules, result['cells'])
    report['states'] = dict(zip(('initialized', '1m-backprop'), report['states'], strict=True))
    return dict(schema_version=1, status='pass', job_id=JOB, job=job, source=manifest['source'],
                data=manifest['data'], runtime=manifest['runtime'], seeds=SEEDS, allocation=ALLOCATION,
                allocator_steps_replayed=report['estimate_counts']['calibration'], **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=Path(__file__).resolve().parent / 'archive')
    args = parser.parse_args()
    try:
        print(json.dumps(verify_archive(args.archive), indent=2, allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError, AttributeError, EOFError,
            tarfile.TarError) as error:
        print(f'Verification failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
