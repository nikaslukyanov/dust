"""Verify the archived two-L40S NCCL proof using only the Python standard library."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import io
import json
from math import isfinite, prod, sqrt, ulp
from pathlib import Path
import re
import sys
import tarfile


ARCHIVE = Path(__file__).resolve().parent / 'archive'
INVENTORY_SHA = 'd8086aa3db9e728eee299e4937bf8ebd32a71dbe5f12ef3cfcdb2d2770812673'
COMMIT = '560fa73fd7be0c7faf9c279ef017b0e2b9f758fd'
SOURCE_SHA = '4f0d0ccb74a70c6caa73d4204b17a1f9e5b4376c2dd07e6064303a67d8b64d9d'
SCRIPT = 'results/distributed-validation-verification/verify_distributed.py'
REMOTE = '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129'
BATCH_DIR = f'{REMOTE}/distributed-nccl-560fa73-20261129'
RUNTIME_REPO = f'{REMOTE}/b-pilot-source-b2b9e7c'
PYTHON = f'{RUNTIME_REPO}/.venv/baseline-cu128/bin/python'
PROOF_DIR = f'{BATCH_DIR}/proof'
CHECKPOINT_DIR = f'{BATCH_DIR}/checkpoints'
DATA_DIR = '/tmp/dust-nccl-14175534-BQ51EP'
JOB, NODE = '14175534', 'ins057'
RANKS = (0, 1)
STEPS, STOPPED, BATCH, SEED = 3, 2, 2, 42
GPU_UUIDS = ('9f7e6e85-fda3-3674-4997-4e22543d9071', 'ee957e62-e667-0679-9122-bb217acbca28')
STATS = 'statistics'
CONTROLS = ('b-fixed', 'b-measure', 'd-fixed', 'd-measure')
ADAPTIVE = ('b-variance', 'b-agreement', 'd-variance', 'd-agreement')
FAULTS = {
    'bad-payload': 'Distributed checkpoint resume failed: rank 1: ValueError: Checkpoint payload hash differs',
    'failed-stage': 'Distributed checkpoint staging failed: rank 1: OSError: injected failed-stage',
    'failed-publication': 'Distributed checkpoint publication failed: rank 0: OSError: injected failed-publication',
}
EXITS = {
    **dict.fromkeys((STATS, *CONTROLS), 0),
    **{f'{case}-{phase}': code for case in ADAPTIVE
       for phase, code in (('straight', 0), ('interrupted', -15), ('resumed', 0), ('reopened', 0))},
    **dict.fromkeys(FAULTS, 1),
}
CASES = (*CONTROLS, *(f'{case}-{mode}' for case in ADAPTIVE for mode in ('straight', 'recovered')))
MODEL = dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
             n_embd=512, window_pattern='SSSL')
LAYERS = range(MODEL['n_layer'])
SCALAR_DRAWS, HEAD_SLAB, CODE_ORDER = 8, 256, 4
LOCAL_LAYERS = {key: LAYERS if key in ('q', 'v', 'k') else LAYERS[1::2]
                for key in ('q', 'v', 'gate', 'k', 've')}
GROUPS = ('writers', 'hidden', 'hubs')
START = dict(writers=[32, 32, 24, 24, 16, 16, 16, 16], hidden=[32, 32, 24, 24, 16, 16, 16, 16],
             hubs=[16, 16, 12, 12, 8, 8, 8, 8], embedding=16, head=64,
             local=dict.fromkeys(LOCAL_LAYERS, 4), nrep=2)
RECIPE = dict(START, lr=0.25, momentum=0.95, gamma=0.98)
LOADED_DATA = {
    key: dict(dtype='torch.int64', shape=shape, sha256=digest)
    for key, shape, digest in (
        ('training', [6, 2049], 'b5ee96e22c3d85e4e728421cc8497e59b46ef7826ea1537a2381db28d32c6da1'),
        ('validation', [8, 2049], '7dfa62c7dcee11b81caeceeb0ddee9306bf5acb975fe942a74399f7af75c8f88'),
        ('test', [8, 2049], 'de90d56d7e878c4c37d892e0ae530125b8e5cfb6a55d4a2a2e3bddc0c5a78c3a'),
        ('order', [488], 'ff803a4221a0ae0bb572d6239313a35a4e0f6d2afd451baebd789608ab7c004e'),
    )
}
PREPARED_DATA = dict(
    manifest_sha256='72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215',
    tokenizer_sha256='a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7',
    files={
        'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d',
        'val.pt': '8d123afe426b7789a47e7959a17f912ee58436941fa02e32bf4662373cf1e52c',
        'test.pt': 'cf7185682b3cae85d35024890f94fe6dd8192cad9122815a43fcccb6e61b9483',
    },
)
DESCRIPTOR = 'state.pt.distributed.json'
COMPACT_FILES = ('config.json', 'metrics.jsonl', 'result.json', DESCRIPTOR)
WORK = ('flops', 'flops_executed', 'forward_equivalents', 'draws')
TIMING = {'phase_seconds', 'step_host_ms', 'step_gpu_ms', 'train_seconds', 'gpu_hours',
          'elapsed_seconds', 'peak_memory_gib'}
DIGEST = re.compile(r'[0-9a-f]{64}')
GENERATION = re.compile(r'[0-9a-f]{32}')
PAYLOAD = re.compile(r'state\.pt\.([0-9a-f]{32})\.rank([01])')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def inventory(data):
    return {name: digest for digest, name in (line.split('  ', 1) for line in data.decode().splitlines())}


def check_inventory(root):
    data = (root / 'inventory.sha256').read_bytes()
    require(sha(data) == INVENTORY_SHA, 'Published inventory SHA-256 differs')
    files = inventory(data)
    actual = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
    require(actual == files.keys() | {'inventory.sha256'}, 'Published archive file roster differs')
    for name, digest in files.items():
        require(sha((root / name).read_bytes()) == digest, f'Published SHA-256 differs for {name}')


def check_source(root, record):
    require(record['commit'] == COMMIT and record['sha256'] == SOURCE_SHA
            and record['archive'] == f'{BATCH_DIR}/source.tar', 'Native source identity differs')
    with gzip.open(root / 'source.tar.gz', 'rb') as stream:
        source = stream.read()
    require(sha(source) == SOURCE_SHA, 'Uncompressed source tar SHA-256 differs')
    with tarfile.open(fileobj=io.BytesIO(source), mode='r:') as archive:
        require(archive.pax_headers.get('comment') == COMMIT, 'Embedded Git source commit differs')
        expected = {SCRIPT, 'dust.py', 'model.py', 'scripts/verify_data.py', 'tokenizer/tokenizer.json',
                    'results/adaptive-multiplexing-verification/verify_functional.py'}
        expected.update(member.name for member in archive if member.isfile()
                        and re.fullmatch(r'new_implementation/[^/]+\.py', member.name))
        require(record['files'].keys() == expected, 'Native source file roster differs')
        for name, digest in record['files'].items():
            with archive.extractfile(name) as member:
                require(sha(member.read()) == digest, f'Native source file hash differs for {name}')
    require(record['files']['tokenizer/tokenizer.json'] == PREPARED_DATA['tokenizer_sha256'],
            'Native source tokenizer differs from the prepared data')


def case_options(case):
    track, method = case.split('-')
    options = None if method == 'fixed' else dict(
        policy='agreement' if method == 'agreement' else 'variance',
        interval=0 if method == 'measure' else 1, budget='flops' if method == 'agreement' else 'draws',
        objective='gradient', rate=1.0,
    )
    return dict(code='hadamard' if track == 'd' else None, options=options)


def check_launch(root, specification, proof):
    original = inventory((root / 'inputs.sha256').read_bytes())
    require(original == {
        'source.tar': SOURCE_SHA,
        **{name: sha((root / name).read_bytes()) for name in ('verify.sbatch', 'launch.json')},
    }, 'Native input SHA-256 inventory differs')
    launch = json.loads((root / 'launch.json').read_bytes())
    expected_launch = dict(
        commit=COMMIT, source_archive_sha256=SOURCE_SHA, batch=BATCH_DIR, runtime_repo=RUNTIME_REPO,
        sbatch_argv=['sbatch', '--parsable', f'--output={BATCH_DIR}/job-%j.log',
                     f'{BATCH_DIR}/verify.sbatch', BATCH_DIR, RUNTIME_REPO, SOURCE_SHA],
        gpus=2, gpu='L40S', backend='nccl', world=2, steps=STEPS, batch_per_rank=BATCH,
        model='8 layers, width512, sequence2048', launches=24, expected_child_exits=48,
    )
    require({key: launch.get(key) for key in expected_launch} == expected_launch, 'Native launch arguments differ')
    protocol = dict(
        backend='nccl', data_dir=DATA_DIR, loaded_data=LOADED_DATA, prepared_data=PREPARED_DATA,
        world=2, steps=STEPS, batch=BATCH, seed=SEED, checkpoint_interval=STOPPED, interrupted_step=STOPPED,
        child_timeout_seconds=480, model=MODEL, recipe=RECIPE,
        cases={case: case_options(case) for case in (*CONTROLS, *ADAPTIVE)}, expected_exit_codes=EXITS,
        invocation=[PYTHON, '-IB', SCRIPT, '--backend', 'nccl', '--data-dir', DATA_DIR,
                    '--output', PROOF_DIR, '--work-dir', CHECKPOINT_DIR,
                    '--source-archive', f'{BATCH_DIR}/source.tar', '--source-sha256', SOURCE_SHA],
    )
    require({k: v for k, v in specification.items() if k != 'source'} == protocol,
            'Native experiment specification differs')
    require(proof['specification_sha256'] == sha((root / 'proof/specification.json').read_bytes()),
            'Native specification SHA-256 differs')


def check_receipts(root):
    require((root / 'submission.txt').read_text().strip() == JOB, 'Slurm submission job differs')
    with (root / 'sacct.txt').open() as stream:
        rows = list(csv.DictReader(stream, delimiter='|'))
    require(len(rows) == 1, 'Slurm accounting row count differs')
    job = rows[0]
    require((job['JobID'], job['JobName'], job['NodeList'], job['State'], job['ExitCode'], job['Elapsed']) ==
            (JOB, 'dust-nccl-proof', NODE, 'COMPLETED', '0:0', '00:04:29'), 'Slurm accounting outcome differs')
    require(datetime.fromisoformat(job['End']) - datetime.fromisoformat(job['Start']) == timedelta(seconds=269)
            and set(job['AllocTRES'].split(',')) ==
            {'billing=24', 'cpu=24', 'gres/gpu:l40s=2', 'gres/gpu=2', 'mem=128G', 'node=1'},
            'Slurm allocation differs')
    require((root / 'environment.txt').read_text().splitlines()[:3] ==
            [f'Slurm job {JOB}', 'Allocated CPU threads 24', NODE], 'Slurm node environment differs')
    require((root / f'job-{JOB}.log').read_text().splitlines() ==
            ['source.tar: OK', 'verify.sbatch: OK', 'launch.json: OK'], 'Native input hash receipt differs')
    nvidia_smi = (root / 'nvidia-smi.txt').read_text()
    require('Driver Version: 550.54.14' in nvidia_smi
            and re.findall(r'\|\s+(\d)\s+NVIDIA L40S', nvidia_smi) == ['0', '1'],
            'Native NVIDIA driver or GPU receipt differs')
    return job


def process_case(label):
    if label == STATS:
        return '', CHECKPOINT_DIR
    if label in CONTROLS:
        return label, f'{CHECKPOINT_DIR}/{label}'
    case = 'd-variance' if label in FAULTS else label.rsplit('-', 1)[0]
    target = label if label.endswith('-straight') else f'{case}-recovered'
    return case, f'{CHECKPOINT_DIR}/{target}'


def process_log(root, label, rank):
    return (root / 'proof' / f'{label}.rank{rank}.log').read_text()


def check_processes(root, proof):
    require(proof['status'] == 'complete', 'Recorded native proof status is incomplete')
    require(proof['commands'].keys() == EXITS.keys(), 'Native launch roster differs')
    require(proof['checks'].keys() == {STATS, 'b-control', 'd-control', *ADAPTIVE, *FAULTS},
            'Native check roster differs')
    require(proof['nvidia_smi'].splitlines() ==
            [f'GPU {rank}: NVIDIA L40S (UUID: GPU-{GPU_UUIDS[rank]})' for rank in RANKS],
            'Native GPU UUID roster differs')
    counts, pids = Counter(), set()
    for label, ranks in proof['commands'].items():
        require([row['rank'] for row in ranks] == list(RANKS), f'{label}: rank roster differs')
        case, directory = process_case(label)
        for rank, row in enumerate(ranks):
            name = f'{label}.rank{rank}'
            require(row['argv'] == [PYTHON, '-IB', f'{BATCH_DIR}/source/{SCRIPT}', '_rank',
                                    f'{PROOF_DIR}/specification.json', PROOF_DIR, directory, label, case, str(rank)]
                    and row['log'] == f'{name}.log', f'{name}: child invocation differs')
            pid = row['pid']
            require(type(pid) is int and pid > 0 and pid not in pids, f'{name}: invalid child PID')
            pids.add(pid)
            require(type(row['exit_code']) is int and row['exit_code'] == EXITS[label], f'{name}: wrong exit code')
            counts[row['exit_code']] += 1
            runtime = dict(
                backend='nccl', device=f'cuda:{rank}', node=NODE, job=JOB, local_rank=rank, rank=rank, world=2,
                python='3.11.5', torch='2.10.0+cu128', cuda='12.8', cuda_visible_devices='0,1',
                thread_environment={'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}, intra_op=1, inter_op=1,
                deterministic=True, matmul_precision='high', cublas_workspace_config=':4096:8',
                gpu='NVIDIA L40S', gpu_uuid=GPU_UUIDS[rank],
            )
            require(row['runtime'] == runtime == json.loads((root / 'proof' / f'{name}.runtime.json').read_bytes()),
                    f'{name}: runtime differs')
            log = process_log(root, label, rank)
            if label in FAULTS:
                require(any(line.startswith(f'[rank{rank}]: ValueError: {FAULTS[label]}')
                            for line in log.splitlines()), f'{name}: expected fault is absent')
            elif EXITS[label] == -15:
                require((root / 'proof' / f'{name}.ready').read_bytes() == b''
                        and (root / 'proof' / f'{label}.rendezvous').stat().st_size > 0,
                        f'{name}: missing committed interruption markers')
            elif label.endswith('-reopened'):
                require(log == '', f'{name}: completed reopen emitted output')
    return counts


def check_statistics(root, recorded):
    left, right = (1, 2, 3, 0), (2, 0, 1, 4)
    dot = sum(a * b for a, b in zip(left, right))
    norms = (sum(value * value for value in half) for half in (left, right))
    pairs = 4
    expected = dict(
        stats={'writer': dict(variance=sum((a - b) ** 2 for a, b in zip(left, right)) / (2 * pairs),
                              signal=dot / (2 * (pairs / 2) ** 2),
                              cosine=dot / sqrt(prod(norms)), draws=2 * pairs)},
        vector_mean=[(1 + 3) / 2, (4 + 6) / 2],
    )
    require(recorded == expected, 'Recorded known-answer pooled statistics differ')
    for rank in RANKS:
        actual = json.loads((root / 'proof' / f'{STATS}.rank{rank}.json').read_bytes())
        require(actual == expected, f'Rank {rank}: known-answer pooled statistics differ')
    return expected


def read_compact(root):
    index_name = 'compact-checkpoints.sha256.json'
    expected = {f'checkpoints/{case}/{name}' for case in CASES for name in COMPACT_FILES}
    with tarfile.open(root / 'compact-checkpoints.tar.gz', 'r:gz') as archive:
        members = archive.getmembers()
        require(len(members) == len(expected) + 1 and {info.name for info in members} == expected | {index_name}
                and all(info.isfile() for info in members), 'Compact checkpoint file roster differs')
        bundle = {}
        for info in members:
            with archive.extractfile(info) as stream:
                bundle[info.name] = stream.read()
    native = json.loads(bundle.pop(index_name))
    require(native.keys() == expected, 'Native compact SHA-256 inventory roster differs')
    for name, data in bundle.items():
        require(native[name] == dict(sha256=sha(data), bytes=len(data)), f'Native compact SHA-256 differs for {name}')
    return bundle, {member.name: member.mtime for member in members if member.name in expected}


def attention_flops(window, executed):
    length, width = MODEL['sequence_len'], MODEL['n_embd']
    pairs = length ** 2 if executed else sum(min(query, window) + 1 for query in range(length))
    return 4 * BATCH * width * pairs


def flop_terms(executed):
    length, width = MODEL['sequence_len'], MODEL['n_embd']
    tokens = BATCH * length
    pattern = MODEL['window_pattern']
    windows = [length if pattern[layer % len(pattern)] == 'L' else length // 2 for layer in LAYERS]
    windows[-1] = length
    attention = [attention_flops(window, executed) for window in windows]
    projections = 2 * tokens * 4 * width ** 2
    mlp = 2 * tokens * 8 * width ** 2
    block = [projections + mlp + cost for cost in attention]
    head = 2 * tokens * width * MODEL['vocab_size']
    suffix = [sum(block[layer:]) + head for layer in LAYERS]
    return attention, head, suffix


def flop_total(settings, direct, executed):
    attention, head, suffix = flop_terms(executed)
    local = sum((settings['local'][group] + len(RANKS)) * attention[layer]
                for group, layers in LOCAL_LAYERS.items() for layer in layers)
    direct_cost = sum(count * cost for count, cost in zip(direct, suffix))
    full_passes = settings['embedding'] + 2 * SCALAR_DRAWS + 1
    head_slab_cost = settings['head'] * head * HEAD_SLAB // MODEL['vocab_size']
    return direct_cost + full_passes * suffix[0] + head_slab_cost + local, suffix[0]


def update_cost(settings, coded):
    population = sum(sum(settings[group]) for group in GROUPS) + settings['embedding']
    direct = [w + hub + (0 if coded else h)
              for w, h, hub in zip(*(settings[group] for group in GROUPS))]
    local_draws = sum(settings['local'][group] * len(layers) for group, layers in LOCAL_LAYERS.items())
    needed, clean = flop_total(settings, direct, False)
    executed, _ = flop_total(settings, direct, True)
    return dict(flops=needed, flops_executed=executed, forward_equivalents=needed / clean,
                draws=population + local_draws + settings['head'] + SCALAR_DRAWS, population=population,
                direct_forwards=sum(direct) + settings['embedding'])


def check_allocation(case, settings, coded):
    require(settings.keys() == START.keys()
            and all(settings[name] == START[name] for name in ('head', 'local', 'nrep')),
            f'{case}: fixed allocation fields differ')
    require(all(len(settings[group]) == len(LAYERS) for group in GROUPS), f'{case}: allocation layer count differs')
    draws = [settings['embedding'], *(draw for group in GROUPS for draw in settings[group])]
    quantum = len(RANKS) * settings['nrep']
    require(all(type(draw) is int and draw >= quantum and draw % quantum == 0 for draw in draws),
            f'{case}: illegal two-rank draw allocation')
    if coded:
        coded_quantum = len(RANKS) * CODE_ORDER
        require(settings['writers'] == settings['hidden']
                and all(draw >= 2 * coded_quantum and draw % coded_quantum == 0 for draw in settings['writers']),
                f'{case}: illegal two-rank Hadamard allocation')


def positive_loss(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def check_history(case, rows):
    require([row['step'] for row in rows] == list(range(STEPS + 1)), f'{case}: metric step sequence differs')
    require(all(positive_loss(row['val_loss']) for row in rows)
            and all(positive_loss(row['train_loss']) for row in rows[1:]), f'{case}: invalid recorded loss')
    require(all(rows[0][key] == 0 for key in WORK), f'{case}: nonzero initial work')
    require(rows[1]['allocation'] == START, f'{case}: initial allocation differs')
    coded = case.startswith('d-')
    budget = 'flops' if case.endswith('-agreement') else 'draws'
    cap = update_cost(START, coded)[budget]
    active, totals = START, dict.fromkeys(WORK, 0)
    for step, row in enumerate(rows[1:], 1):
        require(('allocation' in row) == (step == 1 or 'allocation_noise' in rows[step - 1]),
                f'{case}: allocation transition differs at step {step}')
        if 'allocation' in row:
            active = row['allocation']
            check_allocation(case, active, coded)
        cost = update_cost(active, coded)
        require(cost[budget] <= cap if budget == 'flops' else cost[budget] == cap,
                f'{case}: {budget} budget differs at step {step}')
        for key in WORK:
            totals[key] += cost[key]
        require(all(row[key] == total for key, total in totals.items())
                and all(row[key] == cost[key] for key in ('population', 'direct_forwards')),
                f'{case}: work at step {step} differs')
    require(('allocation' in rows[2] or 'allocation' in rows[3]) == (case in ADAPTIVE),
            f'{case}: unexpected reallocation behavior')
    return totals


def check_descriptor(record, step, label):
    generation = record['generation']
    require(record.keys() == {'version', 'generation', 'world', 'step', 'files'}
            and (record['version'], record['world'], record['step']) == (1, 2, step)
            and GENERATION.fullmatch(generation), f'{label}: invalid descriptor header')
    require(len(record['files']) == len(RANKS), f'{label}: descriptor rank count differs')
    digests = {}
    for rank, item in enumerate(record['files']):
        name = f'state.pt.{generation}.rank{rank}'
        require(item.keys() == {'name', 'sha256'} and item['name'] == name and DIGEST.fullmatch(item['sha256']),
                f'{label}: invalid descriptor rank {rank}')
        digests[name] = item['sha256']
    require(len(set(digests.values())) == len(RANKS), f'{label}: descriptor rank payload hashes match')
    return digests


def check_config(case, config):
    definition = case_options(case)
    expected = dict(case=definition, backend='nccl', recipe=RECIPE, data=LOADED_DATA)
    policy = definition['options']
    if definition['code'] and policy:
        expected['reward_centering'] = {
            'coded': 'code-column mean over the full code sequence',
            'uncoded_direct': 'per-token local draw-chunk mean, skipped at nrep=1',
            'rescaling': False,
        }
        _, _, suffix = flop_terms(False)
        flops = policy['budget'] == 'flops'
        units = {f'coded.{layer}': dict(members=[f'writers.{layer}', f'hidden.{layer}'],
                                     quantum=8, minimum=16, cost=suffix[layer] if flops else 2)
                 for layer in LAYERS}
        if flops:
            units.update({f'hubs.{layer}': dict(members=[f'hubs.{layer}'], quantum=4, minimum=8,
                                               cost=suffix[layer]) for layer in LAYERS})
        units['embedding'] = dict(members=['embedding'], quantum=4, minimum=8, cost=suffix[0] if flops else 1)
        counts = dict(zip((f'coded.{layer}' for layer in LAYERS), START['writers']))
        counts.update({f'hubs.{layer}': count for layer, count in enumerate(START['hubs'])})
        counts['embedding'] = START['embedding']
        expected['adaptive_multiplexing'] = dict(
            code_order=CODE_ORDER, budget=sum(counts[key] * unit['cost'] for key, unit in units.items()),
            budget_kind=policy['budget'], units=units, code_kind='hadamard',
            requested_recipe=RECIPE, effective_recipe=RECIPE,
            policy=policy['policy'], interval=policy['interval'], ema=0.7, rate=policy['rate'],
            objective=policy['objective'],
            measurement={'coded_halves': 'equal numbers of complete code sequences',
                         'variance': 'row-equivalent', 'signal': 'squared norm of the mean',
                         'normalization': 'raw token sums before valid-token division'},
        )
    require(config == expected, f'{case}: compact configuration differs')


def check_result(name, rows, result):
    history = [dict(step=0, val_loss=rows[0]['val_loss']), *rows[1:]]
    best = min(history, key=lambda row: row['val_loss'])
    require(result['history'] == history
            and (result['best_step'], result['best_val']) == (best['step'], best['val_loss'])
            and positive_loss(result['test_at_best_val']), f'{name}: result history or loss differs')
    require(all(result['timing']['totals'][key] == rows[-1][key] for key in (*WORK, 'train_seconds')),
            f'{name}: result totals differ')


def check_log_history(root, name, rows, result):
    if name.endswith('-recovered'):
        case = name.removesuffix('-recovered')
        labels = (f'{case}-interrupted', f'{case}-resumed')
        best = min(row['val_loss'] for row in rows[:STOPPED + 1])
        resume = f'Resuming {CHECKPOINT_DIR}/{name} at step {STOPPED} of {STEPS}, best val {best:.4f}'
        require(all(resume in process_log(root, labels[-1], rank).splitlines() for rank in RANKS),
                f'{name}: missing step-{STOPPED} resume receipt')
    else:
        labels = (name,)
    lines = [line for label in labels for line in process_log(root, label, 0).splitlines()]
    require([json.loads(line) for line in lines if line.startswith('{')] == rows,
            f'{name}: rank 0 log and metrics differ')
    require(lines[-1] == f'Best validation: {result["best_val"]:.4f} (step {result["best_step"]}); '
            f'test: {result["test_at_best_val"]:.4f}', f'{name}: rank 0 loss summary differs')


def check_footprint(label, files):
    require(all(entry.keys() == {'sha256', 'mtime_ns'} and DIGEST.fullmatch(entry['sha256'])
                and type(entry['mtime_ns']) is int and entry['mtime_ns'] > 0 for entry in files.values()),
            f'{label}: invalid file footprint')
    return {name: entry['sha256'] for name, entry in files.items()}


def check_recovery(case, record, straight, recovered, bundle, mtimes):
    require(record.keys() == {'straight', 'stopped', 'resumed', 'totals', 'files'}
            and record['straight'] == straight['descriptor'] and record['resumed'] == recovered['descriptor'],
            f'{case}: recorded recovery descriptor differs')
    stopped = check_descriptor(record['stopped'], STOPPED, case)
    resumed = check_descriptor(record['resumed'], STEPS, case)
    require(len({record[phase]['generation'] for phase in ('straight', 'stopped', 'resumed')}) == 3,
            f'{case}: reused checkpoint generation')
    require(record['totals'] == straight['work'] == recovered['work'], f'{case}: recovered work differs')
    path = f'checkpoints/{case}-recovered'
    files = record['files']
    digests = check_footprint(case, files)
    expected = {**stopped, **resumed, **{name: sha(bundle[f'{path}/{name}']) for name in COMPACT_FILES}}
    require(all(digests.get(name) == digest for name, digest in expected.items()),
            f'{case}: completed reopen footprint hash differs')
    require(all(abs(mtimes[f'{path}/{name}'] - files[name]['mtime_ns'] / 1e9) <= ulp(mtimes[f'{path}/{name}'])
                for name in COMPACT_FILES), f'{case}: completed reopen footprint timestamp differs')
    extras = digests.keys() - expected.keys() - {'best.pt'}
    require('best.pt' in digests and all(PAYLOAD.fullmatch(name) for name in extras),
            f'{case}: completed reopen footprint roster differs')
    if case == 'd-variance':
        generations = {}
        for name in extras:
            generation, rank = PAYLOAD.fullmatch(name).groups()
            generations.setdefault(generation, set()).add(rank)
        require(sorted(sorted(ranks) for ranks in generations.values()) == [['0'], ['0', '1']],
                f'{case}: failed writes did not leave the expected unpublished payloads')
    else:
        require(not extras, f'{case}: unexpected unpublished payloads')


def check_faults(checks, bundle):
    stopped = checks['d-variance']['stopped']
    payloads = check_descriptor(stopped, STOPPED, 'faults')
    committed = {**payloads, DESCRIPTOR: sha((json.dumps(stopped) + '\n').encode())}
    for label in ('failed-stage', 'failed-publication'):
        require(checks[label] == committed, f'{label}: preserved committed generation differs')
    record = checks['bad-payload']
    corrupted = check_footprint('bad-payload', record)
    bad_rank = dict(stopped['files'][1], sha256='0' * 64)
    bad_descriptor = dict(stopped, files=[stopped['files'][0], bad_rank])
    path = 'checkpoints/d-variance-recovered'
    prefix = b''.join(bundle[f'{path}/metrics.jsonl'].splitlines(keepends=True)[:STOPPED + 1])
    require('best.pt' in corrupted and corrupted == {
        **payloads, DESCRIPTOR: sha((json.dumps(bad_descriptor, indent=2) + '\n').encode()),
        'best.pt': corrupted['best.pt'], 'config.json': sha(bundle[f'{path}/config.json']),
        'metrics.jsonl': sha(prefix),
    }, 'bad-payload: stopped-run footprint differs')
    final = checks['d-variance']['files']
    require(all(record[name] == final[name] for name in ('config.json', *payloads)),
            'bad-payload: stopped payload fingerprint differs from final footprint')


def untimed(rows):
    return [{key: value for key, value in row.items() if key not in TIMING} for row in rows]


def check_cases(root, checks, bundle, mtimes):
    runs = {}
    for name in CASES:
        case = name if name in CONTROLS else name.rsplit('-', 1)[0]
        path = f'checkpoints/{name}'
        config, metrics, result, descriptor = (bundle[f'{path}/{file}'] for file in COMPACT_FILES)
        check_config(case, json.loads(config))
        rows = [json.loads(line) for line in metrics.splitlines()]
        work = check_history(case, rows)
        result = json.loads(result)
        check_result(name, rows, result)
        check_log_history(root, name, rows, result)
        descriptor = json.loads(descriptor)
        check_descriptor(descriptor, STEPS, name)
        runs[name] = dict(descriptor=descriptor, work=work, history=untimed(rows),
                          best_val=result['best_val'], best_step=result['best_step'],
                          test_at_best_val=result['test_at_best_val'])

    def compare(left, right):
        require({k: v for k, v in runs[left].items() if k != 'descriptor'} ==
                {k: v for k, v in runs[right].items() if k != 'descriptor'},
                f'{left} and {right}: untimed history or losses differ')

    for track in ('b', 'd'):
        fixed, measured = f'{track}-fixed', f'{track}-measure'
        compare(fixed, measured)
        require(checks[f'{track}-control'] == {name: runs[name]['descriptor'] for name in (fixed, measured)},
                f'{track}: recorded control descriptors differ')
    for case in ADAPTIVE:
        straight, recovered = f'{case}-straight', f'{case}-recovered'
        compare(straight, recovered)
        check_recovery(case, checks[case], runs[straight], runs[recovered], bundle, mtimes)
    check_faults(checks, bundle)
    return {name: {k: v for k, v in run.items() if k not in ('history', 'descriptor')} for name, run in runs.items()}


def verify(root):
    check_inventory(root)
    specification = json.loads((root / 'proof/specification.json').read_bytes())
    proof = json.loads((root / 'proof/proof.json').read_bytes())
    check_source(root, specification['source'])
    check_launch(root, specification, proof)
    job = check_receipts(root)
    counts = check_processes(root, proof)
    checks = proof['checks']
    statistics = check_statistics(root, checks[STATS])
    bundle, mtimes = read_compact(root)
    cases = check_cases(root, checks, bundle, mtimes)
    return dict(
        status='verified', job=JOB, node=NODE, slurm_state=job['State'], slurm_exit=job['ExitCode'],
        slurm_elapsed=job['Elapsed'], source_commit=COMMIT, source_sha256=SOURCE_SHA, inventory_sha256=INVENTORY_SHA,
        backend='nccl', gpu_uuids=list(GPU_UUIDS), launches=len(proof['commands']), children=sum(counts.values()),
        exits={str(code): counts[code] for code in (0, -15, 1)}, compact_records=len(bundle), statistics=statistics,
        cases=cases, native_status=proof['status'], native_checks=list(checks),
        native_tensor_assertions='recorded by the native verifier; tensor payloads were not archived or reloaded locally',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=ARCHIVE)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.archive), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, tarfile.TarError) as error:
        sys.exit(f'NCCL archive verification failed: {error}')


if __name__ == '__main__':
    main()
