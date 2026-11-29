"""Verify Track D's split measurement and process recovery on CPU or one L40S."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation'), str(ROOT / 'scripts')]
import dust
from groups import group_draw_count
from run_metrics import ALLOCATION_FIELDS, dust_update_cost
from toy import toy_data, toy_recipe, TOY_CONFIG
from verify_data import verify_data


@dataclass(frozen=True)
class Spec:
    device: str
    data_dir: str | None
    seed: int = 42
    steps: int = 3
    eval_interval: int = 2
    batch_size: int = 8
    real_eval_rows: int = 8

    def setup(self):
        if self.device == 'cpu':
            return TOY_CONFIG, toy_recipe(scale=4)
        writers = [28, 24, 12, 8, 8, 8, 8, 8]
        return dust.GPTConfig(), replace(dust.recipe('1M', 256), writers=writers, hidden=writers.copy(),
                                        hubs=[6, 6, 6, 4, 4, 4, 4, 4], embedding=10)


@dataclass(frozen=True)
class Case:
    name: str
    code: str
    policy: str | None = None
    budget: str = 'draws'
    interval: int = 0

    def allocation(self):
        if self.policy is not None:
            return dict(policy=self.policy, budget=self.budget, interval=self.interval, objective='gradient', rate=1.0)
        return None


CASES = (
    Case('hadamard-c', 'hadamard'), Case('hadamard-d0', 'hadamard', 'variance'),
    Case('rademacher-c', 'rademacher'), Case('rademacher-d0', 'rademacher', 'variance'),
    Case('variance-draws', 'hadamard', 'variance', 'draws', 1),
    Case('agreement-flops', 'hadamard', 'agreement', 'flops', 1),
)
REQUIRED_CHECKS = {
    'frozen', 'hadamard-d0', 'rademacher-d0', 'variance-draws', 'agreement-flops',
    'bad-tied-count', 'bad-next-recipe',
}
REQUIRED_EXITS = {
    'frozen': 0, 'hadamard-c': 0, 'hadamard-d0': 0, 'rademacher-c': 0, 'rademacher-d0': 0,
    'variance-draws-straight': 0, 'variance-draws-interrupted': -signal.SIGTERM,
    'variance-draws-resumed': 0, 'variance-draws-reopened': 0,
    'agreement-flops-straight': 0, 'agreement-flops-interrupted': -signal.SIGTERM,
    'agreement-flops-resumed': 0, 'agreement-flops-reopened': 0,
    'bad-tied-count': 1, 'bad-next-recipe': 1,
}
TIMERS = {'phase_seconds', 'step_host_ms', 'step_gpu_ms', 'train_seconds', 'gpu_hours', 'elapsed_seconds'}
MEMORY = {'peak_memory_gib'}
NORMALIZATION = 'raw token sums before valid-token division; variance per paired code row'


def tensor_record(tensor):
    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise FloatingPointError('non-finite tensor')
    return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=hashlib.sha256(
        value.reshape(-1).view(torch.uint8).numpy()).hexdigest())


def compare_exact(left, right, path, tensors=None):
    assert type(left) is type(right), f'{path}: {type(left).__name__} != {type(right).__name__}'
    if isinstance(left, torch.Tensor):
        try:
            expected, actual = tensor_record(left), tensor_record(right)
        except FloatingPointError as error:
            raise AssertionError(f'{path}: {error}') from error
        if expected != actual:
            delta = None
            if left.shape == right.shape:
                delta = (left.detach().cpu().double() - right.detach().cpu().double()).abs().max().item()
            raise AssertionError(f'{path}: expected {expected}, got {actual}, max_abs_diff={delta}')
        if tensors is not None:
            tensors[path] = dict(**actual, max_abs_diff=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), f'{path}: missing {left.keys() - right.keys()}, extra {right.keys() - left.keys()}'
        for key, value in left.items():
            compare_exact(value, right[key], f'{path}.{key}', tensors)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f'{path}: {len(left)} items != {len(right)} items'
        for index, (a, b) in enumerate(zip(left, right)):
            compare_exact(a, b, f'{path}[{index}]', tensors)
    elif isinstance(left, float):
        assert math.isfinite(left) and left.hex() == right.hex(), f'{path}: {left!r} != {right!r} or non-finite'
    else:
        assert left == right, f'{path}: {left!r} != {right!r}'


def expect_exit(command, log_path, *, marker=None, error=None, timeout=300):
    assert marker is None or not marker.exists(), f'Stale checkpoint marker: {marker}'
    invocation = shlex.join(command)
    print(invocation, flush=True)
    with log_path.open('x') as log:
        print(invocation, file=log, flush=True)
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                if marker is not None:
                    deadline = time.monotonic() + timeout
                    while not marker.is_file():
                        assert process.poll() is None, f'Child exited before the checkpoint marker. See {log_path}'
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(command, timeout)
                        time.sleep(0.02)
                    process.terminate()
                    assert process.wait(timeout=10) == -signal.SIGTERM, f'Child did not terminate. See {log_path}'
                else:
                    status = process.wait(timeout=timeout)
                    if error is None:
                        assert status == 0, f'Child exited {status}. See {log_path}'
                    else:
                        body = log_path.read_text().removeprefix(invocation + '\n')
                        _, header, traceback = ('\n' + body).rpartition('\nTraceback (most recent call last):\n')
                        exceptions = [line for line in traceback.splitlines() if line and not line[0].isspace()]
                        assert (status == 1 and header and traceback.startswith('  File "')
                                and exceptions == [f'ValueError: {error}']), (
                            f'Child exited {status} without the expected checkpoint error. See {log_path}')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    return dict(argv=command, pid=process.pid, exit_code=process.returncode, log=log_path.name)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def source_record(archive, expected):
    paths = [SCRIPT, ROOT / 'dust.py', ROOT / 'model.py', ROOT / 'scripts/verify_data.py',
             ROOT / 'tokenizer/tokenizer.json', *sorted((ROOT / 'new_implementation').glob('*.py'))]
    files = {str(path.relative_to(ROOT)): dust.file_hash(path) for path in paths}
    if archive is None:
        assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT), 'Use a clean Git checkout'
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        return dict(commit=commit, files=files)
    archive = archive.resolve()
    digest = dust.file_hash(archive)
    assert digest == expected, f'Source archive SHA-256 differs: {digest}'
    with tarfile.open(archive) as source:
        for name, sha in files.items():
            with source.extractfile(name) as member:
                assert hashlib.sha256(member.read()).hexdigest() == sha, f'Source archive differs at {name}'
        return dict(archive=str(archive), sha256=digest, commit=source.pax_headers.get('comment'), files=files)


def load_data(spec, config):
    if spec.data_dir is None:
        rows = toy_data()
    else:
        rows = tuple(
            dust.load_sequences(Path(spec.data_dir) / name, count, config.sequence_len)
            for name, count in zip(('train_1M.pt', 'val.pt', 'test.pt'),
                                   (dust.DEFAULT_CONFIGS['1M']['steps'] * spec.batch_size,
                                    spec.real_eval_rows, spec.real_eval_rows))
        )
    train, val, test = rows
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(spec.seed + 1))
    loaded = train[order], val, test
    identity = dict(zip(('train_unpermuted', 'train_order', 'train', 'validation', 'test'),
                        map(tensor_record, (train, order, *loaded))))
    return loaded, identity


def runtime(spec):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if spec.device == 'cuda' else 'cpu')
    result = dict(device=str(device), node=platform.node(), job=os.environ.get('SLURM_JOB_ID'),
                  python=platform.python_version(), torch=torch.__version__,
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                  matmul_precision=torch.get_float32_matmul_precision(),
                  cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                  autocast='bfloat16' if device.type == 'cuda' else None,
                  thread_environment={name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                  torch_threads=dict(intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads()))
    if device.type == 'cuda':
        assert torch.__version__ == '2.10.0+cu128' and torch.version.cuda == '12.8', result
        assert torch.cuda.device_count() == 1, 'Expected exactly one visible CUDA device'
        torch.cuda.set_device(device)
        gpu = torch.cuda.get_device_name(device)
        assert gpu == 'NVIDIA L40S' and torch.cuda.is_bf16_supported(including_emulation=False), gpu
        result.update(gpu=gpu, cuda=torch.version.cuda, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return device, result


def split_counts(settings):
    paired = {'transformer.wte.weight': settings.embedding // (2 * settings.nrep) * (2 * settings.nrep)}
    order = dust.code_length(2)
    for i, (coded, hub) in enumerate(zip(settings.writers, settings.hubs)):
        assert coded >= 2 * order and coded % order == 0
        for site in ('attn.c_proj', 'mlp.c_proj', 'mlp.c_fc'):
            paired[f'transformer.h.{i}.{site}.weight'] = coded // (2 * order) * (2 * order)
        paired[f'o@{i}'] = hub // (2 * settings.nrep) * (2 * settings.nrep)
    return paired


def model_records(model):
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    return {name: tensor_record(value) for name, value in tensors.items()}


def frozen(spec, config, settings, rows, device):
    batch = rows[:spec.batch_size].to(device)
    x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
    model = dust.make_model(config, device, spec.seed)
    initial = model_records(model)
    forward = model.forward_from
    reports = {}
    expected_counts = split_counts(settings)
    for code in dust.KINDS:
        estimates = []
        for split in (False, True):
            estimator = dust.DUST(model, settings, spec.seed, multiplex=code)
            estimator.measure_split = split
            counts = Counter()

            def count_forward(start, *args, **kwargs):
                counts[str(start)] += 1
                return forward(start, *args, **kwargs)

            try:
                with patch.object(model, 'forward_from', count_forward):
                    gradients, valid_tokens, loss = estimator.estimate(x, y)
                statistics = estimator.split_statistics()
                assert set(gradients) == dict(model.named_parameters()).keys()
                assert valid_tokens.item() == spec.batch_size * config.sequence_len
                rng = dict(perturbation=estimator.generator.get_state(), cpu=torch.get_rng_state(),
                           cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
                assert counts, 'Observed no model forwards'
                estimates.append(dict(gradients={name: value.cpu() for name, value in gradients.items()},
                                      valid_tokens=valid_tokens.item(), clean_loss=loss, rng=rng, forwards=dict(counts)))
                del gradients
                compare_exact(initial, model_records(model), f'{code}.{split}.frozen')
                assert statistics.keys() == (expected_counts.keys() if split else set()), (
                    f'{code}: unexpected split groups {statistics.keys()}')
                for name, result in statistics.items():
                    moments, paired = estimator.split[name]
                    difference, dot, norm_a, norm_b = moments.tolist()
                    assert paired == expected_counts[name], f'{code}.{name}: wrong paired row count'
                    expected = dict(draws=paired, variance=difference / paired, signal=dot / (paired / 2) ** 2,
                                    cosine=dot / math.sqrt(norm_a * norm_b) if norm_a * norm_b > 0 else 0.0)
                    compare_exact(expected, result, f'{code}.split.{name}')
            finally:
                estimator.close()
        tensors = {}
        compare_exact(*estimates, code, tensors)
        reports[code] = dict(
            tensors=tensors, forwards=estimates[1]['forwards'], loss=estimates[1]['clean_loss'],
            valid_tokens=estimates[1]['valid_tokens'], statistics=statistics,
            normalization=NORMALIZATION,
        )
    return dict(model_and_buffers=initial, codes=reports)


def worker(args):
    record = json.loads(args.specification.read_text())
    spec = Spec(**record['spec'])
    config, settings = spec.setup()
    compare_exact(record['model'], asdict(config), 'model configuration')
    compare_exact(record['recipe'], asdict(settings), 'requested recipe')
    device, environment = runtime(spec)
    print(json.dumps(environment), flush=True)
    data, identity = load_data(spec, config)
    compare_exact(record['data']['loaded'], identity, 'loaded data')
    if args.action == '_frozen':
        write_json(args.output, frozen(spec, config, settings, data[0], device))
        return
    case = next(case for case in CASES if case.name == args.case)
    if args.marker is not None:
        save, initial, marker = dust.save_state, asdict(settings), args.marker

        def pause_after_save(*args, **kwargs):
            path = save(*args, **kwargs)
            if kwargs['step'] < spec.steps and kwargs['settings'] != initial:
                marker.touch(exist_ok=False)
                while True:
                    signal.pause()
            return path

        dust.save_state = pause_after_save
    dust.train(config, settings, *data, args.output, steps=spec.steps, eval_interval=spec.eval_interval,
               seed=spec.seed, device=device, batch_size=spec.batch_size, checkpoint_interval=1,
               resume=args.resume, multiplex=case.code, allocation=case.allocation(),
               metadata=dict(spec=record['spec'], case=asdict(case), recipe=record['recipe']),
               echo=lambda line: print(line, flush=True))


def load_run(directory):
    state = torch.load(directory / 'state.pt', map_location='cpu', weights_only=True)
    rows = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines()]
    result = json.loads((directory / 'result.json').read_text())
    best = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    return state, rows, result, best


def untimed(rows):
    return [{key: value for key, value in row.items() if key not in TIMERS | MEMORY} for row in rows]


def work_totals(totals):
    return {key: value for key, value in totals.items() if not key.endswith('_seconds')}


def comparable(run, *, measure_only=False):
    state, rows, result, best = run
    extra = state['extra']
    log = extra['log']
    extra = {**extra, 'history': untimed(extra['history']), 'log': {
        'totals': work_totals(log['totals']), 'last_allocation': log['last_allocation'],
        'warmup': log['meters']['warmup'],
    }}
    state = {**state, 'extra': extra}
    if measure_only:
        del state['allocator_state']
        extra['fingerprint'] = {key: value for key, value in extra['fingerprint'].items() if key != 'allocation'}
    result = {key: value for key, value in result.items() if key != 'timing'} | {
        'history': untimed(result['history']), 'work': work_totals(result['timing']['totals']),
    }
    return dict(state=state, metrics=untimed(rows), result=result, best=best)


def check_training(run, spec, config, settings, case):
    state, rows, result, best = run
    assert state['step'] == spec.steps and [row['step'] for row in rows] == list(range(spec.steps + 1))
    expected_evals = [step for step in range(spec.steps + 1)
                      if step in (0, 1, spec.steps) or step % spec.eval_interval == 0]
    assert [row['step'] for row in rows if 'val_loss' in row] == expected_evals
    best_row = min((row for row in rows if 'val_loss' in row), key=lambda row: row['val_loss'])
    compare_exact((best_row['step'], best_row['val_loss']), (result['best_step'], result['best_val']), 'best selection')
    compare_exact(state['extra']['best_state'], best, 'best checkpoint')
    compare_exact(state['extra']['history'], result['history'], 'saved history')
    compare_exact(untimed(state['extra']['history'][1:]), untimed(rows[1:]), 'metrics history')
    assert state['optimizer']['state'] and all('momentum_buffer' in entry for entry in state['optimizer']['state'].values())
    expected = dust_update_cost(settings, config, batch=spec.batch_size, multiplex=True)
    cumulative = dict(flops=0.0, flops_executed=0.0, forward_equivalents=0.0, draws=0)
    used = settings
    for row in rows[1:]:
        if 'allocation' in row:
            used = replace(used, **row['allocation'])
        assert used.writers == used.hidden
        assert all(key >= 8 and key % 4 == 0 for key in used.writers)
        cost = dust_update_cost(used, config, batch=spec.batch_size, multiplex=True)
        for key in cumulative:
            cumulative[key] += cost[key]
        compare_exact(cumulative, {key: row[key] for key in cumulative}, f'work at step {row["step"]}')
        assert row['population'] == cost['population'] and row['direct_forwards'] == cost['direct_forwards']
        if case.budget == 'draws':
            assert cost['draws'] == expected['draws']
        else:
            assert cost['flops'] <= expected['flops']
    assert [row['step'] for row in rows if 'allocation' in row] == [1] + [
        row['step'] + 1 for row in rows[1:-1] if 'allocation_noise' in row]
    assert rows[1]['allocation'] == {name: getattr(settings, name) for name in ALLOCATION_FIELDS}
    if not case.interval:
        assert state['settings'] == asdict(settings) and all('allocation_noise' not in row for row in rows)
    if case.policy is not None:
        allocator = state['allocator_state']
        assert allocator['variance'].keys() == allocator['signal'].keys() == allocator['layout']['units'].keys()
    else:
        assert state['allocator_state'] is None
    return untimed(rows)


def footprint(directory):
    return {str(path.relative_to(directory)): dict(sha256=dust.file_hash(path), mtime_ns=path.stat().st_mtime_ns)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def check_frozen_tensor(record, path, dtype, shape, *, compared=False):
    fields = {'dtype', 'shape', 'sha256'}
    if compared:
        fields.add('max_abs_diff')
    assert isinstance(record, dict) and record.keys() == fields, f'{path}: incomplete tensor record'
    dimensions, digest = record['shape'], record['sha256']
    assert isinstance(dimensions, list) and all(type(n) is int and n > 0 for n in dimensions), path
    if shape is None:
        assert len(dimensions) == 1, f'{path}: expected a one-dimensional RNG tensor'
    else:
        assert dimensions == shape, f'{path}: expected shape {shape}, got {dimensions}'
    assert record['dtype'] == str(dtype), f'{path}: unexpected dtype {record["dtype"]}'
    assert isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'{path}: invalid SHA-256'
    if compared:
        compare_exact(0, record['max_abs_diff'], f'{path}.max_abs_diff')


def frozen_result(path, spec, config, settings):
    assert path.is_file(), 'Missing frozen proof'
    report = json.loads(path.read_text())
    assert isinstance(report, dict) and report.keys() == {'model_and_buffers', 'codes'}, 'Incomplete frozen proof'
    initial = report['model_and_buffers']
    codes = report['codes']
    assert isinstance(codes, dict) and codes.keys() == set(dust.KINDS), 'Incomplete frozen code roster'

    with torch.device('meta'):
        model = dust.GPT(config)
    if spec.device == 'cuda':
        model.transformer.wte.to(dtype=torch.bfloat16)
        model.value_embeds.to(dtype=torch.bfloat16)
    parameters = dict(model.named_parameters())
    named_tensors = parameters | dict(model.named_buffers())
    assert isinstance(initial, dict) and initial.keys() == named_tensors.keys(), 'Incomplete frozen model and buffer roster'
    for name, tensor in named_tensors.items():
        check_frozen_tensor(initial[name], f'frozen.model_and_buffers.{name}', tensor.dtype, list(tensor.shape))

    cpu_rng_shape = list(torch.get_rng_state().shape)
    rng_shapes = {'cpu': cpu_rng_shape, 'perturbation': cpu_rng_shape}
    if spec.device == 'cuda':
        rng_shapes.update({'cuda[0]': None, 'perturbation': None})
    paired = split_counts(settings)
    forwards = {str(i): (writers + hubs) // settings.nrep
                for i, (writers, hubs) in enumerate(zip(settings.writers, settings.hubs))}
    forwards['0'] += 1 + settings.embedding // settings.nrep + 2 * group_draw_count(settings, 'scalars')
    for code, case in codes.items():
        prefix = f'frozen.{code}'
        assert isinstance(case, dict) and case.keys() == {
            'tensors', 'statistics', 'forwards', 'loss', 'valid_tokens', 'normalization',
        }, f'{prefix}: incomplete case'
        compare_exact(forwards, case['forwards'], f'{prefix}.forwards')
        compare_exact(spec.batch_size * config.sequence_len, case['valid_tokens'], f'{prefix}.valid_tokens')
        assert type(case['loss']) is float and math.isfinite(case['loss']), f'{prefix}: invalid loss'
        assert case['normalization'] == NORMALIZATION, f'{prefix}: unexpected normalization'

        expected = {f'{code}.gradients.{name}': (torch.float32, list(parameter.shape))
                    for name, parameter in parameters.items()}
        expected.update({f'{code}.rng.{name}': (torch.uint8, shape) for name, shape in rng_shapes.items()})
        tensors = case['tensors']
        assert isinstance(tensors, dict) and tensors.keys() == expected.keys(), f'{prefix}: incomplete tensor roster'
        for name, (dtype, shape) in expected.items():
            check_frozen_tensor(tensors[name], f'{prefix}.tensors.{name}', dtype, shape, compared=True)

        statistics = case['statistics']
        assert isinstance(statistics, dict) and statistics.keys() == paired.keys(), f'{prefix}: incomplete split roster'
        for name, values in statistics.items():
            label = f'{prefix}.statistics.{name}'
            assert isinstance(values, dict) and values.keys() == {'draws', 'variance', 'signal', 'cosine'}, label
            compare_exact(paired[name], values['draws'], f'{label}.draws')
            for field in ('variance', 'signal', 'cosine'):
                assert type(values[field]) is float and math.isfinite(values[field]), f'{label}.{field}: invalid value'
    return path.name


def verify(args):
    spec = Spec(args.device, str(args.data_dir.resolve()) if args.data_dir else None)
    output = args.output.resolve()
    output.mkdir()
    work = args.work_dir.resolve() if args.work_dir else output / 'work'
    work.mkdir()
    config, settings = spec.setup()
    source = source_record(args.source_archive, args.source_sha256)
    data = {} if spec.data_dir is None else verify_data(
        Path(spec.data_dir), ROOT / 'tokenizer/tokenizer.json', ['train_1M.pt', 'val.pt', 'test.pt'])
    _, data['loaded'] = load_data(spec, config)
    starting_cost = dust_update_cost(settings, config, batch=spec.batch_size, multiplex=True)
    assert starting_cost['population'] == (256 if spec.device == 'cuda' else 136)
    if spec.device == 'cuda':
        assert starting_cost['draws'] == 1616
    specification = output / 'specification.json'
    write_json(specification, dict(
        spec=asdict(spec), model=asdict(config), recipe=asdict(settings), source=source, data=data,
        starting_cost=starting_cost, invocation=sys.orig_argv, cases=[dict(**asdict(case), allocation=case.allocation()) for case in CASES],
        mode='functional verification', execution='cached-suffix', checkpoint_interval=1,
        interruption='parent SIGTERM after a marker from the real atomic save_state call',
        comparisons=dict(step_timers=sorted(TIMERS), step_memory=sorted(MEMORY),
                         timing_summary='compare work totals; retain reported timers and CUDA peak memory in child logs'),
    ))
    shutil.copyfile(SCRIPT, output / SCRIPT.name)
    proof = dict(checks={}, commands={}, status='incomplete', specification_sha256=dust.file_hash(specification))
    if spec.device == 'cuda':
        proof['nvidia_smi'] = subprocess.check_output(['nvidia-smi'], text=True)

    def launch(label, path, case=None, *, resume=False, marker=None, error=None):
        action = '_frozen' if case is None else '_train'
        command = [sys.executable, '-IB', str(SCRIPT), action, str(specification), str(path)]
        if case is not None:
            command.extend(('--case', case.name))
        if resume:
            command.append('--resume')
        if marker is not None:
            command.extend(('--marker', str(marker)))
        proof['commands'][label] = expect_exit(command, output / f'{label}.log', marker=marker, error=error)

    try:
        launch('frozen', output / 'frozen.json')
        proof['checks']['frozen'] = frozen_result(output / 'frozen.json', spec, config, settings)
        for fixed, measured in zip(CASES[0:4:2], CASES[1:4:2]):
            pair = []
            for case in (fixed, measured):
                directory = work / case.name
                launch(case.name, directory, case)
                run = load_run(directory)
                check_training(run, spec, config, settings, case)
                pair.append(comparable(run, measure_only=True))
            meta = json.loads((directory / 'config.json').read_text())['adaptive_multiplexing']
            assert meta['code_kind'] == measured.code and meta['interval'] == 0
            assert meta['requested_recipe'] == meta['effective_recipe'] == asdict(settings)
            tensors = {}
            compare_exact(*pair, measured.name, tensors)
            proof['checks'][measured.name] = dict(tensors=tensors, metrics=pair[1]['metrics'], effective=meta)
        for case in CASES[4:]:
            straight, resumed = (work / f'{case.name}-{mode}' for mode in ('straight', 'resumed'))
            launch(straight.name, straight, case)
            left = load_run(straight)
            check_training(left, spec, config, settings, case)
            marker = work / f'{case.name}.ready'
            launch(f'{case.name}-interrupted', resumed, case, marker=marker)
            assert not (resumed / 'result.json').exists(), 'Interrupted process completed'
            saved = torch.load(resumed / 'state.pt', map_location='cpu', weights_only=True)
            step = saved['step']
            assert 0 < step < spec.steps and saved['settings'] != asdict(settings)
            assert 'allocation_noise' in saved['extra']['history'][-1]
            compare_exact(untimed(left[1][1:step + 1]), untimed(saved['extra']['history'][1:]), 'interrupted history')
            if case == CASES[4]:
                for label, error in (
                    ('bad-tied-count', 'The checkpoint count for coded.0 violates its minimum or quantum'),
                    ('bad-next-recipe', 'The checkpoint settings disagree with the allocation for the next step'),
                ):
                    rejected = work / label
                    shutil.copytree(resumed, rejected)
                    filename = rejected / 'state.pt'
                    original_hash = dust.file_hash(filename)
                    if label == 'bad-tied-count':
                        mapping, key = saved['allocator_state']['counts'], 'coded.0'
                    else:
                        mapping, key = saved['settings'], 'embedding'
                    original = mapping[key]
                    mapping[key] += 1
                    torch.save(saved, filename)
                    mapping[key] = original
                    before = footprint(rejected)
                    launch(label, rejected, case, resume=True, error=error)
                    compare_exact(before, footprint(rejected), f'{label} files after rejection')
                    proof['checks'][label] = dict(error=error, key=key, original=original,
                                                  mutated=original + 1, original_state_sha256=original_hash,
                                                  files=before)
            launch(resumed.name, resumed, case, resume=True)
            right = load_run(resumed)
            rows = check_training(right, spec, config, settings, case)
            compare_exact({key: saved['settings'][key] for key in ALLOCATION_FIELDS},
                          rows[step + 1]['allocation'], 'next-step saved allocation')
            tensors = {}
            compare_exact(comparable(left), comparable(right), case.name, tensors)
            before = footprint(resumed)
            launch(f'{case.name}-reopened', resumed, case, resume=True)
            after = footprint(resumed)
            for name in ('state.pt', 'best.pt', 'config.json', 'metrics.jsonl'):
                compare_exact(before[name]['sha256'], after[name]['sha256'], f'reopened {name}')
            reopened = load_run(resumed)
            compare_exact(comparable(right), comparable(reopened), f'{case.name} reopened')
            proof['checks'][case.name] = dict(
                interrupted_step=step, checkpoint_on_interrupt=dict(settings=saved['settings'], allocator=saved['allocator_state']),
                tensors=tensors, metrics=rows, reopened=dict(before=before, after=after),
                effective=json.loads((resumed / 'config.json').read_text())['adaptive_multiplexing'],
            )
        compare_exact(REQUIRED_CHECKS, set(proof['checks']), 'verification checks')
        compare_exact(REQUIRED_EXITS, {name: attempt['exit_code'] for name, attempt in proof['commands'].items()},
                      'verification commands')
        compare_exact(source, source_record(args.source_archive, args.source_sha256), 'source identity after verification')
    except Exception as error:
        proof['failure'] = str(error)
        raise
    else:
        proof['status'] = 'pass'
    finally:
        write_json(output / 'proof.json', proof)


def main():
    if not __debug__:
        raise RuntimeError('Run the verifier with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    public = commands.add_parser('verify')
    public.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    public.add_argument('--output', type=Path, required=True)
    public.add_argument('--work-dir', type=Path)
    public.add_argument('--data-dir', type=Path)
    public.add_argument('--source-archive', type=Path)
    public.add_argument('--source-sha256')
    for name in ('_frozen', '_train'):
        private = commands.add_parser(name)
        private.add_argument('specification', type=Path)
        private.add_argument('output', type=Path)
        if name == '_train':
            private.add_argument('--case', choices=[case.name for case in CASES], required=True)
            private.add_argument('--resume', action='store_true')
            private.add_argument('--marker', type=Path)
    args = parser.parse_args()
    if args.action != 'verify':
        worker(args)
        return
    if args.device == 'cuda' and not (args.data_dir and args.source_archive and args.source_sha256):
        public.error('CUDA needs --data-dir, --source-archive, and --source-sha256')
    if args.device == 'cpu' and args.data_dir:
        public.error('CPU uses the scale-4 toy data')
    if bool(args.source_archive) != bool(args.source_sha256):
        public.error('--source-archive and --source-sha256 must be paired')
    verify(args)


if __name__ == '__main__':
    main()
