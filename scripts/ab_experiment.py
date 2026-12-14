"""Run matched training experiments and summarize paired seed results."""
import argparse
import fcntl
import hashlib
import json
import os
import pickle
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dust import (  # noqa: E402
    GPTConfig, Recipe, atomic_write_text, data_hash, evaluate, load_sequences, make_model, train,
)
from checkpoint import ResumePayload, read_metrics_prefix  # noqa: E402
from cuda_cutoff import CAP_FILE  # noqa: E402
from new_implementation.native_gpu import (  # noqa: E402
    CUDA_VERSION, DEFAULT_GPU, TORCH_VERSION, expected_gpu_for, gpu_mode, is_native, validate_cuda_runtime,
)
from toy import toy_data, toy_sequences  # noqa: E402
from ab_results import (  # noqa: E402
    backprop_config, check_checkpoint_identity, check_checkpoint_progress, check_history, check_records,
    dust_config, fingerprint, summarize_campaign, validate_backprop_result, validate_result,
)
from campaign_matrix import (  # noqa: E402,F401
    B_OPTIMIZER, C_RETUNE, CAMPAIGN_SEEDS, D_TRAINING, DEFAULT_SEEDS, P1_SIGMA, TEN_MILLION_CONTROLS, WARMUP_STEPS,
    campaign_plan, data_files, experiment_plan, validate_seeds,
)
from verify_data import sha256, verify_data  # noqa: E402

DATA_FILES = data_files()
SOURCE_FILES = (
    'dust.py', 'model.py', 'requirements.txt', 'scripts/ab_experiment.py', 'scripts/ab_results.py',
    'scripts/campaign_matrix.py', 'scripts/check_baseline_results.py', 'scripts/verify_data.py', 'scripts/launch_ab.py',
    'scripts/ab_gpu.sbatch', 'scripts/setup_baseline_gpu.sbatch', 'scripts/optimizer_selection.py',
    *(f'new_implementation/{name}.py' for name in
      ('accounting', 'allocation', 'checkpoint', 'groups', 'multiplexing', 'run_metrics', 'toy', 'tracking',
       'sigma_control', 'learned_baseline', 'cuda_cutoff', 'native_gpu')),
)
BACKPROP_FILES = ('config.json', 'metrics.jsonl', 'result.json', 'best.pt')
RESULT_FILES = (*BACKPROP_FILES, 'state.pt')
TRAINER_TEMP_FILES = ('config.json.tmp', 'metrics.jsonl.tmp', 'result.json.tmp', 'state.pt.tmp')


def selected_plan(toy, seeds=None, steps=None, checkpoint_interval=None, *, matrix=None, sigma_evidence=None):
    if matrix != P1_SIGMA and sigma_evidence is not None:
        raise ValueError('Frozen sigma evidence requires the p1-sigma matrix')
    if matrix is None:
        return experiment_plan(toy, DEFAULT_SEEDS if seeds is None else seeds, steps, checkpoint_interval)

    plan = campaign_plan(matrix, toy=toy, sigma_evidence=sigma_evidence)
    settings = plan['settings']
    if ((seeds is not None and list(seeds) != plan['seeds'])
            or (steps is not None and steps != settings['steps'])
            or (checkpoint_interval is not None and checkpoint_interval != settings['checkpoint_interval'])):
        raise ValueError(f'{matrix} fixes the seeds, steps, and checkpoint interval')
    return plan


def launch_plan(launch):
    if 'matrix' not in launch:
        return selected_plan(False, seeds=launch['seeds'])
    if launch['matrix'] not in tuple(CAMPAIGN_SEEDS):
        raise ValueError('Launch has an unknown campaign matrix')
    evidence = launch.get('sigma_evidence')
    if launch['matrix'] == P1_SIGMA and (not evidence or evidence['decision'] != 'pass'):
        raise ValueError('Native P1 training requires a passing frozen gate')
    plan = selected_plan(False, matrix=launch['matrix'], sigma_evidence=evidence)
    if fingerprint(launch['seeds']) != fingerprint(plan['seeds']):
        raise ValueError('Launch seeds differ from the plan')
    return plan


def add_experiment_options(parser):
    parser.add_argument('--toy', action='store_true', help='Use synthetic data and a small CPU model.')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--matrix', choices=CAMPAIGN_SEEDS, help='Use a sealed campaign plan.')
    parser.add_argument('--steps', type=int, help='Limit the toy run to 4–40 steps (default: 5).')
    parser.add_argument('--checkpoint-interval', type=int, help='Save state every N steps and at the end.')
    parser.add_argument('--sigma-evidence', type=Path, help='Completed frozen sigma experiment directory.')


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, allow_nan=False) + '\n')


def frozen_sigma_source_names():
    from gpu_diagnostics import SOURCE_FILES as diagnostic_files
    from sigma_experiment import SOURCE_FILES as sigma_files

    return (*diagnostic_files, *sigma_files)


def source_identity(commit, matrix=None):
    files = (*SOURCE_FILES, 'baselines/backprop.py') if matrix in TEN_MILLION_CONTROLS else SOURCE_FILES
    if matrix == P1_SIGMA:
        files = tuple(dict.fromkeys((*files, *frozen_sigma_source_names())))
    return dict(commit=commit, files={name: sha256(ROOT / name) for name in files})


def source_commit():
    if not (ROOT / '.git').exists():
        return None
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def actual_runtime(toy, *, pilot=False, expected_gpu=None):
    runtime = dict(
        device='cpu' if toy else 'cuda:0', python=platform.python_version(), torch=str(torch.__version__),
        system=platform.system(), architecture=platform.machine(), torch_threads=torch.get_num_threads(),
    )
    if not toy:
        target = DEFAULT_GPU if expected_gpu is None else expected_gpu
        gpu_mode(target)
        count = torch.cuda.device_count()
        if count != 1:
            raise ValueError('The GPU campaign requires exactly one visible CUDA GPU')
        torch.cuda.set_device(0)
        gpu = torch.cuda.get_device_properties(0)
        runtime.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory,
                       compute_capability=list(torch.cuda.get_device_capability(0)), cuda=torch.version.cuda)
        capabilities = dict(gpus=count, bf16_supported=torch.cuda.is_bf16_supported(including_emulation=False))
        validate_cuda_runtime(dict(runtime, **capabilities), target)
        if expected_gpu is not None:
            runtime.update(capabilities)
    if pilot:
        runtime.update(
            matmul_precision=torch.get_float32_matmul_precision(), autocast=None if toy else 'bfloat16',
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        if not toy:
            runtime.update(cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                           cudnn_deterministic=torch.backends.cudnn.deterministic,
                           cudnn_benchmark=torch.backends.cudnn.benchmark,
                           cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    return runtime


def verified_data(directory, matrix=None):
    if directory is None:
        raise ValueError('The GPU campaign requires --data-dir')
    return verify_data(directory, ROOT / 'tokenizer/tokenizer.json', data_files(matrix))


def seed_order(seed, count):
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed + 1))


def tensor_identity(tensor):
    return dict(shape=list(tensor.shape), sha256=data_hash(tensor))


def loaded_data_identity(manifest, rows):
    tensors = {name: tensor_identity(tensor) for name, tensor in zip(('train', 'validation', 'test'), rows)
               if tensor is not None}
    training, validation, _ = rows
    orders = {str(seed): seed_order(seed, len(training)) for seed in manifest['seeds']}
    return dict(tensors=tensors,
                orders={seed: tensor_identity(order) for seed, order in orders.items()},
                training_validation_sha256={seed: data_hash(training[order], validation)
                                            for seed, order in orders.items()})


def load_data(manifest, directory):
    settings = manifest['settings']
    training, validation, testing = (settings[key] for key in
                                     ('train_sequences', 'validation_sequences', 'test_sequences'))
    if settings['mode'] == 'cpu-toy':
        rows = (toy_data(training // settings['batch_size'], settings['batch_size'], held_out=validation)
                if testing else (toy_sequences(training, 0), toy_sequences(validation, 1), None))
        return rows, dict(
            source='toy rule', tensor_sha256={name: data_hash(tensor) for name, tensor in
                                             zip(('train', 'validation', 'test'), rows) if tensor is not None},
        )

    matrix = manifest.get('matrix')
    identity = verified_data(directory, matrix)
    if 'data' in manifest and identity != manifest['data']:
        raise ValueError('Data differs from the experiment manifest')
    sequence_len = settings['model']['sequence_len']
    rows = tuple(load_sequences(directory / name, count, sequence_len) if count else None
                 for name, count in zip(data_files(matrix), (training, validation, testing)))
    return rows, identity


def bind_json(path, value, *, strict=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.stem}-', delete=False) as stream:
            pending = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        try:
            os.link(pending, path)
        except FileExistsError:
            pass
        else:
            return True
        finally:
            pending.unlink()
    existing = read_json(path)
    matches = fingerprint(existing) == fingerprint(value) if strict else existing == value
    if not matches:
        raise ValueError(f'{path}: incompatible {path.stem}')
    return False


def bind_manifest(output, manifest):
    bind_json(output / 'manifest.json', manifest, strict=manifest['version'] == 2)


def native_runtime_requirements(plan):
    evidence = plan.get('sigma_evidence')
    gpu = DEFAULT_GPU if evidence is None else expected_gpu_for(evidence)
    return dict(device='cuda:0', gpu=gpu, gpus=1, precision='bfloat16 autocast',
                torch=TORCH_VERSION, cuda=CUDA_VERSION)


def prepare_gpu(output, directory):
    launch = read_json(output / 'launch.json')
    manifest = launch_plan(launch)
    if manifest.get('matrix') == P1_SIGMA:
        location = launch.get('sigma_evidence_directory')
        if not isinstance(location, str) or not Path(location).is_absolute():
            raise ValueError('Native P1 setup requires an absolute frozen evidence directory')
        evidence = read_sigma_evidence(Path(location))
        if fingerprint(evidence) != fingerprint(manifest['sigma_evidence']):
            raise ValueError('Frozen sigma evidence differs from the launch record')
    if manifest['version'] == 2:
        rows, data = load_data(manifest, directory)
        manifest['loaded_data'] = loaded_data_identity(manifest, rows)
    else:
        data = verified_data(directory)
    if manifest.get('matrix') == P1_SIGMA:
        validate_sigma_promotion(manifest['sigma_evidence'], data, launch['commit'])
    manifest.update(source=source_identity(launch['commit'], manifest.get('matrix')), data=data,
                    runtime_requirements=native_runtime_requirements(manifest))
    bind_manifest(output, manifest)


def validated_manifest(output):
    manifest = read_json(output / 'manifest.json')
    if not isinstance(manifest, dict) or type(manifest.get('version')) is not int:
        raise ValueError('Manifest has an invalid version')
    version = manifest['version']
    v2_keys = {'matrix', 'test_enabled', 'tokens', 'loaded_data'}
    if version == 1 and not manifest.keys() & v2_keys:
        settings = manifest['settings']
        toy = settings['mode'] == 'cpu-toy'
        plan = experiment_plan(toy, manifest['seeds'], settings['steps'] if toy else None,
                               settings['checkpoint_interval'])
    elif version == 2 and v2_keys <= manifest.keys() and manifest['matrix'] in tuple(CAMPAIGN_SEEDS):
        toy = manifest['settings']['mode'] == 'cpu-toy'
        plan = selected_plan(toy, matrix=manifest['matrix'], sigma_evidence=manifest.get('sigma_evidence'))
    else:
        raise ValueError('Manifest has an unknown or inconsistent version and matrix')

    bound_plan = {key: manifest.get(key) for key in plan}
    if version == 2:
        if (manifest.keys() != plan.keys() | {'source', 'data', 'runtime_requirements', 'loaded_data'}
                or fingerprint(bound_plan) != fingerprint(plan)):
            raise ValueError('Manifest case matrix or training configuration differs')
    elif bound_plan != plan:
        raise ValueError('Manifest case matrix or training configuration differs')
    if toy:
        commit = source_commit()
    else:
        launch = read_json(output / 'launch.json')
        if launch_plan(launch) != plan:
            raise ValueError('Launch plan differs from the experiment manifest')
        if (plan.get('matrix') == P1_SIGMA
                and fingerprint(manifest['runtime_requirements']) != fingerprint(native_runtime_requirements(plan))):
            raise ValueError('Campaign runtime requirements differ from the frozen GPU identity')
        commit = launch['commit']
    if manifest['source'] != source_identity(commit, manifest.get('matrix')):
        raise ValueError('Source differs from the experiment manifest')
    return manifest


def case_metadata(manifest, case, seed, runtime):
    metadata = dict(campaign_sha256=fingerprint(manifest), case=case, settings=manifest['settings'],
                    seed=seed, runtime=runtime)
    if manifest['version'] == 2:
        data = manifest['loaded_data']
        metadata.update(test_enabled=manifest['test_enabled'], data=dict(
            **data['tensors'], order=data['orders'][str(seed)],
            training_validation_sha256=data['training_validation_sha256'][str(seed)],
        ))
    if manifest.get('matrix') in (*TEN_MILLION_CONTROLS, P1_SIGMA):
        metadata['matrix'] = manifest['matrix']
    return metadata


def result_hashes(folder, *, method='dust', sigma_mode=None):
    names = BACKPROP_FILES if method == 'backprop' else RESULT_FILES
    if is_native(sigma_mode):
        names = (*names, CAP_FILE)
    if sigma_mode is not None and (folder / 'retry-work.json').exists():
        names = (*names, 'retry-work.json')
    return {name: sha256(folder / name) for name in names}


def check_backprop_config(path, metadata):
    expected = backprop_config(metadata)
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError('invalid backprop case configuration')
    if fingerprint(config.get('parameter_groups')) != fingerprint(expected['parameter_groups']):
        raise ValueError('backprop optimizer parameter groups differ from the experiment manifest')
    if fingerprint(config) != fingerprint(expected):
        raise ValueError('case configuration differs from the experiment manifest')


def check_backprop_files(folder):
    allowed = {*BACKPROP_FILES, 'complete.json', 'config.json.tmp', 'result.json.tmp', 'complete.json.tmp'}
    if any(path.name not in allowed or not path.is_file() or path.is_symlink() for path in folder.iterdir()):
        raise ValueError('unrecognized files in a backprop case')


def completed_case(folder, metadata, *, seal=False, include_validation_checkpoints=False):
    case, settings = metadata['case'], metadata['settings']
    method = case.get('method', 'dust')
    test_enabled = metadata.get('test_enabled', True)
    config = folder / 'config.json'
    if method == 'backprop':
        check_backprop_files(folder)
        check_backprop_config(config, metadata)
    elif read_json(config) != dust_config(metadata):
        raise ValueError('case configuration differs from the experiment manifest')
    receipt = folder / 'complete.json'
    sigma_mode = settings['mode'] if metadata.get('matrix') == P1_SIGMA else None
    hashes = result_hashes(folder, method=method, sigma_mode=sigma_mode)
    if (not seal or receipt.exists()) and read_json(receipt) != hashes:
        raise ValueError('completed artifacts differ from their checksums')
    if method == 'backprop':
        report = validate_backprop_result(folder, settings, test_enabled=test_enabled)
    else:
        report = validate_result(folder, case, settings, test_enabled=test_enabled,
                                 include_validation_checkpoints=include_validation_checkpoints,
                                 checkpoint_metadata=metadata if metadata.get('test_enabled') is True or sigma_mode is not None else None,
                                 report_peak_memory=metadata.get('matrix') in TEN_MILLION_CONTROLS)
    if seal and not receipt.exists():
        write_json(receipt, hashes)
    return report


def preflight_checkpoint(folder, metadata, training, validation, testing):
    try:
        state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError('unreadable checkpoint') from error
    if not isinstance(state, dict) or not isinstance(state.get('extra'), dict):
        raise ValueError('invalid checkpoint metadata')
    extra = state['extra']
    case, settings = metadata['case'], metadata['settings']
    step = state['step']
    interval = settings['checkpoint_interval']
    if (type(step) is not int or not 1 <= step <= settings['steps'] or state['world'] != 1 or state['rank'] != 0
            or (step != settings['steps'] and step % interval)):
        raise ValueError('invalid saved checkpoint step or rank')
    strict = 'test_enabled' in metadata
    check_checkpoint_identity(extra, metadata, data_hash(training, validation),
                              data_hash(testing) if strict and testing is not None else None)
    records, prefix = read_metrics_prefix(folder / 'metrics.jsonl', step)
    changes, totals = check_records(records, case, settings, step, validation_only=strict)
    check_history(extra['history'], records)
    if strict:
        if type(state['world']) is not int or type(state['rank']) is not int:
            raise ValueError('invalid saved checkpoint rank')
        check_checkpoint_progress(state, records, changes, totals, case, settings)
    else:
        prefix = ''.join(json.dumps(row) + '\n' for row in records)
    if metadata.get('matrix') == P1_SIGMA:
        capture_retry_work(folder, prefix, step)
    return ResumePayload(state, prefix)


def capture_retry_work(folder, prefix, step, *, archive=None):
    source = folder if archive is None else archive / 'case'
    metrics = source / 'metrics.jsonl'
    suffix = metrics.read_text()[len(prefix):] if metrics.exists() else ''
    if not suffix and archive is None:
        return
    records = [json.loads(line) for line in suffix.splitlines(keepends=True) if line.endswith('\n')]
    updates = [row for row in records if row['step'] > step]
    launches = folder / 'retry-work.json'
    previous = read_json(launches) if launches.exists() else []
    digest = hashlib.sha256(suffix.encode()).hexdigest()
    archived_case = None if archive is None else f'{archive.name}/case'
    if any(row['discarded_metrics_sha256'] == digest and row.get('archived_case') == archived_case for row in previous):
        return
    previous.append(dict(
        after_step=step, archived_case=archived_case, discarded_metrics_sha256=digest,
        steps=[row['step'] for row in updates],
        host_ms=sum(row['step_host_ms'] for row in updates) if updates else None,
        cuda_ms=sum(row['step_gpu_ms'] for row in updates) if updates and 'step_gpu_ms' in updates[0] else None,
        partial_last_record=bool(suffix) and not suffix.endswith('\n'),
        unrecorded_work='unknown',
    ))
    write_json(launches, previous)


def run_dust_case(folder, metadata, rows, device):
    config_path = folder / 'config.json'
    if config_path.exists() and read_json(config_path) != dust_config(metadata):
        raise ValueError('case configuration differs from the experiment manifest')
    resume = (folder / 'state.pt').exists()
    payload = None
    if resume:
        if not config_path.is_file():
            raise ValueError('checkpoint has no case configuration')
        checked = preflight_checkpoint(folder, metadata, *rows)
        if 'test_enabled' in metadata:
            payload = checked
        else:
            atomic_write_text(folder / 'metrics.jsonl', checked.metrics_prefix)
    elif (folder / 'result.json').exists():
        raise ValueError('result has no checkpoint')
    elif folder.exists() and any(folder.iterdir()):
        allowed = {'config.json', 'metrics.jsonl', 'best.pt', *TRAINER_TEMP_FILES}
        files = {path.name for path in folder.iterdir()}
        if files - allowed or (not config_path.exists() and files != {'config.json.tmp'}):
            raise ValueError('unrecognized files in a case without a checkpoint')
        archive = Path(tempfile.mkdtemp(prefix=f'.interrupted-{folder.name}-', dir=folder.parent))
        folder.rename(archive / 'case')
        print(f'Restarting {folder} before its first checkpoint (previous attempt: {archive})', flush=True)

    case, settings = metadata['case'], metadata['settings']
    print(f'Running {folder}', flush=True)
    train(GPTConfig(**settings['model']), Recipe(**case['requested_recipe']), *rows, folder,
          steps=settings['steps'], eval_interval=settings['evaluation_interval'], seed=metadata['seed'],
          batch_size=settings['batch_size'], device=device, checkpoint_interval=settings['checkpoint_interval'],
          resume=resume, resume_payload=payload, allocation=case['allocation'], multiplex=case.get('multiplex'),
          metadata=metadata, sigma=case.get('sigma'), gpu_time_cap_seconds=settings.get('gpu_time_cap_seconds'),
          echo=lambda line: print(line, flush=True))
    if metadata.get('matrix') == P1_SIGMA:
        for archived in sorted(folder.parent.glob(f'.interrupted-{folder.name}-*')):
            capture_retry_work(folder, '', 0, archive=archived)


def run_backprop_case(folder, metadata, rows, device):
    from baselines.backprop import train as train_backprop

    if folder.exists() and (files := {path.name for path in folder.iterdir()}):
        check_backprop_files(folder)
        config = folder / 'config.json'
        if files == {'config.json.tmp'}:
            config = folder / 'config.json.tmp'
        check_backprop_config(config, metadata)
        archive = Path(tempfile.mkdtemp(prefix=f'.{folder.name}-', suffix='.interrupted', dir=folder.parent))
        folder.replace(archive)
        print(f'Restarting {folder} (previous backprop attempt: {archive})', flush=True)
    case, settings = metadata['case'], metadata['settings']
    print(f'Running {folder}', flush=True)
    train_backprop(GPTConfig(**settings['model']), *rows, folder,
                   steps=settings['steps'], eval_interval=settings['evaluation_interval'], seed=metadata['seed'],
                   batch_size=settings['batch_size'], device=device, **case['optimizer'], metadata=metadata,
                   echo=lambda line: print(line, flush=True))


def run_case(folder, metadata, rows, device):
    receipt = folder / 'complete.json'
    method = metadata['case'].get('method', 'dust')
    if receipt.exists():
        completed_case(folder, metadata)
        print(f'Skipping verified {folder}', flush=True)
        return
    if method == 'backprop':
        if (folder / 'result.json').exists():
            completed_case(folder, metadata, seal=True)
            print(f'Sealed verified {folder}', flush=True)
            return
        run_backprop_case(folder, metadata, rows, device)
    else:
        run_dust_case(folder, metadata, rows, device)
    completed_case(folder, metadata, seal=True)


def runtimes_match(left, right, *, declared):
    return fingerprint(left) == fingerprint(right) if declared else left == right


def run_seed(output, manifest, entry, rows, runtime):
    seed = entry['seed']
    training, validation, testing = rows
    order = seed_order(seed, len(training))
    rows = (training[order], validation, testing)
    directory = output / entry['path']
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'seed {seed} is already running') from None
        runtime_path = directory / 'runtime.json'
        if runtime_path.exists():
            declared = 'expected_gpu' in manifest.get('sigma_evidence', {})
            if not runtimes_match(read_json(runtime_path), runtime, declared=declared):
                raise ValueError(f'seed {seed}: incompatible runtime')
        else:
            write_json(runtime_path, runtime)
        cases = {case['name']: case for case in manifest['cases']}
        for name in entry['order']:
            folder = output / entry['paths'][name]
            try:
                run_case(folder, case_metadata(manifest, cases[name], seed, runtime), rows,
                         torch.device(runtime['device']))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                raise ValueError(f'{folder}: {error}') from error


def run_campaign(args):
    if args.toy:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_float32_matmul_precision('high')
    if args.toy:
        evidence = read_sigma_evidence(args.sigma_evidence) if getattr(args, 'sigma_evidence', None) is not None else None
        manifest = selected_plan(True, args.seeds, args.steps, args.checkpoint_interval,
                                 matrix=args.matrix, sigma_evidence=evidence)
        runtime = actual_runtime(True, pilot=manifest['version'] == 2)
        rows, data = load_data(manifest, None)
        if manifest['version'] == 2:
            manifest['loaded_data'] = loaded_data_identity(manifest, rows)
        manifest.update(source=source_identity(source_commit(), manifest.get('matrix')),
                        data=data, runtime_requirements=runtime)
        bind_manifest(args.output, manifest)
    else:
        manifest = validated_manifest(args.output)
        if not is_native(manifest['settings']['mode']):
            raise ValueError('Use --toy to run this CPU experiment')
        runtime = actual_runtime(False, pilot=manifest['version'] == 2,
                                 expected_gpu=manifest.get('sigma_evidence', {}).get('expected_gpu'))
        rows, _ = load_data(manifest, args.data_dir)
        if manifest['version'] == 2 and loaded_data_identity(manifest, rows) != manifest['loaded_data']:
            raise ValueError('Loaded tensors or order differ from the experiment manifest')

    entries = [entry for entry in manifest['runs'] if args.seed is None or entry['seed'] == args.seed]
    if not entries:
        raise ValueError(f'seed {args.seed} is absent from the experiment manifest')
    for entry in entries:
        run_seed(args.output, manifest, entry, rows, runtime)


def verified_summary(output, manifest):
    matrix = manifest.get('matrix')
    selection_enabled = matrix in (B_OPTIMIZER, C_RETUNE)
    validation_checkpoints = selection_enabled or matrix in (D_TRAINING, P1_SIGMA)
    expected_gpu = manifest.get('sigma_evidence', {}).get('expected_gpu')
    seeds = []
    for entry in manifest['runs']:
        runtime = read_json(output / entry['path'] / 'runtime.json')
        if expected_gpu is not None:
            validate_cuda_runtime(runtime, expected_gpu)
        if seeds and not runtimes_match(runtime, seeds[0]['runtime'], declared=expected_gpu is not None):
            raise ValueError('Seed runtimes differ')
        seed = entry['seed']
        reports = {}
        for case in manifest['cases']:
            folder = output / entry['paths'][case['name']]
            try:
                report = completed_case(folder, case_metadata(manifest, case, seed, runtime),
                                        include_validation_checkpoints=validation_checkpoints)
                if selection_enabled or matrix == P1_SIGMA:
                    report['completion_sha256'] = sha256(folder / 'complete.json')
                reports[case['name']] = report
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f'{folder}: {error}') from error
        seeds.append(dict(seed=seed, runtime=runtime, order=entry['order'], cases=reports))
    summary = summarize_campaign(manifest, seeds)
    if selection_enabled or matrix == P1_SIGMA:
        summary['manifest_sha256'] = sha256(output / 'manifest.json')
    return summary


def write_summary(output):
    manifest = validated_manifest(output)
    destination = output / manifest['summary_path']
    write_json(destination, verified_summary(output, manifest))
    print(f'Wrote {destination}')


def write_selection(output):
    from optimizer_selection import build_c_selection, build_selection

    manifest = validated_manifest(output)
    if manifest.get('matrix') == P1_SIGMA:
        path = output / 'selection.json'
        created = bind_json(path, sigma_training_selection(output, manifest))
        print(f'Wrote {path}' if created else f'Skipping verified {path}')
        return
    builder = {B_OPTIMIZER: build_selection, C_RETUNE: build_c_selection}.get(manifest.get('matrix'))
    if builder is None:
        raise ValueError(f'Selection requires a {B_OPTIMIZER} or {C_RETUNE} campaign')
    verified = verified_summary(output, manifest)
    summary = (output / manifest['summary_path']).read_bytes()
    if fingerprint(json.loads(summary)) != fingerprint(verified):
        raise ValueError('Saved summary differs from the verified campaign')
    selection = builder(manifest, verified, summary_sha256=hashlib.sha256(summary).hexdigest())
    path = output / 'selection.json'
    created = bind_json(path, selection)
    print(f'Wrote {path}' if created else f'Skipping verified {path}')


def sigma_training_selection(output, manifest):
    summary = verified_summary(output, manifest)
    summary_path = output / manifest['summary_path']
    if read_json(summary_path) != summary:
        raise ValueError('Saved summary differs from the verified training campaign')
    native = is_native(manifest['settings']['mode'])
    if native and not all(row['noninferior'] for row in summary['sigma_training']['comparisons']
                          if row['case'] == 'adaptive'):
        raise ValueError('Adaptive sigma has not met the validation margin against both controls')
    checkpoints = []
    for seed in summary['seeds']:
        report = seed['cases']['adaptive']
        entry = next(entry for entry in manifest['runs'] if entry['seed'] == seed['seed'])
        path = Path(entry['paths']['adaptive'])
        receipt = read_json(output / path / 'complete.json')
        name = CAP_FILE if native else 'best.pt'
        step = report['cuda_cutoff']['selected']['step'] if native else report['metrics']['best_step']
        checkpoints.append(dict(seed=seed['seed'], step=step, path=str(path / name),
                                sha256=receipt[name], completion_sha256=report['completion_sha256']))
    return dict(schema_version=1, case='adaptive', scope='cuda-cutoff' if native else 'cpu-toy',
                manifest_sha256=summary['manifest_sha256'], summary_sha256=sha256(summary_path),
                frozen_protocol_sha256=manifest['sigma_evidence']['protocol_sha256'], checkpoints=checkpoints)


def evaluate_sigma_test(output, data_dir):
    manifest = validated_manifest(output)
    if manifest.get('matrix') != P1_SIGMA:
        raise ValueError('Separate test evaluation requires a completed p1-sigma campaign')
    selection_path = output / 'selection.json'
    selection = read_json(selection_path)
    if selection != sigma_training_selection(output, manifest):
        raise ValueError('Test selection differs from the frozen treatment and checkpoint roster')
    toy = manifest['settings']['mode'] == 'cpu-toy'
    if toy:
        if data_dir is not None:
            raise ValueError('The toy test uses synthetic data')
        rows = toy_sequences(32, 2)
    else:
        if data_dir is None or verified_data(data_dir, P1_SIGMA) != manifest['data']:
            raise ValueError('Test data differs from the campaign manifest')
        rows = load_sequences(data_dir / 'test.pt', 544, manifest['settings']['model']['sequence_len'])
    identity = dict(selection_sha256=sha256(selection_path), test_sha256=data_hash(rows), scope=selection['scope'])
    result_path = output / 'test-result.json'
    receipt_path = output / 'test-complete.json'
    if receipt_path.exists():
        receipt = dict(**identity, result_sha256=sha256(result_path))
        if read_json(receipt_path) != receipt:
            raise ValueError('Test results differ from their completion receipt')
        print(f'Skipping verified {result_path}')
        return
    runtime = actual_runtime(toy, expected_gpu=manifest['sigma_evidence'].get('expected_gpu'))
    torch.set_float32_matmul_precision('high')
    device = torch.device(runtime['device'])
    config = GPTConfig(**manifest['settings']['model'])
    results = []
    for selected in selection['checkpoints']:
        path = output / selected['path']
        if sha256(path) != selected['sha256']:
            raise ValueError(f'{path}: selected checkpoint changed')
        model = make_model(config, device, selected['seed'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        results.append(dict(**selected, test_loss=evaluate(model, rows, device)))
    bind_json(result_path, dict(**identity, results=results, runtime=runtime))
    bind_json(receipt_path, dict(**identity, result_sha256=sha256(result_path)))
    print(f'Wrote {result_path}')


def read_sigma_evidence(output):
    from sigma_experiment import verified_frozen_summary

    verified = verified_frozen_summary(output)
    summary = output / 'summary.json'
    if read_json(summary) != verified:
        raise ValueError('Saved summary differs from the verified frozen experiment')
    protocol = read_json(output / 'protocol.json')
    common = protocol['common']
    return dict(protocol_sha256=verified['protocol_sha256'], selection_sha256=protocol['selection_sha256'],
                summary_sha256=sha256(summary), decision=verified['decision'], mode=common['mode'],
                source=common['source'], data=common['data'], training=protocol['training'], cases=protocol['cases'],
                **({'expected_gpu': common['expected_gpu']} if 'expected_gpu' in common else {}))


def validate_sigma_promotion(evidence, data, commit):
    if not is_native(evidence.get('mode')) or evidence['decision'] != 'pass':
        raise ValueError('Native P1 training requires a passing frozen gate')
    expected_gpu_for(evidence)
    frozen_source, frozen_data = evidence['source'], evidence['data']
    if frozen_source['commit'] != commit:
        raise ValueError('Training source commit differs from the frozen sigma experiment')
    if frozen_source['files'].keys() != set(frozen_sigma_source_names()):
        raise ValueError('Training source inventory differs from the frozen sigma experiment')
    for name, digest in frozen_source['files'].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT.resolve()) or sha256(path) != digest:
            raise ValueError(f'{name}: training source differs from the frozen sigma experiment')
    if (frozen_data['files']['train_1M.pt'] != data['files']['train_1M.pt']
            or any(frozen_data[key] != data[key] for key in ('manifest_sha256', 'tokenizer_sha256'))):
        raise ValueError('Training data differs from the frozen sigma experiment')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    add_experiment_options(commands.add_parser('plan', help='Print the case matrix without running it.'))
    run = commands.add_parser('run', help='Run or resume cases for the selected seeds.')
    add_experiment_options(run)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--seed', type=int, help='Run one seed from the manifest.')
    run.add_argument('--data-dir', type=Path)
    prepare = commands.add_parser('prepare', help='Verify data and prepare the native campaign manifest.')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--data-dir', type=Path, required=True)
    summary = commands.add_parser('summary', help='Validate and summarize every case and seed.')
    summary.add_argument('--output', type=Path, required=True)
    select = commands.add_parser('select', help='Freeze training selection from a verified campaign summary.')
    select.add_argument('--output', type=Path, required=True)
    test = commands.add_parser('test', help='Evaluate the checkpoints frozen by p1-sigma selection.')
    test.add_argument('--output', type=Path, required=True)
    test.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'plan':
            evidence = read_sigma_evidence(args.sigma_evidence) if args.sigma_evidence is not None else None
            plan = selected_plan(args.toy, args.seeds, args.steps, args.checkpoint_interval,
                                 matrix=args.matrix, sigma_evidence=evidence)
            print(json.dumps(plan, indent=2))
        elif args.command == 'prepare':
            prepare_gpu(args.output, args.data_dir)
        elif args.command == 'run':
            if not args.toy and (args.seed is None or args.steps is not None or args.checkpoint_interval is not None
                                 or args.seeds is not None or args.matrix is not None or args.sigma_evidence is not None):
                raise ValueError('GPU runs require --seed and take settings from the campaign manifest')
            run_campaign(args)
        elif args.command == 'summary':
            write_summary(args.output)
        elif args.command == 'test':
            evaluate_sigma_test(args.output, args.data_dir)
        else:
            write_selection(args.output)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
