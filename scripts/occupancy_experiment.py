"""Run one validation-only DUST case in a timed fresh subprocess.

The external ledger must live outside the case directory and editable trial scope.
GPU allocation precedes this command. Release the GPU between commands; retained
reservations and scheduler-held idle intervals require external accounting.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation')]
from occupancy_ledger import AttemptLedger, digest, finite


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def runtime():
    return dict(python=platform.python_version(), torch=importlib.metadata.version('torch'),
                system=platform.system(), architecture=platform.machine(),
                omp_threads=os.environ.get('OMP_NUM_THREADS'), mkl_threads=os.environ.get('MKL_NUM_THREADS'),
                float32_matmul_precision='high', training_order='torch.randperm(seed+1)',
                timing_policy='same-host-monotonic-before-case-preparation')


def toy_configuration(steps=4, cap_seconds=60, seed=1201):
    return dict(version=1, toy=True, steps=steps, eval_interval=1, seed=seed, batch_size=8,
                cap_seconds=cap_seconds, device='cpu', fast=False, precision='float32',
                runtime=runtime(), options={}, validation_partition='synthetic-development-seed-1')


def validate_configuration(config):
    required = {'version', 'toy', 'steps', 'eval_interval', 'seed', 'batch_size', 'cap_seconds',
                'device', 'fast', 'precision', 'runtime', 'options', 'validation_partition'}
    if (not isinstance(config, dict) or not required <= config.keys() or config['version'] != 1
            or type(config['toy']) is not bool or type(config['fast']) is not bool
            or any(type(config[k]) is not int or config[k] <= 0 for k in ('steps', 'eval_interval', 'batch_size'))
            or type(config['seed']) is not int or not finite(config['cap_seconds']) or config['cap_seconds'] <= 0
            or config['device'] not in ('cpu', 'cuda:0') or config['toy'] != (config['device'] == 'cpu')
            or config['precision'] != ('float32' if config['toy'] else 'bf16-autocast')
            or not isinstance(config['validation_partition'], str) or not config['validation_partition']
            or not isinstance(config['options'], dict)
            or config['options'].keys() - {'suffix', 'allocation', 'multiplex', 'antithetic',
                'multiplex_match_lr', 'multiplex_hubs', 'draw_schedule', 'local_horizon', 'sigma',
                'local_credit', 'first_eval_step'}):
        raise ValueError('Invalid validation-only case configuration')
    if config['options'].get('local_credit', 'gamma') not in ('gamma', 'exact'):
        raise ValueError('Invalid local_credit')
    first = config['options'].get('first_eval_step', 1)
    if type(first) is not int or not 1 <= first <= config['steps']:
        raise ValueError('Invalid first_eval_step')
    expected_runtime = runtime()
    if not isinstance(config['runtime'], dict) or any(config['runtime'].get(k) != v for k, v in expected_runtime.items()):
        raise ValueError('Runtime differs from frozen configuration')
    if config['toy']:
        if config.keys() != required:
            raise ValueError('Unsupported toy configuration fields')
    else:
        if config.keys() != required | {'model', 'recipe', 'training', 'validation', 'gpu'}:
            raise ValueError('Native configuration requires model, recipe, data identities and GPU identity')
        for key in ('training', 'validation'):
            spec = config[key]
            if (not isinstance(spec, dict) or spec.keys() != {'path', 'sha256', 'offset', 'count'}
                    or not digest(spec['sha256']) or type(spec['offset']) is not int or spec['offset'] < 0
                    or type(spec['count']) is not int or spec['count'] <= 0
):
                raise ValueError('Invalid frozen data identity')
        a, b = config['training'], config['validation']
        if ((a['sha256'] == b['sha256'] or Path(a['path']).resolve() == Path(b['path']).resolve())
                and max(a['offset'], b['offset']) < min(a['offset'] + a['count'], b['offset'] + b['count'])):
            raise ValueError('Training and validation rows overlap')
        if config['training']['count'] < config['steps'] * config['batch_size']:
            raise ValueError('Insufficient training rows')


def require_committed_source(source, commit):
    for name, expected in source.items():
        result = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:{name}'],
                                capture_output=True, check=False)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != expected:
            raise ValueError(f'Native execution requires committed source: {name}')


def identity(config):
    validate_configuration(config)
    try:
        top = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                                      text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError('Execution requires a pinned git worktree at the source root') from error
    if Path(top).resolve() != ROOT.resolve():
        raise ValueError('Execution requires a pinned git worktree at the source root')
    names = ['requirements.txt', 'scripts/occupancy_experiment.py', 'tokenizer/tokenizer.json']
    names += [path.name for path in sorted(ROOT.glob('*.py')) if not path.name.startswith('test_')]
    names += [str(path.relative_to(ROOT)) for path in sorted((ROOT / 'new_implementation').glob('*.py'))
              if not path.name.startswith('test_')]
    source = {name: sha256(ROOT / name) for name in names}
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if not config['toy']:
        require_committed_source(source, commit)
    return dict(configuration=config, source=source, commit=commit)


def completed_records(output, configuration_sha256, config):
    rows = []
    root = output / 'completed'
    if root.exists():
        for folder in sorted(root.iterdir()):
            if folder.name.startswith(('.pending-', '.payload-')):
                continue
            try:
                receipt = json.loads((folder / 'receipt.json').read_text())
                row = receipt['record']
                payload_id = receipt['payload_id']
                if (not isinstance(payload_id, str) or len(payload_id) != 32
                        or any(c not in '0123456789abcdef' for c in payload_id)):
                    raise ValueError('Invalid immutable payload identity')
                payload = root / f'.payload-{payload_id}'
                expected = dict(receipt['files'], **{'weights.pt': row['weights_sha256']})
                manifest = json.loads((payload / 'payload.json').read_text())
                if manifest != dict(step=row['step'], validation_loss=row['validation_loss'], files=expected,
                                    configuration_sha256=configuration_sha256,
                                    scope='cpu-wall' if config['toy'] else 'gpu-occupancy'):
                    raise ValueError('Immutable payload manifest differs from completion')
                if (receipt.keys() != {'record', 'files', 'payload_id'} or receipt['files'].keys() != {'state.pt', 'metrics.jsonl'}
                        or row.keys() != {'step', 'validation_loss', 'completed_seconds', 'weights_sha256',
                                          'configuration_sha256', 'scope'}
                        or type(row['step']) is not int or not 0 <= row['step'] <= config['steps'] or folder.name != f"{row['step']:08d}"
                        or row['configuration_sha256'] != configuration_sha256
                        or row['scope'] != ('cpu-wall' if config['toy'] else 'gpu-occupancy')
                        or not finite(abs(row['validation_loss'])) or not finite(row['completed_seconds'])
                        or not digest(row['weights_sha256'])
                        or any(sha256(folder / name) != value or sha256(payload / name) != value
                               for name, value in expected.items())
                        or (rows and (row['step'] <= rows[-1]['step']
                            or row['completed_seconds'] < rows[-1]['completed_seconds']))):
                    raise ValueError('Incompatible or corrupt completed checkpoint')
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
                raise ValueError('Partial or corrupt completed checkpoint') from error
            metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
            if (not metrics or metrics[-1].get('step') != row['step']
                    or metrics[-1].get('val_loss') != row['validation_loss']
                    or any('test_at_best_val' in metric for metric in metrics)):
                raise ValueError('Completed validation differs from committed metrics')
            rows.append(row)
    return rows


def seal(output, configuration_sha256, config, records, *, status='completed'):
    path = output / 'case-completed.json'
    value = dict(configuration_sha256=configuration_sha256, completed=records)
    if status == 'capped':
        value['status'] = status
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Completed case marker differs from verified artifacts')
    else:
        pending = path.with_suffix('.pending')
        with pending.open('w') as stream:
            stream.write(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
        descriptor = os.open(output, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def capped_result(records, configuration_sha256, config):
    """Derive a truncated outcome solely from verified immutable completions."""
    from dataclasses import asdict
    from completion_clock import CompletedCheckpoint, select_checkpoint
    selected = select_checkpoint([CompletedCheckpoint(**row) for row in records],
        cap_seconds=config['cap_seconds'], configuration_sha256=configuration_sha256,
        scope='cpu-wall' if config['toy'] else 'gpu-occupancy')
    if selected is None:
        return None
    return dict(outcome='capped', truncated=True, telemetry_scope='completed-checkpoint-prefix-only',
                local_credit=config['options'].get('local_credit', 'gamma'), selected=asdict(selected),
                occupancy=dict(completed=records))


def child(spec):
    import torch
    import model
    from dust import GPTConfig, Recipe, load_sequences, train
    from completion_clock import OccupancyClock
    from occupancy_checkpoint import resume_completed
    config, output = spec['identity']['configuration'], Path(spec['output'])
    if identity(config) != spec['identity']:
        raise ValueError('Source or configuration changed between supervisor and child')
    torch.set_float32_matmul_precision(config['runtime']['float32_matmul_precision'])
    model.set_fast(config['fast'])
    device = torch.device(config['device'])
    if config['toy']:
        from toy import TOY_CONFIG, toy_recipe, toy_sequences
        model_config, recipe = TOY_CONFIG, toy_recipe()
        training = toy_sequences(config['steps'] * config['batch_size'], 0)
        validation = toy_sequences(32, 1)
    else:
        if torch.cuda.device_count() != 1:
            raise ValueError('Exactly one visible GPU is required')
        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        actual = dict(name=properties.name, uuid=str(properties.uuid), cuda=torch.version.cuda)
        if config['gpu'] != actual:
            raise ValueError('GPU runtime differs from frozen configuration')
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError('Native bf16 support is required')
        if any(sha256(config[key]['path']) != config[key]['sha256'] for key in ('training', 'validation')):
            raise ValueError('Frozen token file hash mismatch')
        model_config, recipe = GPTConfig(**config['model']), Recipe(**config['recipe'])
        training, validation = [load_sequences(config[key]['path'], config[key]['count'],
                                model_config.sequence_len, offset=config[key]['offset'])
                                for key in ('training', 'validation')]
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(config['seed'] + 1))
    training = training[order]
    scope = 'cpu-wall' if config['toy'] else 'gpu-occupancy'
    completed, payload = resume_completed(output, cap_seconds=config['cap_seconds'],
                          configuration_sha256=spec['configuration_sha256'], scope=scope)
    clock = OccupancyClock(cap_seconds=config['cap_seconds'], configuration_sha256=spec['configuration_sha256'],
                           scope=scope, process_start=spec['start'], prior_occupancy_seconds=spec['prior'],
                           completed=completed)
    train(model_config, recipe, training, validation, None, output,
          steps=config['steps'], eval_interval=config['eval_interval'], seed=config['seed'],
          batch_size=config['batch_size'], checkpoint_interval=1, device=device,
          resume=payload is not None, resume_payload=payload, occupancy_clock=clock,
          metadata=dict(configuration_sha256=spec['configuration_sha256'], test_enabled=False,
                        occupancy_start_boundary=spec.get('start_boundary', 'supervise-entry')),
          **config['options'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def supervise(config, output, ledger_path, *, total_seconds=21600, reserved_seconds=10800,
              close_seconds=1, phase='development', preparation_start=None, start_boundary='supervise-entry'):
    preparation_start = time.monotonic() if preparation_start is None else preparation_start
    if not finite(preparation_start) or preparation_start > time.monotonic():
        raise ValueError('Invalid same-host monotonic preparation start')
    output, ledger_path = Path(output).resolve(), Path(ledger_path).resolve()
    if ledger_path.is_relative_to(output):
        raise ValueError('The attempt ledger must be external to the case directory')
    frozen = identity(config)
    configuration_sha256 = json_hash(frozen)
    scope = 'cpu-wall' if config['toy'] else 'gpu-occupancy'
    with AttemptLedger(ledger_path, total_seconds=total_seconds, reserved_seconds=reserved_seconds,
                       close_seconds=close_seconds, scope=scope) as ledger:
        prior = ledger.prior(str(output), configuration_sha256)
        if any(a['status'] == 'running' for a in ledger.attempts.values()):
            raise ValueError('Unfinished occupancy attempt requires explicit recovery evidence')
        records = completed_records(output, configuration_sha256, config)
        if any(row['completed_seconds'] > prior for row in records):
            raise ValueError('Checkpoint completion exceeds charged attempt occupancy')
        result_file = output / 'result.json'
        if result_file.exists():
            result = json.loads(result_file.read_text())
            if 'test_at_best_val' in result or result.get('occupancy', {}).get('completed') != records:
                raise ValueError('Incompatible validation-only result')
        attempts = [a for a in ledger.attempts.values() if a['case'] == str(output)]
        terminal_status = attempts[-1]['status'] if attempts else None
        if (output / 'case-completed.json').exists():
            if terminal_status not in ('completed', 'capped') or not result_file.exists():
                raise ValueError('Case seal requires a successful terminal attempt and result')
            if terminal_status == 'capped' and result != capped_result(records, configuration_sha256, config):
                raise ValueError('Capped result differs from verified completed checkpoints')
            seal(output, configuration_sha256, config, records, status=terminal_status)
            return dict(status=terminal_status, skipped=True, prior_occupancy_seconds=prior)
        if terminal_status == 'capped':
            raise ValueError('Capped attempt lacks a durable case seal; automatic restart is forbidden')
        if output.exists() and any(output.iterdir()) and not records:
            raise ValueError('Partial case has no completed checkpoint; quarantine it explicitly before retry')
        case_remaining = config['cap_seconds'] - prior
        remaining = min(case_remaining, ledger.available(phase))
        if remaining <= 0:
            return dict(status='budget-exhausted', skipped=True, prior_occupancy_seconds=prior)
        attempt = ledger.start(str(output), configuration_sha256, phase, remaining, process_start=preparation_start)
        identity_value = attempt['attempt_id']
        spec = dict(identity=frozen, configuration_sha256=configuration_sha256, output=str(output),
                    prior=prior, start=attempt['start'], start_boundary=start_boundary)
        environment = dict(os.environ, DUST_OCCUPANCY_SPEC=json.dumps(spec))
        cache = ledger_path.parent / 'compiler-cache' / identity_value
        environment.update(TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
                           TRITON_CACHE_DIR=str(cache / 'triton'), CUDA_CACHE_PATH=str(cache / 'cuda'))
        log_path = ledger_path.parent / f'{identity_value}.log'
        process = None
        status, code = 'failed', None
        previous_handlers = {}
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        try:
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous_handlers[signum] = signal.signal(signum, interrupted)
            with log_path.open('xb') as log:
                process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '_child'],
                                           env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                ledger.attach(identity_value, process.pid)
                timeout = max(0, attempt['start'] + remaining - time.monotonic())
                code = process.wait(timeout=timeout)
                status = 'completed' if code == 0 else 'failed'
        except subprocess.TimeoutExpired:
            status = 'capped' if remaining == case_remaining else 'interrupted'
        except KeyboardInterrupt:
            status = 'interrupted'
        finally:
            for signum in previous_handlers:
                signal.signal(signum, signal.SIG_IGN)
            polled = process.poll() if process is not None else None
            if status == 'capped' and polled is not None and polled != 0:
                status = 'failed'
            if process is not None and polled is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                code = process.wait()
            elif process is not None:
                code = polled
            if status == 'capped' and code not in (0, -signal.SIGKILL):
                status = 'failed'
            try:
                if status == 'completed':
                    records = completed_records(output, configuration_sha256, config)
                    result = json.loads(result_file.read_text())
                    if 'test_at_best_val' in result or result.get('occupancy', {}).get('completed') != records:
                        raise ValueError('Child result differs from verified completed checkpoints')
                    seal(output, configuration_sha256, config, records)
                elif status == 'capped':
                    records = completed_records(output, configuration_sha256, config)
                    if any(row['completed_seconds'] > prior + time.monotonic() - attempt['start'] for row in records):
                        raise ValueError('Checkpoint completion exceeds charged attempt occupancy')
                    result = capped_result(records, configuration_sha256, config)
                    if result is None:
                        status = 'failed'
                    else:
                        pending = result_file.with_suffix('.pending')
                        with pending.open('w') as stream:
                            stream.write(json.dumps(result, allow_nan=False, sort_keys=True) + '\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                        pending.replace(result_file)
                        seal(output, configuration_sha256, config, records, status=status)
            except BaseException:
                status = 'failed'
                raise
            finally:
                terminal = ledger.finish(identity_value, status, code)
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
        charged = terminal['charged_seconds']
        spent = sum(a.get('charged_seconds', 0) for a in ledger.attempts.values())
        ceiling = total_seconds - (reserved_seconds if phase == 'development' else 0)
        return dict(status=status, skipped=False, attempt_id=identity_value, log=str(log_path),
                    charged_seconds=charged, prior_occupancy_seconds=prior + charged,
                    deadline_overrun_seconds=max(0, charged - remaining),
                    budget_overrun_seconds=max(0, spent - ceiling))


def main():
    if sys.argv[1:] == ['_child']:
        child(json.loads(os.environ['DUST_OCCUPANCY_SPEC']))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    toy = commands.add_parser('toy-config')
    toy.add_argument('--steps', type=int, default=4)
    toy.add_argument('--cap-seconds', type=float, default=60)
    toy.add_argument('--seed', type=int, default=1201)
    run = commands.add_parser('run')
    run.add_argument('--config', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--ledger', type=Path, required=True)
    run.add_argument('--phase', choices=('development', 'confirmation'), default='development')
    run.add_argument('--total-seconds', type=float, default=21600)
    run.add_argument('--reserved-seconds', type=float, default=10800)
    run.add_argument('--close-seconds', type=float, default=1)
    args = parser.parse_args()
    if args.command == 'toy-config':
        print(json.dumps(toy_configuration(args.steps, args.cap_seconds, args.seed), indent=2))
    else:
        result = supervise(json.loads(args.config.read_text()), args.output, args.ledger,
                           phase=args.phase, total_seconds=args.total_seconds,
                           reserved_seconds=args.reserved_seconds, close_seconds=args.close_seconds)
        print(json.dumps(result))
        if result['status'] not in ('completed', 'capped'):
            sys.exit(1)


if __name__ == '__main__':
    main()
