"""Full-state checkpointing for resumable DUST runs.

The shipped code saves only ``best.pt`` (weights), which cannot resume a run: SGD momentum, the
perturbation RNG, the data position and (for adaptive allocation) the allocator state are all lost.
This saves everything needed to restart a run bit-for-bit, so long or preemptible (Spot) jobs survive.

What is captured:
- model weights (dtype preserved, so bf16 token/value embeddings stay bf16);
- optimizer state (SGD momentum buffers and param-group learning rates);
- the estimator's perturbation generator state, so draws continue the same stream;
- torch CPU and CUDA RNG states;
- the training step, so the data loader resumes at the same batch (the order is derived from the
  seed, so step alone fixes the position);
- an opaque allocator-state blob for adaptive allocation (Track 2), and any ``extra`` metadata.

Each rank writes an immutable payload with its own RNG state. Rank zero publishes a descriptor
after all ranks stage matching shared state. Resume opens only the generation in that descriptor.
"""
from copy import copy
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
from uuid import uuid4

import torch

from run_metrics import HISTORY_TOTALS, TRAINING_PHASES, duration_fits, nonnegative, timing_totals_fit


@dataclass(frozen=True)
class ResumePayload:
    state: dict
    metrics_prefix: str


def campaign_checkpoint_identity(metadata, *, test_enabled):
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    return dict(test_enabled=test_enabled, metadata_sha256=hashlib.sha256(encoded).hexdigest())


def read_metrics_prefix(path, step):
    with path.open('rb') as stream:
        lines = [line.decode('utf-8').rstrip('\r\n') for line in islice(stream, step + 1)]
    records = [json.loads(line) for line in lines]
    if [row['step'] for row in records] != list(range(step + 1)):
        raise ValueError(f'expected complete metrics through step {step}')
    return records, ''.join(line + '\n' for line in lines)


def check_tensors(saved, current, label):
    if not isinstance(saved, dict) or saved.keys() != current.keys() or any(
        not isinstance(value, torch.Tensor) or value.shape != current[name].shape
        or value.dtype != current[name].dtype or value.layout != current[name].layout
        for name, value in saved.items()
    ):
        raise ValueError(f'invalid checkpoint {label} tensors')
    if any(not value.isfinite().all() for value in saved.values()):
        raise ValueError(f'checkpoint {label} tensors contain non-finite values')


def validate_optimizer_state(saved, optimizer, *, training=False):
    groups = saved.get('param_groups') if isinstance(saved, dict) else None
    if (not isinstance(groups, list) or len(groups) != len(optimizer.param_groups)
            or any(not isinstance(group, dict) or not isinstance(group.get('params'), list)
                   or len(group['params']) != len(live['params'])
                   for group, live in zip(groups, optimizer.param_groups))):
        raise ValueError('invalid checkpoint optimizer parameter groups')
    if training and groups != optimizer.state_dict()['param_groups']:
        raise ValueError('invalid checkpoint optimizer parameter groups')
    if not isinstance(optimizer, torch.optim.SGD):
        restored = copy(optimizer)
        restored.load_state_dict(saved)
        # PyTorch may fill older checkpoints' missing optional group fields during load.
        if any(optimizer.defaults.keys() - group.keys() for group in restored.param_groups):
            raise ValueError('invalid checkpoint optimizer parameter groups')
        return

    parameters = [key for group in groups for key in group['params']]
    if any(type(key) is not int for key in parameters) or len(set(parameters)) != len(parameters):
        raise ValueError('invalid checkpoint optimizer parameter groups')
    for group in groups:
        for key in ('lr', 'momentum', 'weight_decay', 'dampening'):
            value = group[key]
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                value = value.item()
            if key == 'dampening':
                value = abs(value) if type(value) in (int, float) else value
            if not nonnegative(value):
                raise ValueError(f'invalid checkpoint optimizer {key}')
        if any(type(group.get(key, False)) is not bool for key in ('nesterov', 'maximize', 'differentiable')):
            raise ValueError('invalid checkpoint optimizer flags')
        if any(group.get(key) is not None and type(group[key]) is not bool for key in ('foreach', 'fused')):
            raise ValueError('invalid checkpoint optimizer flags')

    buffers = saved.get('state')
    expected = {
        key: param for saved_group, live_group in zip(groups, optimizer.param_groups)
        for key, param in zip(saved_group['params'], live_group['params'])
        if not training or live_group['momentum']
    }
    if (not isinstance(buffers, dict) or not buffers.keys() <= expected.keys()
            or (training and buffers.keys() != expected.keys())
            or any(not isinstance(entry, dict) or ((training or entry) and entry.keys() != {'momentum_buffer'})
                   for entry in buffers.values())):
        raise ValueError('invalid checkpoint optimizer momentum state')
    momentum = {key: entry['momentum_buffer'] for key, entry in buffers.items() if entry}
    check_tensors(momentum, {key: expected[key] for key in momentum}, 'optimizer')


def validate_training_state(state, model, optimizer, *, has_best=True):
    parameters = model.state_dict()
    check_tensors(state['model'], parameters, 'model')
    validate_optimizer_state(state['optimizer'], optimizer, training=True)
    best = state['extra']['best_state']
    if has_best:
        check_tensors(best, parameters, 'best state')
    elif best is not None:
        raise ValueError('Only rank zero may carry checkpoint best weights')


def validate_restore_state(state, model, optimizer, estimator, allocator, *, training=False):
    if training:
        validate_training_state(state, model, optimizer, has_best=state['rank'] == 0)
    else:
        check_tensors(state['model'], model.state_dict(), 'model')
        validate_optimizer_state(state['optimizer'], optimizer)

    if allocator is not None or training:
        saved = state['allocator_state']
        settings = estimator.settings
        if allocator is None and saved is not None:
            raise ValueError('Fixed training checkpoint has allocation state')
        if allocator is not None:
            restored = copy(allocator)
            restored.validate_state(saved)
            restored.load_state_dict(saved)
            settings = restored.recipe(settings)
        if asdict(settings) != state['settings']:
            raise ValueError('Checkpoint settings disagree with the next-step recipe')

    def check_rng(device, saved):
        try:
            torch.Generator(device).set_state(saved)
        except (TypeError, RuntimeError) as failure:
            raise ValueError(f'Invalid checkpoint RNG state for {device}') from failure

    check_rng(estimator.generator.device, state['generator'].cpu())
    check_rng('cpu', state['torch_rng'])
    cuda = state['cuda_rng']
    if torch.cuda.is_available():
        if not isinstance(cuda, list) or len(cuda) != torch.cuda.device_count():
            raise ValueError('Invalid checkpoint CUDA RNG list')
        for index, saved_rng in enumerate(cuda):
            check_rng(f'cuda:{index}', saved_rng)
    elif cuda is not None:
        raise ValueError('Checkpoint contains CUDA RNG state on a CPU host')


def validate_distributed_training(state, model, optimizer, estimator, allocator, run_log, steps):
    step = state['step']
    if not 1 <= step <= steps:
        raise ValueError(f'Invalid checkpoint step {step} for a {steps}-step run')
    validate_restore_state(state, model, optimizer, estimator, allocator, training=True)
    validate_distributed_history(state['extra'], step, run_log)


def validate_distributed_history(extra, step, run_log):
    history = extra['history']
    if (not isinstance(history, list) or len(history) != step + 1
            or any(not isinstance(row, dict) or type(row.get('step')) is not int or row['step'] != index
                   for index, row in enumerate(history))
            or history[0].keys() != {'step', 'val_loss'}
            or any(not nonnegative(row.get('train_loss')) for row in history[1:])
            or any(not nonnegative(row['val_loss']) for row in history if 'val_loss' in row)):
        raise ValueError('Invalid checkpoint history')
    train_seconds = previous_elapsed = peak_memory = 0.0
    gpu_samples = 'step_gpu_ms' in history[-1]
    for row in history[1:]:
        phases = row.get('phase_seconds')
        if (not isinstance(phases, dict) or phases.keys() != TRAINING_PHASES
                or any(not nonnegative(value) for value in phases.values())):
            raise ValueError('Invalid checkpoint history phase_seconds')
        if (any(not nonnegative(row.get(key)) for key in ('step_host_ms', 'train_seconds', 'elapsed_seconds', 'gpu_hours'))
                or any(key in row and not nonnegative(row[key]) for key in ('step_gpu_ms', 'peak_memory_gib'))):
            raise ValueError('Invalid checkpoint history timing')
        host_seconds = row['step_host_ms'] / 1000
        train_seconds += host_seconds
        if row['train_seconds'] != train_seconds or row['gpu_hours'] != train_seconds * run_log.world / 3600:
            raise ValueError('Checkpoint history timing disagrees with its host samples')
        elapsed = row['elapsed_seconds']
        if (elapsed < previous_elapsed or not duration_fits(host_seconds, elapsed - previous_elapsed)
                or not duration_fits(train_seconds, elapsed)):
            raise ValueError('Checkpoint history timing does not cover its host samples')
        previous_elapsed = elapsed
        if ('step_gpu_ms' in row) != gpu_samples or ('peak_memory_gib' in row) != gpu_samples:
            raise ValueError('Checkpoint history has inconsistent GPU samples')
        peak = row.get('peak_memory_gib', 0.0)
        if peak < peak_memory:
            raise ValueError('Checkpoint history peak memory decreases')
        peak_memory = peak
    best = min((row for row in history if 'val_loss' in row), key=lambda row: row['val_loss'])
    if type(extra['best_step']) is not int or (extra['best_step'], extra['best']) != (best['step'], best['val_loss']):
        raise ValueError('Checkpoint best step or loss differs from its history')
    log = extra['log']
    meters, totals = log['meters'], log['totals']
    expected = run_log.state_dict()
    if (log.keys() != expected.keys() or not nonnegative(log['elapsed'])
            or meters.keys() != expected['meters'].keys() or meters['warmup'] != expected['meters']['warmup']
            or type(meters['peak_memory_bytes']) is not int or not nonnegative(meters['peak_memory_bytes'])
            or meters['eval_seconds'] != []
            or totals.keys() != expected['totals'].keys() or any(not nonnegative(value) for value in totals.values())
            or any(totals[key] != history[-1][key] for key in HISTORY_TOTALS)):
        raise ValueError('Invalid checkpoint log totals or meters')
    if not duration_fits(previous_elapsed, log['elapsed']):
        raise ValueError('Checkpoint history timing exceeds the saved elapsed time')
    if not timing_totals_fit(totals, log['elapsed']):
        raise ValueError('Invalid checkpoint log timing totals')
    if peak_memory != meters['peak_memory_bytes'] / 1024 ** 3:
        raise ValueError('Checkpoint peak memory meter differs from its history')
    for key in ('step_host_ms', 'step_gpu_ms'):
        if (meters[key] != [row[key] for row in history[1:] if key in row]
                or not all(nonnegative(value) for value in meters[key])):
            raise ValueError('Checkpoint timing meters differ from its history')
    active = next((row['allocation'] for row in reversed(history) if 'allocation' in row), None)
    if active is None or log['last_allocation'] != active:
        raise ValueError('Checkpoint log allocation differs from its history')


def checkpoint_path(base, rank=0, world=1):
    """Return the single-process file or the old uncommitted rank file name."""
    base = Path(base)
    return base if world == 1 else base.with_name(f'{base.name}.rank{rank}')


def descriptor_path(base):
    base = Path(base)
    return base.with_name(f'{base.name}.distributed.json')


def generation_path(base, generation, rank):
    base = Path(base)
    return base.with_name(f'{base.name}.{generation}.rank{rank}')


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor_map_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def shared_hash(state):
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            add(('tensor', str(value.dtype), tuple(value.shape)))
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(value, dict):
            add(('dict', len(value)))
            for key in sorted(value):
                add(key)
                add(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(f'{type(value).__name__}:{len(value)}:'.encode())
            for item in value:
                add(item)
        else:
            digest.update(json.dumps(value, allow_nan=False).encode() + b'\n')

    extra = state['extra'] or {}
    add([state[key] for key in ('step', 'model', 'optimizer', 'settings', 'allocator_state')])
    add([extra.get(key) for key in ('accounting_version', 'fingerprint', 'best', 'best_step')])
    add([{
        key: value for key, value in row.items() if not key.endswith(('_seconds', '_ms'))
        and key not in ('gpu_hours', 'peak_memory_gib')
    } for row in extra.get('history', [])])
    return digest.hexdigest()


def require_group(rank, world):
    dist = torch.distributed
    if not dist.is_initialized() or (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise ValueError('Distributed checkpoint requires the matching process group')


def checkpoint_receipts(world, phase, local, error):
    receipts = [None] * world
    torch.distributed.all_gather_object(receipts, (local, error))
    errors = [f'rank {rank}: {error}' for rank, (_, error) in enumerate(receipts) if error is not None]
    if errors:
        raise ValueError(f'Distributed checkpoint {phase} failed: {"; ".join(errors)}')
    return [local for local, _ in receipts]


def write_atomic(path, write, *, suffix='.tmp'):
    pending = path.with_name(path.name + suffix)
    try:
        write(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def checkpoint_contents(*, model, optimizer, estimator, step, settings, allocator_state, extra, rank, world):
    state = {
        'model': {name: value.detach().cpu() for name, value in model.state_dict().items()},
        'optimizer': optimizer.state_dict(),
        'generator': estimator.generator.get_state().cpu(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'step': step,
        'settings': settings,
        'allocator_state': allocator_state,
        'extra': extra,
        'rank': rank,
        'world': world,
    }
    if getattr(estimator, 'sigma_config', None) is not None:
        state['sigma'] = estimator.checkpoint_sigma_state(step)
    return state


def save_state(base, *, model, optimizer, estimator, step, settings=None,
               allocator_state=None, extra=None, rank=0, world=1):
    """Write a resumable checkpoint for this process. Returns the path written.

    ``settings`` records the recipe. Distributed payloads store it as plain data.
    ``allocator_state`` carries the adaptive allocator's state and ``extra`` carries run metadata.
    """
    if world > 1 and is_dataclass(settings):
        settings = asdict(settings)
    options = dict(model=model, optimizer=optimizer, estimator=estimator, step=step, settings=settings,
                   allocator_state=allocator_state, extra=extra, rank=rank, world=world)
    if world == 1:
        path, state = Path(base), checkpoint_contents(**options)
        write_atomic(path, lambda pending: torch.save(state, pending))
        return path

    require_group(rank, world)
    generation = [uuid4().hex if rank == 0 else None]
    torch.distributed.broadcast_object_list(generation, src=0)
    generation = generation[0]
    path = generation_path(base, generation, rank)
    receipt = error = None
    try:
        state = checkpoint_contents(**options)
        state['generation'] = generation
        common = shared_hash(state)
        write_atomic(path, lambda pending: torch.save(state, pending))
        receipt = (common, dict(name=path.name, sha256=file_hash(path)))
    except Exception as failure:
        error = f'{type(failure).__name__}: {failure}'
    staged = checkpoint_receipts(world, 'staging', receipt, error)
    if any(identity != common for identity, _ in staged):
        raise ValueError('Distributed checkpoint ranks disagree on the step or shared training state')

    if rank == 0:
        try:
            descriptor = dict(version=1, generation=generation, world=world, step=step,
                              files=[file for _, file in staged])
            write_atomic(descriptor_path(base), lambda pending: pending.write_text(json.dumps(descriptor) + '\n'),
                         suffix=f'.{generation}.tmp')
        except Exception as failure:
            error = f'{type(failure).__name__}: {failure}'
    checkpoint_receipts(world, 'publication', None, error)
    return path


def read_descriptor(base, world):
    path = descriptor_path(base)
    if not path.is_file():
        if Path(base).is_file():
            raise ValueError(f'Checkpoint was written with world=1, cannot resume with world={world}')
        if any(Path(base).parent.glob(f'{Path(base).name}.rank*')):
            raise ValueError('Legacy rank files have no committed distributed checkpoint descriptor')
        raise FileNotFoundError(f'Nothing to resume: {path} does not exist')
    descriptor = json.loads(path.read_text())
    if not isinstance(descriptor, dict) or descriptor.keys() != {'version', 'world', 'step', 'generation', 'files'}:
        raise ValueError('Invalid distributed checkpoint descriptor')
    expected_world, step, generation, files = (descriptor[key] for key in ('world', 'step', 'generation', 'files'))
    if type(expected_world) is int and expected_world != world:
        raise ValueError(f'Checkpoint was written with world={expected_world}, cannot resume with world={world}')
    if (type(descriptor['version']) is not int or descriptor['version'] != 1
            or type(expected_world) is not int or type(step) is not int or step < 0
            or not isinstance(generation, str) or not re.fullmatch('[0-9a-f]{32}', generation)
            or not isinstance(files, list) or len(files) != world
            or any(not isinstance(file, dict) or file.keys() != {'name', 'sha256'}
                   or file['name'] != generation_path(base, generation, rank).name
                   or not isinstance(file['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', file['sha256'])
                   for rank, file in enumerate(files))):
        raise ValueError('Invalid distributed checkpoint descriptor')
    return descriptor


def read_distributed_state(base, *, rank, world, map_location='cpu', validate=None, state=None):
    """Agree on the committed or supplied rank set and complete local validation."""
    require_group(rank, world)
    receipt = error = None
    try:
        descriptor = None
        if state is None:
            descriptor = read_descriptor(base, world)
            file = descriptor['files'][rank]
            path = Path(base).with_name(file['name'])
            if file_hash(path) != file['sha256']:
                raise ValueError(f'Checkpoint payload hash differs for {path.name}')
            state = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(state, dict):
            raise ValueError('Invalid distributed checkpoint payload')
        generation, step, saved_world, saved_rank = (state.get(key) for key in ('generation', 'step', 'world', 'rank'))
        if (type(saved_rank) is not int or saved_rank != rank or type(saved_world) is not int
                or saved_world != world or type(step) is not int or step < 0
                or not isinstance(generation, str) or not re.fullmatch('[0-9a-f]{32}', generation)
                or (descriptor is not None and (generation, step) != (descriptor['generation'], descriptor['step']))):
            raise ValueError('Checkpoint payload disagrees with its rank or descriptor')
        if validate is not None:
            validate(state)
        receipt = (descriptor, generation, shared_hash(state))
    except Exception as failure:
        error = f'{type(failure).__name__}: {failure}'
    receipts = checkpoint_receipts(world, 'resume', receipt, error)
    if any(other != receipt for other in receipts):
        raise ValueError('Distributed checkpoint ranks disagree on the descriptor or shared training state')
    return state


def load_state(base, *, model, optimizer, estimator, rank=0, world=1, map_location='cpu', allocator=None, state=None):
    """Restore model, optimizer and every RNG in place; return (step, allocator_state, extra).

    The data loader should resume at the returned step (its order is fixed by the seed). Raises if the
    checkpoint's world size differs from the current one, since the per-rank RNG streams would not line up.
    With an allocator, validate its state and restore the estimator's saved next-step recipe.
    """
    if world > 1:
        state = read_distributed_state(
            base, rank=rank, world=world, map_location=map_location, state=state,
            validate=lambda candidate: validate_restore_state(candidate, model, optimizer, estimator, allocator),
        )
    elif state is None:
        if descriptor_path(base).is_file():
            raise ValueError('A distributed checkpoint cannot resume with world=1')
        state = torch.load(base, map_location=map_location, weights_only=False)
    if state.get('world', world) != world:
        raise ValueError(
            f'Checkpoint was written with world={state.get("world")}, cannot resume with world={world}'
        )
    if getattr(estimator, 'sigma_config', None) is not None:
        estimator.load_sigma_state_dict(state.get('sigma'), step=state['step'])
    elif state.get('sigma') is not None:
        raise ValueError('Checkpoint sigma configuration is enabled in the saved run only')
    if allocator is not None:
        if state.get('rank') != rank:
            raise ValueError(f'Checkpoint was written for rank {state.get("rank")}, cannot resume with rank {rank}')
        allocator.load_state_dict(state.get('allocator_state'))
        settings = allocator.recipe(estimator.settings)
        if asdict(settings) != state.get('settings'):
            raise ValueError('The checkpoint settings disagree with the allocation for the next step')
        estimator.settings = settings
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    # Generator.set_state takes a CPU ByteTensor even for a CUDA generator (its get_state returns one).
    estimator.generator.set_state(state['generator'].cpu())
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step'], state.get('allocator_state'), state.get('extra')
