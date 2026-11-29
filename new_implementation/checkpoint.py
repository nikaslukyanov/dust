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
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
from uuid import uuid4

import torch


@dataclass(frozen=True)
class ResumePayload:
    state: dict
    metrics_prefix: str


def validation_checkpoint_identity(metadata):
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    return dict(test_enabled=False, metadata_sha256=hashlib.sha256(encoded).hexdigest())


def read_metrics_prefix(path, step):
    with path.open('rb') as stream:
        lines = [line.decode('utf-8').rstrip('\r\n') for line in islice(stream, step + 1)]
    records = [json.loads(line) for line in lines]
    if [row['step'] for row in records] != list(range(step + 1)):
        raise ValueError(f'expected complete metrics through step {step}')
    return records, ''.join(line + '\n' for line in lines)


def validate_training_state(state, model, optimizer):
    def check_tensors(saved, current, label):
        if not isinstance(saved, dict) or saved.keys() != current.keys() or any(
            not isinstance(value, torch.Tensor) or value.shape != current[name].shape
            or value.dtype != current[name].dtype or value.layout != current[name].layout
            for name, value in saved.items()
        ):
            raise ValueError(f'invalid checkpoint {label} tensors')
        if any(not value.isfinite().all() for value in saved.values()):
            raise ValueError(f'checkpoint {label} tensors contain non-finite values')

    parameters = model.state_dict()
    check_tensors(state['model'], parameters, 'model')
    check_tensors(state['extra']['best_state'], parameters, 'best state')

    saved = state['optimizer']
    groups = optimizer.state_dict()['param_groups']
    if saved['param_groups'] != groups:
        raise ValueError('invalid checkpoint optimizer parameter groups')
    buffers = saved['state']
    expected = {
        key: param for saved_group, live_group in zip(groups, optimizer.param_groups)
        for key, param in zip(saved_group['params'], live_group['params']) if live_group['momentum']
    }
    if not isinstance(buffers, dict) or buffers.keys() != expected.keys() or any(
        not isinstance(entry, dict) or entry.keys() != {'momentum_buffer'} for entry in buffers.values()
    ):
        raise ValueError('invalid checkpoint optimizer momentum state')
    check_tensors({key: entry['momentum_buffer'] for key, entry in buffers.items()}, expected, 'optimizer')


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
    return {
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


def save_state(base, *, model, optimizer, estimator, step, settings=None,
               allocator_state=None, extra=None, rank=0, world=1):
    """Write a resumable checkpoint for this process. Returns the path written.

    ``settings`` is the Recipe (stored as-is for provenance); ``allocator_state`` is whatever the
    adaptive allocator hands back; ``extra`` is any extra metadata (best val loss, data hashes, ...).
    """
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


def read_distributed_state(base, *, rank, world, map_location='cpu', validate=None):
    """Read and check a committed rank set before any rank restores live state."""
    require_group(rank, world)
    receipt = error = None
    try:
        descriptor = read_descriptor(base, world)
        file = descriptor['files'][rank]
        path = Path(base).with_name(file['name'])
        if file_hash(path) != file['sha256']:
            raise ValueError(f'Checkpoint payload hash differs for {path.name}')
        state = torch.load(path, map_location=map_location, weights_only=True)
        if (not isinstance(state, dict) or type(state.get('rank')) is not int or state['rank'] != rank
                or any(type(state.get(key)) is not type(descriptor[key]) or state[key] != descriptor[key]
                       for key in ('generation', 'step', 'world'))):
            raise ValueError('Checkpoint payload disagrees with its rank or descriptor')
        receipt = (descriptor, shared_hash(state))
        if validate is not None:
            validate(state)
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
    if state is None:
        if world > 1:
            state = read_distributed_state(base, rank=rank, world=world, map_location=map_location)
        else:
            if descriptor_path(base).is_file():
                raise ValueError('A distributed checkpoint cannot resume with world=1')
            state = torch.load(base, map_location=map_location, weights_only=False)
    if state.get('world', world) != world:
        raise ValueError(
            f'Checkpoint was written with world={state.get("world")}, cannot resume with world={world}'
        )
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
