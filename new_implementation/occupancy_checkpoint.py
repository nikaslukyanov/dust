from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import uuid

import torch

from checkpoint import ResumePayload, file_hash
from completion_clock import CompletedCheckpoint, select_checkpoint


def durable(path):
    with Path(path).open('rb') as stream:
        os.fsync(stream.fileno())


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sync_ancestor_entries(path, existing_parent):
    while path != existing_parent:
        path = path.parent
        sync_directory(path)


def write_json(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(Path(path).parent)


class OccupancyArtifacts:
    def __init__(self, output, clock):
        self.root = Path(output) / 'completed'
        self.existing_parent = next(parent for parent in self.root.parents if parent.exists())
        self.clock = clock

    def publish(self, step, value, weights, state_file, metrics_file):
        self.root.mkdir(exist_ok=True)
        destination = self.root / f'{step:08d}'
        if destination.exists():
            raise FileExistsError(f'Immutable checkpoint already exists: {destination}')
        payload_id = uuid.uuid4().hex
        pending = self.root / f'.pending-{payload_id}'
        published = self.root / f'.payload-{payload_id}'
        pending.mkdir()
        try:
            torch.save(weights, pending / 'weights.pt')
            shutil.copyfile(state_file, pending / 'state.pt')
            shutil.copyfile(metrics_file, pending / 'metrics.jsonl')
            for name in ('weights.pt', 'state.pt', 'metrics.jsonl'):
                durable(pending / name)
            files = {name: file_hash(pending / name) for name in ('weights.pt', 'state.pt', 'metrics.jsonl')}
            write_json(pending / 'payload.json', dict(step=step, validation_loss=value, files=files,
                       configuration_sha256=self.clock.configuration_sha256, scope=self.clock.scope))
            pending.rename(published)
            sync_directory(self.root)
            sync_ancestor_entries(self.root, self.existing_parent)
            record = self.clock.complete_checkpoint(step=step, validation_loss=value,
                                                     weights_path=published / 'weights.pt')
            pending.mkdir()
            for name in files:
                os.link(published / name, pending / name)
            receipt = dict(record=asdict(record), payload_id=payload_id,
                           files={name: files[name] for name in ('state.pt', 'metrics.jsonl')})
            write_json(pending / 'receipt.json', receipt)
            pending.rename(destination)
            sync_directory(self.root)
        finally:
            if pending.exists():
                shutil.rmtree(pending)
        return record

    def report(self):
        best = self.clock.best_checkpoint()
        return dict(scope=self.clock.scope, cap_seconds=self.clock.cap_seconds,
                    completed=[asdict(record) for record in self.clock.completed],
                    selected=None if best is None else asdict(best))


def read_completed(output, *, cap_seconds, configuration_sha256, scope):
    root = Path(output) / 'completed'
    records, receipts = [], []
    if root.exists():
        for folder in sorted(root.iterdir()):
            if folder.name.startswith(('.pending-', '.payload-')):
                continue
            if not folder.is_dir() or not folder.name.isdigit() or len(folder.name) != 8:
                raise ValueError('Invalid completed checkpoint directory')
            try:
                receipt = json.loads((folder / 'receipt.json').read_text())
                if receipt.keys() != {'record', 'files', 'payload_id'} or receipt['files'].keys() != {'state.pt', 'metrics.jsonl'}:
                    raise ValueError('Invalid completion receipt')
                record = CompletedCheckpoint(**receipt['record'])
                payload = root / f".payload-{receipt['payload_id']}"
                if (not isinstance(receipt['payload_id'], str) or len(receipt['payload_id']) != 32
                        or any(c not in '0123456789abcdef' for c in receipt['payload_id'])):
                    raise ValueError('Invalid immutable payload identity')
                if folder.name != f'{record.step:08d}':
                    raise ValueError('Checkpoint step differs from its path')
                expected = dict(receipt['files'], **{'weights.pt': record.weights_sha256})
                manifest = json.loads((payload / 'payload.json').read_text())
                if manifest != dict(step=record.step, validation_loss=record.validation_loss, files=expected,
                                    configuration_sha256=configuration_sha256, scope=scope):
                    raise ValueError('Immutable payload manifest differs from completion')
                if any(file_hash(folder / name) != digest or file_hash(payload / name) != digest
                       for name, digest in expected.items()):
                    raise ValueError('Completed checkpoint artifact hash mismatch')
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
                raise ValueError(f'Incomplete or corrupt completed checkpoint: {folder}') from error
            records.append(record)
            receipts.append(folder)
    select_checkpoint(records, cap_seconds=cap_seconds, configuration_sha256=configuration_sha256, scope=scope)
    return tuple(records), receipts


def resume_completed(output, *, cap_seconds, configuration_sha256, scope):
    records, folders = read_completed(output, cap_seconds=cap_seconds,
                                      configuration_sha256=configuration_sha256, scope=scope)
    if not records:
        return records, None
    folder = folders[-1]
    state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=False)
    weights = torch.load(folder / 'weights.pt', map_location='cpu', weights_only=True)
    if (state['step'] != records[-1].step or state['model'].keys() != weights.keys()
            or any(not torch.equal(value, weights[name]) for name, value in state['model'].items())
            or state['extra']['history'][-1]['val_loss'] != records[-1].validation_loss):
        raise ValueError('Resumable state differs from completed checkpoint')
    return records, ResumePayload(state=state, metrics_prefix=(folder / 'metrics.jsonl').read_text())
