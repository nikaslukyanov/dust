"""Reserve and reconcile the campaign's 6 GPU-hours at Slurm allocation boundaries.

Only a newly created reservation authorizes one submission. A repeated reservation
never authorizes retrying sbatch: attach explicit job evidence after an uncertain
outcome. All unreconciled allocations retain their full reservation. The attempt
ledger is a breakdown of this charge and must never be added to this total.

Export evidence with sacct -P --format=Cluster,JobIDRaw,State,Start,End,ElapsedRaw,AllocTRES.
Use full, untruncated fields and record the command, capture time and timezone in
--provenance. Only the allocation row is authoritative; step rows are ignored.
Manual Ironman allocations are unsupported. This helper never submits jobs.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys


TOTAL_GPU_SECONDS = 21600
CONFIRMATION_GPU_SECONDS = 10800
ZERO_SHA256 = '0' * 64
TERMINAL_STATES = {
    'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
    'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED', 'SPECIAL_EXIT',
}


class BudgetError(ValueError):
    """Budget admission or evidence is unsafe; do not submit another job."""


def _require(condition, message):
    if not condition:
        raise BudgetError(message)


def _integer(value, minimum=0):
    _require(type(value) is int and value >= minimum, 'Expected a bounded nonnegative integer')


def _text(value):
    _require(isinstance(value, str) and bool(value.strip()), 'Expected nonempty evidence or identifier')


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid SHA-256')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _evidence(raw, provenance):
    _text(raw)
    _text(provenance)
    return dict(raw=raw, provenance=provenance)


def _validate_evidence(value):
    _require(isinstance(value, dict) and set(value) == {'raw', 'provenance'}, 'Invalid evidence record')
    _evidence(value['raw'], value['provenance'])


def _time(value):
    try:
        result = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        raise BudgetError('Missing or invalid scheduler timestamp') from None
    _require('T' in value and len(value) >= 19, 'Scheduler timestamps must include seconds')
    return result


def _slurm_allocation(raw, cluster, job_id):
    """Parse one terminal allocation, never sum its .batch or .extern steps."""
    lines = raw.splitlines()
    fields = ['Cluster', 'JobIDRaw', 'State', 'Start', 'End', 'ElapsedRaw', 'AllocTRES']
    _require(bool(lines) and lines[0].split('|') == fields, 'Unexpected sacct fields')
    rows = [line.split('|') for line in lines[1:]]
    _require(all(len(row) == len(fields) for row in rows), 'Malformed sacct row')
    matches = [dict(zip(fields, row)) for row in rows if row[:2] == [cluster, job_id]]
    _require(len(matches) == 1, 'Require exactly one matching Slurm allocation row')
    row = matches[0]
    state = row['State']
    if re.fullmatch(r'CANCELLED by \d+', state):
        state = 'CANCELLED'
    _require(state in TERMINAL_STATES, 'Allocation is missing or not terminal')
    _require(re.fullmatch(r'\d+', row['ElapsedRaw']) is not None, 'Invalid ElapsedRaw')
    elapsed = int(row['ElapsedRaw'])
    end = _time(row['End'])
    if row['Start'] in ('Unknown', 'None', ''):
        _require(state == 'CANCELLED' and elapsed == 0 and row['AllocTRES'] == '',
                 'Zero charge requires evidence that a cancelled job never allocated GPUs')
        return dict(gpus=0, elapsed_seconds=0, actual_gpu_seconds=0, scheduler_state=state)
    start = _time(row['Start'])
    try:
        duration = (end - start).total_seconds()
    except TypeError:
        raise BudgetError('Scheduler timestamps use inconsistent timezones') from None
    _require(duration == elapsed, 'Start/End disagree with allocation ElapsedRaw')
    resources = {}
    for entry in row['AllocTRES'].split(','):
        parts = entry.split('=')
        _require(len(parts) == 2 and all(parts) and parts[0] not in resources, 'Invalid AllocTRES')
        resources[parts[0]] = parts[1]
    gpu_values = {key: value for key, value in resources.items()
                  if key == 'gres/gpu' or key.startswith('gres/gpu:')}
    _require(gpu_values and all(re.fullmatch(r'[1-9]\d*', value) for value in gpu_values.values()),
             'AllocTRES must report positive allocated GPU counts')
    typed_gpus = sum(int(value) for key, value in gpu_values.items() if key != 'gres/gpu')
    gpus = int(gpu_values['gres/gpu']) if 'gres/gpu' in gpu_values else typed_gpus
    _require(not typed_gpus or typed_gpus == gpus, 'Generic and typed GPU counts disagree')
    return dict(gpus=gpus, elapsed_seconds=elapsed, actual_gpu_seconds=elapsed * gpus,
                scheduler_state=state)


@dataclass
class Allocation:
    allocation_id: str
    phase: str
    wall_seconds: int
    grace_seconds: int
    gpus: int
    configuration_sha256: str
    cluster: str | None = None
    job_id: str | None = None
    submission_evidence: dict | None = None
    reconciliation_evidence: dict | None = None
    actual_gpu_seconds: int | None = None
    discrepancy_evidence: dict | None = None
    discrepancy_gpu_seconds: int = 0

    @property
    def reserved_gpu_seconds(self):
        return (self.wall_seconds + self.grace_seconds) * self.gpus

    @property
    def charge(self):
        if self.actual_gpu_seconds is not None:
            return self.actual_gpu_seconds
        return max(self.reserved_gpu_seconds, self.discrepancy_gpu_seconds)

    def summary(self):
        return dict(allocation_id=self.allocation_id, phase=self.phase,
                    state=('disputed' if self.discrepancy_evidence is not None else
                           'reconciled' if self.actual_gpu_seconds is not None else
                           'submitted' if self.job_id is not None else 'reserved'),
                    reserved_gpu_seconds=self.reserved_gpu_seconds, charged_gpu_seconds=self.charge,
                    actual_gpu_seconds=self.actual_gpu_seconds, cluster=self.cluster, job_id=self.job_id,
                    configuration_sha256=self.configuration_sha256,
                    discrepancy_sha256=(_sha256(self.discrepancy_evidence['raw'])
                                        if self.discrepancy_evidence else None))


def _summary(allocations):
    values = list(allocations.values())
    charged = sum(item.charge for item in values)
    development = sum(item.charge for item in values if item.phase == 'development')
    return dict(total_gpu_seconds=TOTAL_GPU_SECONDS,
                confirmation_protected_gpu_seconds=CONFIRMATION_GPU_SECONDS,
                charged_gpu_seconds=charged,
                actual_gpu_seconds=sum(item.actual_gpu_seconds or 0 for item in values),
                reserved_gpu_seconds=sum(item.charge for item in values if item.actual_gpu_seconds is None),
                remaining_gpu_seconds=TOTAL_GPU_SECONDS - charged,
                development_charged_gpu_seconds=development,
                development_remaining_gpu_seconds=min(TOTAL_GPU_SECONDS - charged,
                                                       TOTAL_GPU_SECONDS - CONFIRMATION_GPU_SECONDS - development),
                blocked_by_overrun=any(item.charge > item.reserved_gpu_seconds for item in values),
                blocked_by_discrepancy=any(item.discrepancy_evidence is not None for item in values),
                allocations=[item.summary() for item in values])


def _admit(allocations, allocation):
    status = _summary(allocations)
    _require(not status['blocked_by_overrun'] and not status['blocked_by_discrepancy'],
             'Prior allocation overrun or GPU discrepancy blocks all new submissions')
    _require(allocation.charge <= status['remaining_gpu_seconds'], 'Shared GPU budget exhausted')
    if allocation.phase == 'development':
        _require(allocation.charge <= status['development_remaining_gpu_seconds'],
                 'Development cannot spend the protected confirmation reserve')


def _apply(allocations, event):
    common = {'version', 'kind', 'allocation_id', 'previous_sha256', 'sha256'}
    fields = {
        'reserved': {'phase', 'wall_seconds', 'grace_seconds', 'gpus', 'configuration_sha256'},
        'submitted': {'cluster', 'job_id', 'evidence'},
        'reconciled': {'evidence', 'corrects_sha256'},
        'disputed': {'evidence'},
    }
    kind = event.get('kind')
    _require(kind in fields and set(event) == common | fields[kind], 'Unknown or corrupt ledger record')
    _require(type(event['version']) is int and event['version'] == 1, 'Unknown ledger version')
    identity = event['allocation_id']
    _require(isinstance(identity, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', identity),
             'Invalid allocation identity')
    if kind == 'reserved':
        _require(identity not in allocations, 'Duplicate reservation record')
        _require(event['phase'] in ('development', 'confirmation'), 'Invalid budget phase')
        for key, minimum in [('wall_seconds', 1), ('grace_seconds', 0), ('gpus', 1)]:
            _integer(event[key], minimum)
        _digest(event['configuration_sha256'])
        allocation = Allocation(identity, **{key: event[key] for key in fields[kind]})
        _admit(allocations, allocation)
        allocations[identity] = allocation
        return
    _require(identity in allocations, 'Reservation does not exist')
    allocation = allocations[identity]
    _validate_evidence(event['evidence'])
    if kind == 'submitted':
        _require(allocation.job_id is None, 'Job identity is already attached')
        _require(isinstance(event['cluster'], str) and re.fullmatch(r'[A-Za-z0-9_.-]+', event['cluster']),
                 'Invalid cluster')
        _require(isinstance(event['job_id'], str) and re.fullmatch(r'[1-9]\d*', event['job_id']),
                 'Require a single numeric Slurm allocation ID')
        _require(not any((item.cluster, item.job_id) == (event['cluster'], event['job_id'])
                         for item in allocations.values()), 'Slurm allocation already charged elsewhere')
        allocation.cluster, allocation.job_id = event['cluster'], event['job_id']
        allocation.submission_evidence = event['evidence']
        return
    _require(allocation.job_id is not None and allocation.actual_gpu_seconds is None,
             'Require an unreconciled submitted allocation')
    result = _slurm_allocation(event['evidence']['raw'], allocation.cluster, allocation.job_id)
    if kind == 'disputed':
        _require(result['gpus'] not in (0, allocation.gpus), 'Discrepancy record has no GPU mismatch')
        allocation.discrepancy_evidence = event['evidence']
        allocation.discrepancy_gpu_seconds = max(allocation.discrepancy_gpu_seconds,
                                               result['actual_gpu_seconds'])
        return
    _require(result['gpus'] in (0, allocation.gpus), 'Allocated GPU count differs from reservation')
    expected_correction = (_sha256(allocation.discrepancy_evidence['raw'])
                           if allocation.discrepancy_evidence else None)
    _require(event['corrects_sha256'] == expected_correction,
             'Corrected scheduler evidence must explicitly identify the disputed evidence SHA-256')
    allocation.actual_gpu_seconds = result['actual_gpu_seconds']
    allocation.reconciliation_evidence = event['evidence']
    allocation.discrepancy_evidence = None


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'Duplicate JSON key in ledger')
        result[key] = value
    return result


class BudgetLedger:
    """One locked, append-only ledger shared by every allocation in this campaign."""

    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def _locked(self):
        with self.path.open('a+', encoding='utf-8') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            try:
                raw = handle.read()
                _require(not raw or raw.endswith('\n'), 'Torn ledger tail; preserve and resolve before launch')
                allocations, previous = {}, ZERO_SHA256
                for line in raw.splitlines():
                    event = json.loads(line, object_pairs_hook=_unique_pairs)
                    _require(isinstance(event, dict), 'Invalid ledger record')
                    digest = event.get('sha256')
                    _digest(digest)
                    _require(event.get('previous_sha256') == previous, 'Broken ledger hash chain')
                    unsigned = {key: value for key, value in event.items() if key != 'sha256'}
                    _require(_sha256(_canonical(unsigned)) == digest, 'Corrupt ledger record digest')
                    _apply(allocations, event)
                    previous = digest
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                raise BudgetError(f'Corrupt allocation ledger: {error}') from None
            yield handle, allocations, previous

    def _append(self, handle, allocations, previous, **payload):
        event = dict(version=1, previous_sha256=previous, **payload)
        event['sha256'] = _sha256(_canonical(event))
        _apply(allocations, event)
        handle.write(_canonical(event) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
        # Also make creation of the ledger's directory entry durable before submission.
        directory = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def reserve(self, allocation_id, *, phase, wall_seconds, grace_seconds, gpus, configuration_sha256):
        payload = dict(phase=phase, wall_seconds=wall_seconds, grace_seconds=grace_seconds,
                       gpus=gpus, configuration_sha256=configuration_sha256)
        with self._locked() as (handle, allocations, previous):
            existing = allocations.get(allocation_id)
            if existing:
                _require(all(getattr(existing, key) == value and type(getattr(existing, key)) is type(value)
                             for key, value in payload.items()), 'Reservation identity/configuration mismatch')
                return dict(existing.summary(), submission_authorized=False)
            self._append(handle, allocations, previous, kind='reserved', allocation_id=allocation_id, **payload)
            return dict(allocations[allocation_id].summary(), submission_authorized=True)

    def attach(self, allocation_id, *, cluster, job_id, raw_evidence, provenance):
        evidence = _evidence(raw_evidence, provenance)
        with self._locked() as (handle, allocations, previous):
            existing = allocations.get(allocation_id)
            if existing and existing.job_id is not None:
                _require((existing.cluster, existing.job_id, existing.submission_evidence) ==
                         (cluster, job_id, evidence), 'Job is already attached with different evidence')
            else:
                self._append(handle, allocations, previous, kind='submitted', allocation_id=allocation_id,
                             cluster=cluster, job_id=job_id, evidence=evidence)
            return allocations[allocation_id].summary()

    def reconcile(self, allocation_id, *, raw_sacct, provenance, corrects_sha256=None):
        evidence = _evidence(raw_sacct, provenance)
        with self._locked() as (handle, allocations, previous):
            _require(allocation_id in allocations, 'Reservation does not exist')
            allocation = allocations[allocation_id]
            _require(allocation.job_id is not None, 'Attach explicit job identity evidence first')
            if allocation.actual_gpu_seconds is not None:
                _require(allocation.reconciliation_evidence == evidence, 'Conflicting reconciliation evidence')
                return allocation.summary()
            result = _slurm_allocation(raw_sacct, allocation.cluster, allocation.job_id)
            if result['gpus'] not in (0, allocation.gpus):
                if allocation.discrepancy_evidence != evidence:
                    self._append(handle, allocations, previous, kind='disputed', allocation_id=allocation_id,
                                 evidence=evidence)
                raise BudgetError('GPU count mismatch recorded; all new submissions are blocked')
            self._append(handle, allocations, previous, kind='reconciled', allocation_id=allocation_id,
                         evidence=evidence, corrects_sha256=corrects_sha256)
            return allocation.summary()

    def status(self):
        with self._locked() as (_, allocations, _previous):
            return _summary(allocations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ledger', type=Path, required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    reservation = commands.add_parser('reserve', help='Durably reserve before one submission')
    reservation.add_argument('--allocation-id', required=True)
    reservation.add_argument('--phase', choices=['development', 'confirmation'], required=True)
    for name in ('wall-seconds', 'grace-seconds', 'gpus'):
        reservation.add_argument('--' + name, type=int, required=True)
    reservation.add_argument('--configuration-sha256', required=True)
    attach = commands.add_parser('attach', help='Bind explicit Slurm job evidence to a reservation')
    attach.add_argument('--allocation-id', required=True)
    attach.add_argument('--cluster', required=True)
    attach.add_argument('--job-id', required=True)
    attach.add_argument('--evidence-file', type=Path, required=True)
    attach.add_argument('--provenance', required=True)
    reconcile = commands.add_parser('reconcile', help='Charge terminal Slurm allocation evidence')
    reconcile.add_argument('--allocation-id', required=True)
    reconcile.add_argument('--sacct-file', type=Path, required=True)
    reconcile.add_argument('--provenance', required=True)
    reconcile.add_argument('--corrects-sha256', help='Raw evidence digest of an explicitly corrected GPU discrepancy')
    commands.add_parser('status')
    args = vars(parser.parse_args(argv))
    ledger = BudgetLedger(args.pop('ledger'))
    command = args.pop('command')
    try:
        if command == 'attach':
            args['raw_evidence'] = args.pop('evidence_file').read_text()
        elif command == 'reconcile':
            args['raw_sacct'] = args.pop('sacct_file').read_text()
        print(json.dumps(getattr(ledger, command)(**args), sort_keys=True))
    except (BudgetError, OSError, UnicodeError) as error:
        print(f'gpu-budget: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
