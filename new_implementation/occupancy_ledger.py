import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import time
import uuid


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


class AttemptLedger:
    def __init__(self, path, *, total_seconds=21600, reserved_seconds=10800,
                 close_seconds=1, scope, monotonic=time.monotonic):
        if (not all(finite(v) for v in (total_seconds, reserved_seconds, close_seconds))
                or total_seconds <= reserved_seconds + close_seconds or close_seconds <= 0
                or scope not in ('cpu-wall', 'gpu-occupancy')):
            raise ValueError('Invalid occupancy budget')
        self.path = Path(path)
        self.header = dict(event='budget', version=1, total_seconds=total_seconds,
                           reserved_seconds=reserved_seconds, close_seconds=close_seconds, scope=scope)
        self.monotonic = monotonic
        self.attempts = {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + '.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            if self.path.exists():
                try:
                    contents = self.path.read_text()
                    if not contents.endswith('\n'):
                        raise ValueError('Partial occupancy ledger lacks its final newline')
                    rows = [json.loads(line) for line in contents.splitlines()]
                    if not rows or rows[0] != self.header:
                        raise ValueError('Incompatible or empty occupancy ledger')
                    for row in rows[1:]:
                        self._apply(row)
                except (TypeError, KeyError, json.JSONDecodeError) as error:
                    raise ValueError('Partial or corrupt occupancy ledger') from error
            else:
                self._append(self.header)
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self, *args):
        self.lock.close()

    def _append(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _apply(self, row):
        event, identity = row['event'], row['attempt_id']
        if not isinstance(identity, str) or not re.fullmatch('[0-9a-f]{32}', identity):
            raise ValueError('Invalid attempt identity')
        if event == 'running':
            if (identity in self.attempts or row.keys() != {'event', 'attempt_id', 'case', 'configuration_sha256',
                    'phase', 'start', 'started_unix', 'limit_seconds'}
                    or not isinstance(row['case'], str) or not row['case']
                    or not digest(row['configuration_sha256']) or row['phase'] not in ('development', 'confirmation')
                    or not all(finite(row[k]) for k in ('start', 'started_unix', 'limit_seconds'))
                    or row['limit_seconds'] <= 0):
                raise ValueError('Invalid running attempt')
            self._ready(row['case'], row['configuration_sha256'], row['phase'], row['limit_seconds'])
            self.attempts[identity] = dict(row, status='running', pid=None)
        elif event == 'spawned':
            attempt = self.attempts[identity]
            if (row.keys() != {'event', 'attempt_id', 'pid'} or type(row['pid']) is not int or row['pid'] <= 0
                    or attempt['status'] != 'running' or attempt['pid'] is not None):
                raise ValueError('Invalid process lifecycle')
            attempt['pid'] = row['pid']
        elif event in ('completed', 'capped', 'failed', 'interrupted'):
            attempt = self.attempts[identity]
            if (row.keys() != {'event', 'attempt_id', 'end', 'charged_seconds', 'returncode', 'evidence'}
                    or attempt['status'] != 'running' or not finite(row['end'])
                    or not finite(row['charged_seconds']) or row['end'] < attempt['start']
                    or not math.isclose(row['charged_seconds'], row['end'] - attempt['start'], abs_tol=1e-8)
                    or (row['returncode'] is not None and type(row['returncode']) is not int)
                    or not isinstance(row['evidence'], str) or not row['evidence']
                    or (event == 'capped' and (attempt['pid'] is None or row['returncode'] not in (0, -signal.SIGKILL)
                        or row['charged_seconds'] < attempt['limit_seconds']))):
                raise ValueError('Invalid terminal attempt')
            attempt.update(row, status=event)
        else:
            raise ValueError('Unknown occupancy ledger event')

    def _ready(self, case, configuration_sha256, phase, limit):
        if any(a['status'] == 'running' for a in self.attempts.values()):
            raise ValueError('Unfinished occupancy attempt requires explicit recovery evidence')
        self.prior(case, configuration_sha256)
        if any(a['case'] == case and a['status'] == 'capped' for a in self.attempts.values()):
            raise ValueError('Capped case cannot restart')
        if not finite(limit) or limit <= 0 or limit > self.available(phase):
            raise ValueError('Attempt would consume the reserved budget or close overhead')

    def prior(self, case, configuration_sha256):
        attempts = [a for a in self.attempts.values() if a['case'] == case]
        if any(a['configuration_sha256'] != configuration_sha256 for a in attempts):
            raise ValueError('Case configuration differs from occupancy ledger')
        return sum(a.get('charged_seconds', 0) for a in attempts)

    def available(self, phase):
        if phase not in ('development', 'confirmation'):
            raise ValueError('Invalid campaign phase')
        spent = sum(a.get('charged_seconds', 0) for a in self.attempts.values())
        ceiling = self.header['total_seconds']
        if phase == 'development':
            ceiling -= self.header['reserved_seconds']
        return max(0, ceiling - spent - self.header['close_seconds'])

    def start(self, case, configuration_sha256, phase, limit_seconds, *, process_start=None):
        now = self.monotonic()
        start = now if process_start is None else process_start
        if not finite(start) or start > now:
            raise ValueError('Preparation start must be a past same-host monotonic timestamp')
        row = dict(event='running', attempt_id=uuid.uuid4().hex, case=case,
                   configuration_sha256=configuration_sha256, phase=phase,
                   start=start, started_unix=time.time() - (now - start), limit_seconds=limit_seconds)
        self._apply(row)
        self._append(row)
        return row

    def attach(self, attempt_id, pid):
        row = dict(event='spawned', attempt_id=attempt_id, pid=pid)
        self._apply(row)
        self._append(row)

    def finish(self, attempt_id, status, returncode):
        attempt = self.attempts[attempt_id]
        end = self.monotonic()
        row = dict(event=status, attempt_id=attempt_id, end=end,
                   charged_seconds=end - attempt['start'], returncode=returncode, evidence='supervisor reaped child')
        self._apply(row)
        self._append(row)
        return row

    def recover(self, attempt_id, *, charged_seconds, evidence):
        attempt = self.attempts[attempt_id]
        if not finite(charged_seconds) or not isinstance(evidence, str) or not evidence.strip():
            raise ValueError('Recovery requires a conservative occupied interval and evidence')
        if attempt['pid'] is not None:
            try:
                os.kill(attempt['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError('Cannot reconcile a process that may still be alive')
        row = dict(event='interrupted', attempt_id=attempt_id, end=attempt['start'] + charged_seconds,
                   charged_seconds=charged_seconds, returncode=None, evidence=evidence)
        self._apply(row)
        self._append(row)
