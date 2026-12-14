"""Run one bounded direct allocation, with supervisor-generated terminal evidence.

Example: python -B scripts/direct_gpu_allocation.py --ledger allocations.jsonl
  --allocation-id smoke-1 --phase development --wall-seconds 120 --grace-seconds 10
  --configuration-sha256 <sha256> --mode gpu --device-uuid GPU-<uuid>
  --receipt smoke-1.json -- python -B smoke.py

A repeated identity never launches again. Unknown supervisor outcomes retain the
full reservation and block all new ledger admission. cpu-wall is a CPU-only test
mode; its receipts cannot serve as native GPU evidence. Linux GPU mode uses a
shared UUID flock; unrelated programs must also honor that lease to avoid races.
"""

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time

from gpu_budget import BudgetError, BudgetLedger, _require, _sha256


class UnknownOutcome(BudgetError):
    pass


def boot_identity():
    if sys.platform == 'linux':
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return 'cpu-wall:boot-identity-unavailable'


def process_table():
    records = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            records[int(entry.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    return records


def descendants(records, known):
    owned = {pid: birth for pid, birth in known.items()
             if pid in records and records[pid][1] == birth}
    parents = {os.getpid(), *owned}
    while True:
        additions = {pid: birth for pid, (parent, birth) in records.items()
                     if parent in parents and pid not in owned}
        if not additions:
            return owned
        owned.update(additions)
        parents.update(additions)


def signal_owned(known, sig):
    records = process_table()
    for pid, birth in known.items():
        if records.get(pid, (None, None))[1] != birth:
            continue
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def child_signals():
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)


@contextmanager
def gpu_lease(device_uuid, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (device_uuid + '.lock')
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if 'fd' in locals():
            os.close(fd)
        raise BudgetError(f'GPU UUID lease unavailable: {error}') from None
    try:
        _require(os.fstat(fd).st_ino == path.stat().st_ino, 'GPU lease inode changed')
        yield
    finally:
        os.close(fd)


def verify_idle(device_uuid, deadline):
    def query(arguments):
        remaining = deadline - time.monotonic()
        _require(remaining > 0, 'Allocation runtime exhausted during setup')
        return subprocess.run(['nvidia-smi', *arguments], check=True, capture_output=True,
                              text=True, timeout=min(remaining, 10)).stdout

    devices = query(['--id=' + device_uuid, '--query-gpu=uuid', '--format=csv,noheader'])
    _require(devices.strip() == device_uuid, 'Selected physical GPU UUID was not verified')
    processes = query(['--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'])
    for line in processes.splitlines():
        fields = [value.strip() for value in line.split(',')]
        _require(len(fields) == 2 and fields[0].startswith('GPU-') and fields[1].isdigit(),
                 'Cannot verify GPU compute process inventory')
        _require(fields[0] != device_uuid, 'Selected GPU already has a compute process; no launch')
    return dict(device_query=devices, compute_process_query=processes)


def supervise(command, control_fd, deadline, grace, start_ns, device_uuid):
    """Own every command descendant, including nested sessions, until reaped."""
    libc = ctypes.CDLL(None, use_errno=True)
    _require(libc.prctl(36, 1, 0, 0, 0) == 0, 'Cannot become child subreaper')
    _require(time.monotonic() < deadline, 'Runtime exhausted before command launch')
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = device_uuid or ''
    environment['DUST_ALLOCATION_START_MONOTONIC'] = str(start_ns / 1000000000)
    process = subprocess.Popen(command, start_new_session=True, env=environment,
                               preexec_fn=child_signals)
    known = {}
    terminal, code = None, None
    while terminal is None:
        known = descendants(process_table(), known)
        ready, _, _ = select.select([control_fd], [], [], max(0, min(.02, deadline - time.monotonic())))
        if ready:
            os.read(control_fd, 1)
            terminal = 'interrupted'
        elif time.monotonic() >= deadline:
            terminal = 'timeout'
        else:
            code = process.poll()
            if code is not None:
                terminal = 'completed' if code == 0 else 'failed'
    if terminal in ('timeout', 'interrupted'):
        code = None
    cleanup_deadline = min(time.monotonic() + grace, deadline + grace)
    hard_stop = max(time.monotonic(), cleanup_deadline) + 3
    while True:
        known = descendants(process_table(), known)
        signal_owned(known, signal.SIGTERM if time.monotonic() < cleanup_deadline else signal.SIGKILL)
        children_remain = False
        while True:
            try:
                child, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if child == 0:
                children_remain = True
                break
            if child == process.pid:
                process.returncode = os.waitstatus_to_exitcode(status)
        if not children_remain:
            _require(not descendants(process_table(), known), 'Owned descendants survived reaping')
            break
        if time.monotonic() > hard_stop:
            raise UnknownOutcome('Owned descendants could not be reaped; retain full reservation')
        time.sleep(.01)
    return dict(process_pid=process.pid, process_group=process.pid, terminal_status=terminal,
                command_returncode=code, error=None)


def execute(command, deadline, grace, start_ns, device_uuid, cancelled):
    control_read, control_write = os.pipe()
    result_read, result_write = os.pipe()
    watcher = os.fork()
    if watcher == 0:
        os.close(control_write)
        os.close(result_read)
        os.setsid()
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        try:
            result = supervise(command, control_read, deadline, grace, start_ns, device_uuid)
        except BaseException as exc:
            owned = descendants(process_table(), {})
            signal_owned(owned, signal.SIGKILL)
            while True:
                try:
                    os.waitpid(-1, 0)
                except ChildProcessError:
                    break
                owned = descendants(process_table(), owned)
                signal_owned(owned, signal.SIGKILL)
            result = dict(unknown=str(exc))
        try:
            os.write(result_write, json.dumps(result).encode() + b'\n')
        except BrokenPipeError:
            pass
        os._exit(0)
    os.close(control_read)
    os.close(result_write)
    raw = b''
    cancellation_sent = False
    try:
        while True:
            if cancelled() and not cancellation_sent:
                try:
                    os.write(control_write, b'I')
                except BrokenPipeError:
                    pass
                cancellation_sent = True
            ready, _, _ = select.select([result_read], [], [], .02)
            if ready:
                chunk = os.read(result_read, 4096)
                if not chunk:
                    break
                raw += chunk
        os.waitpid(watcher, 0)
    finally:
        os.close(control_write)
        os.close(result_read)
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeError):
        raise UnknownOutcome('Missing supervisor result; retain full reservation') from None
    if 'unknown' in result:
        raise UnknownOutcome(result['unknown'])
    return result


def write_receipt(path, receipt):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    with os.fdopen(fd, 'w') as handle:
        json.dump(receipt, handle, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--allocation-id', required=True)
    parser.add_argument('--phase', choices=['development', 'confirmation'], required=True)
    parser.add_argument('--wall-seconds', type=int, required=True)
    parser.add_argument('--grace-seconds', type=int, required=True)
    parser.add_argument('--configuration-sha256', required=True)
    parser.add_argument('--mode', choices=['gpu', 'cpu-wall'], required=True)
    parser.add_argument('--device-uuid')
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command[:1] == ['--']:
        args.command = args.command[1:]
    ledger = BudgetLedger(args.ledger)
    original_handlers = {}
    interrupted_signal = None

    def interrupted(signum, _frame):
        nonlocal interrupted_signal
        interrupted_signal = signum
        for sig in original_handlers:
            signal.signal(sig, signal.SIG_IGN)

    try:
        _require(bool(args.command), 'Require a command after --')
        _require(not args.receipt.exists(), 'Receipt already exists; never launch twice')
        _require(sys.platform == 'linux', 'Direct allocation supervision requires Linux (including cpu-wall tests)')
        plan = dict(mode=args.mode, device_uuid=args.device_uuid,
                    configuration_sha256=args.configuration_sha256,
                    command_argv=args.command, command_sha256=_sha256(json.dumps(args.command, separators=(',', ':'))),
                    cwd=os.getcwd(), hostname=socket.gethostname(), boot_identity=boot_identity(),
                    supervisor_pid=os.getpid(), monotonic_start_ns=time.monotonic_ns())
        authorized = ledger._reserve_direct(args.allocation_id, phase=args.phase,
                                            wall_seconds=args.wall_seconds, grace_seconds=args.grace_seconds,
                                            configuration_sha256=args.configuration_sha256, plan=plan)
        _require(authorized, 'Reservation already exists; no automatic retry or second launch')
        deadline = plan['monotonic_start_ns'] / 1000000000 + args.wall_seconds
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            original_handlers[sig] = signal.signal(sig, interrupted)
        result = dict(process_pid=None, process_group=None, terminal_status='setup-failed',
                      command_returncode=None, error=None)
        preflight = None
        try:
            _require(interrupted_signal is None, 'Interrupted before command setup')
            if args.mode == 'gpu':
                with gpu_lease(args.device_uuid, Path('/tmp/dust-gpu-leases')):
                    preflight = verify_idle(args.device_uuid, deadline)
                    result = execute(args.command, deadline, args.grace_seconds,
                                     plan['monotonic_start_ns'], args.device_uuid,
                                     lambda: interrupted_signal is not None)
            else:
                result = execute(args.command, deadline, args.grace_seconds,
                                 plan['monotonic_start_ns'], None,
                                 lambda: interrupted_signal is not None)
        except UnknownOutcome:
            raise
        except (OSError, BudgetError, subprocess.SubprocessError) as exc:
            result['error'] = str(exc)
            if interrupted_signal is not None:
                result['terminal_status'] = 'interrupted'
        for sig in original_handlers:
            signal.signal(sig, signal.SIG_IGN)
        end = time.monotonic_ns()
        receipt = dict(plan, **result, monotonic_end_ns=end,
                       device_preflight=preflight,
                       charged_elapsed_seconds=(end - plan['monotonic_start_ns'] + 999999999) // 1000000000)
        write_receipt(args.receipt, receipt)
        summary = ledger._finish_direct(args.allocation_id, receipt)
        print(json.dumps(summary, sort_keys=True))
        if receipt['terminal_status'] == 'timeout':
            return 124
        if receipt['terminal_status'] == 'interrupted':
            return 128 + interrupted_signal
        if receipt['terminal_status'] == 'setup-failed':
            return 2
        return result['command_returncode'] if result['command_returncode'] >= 0 else 128 - result['command_returncode']
    except (OSError, BudgetError, subprocess.SubprocessError) as exc:
        print(f'direct-gpu-allocation: {exc}', file=sys.stderr)
        return 2
    finally:
        for sig, handler in original_handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
