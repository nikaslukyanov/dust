"""CPU-only execution probes; these receipts are never native GPU evidence."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from gpu_budget import BudgetError, BudgetLedger


SCRIPT = Path(__file__).with_name('direct_gpu_allocation.py')
CONFIG = 'b' * 64
pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Direct supervisor requires Linux')


def invocation(tmp_path, code, *, identity='direct', wall=3, grace=1, mode='cpu-wall'):
    return [sys.executable, '-B', str(SCRIPT), '--ledger', str(tmp_path / 'ledger.jsonl'),
            '--allocation-id', identity, '--phase', 'development', '--wall-seconds', str(wall),
            '--grace-seconds', str(grace), '--configuration-sha256', CONFIG,
            '--mode', mode, '--receipt', str(tmp_path / (identity + '.json')),
            '--', sys.executable, '-B', '-c', code]


def run(tmp_path, code, **kwargs):
    result = subprocess.run(invocation(tmp_path, code, **kwargs), text=True, capture_output=True,
                            timeout=15)
    assert (tmp_path / (kwargs.get('identity', 'direct') + '.json')).exists(), result.stderr
    receipt = json.loads((tmp_path / (kwargs.get('identity', 'direct') + '.json')).read_text())
    return result, receipt, BudgetLedger(tmp_path / 'ledger.jsonl').status()


@pytest.mark.parametrize(('code', 'status', 'returncode'), [
    ('import time; time.sleep(.1)', 'completed', 0),
    ('raise SystemExit(7)', 'failed', 7),
    ('import time; time.sleep(20)', 'timeout', 124),
])
def test_real_cpu_lifecycle(tmp_path, code, status, returncode):
    result, receipt, summary = run(tmp_path, code, wall=1)
    assert result.returncode == returncode, result.stderr
    assert receipt['mode'] == 'cpu-wall'
    assert receipt['device_uuid'] is None
    assert receipt['device_preflight'] is None
    assert receipt['terminal_status'] == status
    assert receipt['command_returncode'] == (None if status == 'timeout' else returncode)
    assert receipt['hostname'] and receipt['boot_identity']
    assert receipt['process_pid'] == receipt['process_group'] > 0
    assert receipt['monotonic_end_ns'] >= receipt['monotonic_start_ns']
    duration = receipt['monotonic_end_ns'] - receipt['monotonic_start_ns']
    assert receipt['charged_elapsed_seconds'] == (duration + 999999999) // 1000000000
    assert receipt['command_sha256'] == hashlib.sha256(json.dumps(
        receipt['command_argv'], separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    assert summary['charged_gpu_seconds'] == receipt['charged_elapsed_seconds']
    assert summary['allocations'][0]['accounting_mode'] == 'cpu-wall'
    assert summary['allocations'][0]['state'] == 'reconciled'
    assert (tmp_path / 'direct.json').stat().st_mode & 0o222 == 0


def test_reservation_precedes_command_and_cannot_launch_twice(tmp_path):
    marker = tmp_path / 'marker'
    code = f'from pathlib import Path; Path({str(marker)!r}).open("a").write("once\\n")'
    result, receipt, _ = run(tmp_path, code)
    assert result.returncode == 0, result.stderr
    result = subprocess.run(invocation(tmp_path, code), capture_output=True, text=True)
    assert result.returncode == 2
    assert marker.read_text() == 'once\n'
    events = [json.loads(line) for line in (tmp_path / 'ledger.jsonl').read_text().splitlines()]
    assert events[0]['kind'] == 'direct_reserved'
    assert events[-1]['kind'] == 'direct_finished'
    assert events[-1]['receipt'] == receipt
    changed_command = invocation(tmp_path, 'raise SystemExit(9)')
    changed_command[changed_command.index('--receipt') + 1] = str(tmp_path / 'changed.json')
    changed = subprocess.run(changed_command, capture_output=True, text=True)
    assert changed.returncode == 2
    assert 'configuration' in changed.stderr.lower()


def test_unknown_supervisor_outcome_keeps_full_charge_and_blocks_admission(tmp_path):
    marker = tmp_path / 'pid'
    code = f'import os,time; open({str(marker)!r},"w").write(str(os.getpid())); time.sleep(20)'
    process = subprocess.Popen(invocation(tmp_path, code, wall=2), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists()
        pid = int(marker.read_text())
        process.kill()
        process.communicate(timeout=5)
        time.sleep(1.3)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        ledger = BudgetLedger(tmp_path / 'ledger.jsonl')
        summary = ledger.status()
        assert summary['charged_gpu_seconds'] == 3
        assert summary['blocked_by_unknown_direct'] is True
        assert not (tmp_path / 'direct.json').exists()
        with pytest.raises(BudgetError):
            ledger.reserve('another', phase='confirmation', wall_seconds=1,
                           grace_seconds=0, gpus=1, configuration_sha256=CONFIG)
        result = subprocess.run(invocation(tmp_path, code, wall=2), text=True, capture_output=True)
        assert result.returncode == 2
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def test_sigterm_reaps_and_receipts_interruption(tmp_path):
    marker = tmp_path / 'pid'
    code = f'import os,time; open({str(marker)!r},"w").write(str(os.getpid())); time.sleep(20)'
    process = subprocess.Popen(invocation(tmp_path, code), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert marker.exists()
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=5)
    receipt = json.loads((tmp_path / 'direct.json').read_text())
    assert process.returncode == 128 + signal.SIGTERM
    assert receipt['terminal_status'] == 'interrupted'
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_native_mode_does_not_silently_fall_back_to_cpu(tmp_path):
    result = subprocess.run(invocation(tmp_path, 'pass', mode='gpu'), capture_output=True, text=True)
    assert result.returncode == 2
    assert not (tmp_path / 'direct.json').exists()


def plan():
    argv = ['true']
    return dict(mode='cpu-wall', device_uuid=None, command_argv=argv,
                command_sha256=hashlib.sha256(b'["true"]').hexdigest(), cwd='/fixture',
                hostname='fixture', boot_identity='cpu-wall:fixture', supervisor_pid=123,
                monotonic_start_ns=1000000000, configuration_sha256=CONFIG)


def reserve_direct(ledger, identity='direct', *, wall=600, grace=30, phase='development'):
    return ledger._reserve_direct(identity, phase=phase, wall_seconds=wall, grace_seconds=grace,
                                  configuration_sha256=CONFIG, plan=plan())


def finish_direct(ledger, seconds, *, mode='cpu-wall'):
    receipt = dict(plan(), process_pid=124, process_group=124,
                   monotonic_end_ns=(seconds + 1) * 1000000000,
                   charged_elapsed_seconds=seconds, terminal_status='completed',
                   command_returncode=0, error=None, device_preflight=None)
    receipt['mode'] = mode
    return ledger._finish_direct('direct', receipt)


def test_known_number_direct_and_slurm_share_phase_and_total_ceiling(tmp_path):
    ledger = BudgetLedger(tmp_path / 'ledger.jsonl')
    ledger.reserve('slurm', phase='development', wall_seconds=10000, grace_seconds=0,
                   gpus=1, configuration_sha256=CONFIG)
    with pytest.raises(BudgetError):
        reserve_direct(ledger, wall=800, grace=1)
    assert reserve_direct(ledger, wall=799, grace=1) is True
    assert reserve_direct(ledger, wall=799, grace=1) is False
    assert ledger.status()['charged_gpu_seconds'] == 10800
    finish_direct(ledger, 700)
    assert ledger.status()['charged_gpu_seconds'] == 10700
    ledger.reserve('confirmation', phase='confirmation', wall_seconds=10900, grace_seconds=0,
                   gpus=1, configuration_sha256=CONFIG)
    with pytest.raises(BudgetError):
        reserve_direct(ledger, identity='beyond-total', wall=1, grace=0, phase='confirmation')


def test_cpu_receipt_cannot_be_promoted_or_reconciled_with_slurm(tmp_path):
    ledger = BudgetLedger(tmp_path / 'ledger.jsonl')
    reserve_direct(ledger)
    with pytest.raises(BudgetError):
        finish_direct(ledger, 10, mode='gpu')
    with pytest.raises(BudgetError):
        ledger.attach('direct', cluster='fixture', job_id='42', raw_evidence='manual', provenance='fixture')
    assert ledger.status()['charged_gpu_seconds'] == 630
    assert ledger.status()['blocked_by_unknown_direct'] is True


def test_direct_overrun_charged_fully_and_blocks_further_admission(tmp_path):
    ledger = BudgetLedger(tmp_path / 'ledger.jsonl')
    reserve_direct(ledger)
    finish_direct(ledger, 700)
    assert ledger.status()['charged_gpu_seconds'] == 700
    assert ledger.status()['blocked_by_overrun'] is True
    with pytest.raises(BudgetError):
        ledger.reserve('later', phase='confirmation', wall_seconds=1, grace_seconds=0,
                       gpus=1, configuration_sha256=CONFIG)


def test_child_receives_single_case_enclosing_start_and_cpu_cuda_mask(tmp_path):
    output = tmp_path / 'env.json'
    code = ('import os,json,time; '
            f'json.dump(dict(start=os.environ["DUST_ALLOCATION_START_MONOTONIC"], '
            f'now=time.monotonic(), cuda=os.environ["CUDA_VISIBLE_DEVICES"]),open({str(output)!r},"w"))')
    result, receipt, _ = run(tmp_path, code)
    assert result.returncode == 0, result.stderr
    captured = json.loads(output.read_text())
    assert float(captured['start']) == receipt['monotonic_start_ns'] / 1000000000
    assert float(captured['start']) < captured['now']
    assert captured['cuda'] == ''


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux subreaper supervision')
@pytest.mark.parametrize('ending', ['timeout', 'supervisor-death', 'leader-exit'])
def test_nested_sessions_are_terminated_and_reaped(tmp_path, ending):
    marker = tmp_path / 'nested-pid'
    child = f'import os,time; open({str(marker)!r},"w").write(str(os.getpid())); time.sleep(20)'
    code = ('import subprocess,sys,time; '
            f'subprocess.Popen([sys.executable,"-B","-c",{child!r}],start_new_session=True); '
            + ('time.sleep(.2)' if ending == 'leader-exit' else 'time.sleep(20)'))
    process = subprocess.Popen(invocation(tmp_path, code, wall=1), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists()
        nested_pid = int(marker.read_text())
        if ending == 'supervisor-death':
            process.kill()
        _stdout, stderr = process.communicate(timeout=8)
        with pytest.raises(ProcessLookupError):
            os.kill(nested_pid, 0)
        if ending == 'supervisor-death':
            assert not (tmp_path / 'direct.json').exists()
            assert BudgetLedger(tmp_path / 'ledger.jsonl').status()['charged_gpu_seconds'] == 2
        else:
            assert process.returncode == (0 if ending == 'leader-exit' else 124), stderr
            receipt = json.loads((tmp_path / 'direct.json').read_text())
            assert receipt['terminal_status'] == ('completed' if ending == 'leader-exit' else 'timeout')
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=8)


def test_signal_at_postfork_close_waits_for_owned_cleanup(tmp_path):
    marker = tmp_path / 'owned-pid'
    code = ('import signal,os,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
            f'open({str(marker)!r},"w").write(str(os.getpid())); time.sleep(20)')
    arguments = invocation(tmp_path, code, wall=3)[3:]
    harness = f'''
import os,signal,sys,time
sys.path.insert(0,{str(SCRIPT.parent)!r})
import direct_gpu_allocation as direct
owner=os.getpid()
armed=False
fork=os.fork
close=os.close
def injected_fork():
    global armed
    child=fork()
    if child>0:
        armed=True
    return child
def injected_close(fd):
    global armed
    close(fd)
    if armed and os.getpid()==owner:
        armed=False
        deadline=time.monotonic()+2
        while not os.path.exists({str(marker)!r}) and time.monotonic()<deadline:
            time.sleep(.01)
        os.kill(owner,signal.SIGTERM)
direct.os.fork=injected_fork
direct.os.close=injected_close
raise SystemExit(direct.main({arguments!r}))
'''
    result = subprocess.run([sys.executable, '-B', '-c', harness], capture_output=True,
                            text=True, timeout=10)
    assert result.returncode == 143, result.stderr
    assert marker.exists()
    receipt = json.loads((tmp_path / 'direct.json').read_text())
    assert receipt['process_pid'] == int(marker.read_text())
    assert receipt['terminal_status'] == 'interrupted'
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
