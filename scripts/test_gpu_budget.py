"""Known-number accounting checks. These fixtures do not execute GPU work."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest

from gpu_budget import BudgetError, BudgetLedger


CONFIG = 'a' * 64
HEADER = 'Cluster|JobIDRaw|State|Start|End|ElapsedRaw|AllocTRES\n'


def sacct(seconds=300, *, job='123', state='COMPLETED', gpus=1):
    from datetime import datetime, timedelta

    start = datetime(2026, 12, 11, 12)
    end = start + timedelta(seconds=seconds)
    return (HEADER + f'insomnia|{job}|{state}|{start.isoformat()}|{end.isoformat()}|'
            f'{seconds}|cpu=4,gres/gpu={gpus},gres/gpu:a100={gpus}\n')


def reserve(ledger, identity='probe', *, phase='development', wall=600, grace=30, gpus=1):
    return ledger.reserve(identity, phase=phase, wall_seconds=wall, grace_seconds=grace,
                          gpus=gpus, configuration_sha256=CONFIG)


def attach(ledger, identity='probe', job='123'):
    return ledger.attach(identity, cluster='insomnia', job_id=job,
                         raw_evidence=f'Submitted batch job {job}\n',
                         provenance='fixture sbatch receipt, not a real submission')


def reconcile(ledger, raw, identity='probe'):
    return ledger.reconcile(identity, raw_sacct=raw,
                            provenance='fixture sacct allocation export, UTC')


def test_allocation_includes_startup_gaps_and_teardown(tmp_path):
    ledger = BudgetLedger(tmp_path / 'allocations.jsonl')
    reserve(ledger)
    attach(ledger)
    # Child attempts took 40 + 80 seconds; the enclosing allocation held 300.
    raw = sacct() + 'insomnia|123.batch|COMPLETED|Unknown|Unknown|120|gres/gpu=1\n'
    reconcile(ledger, raw)
    before = (tmp_path / 'allocations.jsonl').read_bytes()
    reconcile(ledger, raw)
    assert (tmp_path / 'allocations.jsonl').read_bytes() == before
    status = ledger.status()
    assert status['charged_gpu_seconds'] == 300
    assert status['actual_gpu_seconds'] == 300
    assert status['reserved_gpu_seconds'] == 0
    assert raw in (tmp_path / 'allocations.jsonl').read_text().replace('\\n', '\n')
    assert 'fixture sacct allocation export, UTC' in (tmp_path / 'allocations.jsonl').read_text()


def test_pending_and_completed_allocations_share_one_budget(tmp_path):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger, 'completed', wall=1200, grace=0, gpus=2)
    attach(ledger, 'completed', '123')
    reconcile(ledger, sacct(1000, gpus=2), 'completed')
    reserve(ledger, 'pending', wall=4000, grace=100, gpus=2)
    attach(ledger, 'pending', '124')
    assert ledger.status()['charged_gpu_seconds'] == 10200
    assert ledger.status()['actual_gpu_seconds'] == 2000
    assert ledger.status()['reserved_gpu_seconds'] == 8200
    with pytest.raises(BudgetError):
        reserve(ledger, 'too-large', wall=601, grace=0)
    reserve(ledger, 'fits', wall=600, grace=0)
    assert ledger.status()['development_remaining_gpu_seconds'] == 0


def test_reservation_retries_never_authorize_second_submission(tmp_path):
    path = tmp_path / 'budget.jsonl'
    ledger = BudgetLedger(path)
    first = reserve(ledger)
    before = path.read_bytes()
    repeated = reserve(BudgetLedger(path))
    assert first['submission_authorized'] is True
    assert repeated['submission_authorized'] is False
    assert path.read_bytes() == before
    assert ledger.status()['charged_gpu_seconds'] == 630
    with pytest.raises(BudgetError):
        reserve(ledger, wall=601)
    attach(ledger)
    attach(ledger)
    with pytest.raises(BudgetError):
        attach(ledger, job='124')
    reserve(ledger, 'duplicate-job')
    with pytest.raises(BudgetError):
        attach(ledger, 'duplicate-job')


def test_development_cannot_spend_confirmation_reserve(tmp_path):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger, wall=10799, grace=1)
    with pytest.raises(BudgetError):
        reserve(ledger, 'one-more', wall=1, grace=0)
    reserve(ledger, 'final', phase='confirmation', wall=10799, grace=1)
    assert ledger.status()['charged_gpu_seconds'] == 21600
    with pytest.raises(BudgetError):
        reserve(ledger, 'beyond-total', phase='confirmation', wall=1, grace=0)


@pytest.mark.parametrize('state', ['FAILED', 'CANCELLED by 42', 'TIMEOUT', 'OUT_OF_MEMORY'])
def test_failed_allocated_jobs_still_charge_elapsed(tmp_path, state):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger)
    attach(ledger)
    reconcile(ledger, sacct(450, state=state))
    assert ledger.status()['charged_gpu_seconds'] == 450


def test_only_evidenced_never_allocated_cancellation_can_charge_zero(tmp_path):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger)
    attach(ledger)
    raw = HEADER + 'insomnia|123|CANCELLED by 42|Unknown|2026-12-11T12:00:00|0|\n'
    reconcile(ledger, raw)
    assert ledger.status()['charged_gpu_seconds'] == 0


@pytest.mark.parametrize('raw', [
    HEADER,
    sacct(state='RUNNING'),
    sacct(job='124'),
    sacct().replace('insomnia|123|', 'other|123|'),
    HEADER + 'insomnia|123|FAILED|Unknown|2026-12-11T12:00:00|0|\n',
    sacct().replace('2026-12-11T12:05:00', 'Unknown'),
    sacct().replace('|300|', '|299|'),
    sacct().replace('gres/gpu=1', 'gres/gpu=0'),
    sacct().replace('gres/gpu:a100=1', 'gres/gpu:a100=2'),
    sacct() + sacct().split('\n', 1)[1],
    HEADER + 'insomnia|123.batch|COMPLETED|Unknown|Unknown|0|\n',
])
def test_unknown_nonterminal_or_inconsistent_evidence_cannot_release_budget(tmp_path, raw):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger)
    attach(ledger)
    with pytest.raises(BudgetError):
        reconcile(ledger, raw)
    assert ledger.status()['charged_gpu_seconds'] == 630


@pytest.mark.parametrize(('elapsed', 'remaining'), [(700, 20900), (22000, -400)])
def test_overrun_is_charged_in_full_and_blocks_new_launches(tmp_path, elapsed, remaining):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger)
    attach(ledger)
    reconcile(ledger, sacct(elapsed))
    assert ledger.status()['charged_gpu_seconds'] == elapsed
    assert ledger.status()['remaining_gpu_seconds'] == remaining
    assert ledger.status()['blocked_by_overrun'] is True
    with pytest.raises(BudgetError):
        reserve(ledger, 'later', phase='confirmation', wall=1, grace=0)


def test_discrepancy_release_requires_explicit_authoritative_correction(tmp_path):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    reserve(ledger)
    attach(ledger)
    disputed = sacct(12000, gpus=2)
    with pytest.raises(BudgetError):
        reconcile(ledger, disputed)
    with pytest.raises(BudgetError):
        reconcile(ledger, sacct())
    assert ledger.status()['charged_gpu_seconds'] == 24000
    ledger.reconcile('probe', raw_sacct=sacct(), provenance='Explicit corrected sacct fixture, UTC',
                     corrects_sha256=hashlib.sha256(disputed.encode()).hexdigest())
    assert ledger.status()['charged_gpu_seconds'] == 300
    assert ledger.status()['blocked_by_discrepancy'] is False
    reserve(ledger, 'later')


def test_gpu_count_discrepancy_is_preserved_and_blocks_admission(tmp_path):
    path = tmp_path / 'budget.jsonl'
    ledger = BudgetLedger(path)
    reserve(ledger)
    attach(ledger)
    raw = sacct(12000, gpus=2)
    with pytest.raises(BudgetError):
        reconcile(ledger, raw)
    assert ledger.status()['blocked_by_discrepancy'] is True
    assert ledger.status()['allocations'][0]['state'] == 'disputed'
    assert ledger.status()['charged_gpu_seconds'] == 24000
    assert raw in path.read_text().replace('\\n', '\n')
    with pytest.raises(BudgetError):
        reserve(ledger, 'later', phase='confirmation', wall=1, grace=0)


@pytest.mark.parametrize('kwargs', [
    {'phase': 'other'}, {'wall_seconds': 0}, {'wall_seconds': True},
    {'grace_seconds': -1}, {'grace_seconds': 0.5}, {'gpus': 0},
    {'configuration_sha256': 'unbound'},
])
def test_invalid_reservation_cannot_enter_ledger(tmp_path, kwargs):
    ledger = BudgetLedger(tmp_path / 'budget.jsonl')
    arguments = dict(phase='development', wall_seconds=600, grace_seconds=30,
                     gpus=1, configuration_sha256=CONFIG)
    with pytest.raises(BudgetError):
        ledger.reserve('probe', **(arguments | kwargs))
    assert ledger.status()['charged_gpu_seconds'] == 0


@pytest.mark.parametrize('corruption', ['torn', 'malformed', 'changed', 'valid-hash-invalid-record', 'nonfinite'])
def test_corrupt_ledgers_fail_closed(tmp_path, corruption):
    path = tmp_path / 'budget.jsonl'
    ledger = BudgetLedger(path)
    reserve(ledger)
    text = path.read_text()
    if corruption == 'torn':
        path.write_text(text.rstrip('\n'))
    elif corruption == 'malformed':
        path.write_text(text + '{bad json}\n')
    else:
        event = json.loads(text)
        event['wall_seconds'] = float('nan') if corruption == 'nonfinite' else -10
        if corruption == 'valid-hash-invalid-record':
            unsigned = {key: value for key, value in event.items() if key != 'sha256'}
            event['sha256'] = hashlib.sha256(json.dumps(
                unsigned, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        path.write_text(json.dumps(event) + '\n')
    with pytest.raises(BudgetError):
        ledger.status()
    with pytest.raises(BudgetError):
        reserve(ledger, 'later')


def _concurrent_reserve(path, identity):
    try:
        reserve(BudgetLedger(path), identity, wall=7000, grace=0)
        return True
    except BudgetError:
        return False


def test_concurrent_reservations_cannot_overspend_development(tmp_path):
    path = tmp_path / 'budget.jsonl'
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_concurrent_reserve, [path, path], ['one', 'two']))
    assert sorted(results) == [False, True]
    assert BudgetLedger(path).status()['charged_gpu_seconds'] == 7000


def test_real_cli_fixture_lifecycle(tmp_path):
    script = Path(__file__).with_name('gpu_budget.py')
    path = tmp_path / 'budget.jsonl'
    receipt = tmp_path / 'submission.txt'
    receipt.write_text('Submitted batch job 123\n')
    scheduler = tmp_path / 'sacct.txt'
    scheduler.write_text(sacct(180))

    def command(*arguments):
        result = subprocess.run([sys.executable, str(script), '--ledger', str(path), *arguments],
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    reserved = command('reserve', '--allocation-id', 'cli-toy', '--phase', 'development',
                       '--wall-seconds', '300', '--grace-seconds', '10', '--gpus', '1',
                       '--configuration-sha256', CONFIG)
    assert reserved['submission_authorized'] is True
    command('attach', '--allocation-id', 'cli-toy', '--cluster', 'insomnia', '--job-id', '123',
            '--evidence-file', str(receipt), '--provenance', 'CPU CLI toy receipt')
    command('reconcile', '--allocation-id', 'cli-toy', '--sacct-file', str(scheduler),
            '--provenance', 'CPU CLI toy sacct fixture, UTC')
    status = command('status')
    assert status['charged_gpu_seconds'] == 180
    assert status['allocations'][0]['state'] == 'reconciled'
