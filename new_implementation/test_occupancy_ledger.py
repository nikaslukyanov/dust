import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from occupancy_ledger import AttemptLedger


def test_failed_and_killed_attempts_charge_time_but_idle_does_not(tmp_path):
    now = [100.]
    path = tmp_path / 'ledger.jsonl'
    options = dict(total_seconds=60, reserved_seconds=30, close_seconds=1,
                   scope='cpu-wall', monotonic=lambda: now[0])
    with AttemptLedger(path, **options) as ledger:
        first = ledger.start('case', 'a' * 64, 'development', 10)
        now[0] = 103.
        ledger.finish(first['attempt_id'], 'failed', 1)
    now[0] = 1000.
    with AttemptLedger(path, **options) as ledger:
        assert ledger.prior('case', 'a' * 64) == 3
        second = ledger.start('case', 'a' * 64, 'development', 10)
        ledger.attach(second['attempt_id'], 12345)
        now[0] = 1005.
        ledger.finish(second['attempt_id'], 'interrupted', -9)
        assert ledger.prior('case', 'a' * 64) == 8
        assert ledger.available('development') == 21
        with pytest.raises(ValueError):
            ledger.start('case', 'b' * 64, 'development', 1)


def test_reserve_prevents_launch_and_incomplete_ledger_needs_evidence(tmp_path):
    now = [0.]
    path = tmp_path / 'ledger.jsonl'
    options = dict(total_seconds=20, reserved_seconds=10, close_seconds=1,
                   scope='cpu-wall', monotonic=lambda: now[0])
    with AttemptLedger(path, **options) as ledger:
        with pytest.raises(ValueError):
            ledger.start('case', 'a' * 64, 'development', 10)
        attempt = ledger.start('case', 'a' * 64, 'development', 8)
    with AttemptLedger(path, **options) as ledger:
        with pytest.raises(ValueError, match='Unfinished'):
            ledger.start('other', 'a' * 64, 'development', 1)
        ledger.recover(attempt['attempt_id'], charged_seconds=11,
                       evidence='scheduler confirms release after 11 seconds')
        assert ledger.available('development') == 0
        with pytest.raises(ValueError):
            ledger.start('other', 'a' * 64, 'development', 1)
    with path.open('a') as stream:
        stream.write('{partial')
    before = path.read_bytes()
    with pytest.raises(ValueError):
        with AttemptLedger(path, **options):
            pass
    assert path.read_bytes() == before


def test_torn_final_newline_rejected_without_mutation(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    with AttemptLedger(path, scope='cpu-wall'):
        pass
    path.write_bytes(path.read_bytes().rstrip(b'\n'))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        with AttemptLedger(path, scope='cpu-wall'):
            pass
    assert path.read_bytes() == before
