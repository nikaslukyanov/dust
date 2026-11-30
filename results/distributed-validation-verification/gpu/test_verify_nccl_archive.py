import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import verify_nccl_archive as audit


GPU = Path(__file__).resolve().parent
ARCHIVE = GPU / 'archive'


def read(name):
    return json.loads((ARCHIVE / name).read_bytes())


def test_native_archive_summary():
    completed = subprocess.run(
        [sys.executable, '-IB', str(GPU / 'verify_nccl_archive.py')],
        check=True, capture_output=True,
    )
    assert completed.stdout == (GPU / 'verification.json').read_bytes()
    report = json.loads(completed.stdout)
    assert report['exits'] == {'0': 34, '-15': 8, '1': 6}
    assert report['launches'] == 24
    assert report['compact_records'] == 48
    assert report['cases']['d-variance-straight']['work']['flops'] == 180432402382848.0
    assert report['cases']['d-agreement-straight']['work']['draws'] == 2076


def test_changed_file_is_rejected(tmp_path):
    copied = tmp_path / 'archive'
    shutil.copytree(ARCHIVE, copied)
    (copied / 'submission.txt').write_text('99999999\n')
    with pytest.raises(ValueError, match='SHA-256 differs for submission.txt'):
        audit.check_inventory(copied)


@pytest.mark.parametrize('member', ['commit', 'files'])
def test_changed_source_is_rejected(member):
    source = read('proof/specification.json')['source']
    if member == 'commit':
        source['commit'] = 'a' * 40
    else:
        source['files']['dust.py'] = '0' * 64
    with pytest.raises(ValueError, match='source'):
        audit.check_source(ARCHIVE, source)


@pytest.mark.parametrize(('changes', 'message'), [
    ({'rank': 0}, 'rank roster'),
    ({'exit_code': 1}, 'exit code'),
    ({'runtime': {'device': 'cuda:0'}}, 'runtime'),
])
def test_invalid_process_is_rejected(changes, message):
    proof = read('proof/proof.json')
    proof['commands']['b-fixed'][1].update(changes)
    with pytest.raises(ValueError, match=message):
        audit.check_processes(ARCHIVE, proof)


def test_wrong_generation_rank_is_rejected():
    descriptor = read('proof/proof.json')['checks']['d-variance']['stopped']
    descriptor['files'][1]['name'] = descriptor['files'][0]['name']
    with pytest.raises(ValueError, match='descriptor rank'):
        audit.check_descriptor(descriptor, 2, 'd-variance stopped')


def test_changed_cumulative_work_is_rejected():
    bundle = audit.read_compact(ARCHIVE)
    rows = [json.loads(line) for line in bundle['checkpoints/d-agreement-straight/metrics.jsonl'].splitlines()]
    rows[2]['flops_executed'] += 32
    with pytest.raises(ValueError, match='work at step 2'):
        audit.check_history('d-agreement', rows)


def test_incomplete_native_proof_is_rejected():
    proof = read('proof/proof.json')
    proof['status'] = 'incomplete'
    with pytest.raises(ValueError, match='native proof status'):
        audit.check_processes(ARCHIVE, proof)
