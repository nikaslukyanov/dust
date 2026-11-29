import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import verify_archive as verifier


GPU = Path(__file__).resolve().parent
ARCHIVE = GPU / 'archive'


def read(name):
    return json.loads((ARCHIVE / name).read_text())


def test_resealing_a_substituted_inventory_is_rejected(tmp_path):
    archive = tmp_path / 'archive'
    shutil.copytree(ARCHIVE, archive)
    receipt = archive / 'submission.txt'
    receipt.write_text('99999999\n')
    inventory = archive / 'inventory.sha256'
    inventory.write_text('\n'.join(
        f'{hashlib.sha256(receipt.read_bytes()).hexdigest()}  submission.txt'
        if line.endswith('  submission.txt') else line
        for line in inventory.read_text().splitlines()
    ) + '\n')
    completed = subprocess.run(
        [sys.executable, '-IB', str(GPU / 'verify_archive.py'), str(archive)],
        capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert 'Inventory SHA-256 differs' in completed.stderr


@pytest.mark.parametrize('member', ['checks', 'commands'])
def test_missing_required_proof_is_rejected(member):
    proof = read('proof/proof.json')
    proof[member].pop('frozen')
    with pytest.raises(AssertionError, match=member):
        verifier.check_proof_roster(proof)


@pytest.mark.parametrize(('record', 'key', 'value', 'message'), [
    ('source', 'commit', '0' * 40, 'source commit'),
    ('spec', 'seed', 43, 'experiment specification'),
    ('recipe', 'writers', [8] * 8, 'starting recipe'),
])
def test_changed_protocol_identity_is_rejected(record, key, value, message):
    specification = read('proof/specification.json')
    specification[record][key] = value
    with pytest.raises(AssertionError, match=message):
        verifier.check_protocol(specification)


@pytest.mark.parametrize(('field', 'value'), [
    ('sha256', 'arbitrary'),
    ('shape', [0]),
    ('max_abs_diff', 1),
])
def test_malformed_tensor_comparison_is_rejected(field, value):
    proof = read('proof/proof.json')['checks']['variance-draws']['tensors']
    tensors = read('proof/frozen.json')['model_and_buffers']
    name = 'variance-draws.state.model.lm_head.weight'
    proof[name][field] = value
    with pytest.raises(AssertionError, match=r'state\.model\.lm_head\.weight'):
        verifier.check_tensors('variance-draws', proof, tensors)


def test_native_archive_summary():
    completed = subprocess.run(
        [sys.executable, '-IB', str(GPU / 'verify_archive.py')],
        check=True, capture_output=True,
    )
    assert completed.stdout == (GPU / 'verification.json').read_bytes()
    work = json.loads(completed.stdout)['final_work']
    assert {name: entry['draws'] for name, entry in work.items()} == {
        'hadamard-d0': 4848, 'rademacher-d0': 4848, 'variance-draws': 4848, 'agreement-flops': 4900,
    }
    assert work['agreement-flops']['flops'] == 466798487011328.0
    assert work['variance-draws']['flops'] == 462074576633856.0
