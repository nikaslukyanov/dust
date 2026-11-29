import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


PILOT = Path(__file__).resolve().parent
ARCHIVE = PILOT / 'archive'


def run_cli(directory, *flags):
    return subprocess.run(
        [sys.executable, *flags, '-IB', str(directory / 'verify_pilot.py')],
        capture_output=True, text=True,
    )


def test_saved_archive_reproduces_known_work_and_paired_quality():
    checked = run_cli(PILOT)
    assert checked.returncode == 0, checked.stderr
    assert checked.stdout == (PILOT / 'summary.json').read_text()
    summary = json.loads(checked.stdout)
    assert summary['status'] == 'pass'
    assert len(summary['cells']) == 180
    assert len(summary['contrasts']) == 360
    assert all([row['seed'] for row in cell['samples']] == list(range(100, 116))
               for cell in summary['cells'])
    first = summary['cells'][0]
    assert first['work']['suffix_flops'] == {
        'needed': 35_740_033_482_752, 'dense_executed': 46_179_488_366_592,
    }
    assert first['work']['batched_suffix_calls'] == 16
    assert first['samples'][0]['layer_cosine'] == pytest.approx(0.14133668496941001)
    assert first['metrics']['layer_cosine']['mean'] == pytest.approx(0.12095922837994603)
    assert first['metrics']['layer_cosine']['sample_sd'] == pytest.approx(0.012283677779571482)
    late = summary['cells'][31]
    assert late['work']['suffix_flops'] == {
        'needed': 5_360_790_274_048, 'dense_executed': 6_597_069_766_656,
    }
    contrast = next(row for row in summary['contrasts']
                    if (row['state'], row['nrep'], row['layer'], row['sigma'], row['method'], row['baseline'])
                    == ('initialized', 2, 0, 0.1, 'hadamard', 'separate/2'))
    assert contrast['deltas']['layer_cosine'] == pytest.approx(
        dict(n=16, mean=0.004461588831449786, sample_sd=0.015876025055146827),
    )
    assert contrast['deltas']['host_ms'] == pytest.approx(
        dict(n=16, mean=25.494773712125607, sample_sd=0.34919873388399225),
    )


def test_saved_archive_runs_standalone(tmp_path):
    shutil.copy2(PILOT / 'verify_pilot.py', tmp_path)
    shutil.copytree(ARCHIVE, tmp_path / 'archive')
    checked = run_cli(tmp_path, '-O')
    assert checked.returncode == 0, checked.stderr
    assert checked.stdout == (PILOT / 'summary.json').read_text()


def test_standalone_cli_rejects_python_310(tmp_path):
    verifier = shutil.copy2(PILOT / 'verify_pilot.py', tmp_path)
    checked = subprocess.run(
        [sys.executable, '-OIB', '-c',
         'import runpy, sys\n'
         'sys.version_info = (3, 10, 19, "final", 0)\n'
         'runpy.run_path(sys.argv.pop(1), run_name="__main__")', verifier],
        capture_output=True, text=True,
    )
    assert checked.returncode == 1
    assert 'Python 3.11 or newer' in checked.stderr
    assert not checked.stdout


def test_resealed_inventory_is_rejected_under_optimization(tmp_path):
    shutil.copy2(PILOT / 'verify_pilot.py', tmp_path)
    archive = tmp_path / 'archive'
    shutil.copytree(ARCHIVE, archive)
    receipt = archive / 'submission.txt'
    receipt.write_text('14168437\n')
    inventory = archive / 'inventory.sha256'
    new_digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    inventory.write_text(''.join(
        f'{new_digest}  submission.txt\n' if line.endswith('  submission.txt\n') else line
        for line in inventory.read_text().splitlines(keepends=True)
    ))
    checked = run_cli(tmp_path, '-O')
    assert checked.returncode != 0
    assert 'publisher inventory SHA-256' in checked.stderr
    assert not checked.stdout


def test_missing_native_artifact_is_rejected(tmp_path):
    shutil.copy2(PILOT / 'verify_pilot.py', tmp_path)
    archive = tmp_path / 'archive'
    shutil.copytree(ARCHIVE, archive)
    (archive / 'diagnostics/result.json.gz').unlink()
    checked = run_cli(tmp_path)
    assert checked.returncode != 0
    assert 'archive member roster' in checked.stderr
    assert not checked.stdout


@pytest.mark.parametrize(('path', 'value', 'message'), [
    (('status',), 'failed', 'complete result'),
    (('source_after', 'commit'), '0' * 40, 'source identity'),
    (('frozen_states', 0, 'model_state_sha256_after'), '0' * 64, 'frozen model'),
    (('frozen_states', 0, 'reference', 'autocast_enabled'), True, 'reference precision'),
    (('cells', 1, 'method'), 'separate', 'cell roster'),
    (('cells', 0, 'samples', 0, 'seed'), 101, 'sample seeds'),
    (('cells', 0, 'samples', 0, 'method_position'), 1, 'method position'),
    (('cells', 0, 'samples', 0, 'host_ms'), 0, 'sample timing'),
    (('cells', 0, 'samples', 0, 'per_group', 'layer', 'cosine'), 0.5, 'group cosine'),
    (('cells', 0, 'timing', 'cuda_event', 'p90_ms'), 10, 'timing percentile'),
    (('cells', 0, 'summary', 'per_layer_type', 'mlp', 'cosine', 'sample_sd'), 0.5, 'sample SD'),
    (('cells', 0, 'work', 'suffix_flops', 'needed'), 1, 'suffix work'),
    (('cells', 0, 'matrix_statistics', 'transformer.h.0.attn.c_proj.weight', 'coordinates'), 0, 'matrix coordinates'),
    (('cells', 0, 'matrix_statistics', 'transformer.h.0.attn.c_proj.weight', 'empirical_bias_norm'), 1, 'bias identity'),
])
def test_corrupted_records_are_rejected(path, value, message):
    from verify_pilot import VerificationError, audit_records

    manifest = json.loads((ARCHIVE / 'diagnostics/manifest.json').read_bytes())
    result = json.loads(gzip.decompress((ARCHIVE / 'diagnostics/result.json.gz').read_bytes()))
    record = result
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    with pytest.raises(VerificationError, match=message):
        audit_records(manifest, result)
