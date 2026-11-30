import gzip
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest


PILOT = Path(__file__).resolve().parent
ARCHIVE = PILOT / 'archive'
VERIFIER = 'verify_code_rates.py'


def run_cli(directory, *flags):
    return subprocess.run(
        [sys.executable, *flags, '-IB', str(directory / VERIFIER)],
        capture_output=True, text=True,
    )


@pytest.fixture(scope='module')
def verifier():
    return runpy.run_path(str(PILOT / VERIFIER))


@pytest.fixture
def records():
    manifest = json.loads((ARCHIVE / 'diagnostics/manifest.json').read_bytes())
    result = json.loads(gzip.decompress((ARCHIVE / 'diagnostics/result.json.gz').read_bytes()))
    return manifest, result


def test_saved_archive_reproduces_native_counts_and_work():
    checked = run_cli(PILOT)
    assert checked.returncode == 0, checked.stderr
    assert checked.stdout == (PILOT / 'summary.json').read_text()
    summary = json.loads(checked.stdout)
    assert summary['audit'] == dict(cells=42, retained_estimates=336, discarded_warmups=126, source_files=31)
    assert len(summary['cells']) == len(summary['contrasts']) == 42
    assert list(summary['states']) == ['initialized', '1m-backprop']
    adjacent = {cell['method']: cell['work'] for cell in summary['cells']
                if cell['grouping'] == 'adjacent-writers' and cell['state'] == 'initialized'}
    row_matched = adjacent['separate/3']
    coded = adjacent['hadamard-8']
    assert row_matched['logical_suffix_rows'] == coded['logical_suffix_rows'] == 24
    assert row_matched['shared_suffix_calls'] == 0
    assert coded['shared_suffix_calls'] == 12
    assert row_matched['suffix_flops'] == dict(needed=16_426_437_967_872, dense_executed=20_890_720_927_744)
    assert coded['suffix_flops'] == dict(needed=17_526_083_813_376, dense_executed=22_265_110_462_464)
    assert coded['per_group']['next_writers']['independent_gaussian_site_fields'] == 6


def test_standalone_cli_runs_under_optimization_and_rejects_altered_source(tmp_path):
    shutil.copy2(PILOT / VERIFIER, tmp_path)
    shutil.copytree(ARCHIVE, tmp_path / 'archive')
    verified = run_cli(tmp_path, '-O')
    assert verified.returncode == 0, verified.stderr
    assert verified.stdout == (PILOT / 'summary.json').read_text()

    source = tmp_path / 'archive/source.tar.gz'
    source.write_bytes(source.read_bytes()[:-1])
    rejected = run_cli(tmp_path, '-O')
    assert rejected.returncode != 0
    assert 'SHA-256 differs at source.tar.gz' in rejected.stderr
    assert not rejected.stdout


def test_known_timing_and_seed_paired_summary(verifier):
    values, baseline = (2, 9, 4), (4, 5, 8)
    assert verifier['distribution'](values) == {
        'min_ms': 2, 'p10_ms': 2.4, 'median_ms': 4, 'p90_ms': 8, 'max_ms': 9,
    }
    assert verifier['metric_stats'](values) == pytest.approx(dict(n=3, mean=5, sample_sd=13**0.5))
    assert verifier['paired_stats'](values, baseline) == pytest.approx(
        dict(n=3, mean=-2/3, sample_sd=(52/3)**0.5),
    )


@pytest.mark.parametrize(('record', 'path', 'value', 'error'), [
    (1, ('cells',), [], 'cell roster'),
    (1, ('cells', 0, 'status'), 'partial', 'complete cell'),
    (0, ('runtime', 'float32_matmul_precision'), 'highest', 'runtime'),
    (0, ('method_order', 0, 'seed'), 201, 'schedule'),
    (0, ('code_triple_products', 'hadamard-4', 'triple_products', 0, 1, 2), 0, 'triple products'),
    (1, ('source_after', 'commit'), '0' * 40, 'source identity'),
    (1, ('frozen_states', 0, 'reference', 'autocast_enabled'), True, 'reference precision'),
    (1, ('frozen_states', 0, 'inputs_targets_sha256_after'), '0' * 64, 'frozen batch'),
    (1, ('cells', 0, 'samples', 0, 'seed'), 201, 'sample seeds'),
    (1, ('cells', 0, 'samples', 0, 'method_position'), 1, 'method position'),
    (1, ('cells', 0, 'samples', 0, 'host_ms'), float('inf'), 'sample timing'),
    (1, ('cells', 0, 'timing', 'cuda_event', 'p90_ms'), 99, 'timing percentile'),
    (1, ('cells', 0, 'work', 'suffix_flops', 'needed'), 1, 'suffix work'),
    (1, ('cells', 0, 'paired_summary', 'timing_delta_ms', 'host_ms', 'mean'), 0, 'paired timing'),
    (1, ('cells', 0, 'summary', 'per_group', 'hidden', 'cosine', 'sample_sd'), 1, 'sample SD'),
    (1, ('cells', 8, 'target_statistics', 'o@3', 'empirical_bias_norm'), 1, 'bias identity'),
    (1, ('cells', 8, 'targets', 'o@3', 'shape'), [512, 2048], 'target shapes'),
    (1, ('cells', 8, 'samples', 0, 'per_kind', 'activation_error', 'cosine'), 0.5, 'per_kind cosine'),
])
def test_rejects_inconsistent_native_record(verifier, records, record, path, value, error):
    record = records[record]
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    with pytest.raises(verifier['VerificationError'], match=error):
        verifier['audit_records'](*records)
