import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = 'scripts/summarize_trace.py'


def run_cli(source, output):
    return subprocess.run(
        [sys.executable, '-S', SCRIPT, '--kineto', str(source), '--output', str(output)],
        cwd=ROOT, capture_output=True, text=True,
    )


@pytest.mark.parametrize('compressed', [True, False])
def test_offline_cli_preserves_input_and_refuses_output_reuse(tmp_path, compressed):
    source = tmp_path / ('trace.json.gz' if compressed else 'trace.json')
    output = tmp_path / 'summary.json'
    payload = json.dumps({
        'schemaVersion': 1, 'displayTimeUnit': 'ms',
        'traceEvents': [
            dict(ph='X', cat='user_annotation', name='dust/clean', ts=0, dur=1, pid=100, tid=100),
            dict(ph='X', cat='cpu_op', name='aten::mm', ts=0.1, dur=0.2, pid=100, tid=100),
        ],
    }).encode()
    original = gzip.compress(payload) if compressed else payload
    source.write_bytes(original)

    result = run_cli(source, output)
    assert result.returncode == 0, result.stderr
    first = output.read_bytes()
    report = json.loads(first)
    assert report['schema_version'] == 1 and report['input']['schema_version'] == 1
    assert report['input']['sha256'] == hashlib.sha256(original).hexdigest()
    assert report['input']['format'] == 'kineto'
    assert report['argv'] == [SCRIPT, '--kineto', str(source), '--output', str(output)]
    assert report['windows'][0]['scope'] == 'activity_envelope'
    assert report['status'] == 'unavailable'
    assert source.read_bytes() == original

    assert run_cli(source, output).returncode != 0
    assert output.read_bytes() == first
    assert run_cli(source, source).returncode != 0
    assert source.read_bytes() == original


@pytest.mark.parametrize('payload', [b'{"traceEvents":[', b'{"traceEvents":null}',
                                    b'{"displayTimeUnit":"minutes","traceEvents":[]}'])
def test_invalid_trace_fails_before_creating_output(tmp_path, payload):
    source = tmp_path / 'invalid.json'
    output = tmp_path / 'summary.json'
    source.write_bytes(payload)
    result = run_cli(source, output)
    assert result.returncode != 0
    assert 'error:' in result.stderr
    assert not output.exists()
