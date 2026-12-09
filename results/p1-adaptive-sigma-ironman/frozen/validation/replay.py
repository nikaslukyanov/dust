import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from sigma_experiment import verified_frozen_summary


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).resolve().parent
NATIVE = Path('/Users/patrick/Documents/school/hpml/dust/runs/p0-p1-development/ironman/completed-frozen/frozen-0fbdb26')
CPU = EVIDENCE / 'cpu/runs/frozen-public'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


for archive in (NATIVE, CPU):
    before = {str(path): digest(path) for path in archive.rglob('*') if path.is_file()}
    report = verified_frozen_summary(archive)
    assert report == read(archive / 'summary.json')
    assert before == {str(path): digest(path) for path in archive.rglob('*') if path.is_file()}
    sample_count = sum(len(read(archive / entry['directory'] / 'result.json')[
        'quality']['populations'][0]['samples']) for entry in read(archive / 'roster.json'))
    print(f'{archive.name}: unchanged summary, decision={report["decision"]}, samples={sample_count}, '
          f'discarded_attempts={len(report["discarded_attempts"])}', flush=True)

with tempfile.TemporaryDirectory(dir=EVIDENCE) as temporary:
    run = Path(temporary) / 'corrupt'
    shutil.copytree(CPU, run)
    case = run / read(run / 'roster.json')[0]['directory']
    result = read(case / 'result.json')
    result['quality']['populations'][0]['samples'][0]['per_matrix'][
        'transformer.h.0.mlp.c_fc.weight']['squared_error'] *= 2
    write(case / 'result.json', result)
    receipt = read(case / 'receipt.json')
    receipt['result_sha256'] = digest(case / 'result.json')
    write(case / 'receipt.json', receipt)
    completion = read(case.parent / 'complete.json')
    for name in ('result', 'receipt'):
        completion[f'{case.name}/{name}.json'] = digest(case / f'{name}.json')
    write(case.parent / 'complete.json', completion)
    (run / 'summary.json').unlink()
    public = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/sigma_experiment.py'),
                             'summarize', '--output', str(run)], capture_output=True, text=True)
    print(f'rehashed corruption: exit={public.returncode}, stdout={public.stdout.strip()}, '
          f'stderr={public.stderr.strip()}', flush=True)
    assert public.returncode == 1, 'Public reader accepted internally inconsistent raw squared error'
    assert 'inconsistent' in public.stderr
    assert not (run / 'summary.json').exists()
