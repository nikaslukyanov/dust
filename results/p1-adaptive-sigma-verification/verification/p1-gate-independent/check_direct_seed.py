"""Check whether a hand-written current manifest can skip prepare."""
import json
from pathlib import Path
import subprocess
import sys

cases = Path(sys.argv[1]).resolve()
old = Path(sys.argv[2]).resolve() / 'staged-gate-fixture'
source = cases / 'archived-probe' / 'source'
batch = cases / 'manually-authored-manifest'
batch.mkdir()

read = lambda path: json.loads(path.read_text())

launch = read(cases / 'archived-probe' / 'launch.json')
launch.update(sigma_evidence_directory=str(batch / 'missing-frozen-proof'))
(batch / 'launch.json').write_text(json.dumps(launch))

args = ['scripts/ab_experiment.py', 'prepare', '--output', str(batch), '--data-dir', str(old / 'data')]
setup = subprocess.run([sys.executable, *args], cwd=source, capture_output=True, text=True, timeout=60)
print(f'prepare exit {setup.returncode}\n{setup.stderr}', flush=True)
assert setup.returncode == 2 and 'protocol.json' in setup.stderr
assert not (batch / 'manifest.json').exists()

# Replace the source records in a former accepted manifest with current hashes.
# The template uses the same synthetic data. No frozen artifacts are supplied.
current = read(cases / 'positive-synthetic' / 'manifest.json')
previous = read(old / 'complete-synthetic-envelope' / 'manifest.json')
previous.update(sigma_evidence=launch['sigma_evidence'], source=current['source'])
(batch / 'manifest.json').write_text(json.dumps(previous))

args = ['scripts/ab_experiment.py', 'run', '--seed', '42', '--output', str(batch),
        '--data-dir', str(old / 'data')]
seed = subprocess.run([sys.executable, *args], cwd=source, capture_output=True, text=True, timeout=60)
print(f'run exit {seed.returncode}\n{seed.stderr}', flush=True)
assert seed.returncode == 2 and 'requires exactly one visible CUDA GPU' in seed.stderr
assert not (batch / 'environment.ready').exists()
assert not (batch / 'missing-frozen-proof').exists()
assert not (batch / 'seed-42').exists()
