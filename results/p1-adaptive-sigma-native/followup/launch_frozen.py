import hashlib
import json
from pathlib import Path
import subprocess
import sys


base = Path(__file__).resolve().parent
context = json.loads((base / 'context.json').read_text())
source = Path(context['checkout'])
smoke = json.loads((base / 'smoke/output/smoke.json').read_text())
if smoke['status'] != 'native-pass' or smoke['gpu'] != 'NVIDIA L40S':
    raise ValueError('A verified native L40S smoke is required')
commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
if commit != context['commit'] or subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True):
    raise ValueError('The pinned launch checkout changed')
draft = source / 'tasks/p1-protocol-draft.json'
if hashlib.sha256(draft.read_bytes()).hexdigest() != '0f912e4da0f33afab5809eb98e5ddeeb1389faf9764fa5890af5efc3542ba7c9':
    raise ValueError('The predeclared development design changed')
command = [
    sys.executable, 'scripts/sigma_experiment.py', 'all', '--slurm',
    '--draft', str(draft), '--data-dir', context['data'], '--warmup', '1',
    '--calibration-checkpoint', '/insomnia001/home/pts2125/hpml/dust/runs/baseline-gpu-20261118-172822/seed-42/backprop/best.pt',
    '--evaluation-checkpoint', '/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/controls-10m-43ad4c7-20261130/seed-43/backprop/best.pt',
    '--output', context['frozen'],
]
if Path(context['frozen']).exists():
    raise ValueError('Frozen launch already exists; inspect its submitted job before any retry')
preview = subprocess.run([*command, '--dry-run'], cwd=source, text=True, capture_output=True)
(base / 'frozen-preview.json').write_text(json.dumps(dict(
    argv=[*command, '--dry-run'], returncode=preview.returncode,
    stdout=preview.stdout, stderr=preview.stderr), indent=2) + '\n')
preview.check_returncode()
if Path(context['frozen']).exists():
    raise ValueError('Dry-run unexpectedly created the launch output')
print(preview.stdout, flush=True)
subprocess.run(command, cwd=source, check=True)
