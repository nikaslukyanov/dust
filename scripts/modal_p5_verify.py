"""Run the P5 verification (scripts/p5_verify.sh) on Modal: one L40S container per seed, in parallel.

    pip install modal && modal setup                     # once
    modal run scripts/modal_p5_verify.py                 # seeds 42-46
    modal run scripts/modal_p5_verify.py --seeds 43,44   # only these

Steps: prepare (download the 1M FineWeb data once onto the Volume, run the CPU tests), train (one
container per seed: base, shift10, shift20 on one GPU, so the step-time comparison is paired),
summarize (p5_summary.py's pass rule). Data, checkpoints and run folders live on the Modal Volume
"dust-p5-verify", so rerunning the same command skips finished arms and resumes interrupted ones.
At the end the small result files (no checkpoints) land in results/p5-verify/ of this checkout:
commit and push them.
"""
import io
import os
import subprocess
import tarfile
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
REMOTE = '/root/dust'
OUT = '/vol/runs/p5-verify'
GPU = 'L40S'  # the team's runs used L40S; keep it unless Modal has none available

image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('build-essential')  # torch.compile (--fast) builds small C helpers at run time
    .pip_install('torch==2.10.0', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('tokenizers==0.23.1', 'datasets==4.8.4', 'pytest')
    .env({'PYTHONUNBUFFERED': '1'})
    .add_local_dir(REPO, REMOTE, ignore=['.git', '.venv', 'runs', 'data', 'results', 'literature',
                                         '**/__pycache__', 'CLAUDE.md'])
)
volume = modal.Volume.from_name('dust-p5-verify', create_if_missing=True)
app = modal.App('dust-p5-verify', image=image)


def link_data():
    Path('/vol/data').mkdir(parents=True, exist_ok=True)
    link = Path(REMOTE, 'data')
    if not link.exists():
        link.symlink_to('/vol/data')


@app.function(volumes={'/vol': volume}, cpu=4, memory=16384, timeout=3600)
def prepare():
    """Download the data once (p5_verify.sh checks its hashes later), then run the CPU tests."""
    volume.reload()
    link_data()
    if not all(Path('/vol/data', n).is_file() for n in ('train_1M.pt', 'val.pt', 'test.pt')):
        subprocess.run(['python', 'prepare_data.py', '--tokens', '1M', '--output', '/vol/data'],
                       cwd=REMOTE, check=True)
        volume.commit()
    tests = subprocess.run(['python', '-m', 'pytest', '-q', 'new_implementation/test_marginal_allocation.py',
                            'new_implementation/test_p5_summary.py'], cwd=REMOTE, capture_output=True, text=True)
    return tests.returncode, (tests.stdout + tests.stderr)[-3000:]


@app.function(gpu=GPU, volumes={'/vol': volume}, cpu=8, memory=32768, timeout=3 * 3600, retries=2)
def train(seed: int, commit: str):
    volume.reload()
    link_data()
    env = dict(os.environ, PY='python', GPUS='0', OUT=OUT, P5_TRAIN_ONLY='1', P5_COMMIT=commit)
    proc = subprocess.run(['bash', 'scripts/p5_verify.sh', str(seed)], cwd=REMOTE, env=env)
    volume.commit()
    if proc.returncode:  # raising lets Modal retry; the rerun resumes from the last checkpoint
        raise RuntimeError(f'seed {seed} failed: see {OUT}/seed{seed}/*.log on the volume')
    return seed


@app.function(volumes={'/vol': volume}, timeout=600)
def summarize():
    """Apply the pass rule; return its text and a tarball of every result file except checkpoints."""
    volume.reload()
    root = Path(OUT)
    run = subprocess.run(['python', 'new_implementation/p5_summary.py', OUT], cwd=REMOTE,
                         capture_output=True, text=True)
    text = run.stdout + run.stderr
    (root / 'summary.txt').write_text(text)
    volume.commit()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for f in sorted(root.rglob('*')):
            if f.is_file() and f.suffix != '.pt' and 'wandb' not in f.parts:
                tar.add(f, arcname=str(f.relative_to(root)))
    return text, buffer.getvalue()


@app.local_entrypoint()
def main(seeds: str = '42,43,44,45,46'):
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                            text=True).stdout.strip() or 'unknown'
    code, tests = prepare.remote()
    print(tests)
    if code:
        raise SystemExit('CPU tests failed: not training')
    seed_list = [int(s) for s in seeds.split(',')]
    for result in train.starmap([(s, commit) for s in seed_list], return_exceptions=True):
        print('finished seed', result if not isinstance(result, Exception) else f'FAILED: {result}')
    text, archive = summarize.remote()
    print(text)
    dest = REPO / 'results' / 'p5-verify'
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        try:
            tar.extractall(dest, filter='data')
        except TypeError:  # Python without extraction filters
            tar.extractall(dest)
    print(f'results copied to {dest}: commit and push them (see P5_VERIFY.md)')
