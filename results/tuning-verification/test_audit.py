import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parents[1]


@pytest.mark.parametrize(('matrix', 'commit'), [
    ('b-optimizer', 'd67a1a2211524c459c9eced14ca971986ae688b1'),
    ('c-retune', '3f451c35c90f1a8dfca812758050688f10f08762'),
])
def test_frozen_campaign(matrix, commit, tmp_path):
    batch = tmp_path / matrix
    source = batch / 'source'
    source.mkdir(parents=True)
    archive = tmp_path / 'source.tar'
    with archive.open('wb') as stream:
        subprocess.run(
            ['git', 'archive', commit, 'scripts', 'new_implementation', 'dust.py',
             'model.py', 'requirements.txt'], cwd=ROOT, stdout=stream, check=True,
        )
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter='data')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
               TUNING_AUDIT_BATCH=str(batch), TUNING_AUDIT_COMMIT=commit, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    runner = [sys.executable, '-B', str(source / 'scripts/ab_experiment.py')]
    for args in [('run', '--toy', '--matrix', matrix), ('summary',), ('select',)]:
        result = subprocess.run([*runner, *args, '--output', str(batch)], cwd=source, env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    result = subprocess.run(
        [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         str(ARTIFACT / 'checkpoint_checks.py')],
        cwd=source, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
