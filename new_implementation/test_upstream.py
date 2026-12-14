import json
import shutil
import subprocess
import sys

import pytest
import torch

from upstream_check import ROOT, UPSTREAM, first_difference, run_worker, stage_upstream, toy_batches


@pytest.fixture(scope='module')
def staged_source(tmp_path_factory):
    source = tmp_path_factory.mktemp('upstream-source')
    for name in ('dust.py', 'model.py'):
        shown = subprocess.run(['git', 'show', f'{UPSTREAM}:{name}'], cwd=ROOT, capture_output=True)
        if shown.returncode:
            pytest.skip(f'upstream commit {UPSTREAM} is not in this checkout')
        (source / name).write_bytes(shown.stdout)
    return source


@pytest.fixture(scope='module')
def runs(staged_source, tmp_path_factory):
    folder = tmp_path_factory.mktemp('upstream')
    original = folder / 'original'
    stage_upstream(staged_source, original)
    inputs = folder / 'inputs.pt'
    torch.save(toy_batches(3, mask_labels=False), inputs)
    return {
        mode: run_worker(code, mode, inputs, folder, device='cpu', toy=True)['trajectory']
        for mode, code in (('upstream', original), ('split', ROOT), ('suffix', ROOT))
    }


@pytest.mark.parametrize('mode', ['split', 'suffix'])
def test_training_matches_the_original_code(runs, mode):
    original, ours = runs['upstream']['steps'], runs[mode]['steps']
    assert original[0]['loss'] > original[-1]['loss']
    assert [step['loss'] for step in ours] == [step['loss'] for step in original]
    assert ours[-1]['weights'] == original[-1]['weights']


@pytest.fixture
def archive(tmp_path):
    archive = tmp_path / 'source'
    archive.mkdir()
    for name in ('dust.py', 'model.py'):
        shutil.copyfile(ROOT / name, archive / name)
    shutil.copytree(ROOT / 'new_implementation', archive / 'new_implementation',
                    ignore=shutil.ignore_patterns('__pycache__'))
    git = subprocess.run(['git', 'rev-parse', '--git-dir'], cwd=archive, capture_output=True)
    assert git.returncode != 0
    return archive


def check_cli(archive, staged_source, output):
    return subprocess.run(
        [sys.executable, 'new_implementation/upstream_check.py', '--toy', '--device', 'cpu',
         '--upstream-source', str(staged_source), '--output', str(output)],
        cwd=archive, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize('field', ['gradients', 'momentum'])
def test_comparison_detects_changed_state_with_matching_rng(field):
    original = {'steps': [{'gradients': {'weight': 0.5}, 'momentum': {'weight': 0.8}, 'rng': 'same'}]}
    same = {'steps': [{'gradients': {'weight': 0.5}, 'momentum': {'weight': 0.8}, 'rng': 'same'}]}
    assert first_difference(original, same) is None
    same['steps'][0][field]['weight'] = 0.9
    assert first_difference(original, same) == f'steps[0].{field}.weight'


def test_public_check_compares_two_updates_from_a_git_free_source(archive, staged_source, tmp_path):
    output = tmp_path / 'check'
    result = check_cli(archive, staged_source, output)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / 'result.json').read_text())
    original = json.loads((output / 'upstream.json').read_text())
    split = json.loads((output / 'split.json').read_text())
    assert report['status'] == 'PASS'
    assert report['first_difference'] is None
    assert report['batch_shape'] == [8, 64]
    assert len(set(report['batch_sha256'])) == 2
    batches = torch.load(output / 'inputs.pt', weights_only=True)
    assert [(y == -1).sum().item() for _, y in batches] == [1, 2]
    assert original['implementation'] == 'DUST.step'
    assert split['implementation'] == 'DUST.estimate + DUST.apply'
    assert split['runtime']['device'] == 'cpu'
    assert split['runtime']['dtype'] == 'torch.float32'
    assert split['runtime']['deterministic'] is True
    assert split['runtime']['warn_only'] is False
    assert split['runtime']['matmul_precision'] == 'high'
    assert split['runtime']['cublas_workspace_config'] == ':4096:8'
    trajectory = split['trajectory']
    assert trajectory == original['trajectory']
    assert trajectory['local_order'] == ['q', 'v', 'gate', 'k', 've']
    initial = trajectory['initial']
    assert set(initial['buffers']) == {'cos', 'sin'}
    assert initial['optimizer']['state'] == {}
    assert initial['optimizer']['param_groups']
    first, second = trajectory['steps']
    assert first['loss'] != second['loss']
    assert initial['weights'] != first['weights'] != second['weights']
    assert first['momentum'] != second['momentum']
    assert initial['rng'] != first['rng'] != second['rng']
    assert set(second['gradients']) == set(second['weights']) == set(second['momentum'])


@pytest.mark.parametrize('name', ['dust.py', 'model.py'])
def test_public_check_rejects_wrong_upstream_source(archive, staged_source, name, tmp_path):
    wrong_source = tmp_path / 'wrong-source'
    shutil.copytree(staged_source, wrong_source)
    shutil.copyfile(archive / name, wrong_source / name)
    output = tmp_path / 'check'
    result = check_cli(archive, wrong_source, output)
    assert result.returncode == 1
    assert f'{name} does not match upstream {UPSTREAM}' in result.stdout + result.stderr
    assert not (output / 'upstream.log').exists()


def test_public_check_rejects_changed_denominator_with_matching_rng(archive, staged_source, tmp_path):
    candidate = archive / 'dust.py'
    code = candidate.read_text()
    gradient = 'gradients[name] / valid_tokens'
    assert code.count(gradient) == 1
    candidate.write_text(code.replace(gradient, 'gradients[name] / (valid_tokens + 1)'))

    output = tmp_path / 'check'
    result = check_cli(archive, staged_source, output)
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads((output / 'result.json').read_text())
    original = json.loads((output / 'upstream.json').read_text())['trajectory']
    split = json.loads((output / 'split.json').read_text())['trajectory']
    assert report['status'] == 'FAIL'
    assert report['first_difference'].startswith('steps[0].gradients.')
    assert original['initial'] == split['initial']
    assert original['steps'][0]['loss'] == split['steps'][0]['loss']
    assert [step['rng'] for step in original['steps']] == [step['rng'] for step in split['steps']]


def test_explicit_native_gpu_identity(monkeypatch):
    import upstream_check
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda device: 'NVIDIA GeForce RTX 3090')
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **kwargs: True)
    assert upstream_check.native_gpu('cuda:0', 'NVIDIA GeForce RTX 3090') == 'NVIDIA GeForce RTX 3090'
    with pytest.raises(RuntimeError, match='NVIDIA L40S'):
        upstream_check.native_gpu('cuda:0', 'NVIDIA L40S')
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **kwargs: False)
    with pytest.raises(RuntimeError, match='native bfloat16'):
        upstream_check.native_gpu('cuda:0', 'NVIDIA GeForce RTX 3090')


def test_worker_command_binds_explicit_gpu_name(tmp_path, monkeypatch):
    import upstream_check
    captured = []
    def fake_run(command, **kwargs):
        captured.append(command)
        (tmp_path / 'split.json').write_text('{}')
        return type('Result', (), {'returncode': 0})()
    monkeypatch.setattr(upstream_check.subprocess, 'run', fake_run)
    upstream_check.run_worker(tmp_path, 'split', tmp_path / 'inputs.pt', tmp_path,
                              device='cuda', toy=False, gpu_name='NVIDIA GeForce RTX 3090')
    assert captured[0][-3:] == ['cuda', 'fineweb', 'NVIDIA GeForce RTX 3090']
