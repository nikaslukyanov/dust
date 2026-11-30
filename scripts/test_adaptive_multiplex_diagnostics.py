"""Behavior checks for the frozen adaptive multiplexing pilot."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from gpu_diagnostics import ROOT, TOY_CONFIG, make_model


SCRIPT = ROOT / 'scripts/adaptive_multiplex_diagnostics.py'
METHODS = (
    'A', 'B-variance', 'B-agreement', 'C-hadamard', 'C-rademacher',
    'D-hadamard-variance', 'D-hadamard-agreement', 'D-rademacher-variance', 'D-rademacher-agreement',
)


def cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def read(path):
    return json.loads(path.read_text())


def test_dry_run_lists_exact_native_matrix_and_shared_start(tmp_path):
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.touch()
    output = tmp_path / 'never-created'
    run = cli('--include-initialized', '--checkpoint', checkpoint, '--output', output, '--dry-run')
    assert run.returncode == 0, run.stderr
    assert not output.exists()
    plan = json.loads(run.stdout)
    assert (plan['config']['n_layer'], plan['config']['n_embd']) == (8, 512)
    assert (plan['config']['batch_size'], plan['config']['sequence_len']) == (8, 2048)
    assert plan['calibration_seeds'] == list(range(300, 308))
    assert plan['evaluation_seeds'] == list(range(400, 408))
    assert plan['warmup_seeds'] == [490, 491, 492]
    assert plan['estimate_counts'] == dict(calibration=96, evaluation=144, warmup=90)
    assert [cell['method'] for cell in plan['cells']] == list(METHODS) * 2
    assert {cell['checkpoint'] for cell in plan['cells']} == {None, str(checkpoint)}
    for cell in plan['cells']:
        recipe = cell['initial_recipe']
        assert recipe['writers'] == recipe['hidden'] == [28, 24, 12, 8, 8, 8, 8, 8]
        assert recipe['hubs'] == [6, 6, 6, 4, 4, 4, 4, 4]
        assert (recipe['embedding'], recipe['nrep'], recipe['head']) == (10, 2, 1024)
        assert cell['initial_work']['population'] == 256
        assert cell['initial_work']['draws'] == 1616


@pytest.mark.parametrize('overlap', [
    ('--calibration-seeds', 400, 301, 302, 303, 304),
    ('--evaluation-seeds', 490, 401, 402, 403, 404),
    ('--warmup-seeds', 300, 491, 492),
])
def test_seed_overlap_is_rejected_before_writes(tmp_path, overlap):
    output = tmp_path / 'never-created'
    run = cli('--toy', '--output', output, *overlap)
    assert run.returncode == 2
    assert 'disjoint' in run.stderr
    assert not output.exists()


@pytest.fixture
def pilot(monkeypatch):
    script = importlib.import_module('adaptive_multiplex_diagnostics')
    engine = importlib.import_module('adaptive_multiplex_experiment')
    monkeypatch.setattr(script, 'checked_source', lambda **kwargs: dict(commit='fixture'))
    return script, engine


@pytest.fixture
def measured(pilot, monkeypatch, tmp_path):
    script, engine = pilot
    output = tmp_path / 'pilot'
    calls = []
    observed = []
    states = []
    initial_hooks = {}

    def estimate(estimator, x, y, seed):
        code, split = estimator.multiplex, estimator.measure_split
        calls.append((seed, code, split, estimator.settings.embedding))
        states.append(estimator.model)
        if seed in range(400, 408):
            snapshot = read(output / 'result.json')
            assert len(snapshot['frozen_states'][-1]['calibration_receipt']['final_recipes']) == 9
            assert not split
        for name, module in estimator.model.named_modules():
            hooks = len(module._forward_hooks) + len(module._forward_pre_hooks)
            initial_hooks.setdefault(name, hooks)
            assert hooks == initial_hooks[name]
        estimator.test_seed = seed
        sign = -1 if code is None and estimator.settings.embedding != 8 else 1
        if seed == 401:
            sign = -sign
        return {name: torch.full_like(parameter, sign) for name, parameter in estimator.model.named_parameters()}, 1.0

    def split_statistics(estimator):
        observed.append(estimator.test_seed)
        names = ['transformer.wte.weight']
        for layer in range(4):
            names.extend((f'transformer.h.{layer}.attn.c_proj.weight', f'transformer.h.{layer}.mlp.c_proj.weight',
                          f'transformer.h.{layer}.mlp.c_fc.weight', f'o@{layer}'))
        return {name: dict(variance=1 if name == names[0] else 0, signal=1, cosine=0, draws=8)
                for name in names}

    def reference(model, x, y, names, chunk):
        return {name: torch.ones_like(p) for name, p in model.named_parameters()}, dict(precision='fp32', chunk=chunk)

    monkeypatch.setattr(engine, 'estimate_gradients', estimate)
    monkeypatch.setattr(engine.DUST, 'split_statistics', split_statistics)
    monkeypatch.setattr(engine, 'strict_matrix_reference', reference)
    return script, engine, output, calls, observed, states


def test_calibration_freezes_before_evaluation_and_uses_paired_seed_deltas(measured):
    script, _, output, calls, observed, states = measured
    previous_rng = torch.random.get_rng_state()
    assert script.main(['--toy', '--output', str(output)]) == 0
    assert torch.equal(torch.random.get_rng_state(), previous_rng)
    report = read(output / 'result.json')
    assert report['status'] == 'complete'
    state, = report['frozen_states']
    assert state['model_state_sha256_after'] == state['model_state_sha256']
    assert observed == list(range(300, 308)) * 6
    assert len(calls) == 48 + 72 + 45
    assert sum(split for _, _, split, _ in calls) == 66
    assert [seed for seed, _, _, _ in calls[:66]] == ([490, 491, 492] + list(range(300, 308))) * 6
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in states[0].modules())
    cells = {cell['method']: cell for cell in report['cells']}
    assert list(cells) == list(METHODS)
    assert cells['A']['final_recipe'] == cells['A']['initial_recipe']
    assert cells['C-hadamard']['final_recipe'] == cells['A']['initial_recipe']
    expected = {
        'B-variance': ([10, 10, 6, 6], [8, 8, 8, 8], 40),
        'B-agreement': ([10, 10, 6, 6], [6, 6, 6, 6], 48),
        'D-hadamard-variance': ([12, 12, 8, 8], [8, 8, 8, 8], 24),
        'D-rademacher-agreement': ([12, 12, 8, 8], [6, 6, 6, 6], 32),
    }
    for method, (writers, hubs, embedding) in expected.items():
        cell = cells[method]
        fourth, fifth = cell['calibration']['samples'][3:5]
        assert fourth['changed'] is True
        assert fourth['recipe'] == cell['initial_recipe']
        assert fourth['next_recipe'] == fifth['recipe']
        assert fourth['next_recipe']['writers'] == fourth['next_recipe']['hidden'] == writers
        assert fourth['next_recipe']['hubs'] == hubs
        assert fourth['next_recipe']['embedding'] == embedding
        assert cell['calibration']['cost']['retained']['draws'] == 8 * cell['initial_work']['draws']
        assert cell['calibration']['cost']['warmup']['draws'] == 3 * cell['initial_work']['draws']
    for cell in cells.values():
        assert cell['work']['draws'] == cells['A']['initial_work']['draws']
        assert cell['work']['population'] == 136
        assert [sample['seed'] for sample in cell['samples']] == list(range(400, 408))
        assert cell['timing']['warmup_discarded'] == 3
        if cell['code']:
            recipe = cell['final_recipe']
            assert recipe['writers'] == recipe['hidden']
            assert all(count >= 8 and count % 4 == 0 for count in recipe['writers'])
            assert cell['work']['shared_forward_calls'] == sum(recipe['writers']) // 2
    assert [cells[method]['samples'][1]['method_position'] for method in METHODS] == [8, *range(8)]
    pairs = {(pair['method'], pair['baseline']): pair for pair in state['paired_comparisons']}
    assert len(pairs) == 10
    delta = pairs['B-variance', 'A']['quality_delta']['per_group']['embedding']['cosine']
    assert delta == dict(mean=pytest.approx(-1.5), sample_sd=pytest.approx(2 ** 0.5), n=8)
    assert pairs['D-hadamard-variance', 'B-variance']['work_delta']['draws'] == 0


def test_failed_sample_preserves_calibration_and_partial_evaluation(measured, monkeypatch):
    script, engine, output, _, _, models = measured
    estimate = engine.estimate_gradients

    def fail_on_second_seed(estimator, x, y, seed):
        if seed == 401:
            raise FloatingPointError('injected evaluation failure')
        return estimate(estimator, x, y, seed)

    monkeypatch.setattr(engine, 'estimate_gradients', fail_on_second_seed)
    before = torch.random.get_rng_state()
    assert script.main(['--toy', '--output', str(output)]) == 1
    assert torch.equal(torch.random.get_rng_state(), before)
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert result['error']['message'] == 'injected evaluation failure'
    state, = result['frozen_states']
    assert 'calibration_receipt' in state
    assert 'paired_comparisons' not in state
    assert state['model_state_sha256'] == state['model_state_sha256_after']
    assert [len(cell['samples']) for cell in result['cells']] == [1] * 9
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in models[0].modules())


def test_model_mutation_cannot_publish_complete(measured, monkeypatch):
    script, engine, output, _, _, _ = measured
    estimate = engine.estimate_gradients

    def mutate(estimator, x, y, seed):
        if seed == 407 and estimator.multiplex is None:
            with torch.no_grad():
                next(estimator.model.parameters()).view(-1)[0].add_(1)
        return estimate(estimator, x, y, seed)

    monkeypatch.setattr(engine, 'estimate_gradients', mutate)
    assert script.main(['--toy', '--output', str(output)]) == 1
    report = read(output / 'result.json')
    assert report['status'] == 'failed'
    assert report['error']['message'] == 'Frozen model parameters or buffers changed'


def test_incomplete_roster_cannot_publish_complete(measured, monkeypatch):
    script, _, output, _, _, _ = measured
    run_pilot = script.run_frozen_pilot

    def omit_method(model, x, y, cells, state, **kwargs):
        run_pilot(model, x, y, cells[:-1], state, **kwargs)

    monkeypatch.setattr(script, 'run_frozen_pilot', omit_method)
    assert script.main(['--toy', '--output', str(output)]) == 1
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert 'roster' in result['error']['message'].lower()
    assert all(not cell['samples'] for cell in result['cells'])


def test_source_change_cannot_publish_complete(measured, monkeypatch):
    script, _, output, _, _, _ = measured
    commits = iter(('before', 'after'))
    monkeypatch.setattr(script, 'checked_source', lambda **kwargs: dict(commit=next(commits)))
    assert script.main(['--toy', '--output', str(output)]) == 1
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert result['error']['message'] == 'Diagnostic source changed during the run'


def test_draw_budget_violation_stops_before_evaluation(measured, monkeypatch):
    from allocation import Allocator

    script, _, output, calls, _, _ = measured
    update = Allocator.update

    def corrupt(allocator, step):
        changed = update(allocator, step)
        if step == 4:
            allocator.counts['embedding'] += 2
        return changed

    monkeypatch.setattr(Allocator, 'update', corrupt)
    assert script.main(['--toy', '--output', str(output)]) == 1
    result = read(output / 'result.json')
    assert result['status'] == 'failed'
    assert 'budget' in result['error']['message'].lower()
    assert [seed for seed, _, _, _ in calls] == [490, 491, 492, 300, 301, 302, 303]
    assert len(result['cells'][1]['calibration']['samples']) == 3
