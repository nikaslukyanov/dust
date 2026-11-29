from argparse import Namespace
from copy import deepcopy
from dataclasses import replace
import json
import re
import subprocess
import sys

import pytest
import torch

import verify_functional as verifier
from verify_functional import compare_exact, expect_exit


@pytest.mark.parametrize('field, before, after', [
    ('gradient', torch.tensor([1.0]), torch.tensor([1.25])),
    ('model', torch.tensor([0.0]), torch.tensor([-0.0])),
    ('momentum', torch.tensor([1.0]), torch.tensor([2.0])),
    ('rng', torch.tensor([1], dtype=torch.uint8), torch.tensor([2], dtype=torch.uint8)),
    ('best_step', 0, 1),
    ('history', [{'flops': 1.0}], [{'flops': 2.0}]),
    ('allocator', {'variance': {'coded.0': 1.0}}, {'variance': {'coded.0': 2.0}}),
])
def test_exact_comparison_rejects_changed_evidence(field, before, after):
    original = {'state': {field: before}}
    compare_exact(original, original, 'run')
    with pytest.raises(AssertionError, match=rf'run\.state\.{field}'):
        compare_exact(original, {'state': {field: after}}, 'run')


def test_early_exit_cannot_count_as_an_interruption(tmp_path):
    command = [sys.executable, '-c', 'print("ended before checkpoint")']
    with pytest.raises(AssertionError, match='exited before the checkpoint marker'):
        expect_exit(command, tmp_path / 'worker.log', marker=tmp_path / 'ready')


def test_an_unrelated_failure_cannot_count_as_expected_rejection(tmp_path):
    command = [sys.executable, '-c', 'raise ValueError("different failure")']
    with pytest.raises(AssertionError, match='expected checkpoint error'):
        expect_exit(command, tmp_path / 'worker.log', error='the checkpoint has a wrong recipe')


def test_a_checkpoint_marker_and_termination_are_both_required(tmp_path):
    marker = tmp_path / 'ready'
    command = [sys.executable, '-c', 'from pathlib import Path; import signal, sys; '
               'Path(sys.argv[1]).touch(); signal.pause()', str(marker)]
    result = expect_exit(command, tmp_path / 'worker.log', marker=marker)
    assert marker.is_file() and result['exit_code'] == -15
    with pytest.raises(subprocess.TimeoutExpired):
        expect_exit([sys.executable, '-c', 'import time; time.sleep(2)'],
                    tmp_path / 'hung.log', timeout=0.2)


@pytest.mark.parametrize('missing', ['file', 'rademacher'])
def test_incomplete_frozen_evidence_cannot_pass(tmp_path, frozen_inputs, missing):
    from verify_functional import frozen_result

    path = tmp_path / 'frozen.json'
    if missing == 'rademacher':
        path.write_text('{"codes": {"hadamard": {}}}')
    with pytest.raises(AssertionError, match='frozen'):
        frozen_result(path, *frozen_inputs[:3])



@pytest.mark.parametrize('child', [
    "try:\n raise ValueError('wrong recipe')\nexcept ValueError as error:\n"
    " raise RuntimeError('unrelated failure') from error",
    "print('ValueError: wrong recipe'); raise SystemExit(7)",
    "print('ValueError: wrong recipe'); raise SystemExit(1)",
    "raise ValueError('wrong recipe hint')",
])
def test_only_the_terminal_checkpoint_exception_counts(tmp_path, child):
    with pytest.raises(AssertionError, match='expected checkpoint error'):
        expect_exit([sys.executable, '-c', child], tmp_path / 'worker.log', error='wrong recipe')


def test_expected_terminal_checkpoint_exception_counts(tmp_path):
    result = expect_exit([sys.executable, '-c', "raise ValueError('wrong recipe')"],
                         tmp_path / 'worker.log', error='wrong recipe')
    assert result['exit_code'] == 1


@pytest.fixture(scope='module')
def frozen_inputs():
    spec = verifier.Spec('cpu', None)
    config, settings = spec.setup()
    rows, _ = verifier.load_data(spec, config)
    return spec, config, settings, rows[0], torch.device('cpu')


@pytest.fixture(scope='module')
def frozen_evidence(frozen_inputs):
    return verifier.frozen(*frozen_inputs)


@pytest.fixture(scope='module')
def cuda_frozen_evidence(frozen_inputs, frozen_evidence):
    spec, config, settings, _, device = frozen_inputs
    evidence = deepcopy(frozen_evidence)
    model = verifier.dust.make_model(config, device, spec.seed)
    model.transformer.wte.bfloat16()
    model.value_embeds.bfloat16()
    evidence['model_and_buffers'] = verifier.model_records(model)
    rng = verifier.tensor_record(torch.zeros(16, dtype=torch.uint8))
    for code, case in evidence['codes'].items():
        for name in ('perturbation', 'cuda[0]'):
            case['tensors'][f'{code}.rng.{name}'] = dict(rng, max_abs_diff=0)
    return replace(spec, device='cuda'), config, settings, evidence


def test_cuda_frozen_evidence_accepts_full_rng_records(tmp_path, cuda_frozen_evidence):
    spec, config, settings, evidence = cuda_frozen_evidence
    path = tmp_path / 'frozen.json'
    path.write_text(json.dumps(evidence))
    assert verifier.frozen_result(path, spec, config, settings) == path.name


@pytest.mark.parametrize('code', ['hadamard', 'rademacher'])
@pytest.mark.parametrize('rng', ['perturbation', 'cuda[0]'])
@pytest.mark.parametrize('shape', [(1,), (17,), (4, 4)], ids=['truncated', 'oversized', 'wrong-rank'])
def test_cuda_frozen_evidence_rejects_wrong_rng_shape(tmp_path, cuda_frozen_evidence, code, rng, shape):
    spec, config, settings, original = cuda_frozen_evidence
    evidence = deepcopy(original)
    name = f'{code}.rng.{rng}'
    record = verifier.tensor_record(torch.zeros(shape, dtype=torch.uint8))
    evidence['codes'][code]['tensors'][name] = dict(record, max_abs_diff=0)
    path = tmp_path / 'frozen.json'
    path.write_text(json.dumps(evidence))
    with pytest.raises(AssertionError, match=re.escape(name)):
        verifier.frozen_result(path, spec, config, settings)


@pytest.mark.parametrize('path, invalid', [
    (('model_and_buffers',), {}),
    (('model_and_buffers', 'cos', 'sha256'), 'not a hash'),
    (('codes', 'hadamard', 'tensors'), {'arbitrary': 3}),
    (('codes', 'hadamard', 'tensors', 'hadamard.rng.perturbation', 'max_abs_diff'), 1),
    (('codes', 'hadamard', 'statistics'), [True]),
    (('codes', 'hadamard', 'statistics', 'o@0', 'draws'), 1),
    (('codes', 'hadamard', 'statistics', 'o@0', 'variance'), float('nan')),
    (('codes', 'hadamard', 'forwards'), ['made up']),
    (('codes', 'hadamard', 'forwards', '1'), 0),
    (('codes', 'hadamard', 'loss'), float('inf')),
    (('codes', 'hadamard', 'valid_tokens'), 1),
])
def test_malformed_frozen_evidence_cannot_pass(tmp_path, frozen_inputs, frozen_evidence, path, invalid):
    filename = tmp_path / 'frozen.json'
    evidence = deepcopy(frozen_evidence)
    record = evidence
    for name in path[:-1]:
        record = record[name]
    record[path[-1]] = invalid
    filename.write_text(json.dumps(evidence))
    with pytest.raises(AssertionError, match='frozen'):
        verifier.frozen_result(filename, *frozen_inputs[:3])


def test_missing_cases_cannot_pass(tmp_path, monkeypatch, frozen_evidence):
    output = tmp_path / 'proof'

    def run_frozen_child(command, log_path, **kwargs):
        assert command[3] == '_frozen'
        verifier.write_json(output / 'frozen.json', frozen_evidence)
        return dict(exit_code=0)

    monkeypatch.setattr(verifier, 'source_record', lambda *args: {})
    monkeypatch.setattr(verifier, 'expect_exit', run_frozen_child)
    monkeypatch.setattr(verifier, 'CASES', ())
    args = Namespace(device='cpu', data_dir=None, output=output, work_dir=None,
                     source_archive=None, source_sha256=None)
    with pytest.raises(AssertionError, match='verification checks'):
        verifier.verify(args)
    assert json.loads((output / 'proof.json').read_text())['status'] == 'incomplete'


@pytest.mark.parametrize('mutation', ['replace', 'add', 'remove', 'in-place'])
def test_frozen_estimate_rejects_changed_buffers(monkeypatch, frozen_inputs, mutation):
    estimate = verifier.dust.DUST.estimate

    def change_final_buffer(estimator, *args):
        result = estimate(estimator, *args)
        if estimator.multiplex == 'rademacher' and estimator.measure_split:
            model = estimator.model
            if mutation == 'replace':
                model.cos = model.cos + 1
            elif mutation == 'add':
                model.register_buffer('added', model.cos.clone())
            elif mutation == 'remove':
                del model.cos
            else:
                model.cos.add_(1)
        return result

    monkeypatch.setattr(verifier.dust.DUST, 'estimate', change_final_buffer)
    with pytest.raises(AssertionError, match=r'rademacher.True.frozen'):
        verifier.frozen(*frozen_inputs)


def test_runtime_records_effective_torch_threads_separately(monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('MKL_NUM_THREADS', '2')
    _, runtime = verifier.runtime(verifier.Spec('cpu', None))
    assert runtime['thread_environment'] == {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '2'}
    assert runtime.get('torch_threads') == {
        'intra_op': torch.get_num_threads(),
        'inter_op': torch.get_num_interop_threads(),
    }
