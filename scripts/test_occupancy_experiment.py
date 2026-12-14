import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'new_implementation')]
import occupancy_experiment as experiment
from occupancy_ledger import AttemptLedger


def command(config, output, ledger):
    return [sys.executable, '-B', str(ROOT / 'scripts/occupancy_experiment.py'), 'run',
            '--config', str(config), '--output', str(output), '--ledger', str(ledger)]


def launch(config, output, ledger):
    result = subprocess.run(command(config, output, ledger), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def test_real_subprocess_interruption_resume_and_completed_skip(tmp_path):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(experiment.toy_configuration(steps=6)))
    control, resumed = tmp_path / 'control', tmp_path / 'resumed'
    control_ledger, ledger = tmp_path / 'control-ledger.jsonl', tmp_path / 'ledger.jsonl'
    launch(config, control, control_ledger)
    process = subprocess.Popen(command(config, resumed, ledger), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 30
    while not (resumed / 'completed' / '00000001' / 'receipt.json').exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            pytest.fail(str(process.communicate()))
        time.sleep(.01)
    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=20)
    assert process.returncode == 1, stdout + stderr
    assert json.loads(stdout)['status'] == 'interrupted'
    preserved = {p: p.read_bytes() for p in (resumed / 'completed').glob('*/receipt.json')}
    (resumed / 'state.pt').unlink(missing_ok=True)
    (resumed / 'result.json').unlink(missing_ok=True)
    launch(config, resumed, ledger)
    assert all(path.read_bytes() == value for path, value in preserved.items())
    a, b = [torch.load(path / 'completed' / '00000006' / 'state.pt', weights_only=False)
            for path in (control, resumed)]
    for key in ('model', 'optimizer', 'generator', 'torch_rng', 'settings', 'allocator_state'):
        assert equal(a[key], b[key]), key
    assert a['extra']['best'] == b['extra']['best']
    before = {p: p.read_bytes() for p in resumed.rglob('*') if p.is_file()}
    ledger_before = ledger.read_bytes()
    assert launch(config, resumed, ledger)['skipped']
    assert launch(config, resumed, ledger)['skipped']
    assert before == {p: p.read_bytes() for p in resumed.rglob('*') if p.is_file()}
    assert ledger.read_bytes() == ledger_before
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [e['event'] for e in events] == ['budget', 'running', 'spawned', 'interrupted', 'running', 'spawned', 'completed']
    terminal = [e for e in events if e['event'] in ('interrupted', 'completed')]
    assert terminal[0]['charged_seconds'] > 0
    last = json.loads((resumed / 'completed' / '00000006' / 'receipt.json').read_text())['record']
    assert last['completed_seconds'] > terminal[0]['charged_seconds']
    assert last['completed_seconds'] <= sum(e['charged_seconds'] for e in terminal)


def test_failed_import_startup_and_global_budget_are_charged(tmp_path, monkeypatch):
    config = experiment.toy_configuration()
    monkeypatch.setenv('DUST_OCCUPANCY_SPEC', 'unused')
    result = experiment.supervise(config, tmp_path / 'run', tmp_path / 'ledger.jsonl',
                                  total_seconds=2, reserved_seconds=1, close_seconds=.2)
    assert result['status'] == 'interrupted'
    assert result['charged_seconds'] >= .8
    assert not (tmp_path / 'run' / 'case-completed.json').exists()
    with AttemptLedger(tmp_path / 'ledger.jsonl', total_seconds=2, reserved_seconds=1,
                       close_seconds=.2, scope='cpu-wall') as ledger:
        assert ledger.available('development') == 0


def test_changed_and_corrupt_artifacts_rejected_before_launch(tmp_path):
    config = experiment.toy_configuration(steps=1)
    output, ledger = tmp_path / 'run', tmp_path / 'ledger.jsonl'
    assert experiment.supervise(config, output, ledger)['status'] == 'completed'
    before = ledger.read_bytes()
    for option, value in [('fast', True), ('cap_seconds', 59), ('seed', 1202),
                          ('precision', 'float64'), ('runtime', {}), ('validation_partition', 'other')]:
        changed = dict(config, **{option: value})
        with pytest.raises(ValueError):
            experiment.supervise(changed, output, ledger)
        assert ledger.read_bytes() == before
    result_path = output / 'result.json'
    result = json.loads(result_path.read_text())
    result['test_at_best_val'] = 0
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        experiment.supervise(config, output, ledger)
    del result['test_at_best_val']
    result_path.write_text(json.dumps(result))
    weights = output / 'completed' / '00000001' / 'weights.pt'
    weights.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        experiment.supervise(config, output, ledger)
    assert ledger.read_bytes() == before


def test_failed_child_import_is_retained_in_external_ledger(tmp_path, monkeypatch):
    injection = tmp_path / 'injection'
    injection.mkdir()
    (injection / 'torch.py').write_text("raise ImportError('deliberate child import failure')\n")
    monkeypatch.setenv('PYTHONPATH', str(injection))
    result = experiment.supervise(experiment.toy_configuration(), tmp_path / 'run', tmp_path / 'ledger.jsonl')
    assert result['status'] == 'failed'
    assert result['charged_seconds'] > 0
    assert 'deliberate child import failure' in Path(result['log']).read_text()
    rows = [json.loads(line) for line in (tmp_path / 'ledger.jsonl').read_text().splitlines()]
    assert rows[-1]['event'] == 'failed'
    assert rows[-1]['charged_seconds'] == result['charged_seconds']


@pytest.mark.parametrize('same_path,same_digest,validation_offset,rejected', [
    (False, True, 4, True),
    (True, False, 4, True),
    (False, False, 4, False),
    (False, True, 8, False),
])
def test_native_frozen_data_overlap(tmp_path, same_path, same_digest, validation_offset, rejected):
    training = dict(path=str(tmp_path / 'training.pt'), sha256='a' * 64, offset=0, count=8)
    validation = dict(path=training['path'] if same_path else str(tmp_path / 'validation.pt'),
                      sha256=training['sha256'] if same_digest else 'b' * 64,
                      offset=validation_offset, count=8)
    config = dict(experiment.toy_configuration(steps=1), toy=False, device='cuda:0',
                  precision='bf16-autocast', model={}, recipe={}, gpu={},
                  training=training, validation=validation)
    if rejected:
        with pytest.raises(ValueError, match='Training and validation rows overlap'):
            experiment.validate_configuration(config)
    else:
        experiment.validate_configuration(config)


def test_runtime_freezes_entry_point_rules():
    frozen = experiment.runtime()
    assert frozen['float32_matmul_precision'] == 'high'
    assert frozen['training_order'] == 'torch.randperm(seed+1)'


def test_child_preserves_seeded_training_order_across_batches(tmp_path, monkeypatch):
    import dust
    import occupancy_checkpoint
    from toy import toy_sequences
    calls, precision = [], []
    monkeypatch.setattr(torch, 'set_float32_matmul_precision', precision.append)
    monkeypatch.setattr(occupancy_checkpoint, 'resume_completed', lambda *args, **kwargs: ((), None))
    monkeypatch.setattr(dust, 'train', lambda model, recipe, training, *args, **kwargs:
                        calls.append(training.clone()))
    for batch, seed in ((4, 41), (8, 41), (8, 42)):
        config = dict(experiment.toy_configuration(steps=16 // batch, seed=seed), batch_size=batch)
        frozen = experiment.identity(config)
        experiment.child(dict(identity=frozen, output=str(tmp_path / f'{batch}-{seed}'),
                              configuration_sha256=experiment.json_hash(frozen), start=0, prior=0))
    expected = toy_sequences(16, 0)[torch.randperm(16, generator=torch.Generator().manual_seed(42))]
    assert precision == ['high', 'high', 'high']
    assert torch.equal(calls[0], expected)
    assert torch.equal(calls[0], calls[1])
    assert torch.equal(calls[0][:8], calls[1][:8])
    assert not torch.equal(calls[1], calls[2])
