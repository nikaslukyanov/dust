import pytest
import torch

from cuda_cutoff import ValidationCutoff
import dust
from toy import TOY_CONFIG, toy_data, toy_recipe


def test_cutoff_keeps_actual_eligible_weights_when_later_loss_is_better():
    cap = ValidationCutoff(seconds=0.25, cuda=True)

    def validate(step, loss, ms=None):
        record = dict(step=step, val_loss=loss, draws=4 * step, flops_executed=100 * step)
        if ms is not None:
            record['step_gpu_ms'] = ms
        cap.record(record)
        if cap.eligible(record):
            cap.select(record, {'weight': torch.tensor([step])})

    validate(0, 5)
    validate(1, 4, 100)
    validate(2, 3, 150)
    validate(3, 2, 60)
    assert cap.selection['step'] == 2
    assert cap.selection['cumulative_gpu_seconds'] == 0.25
    assert cap.weights['weight'].item() == 2
    assert cap.report()['seconds_over_cap'] == 0.06

    resumed = ValidationCutoff(seconds=0.25, cuda=True, state=cap.state_dict())
    assert resumed.report() == cap.report()
    assert resumed.weights['weight'].item() == 2


def test_cpu_cutoff_has_no_eligibility_or_cuda_time():
    cap = ValidationCutoff(seconds=600, cuda=False)
    initial = dict(step=0, val_loss=4, draws=0, flops_executed=0)
    cap.record(initial)
    assert initial['cumulative_gpu_seconds'] is None
    assert not cap.eligible(initial)
    assert cap.report()['status'] == 'cuda-unavailable'
    assert cap.report()['observed_cuda_seconds'] is None

@pytest.mark.parametrize('corrupt', ['ms', 'weights'])
def test_resume_rejects_unbound_cutoff_state(tmp_path, monkeypatch, corrupt):
    training, validation, _ = toy_data(3, batch=1, held_out=2)
    original_record = dust.TrainingLog.record

    def record(logger, step, *args):
        return dict(original_record(logger, step, *args), step_gpu_ms=100.0)

    losses = iter([4.0, 3.0, 2.0, 1.0])
    monkeypatch.setattr(dust.TrainingLog, 'record', record)
    monkeypatch.setattr(dust, 'evaluate', lambda *args: next(losses))
    monkeypatch.setattr(dust, 'ValidationCutoff',
                        lambda seconds, cuda, state=None: ValidationCutoff(seconds, True, state=state))
    opts = dict(batch_size=1, eval_interval=1, checkpoint_interval=1, gpu_time_cap_seconds=0.2,
                echo=lambda _: None)
    dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=2, **opts)
    path = tmp_path / 'state.pt'
    saved = torch.load(path, weights_only=True)
    if corrupt == 'ms':
        saved['extra']['cutoff']['ms'] = 0.0
    else:
        next(iter(saved['extra']['cutoff']['weights'].values())).zero_()
    torch.save(saved, path)
    with pytest.raises(ValueError, match='cutoff.*history'):
        dust.train(TOY_CONFIG, toy_recipe(), training, validation, None, tmp_path, steps=3, resume=True, **opts)