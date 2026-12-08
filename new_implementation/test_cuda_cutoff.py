"""Cumulative CUDA cutoff uses an observed validation checkpoint and its weights."""
import torch

from cuda_cutoff import ValidationCutoff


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
