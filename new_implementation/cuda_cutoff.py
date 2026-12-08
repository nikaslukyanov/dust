"""Select actual validation checkpoints within a cumulative CUDA update budget."""
import math


CAP_FILE = 'best-cap.pt'
CAP_FIELDS = ('step', 'val_loss', 'draws', 'flops_executed', 'cumulative_gpu_seconds')


class ValidationCutoff:
    def __init__(self, seconds, cuda, state=None):
        if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
            raise ValueError('The CUDA time cap must be positive and finite')
        self.seconds = seconds
        self.milliseconds = 0.0 if cuda else None
        self.selection, self.weights = None, None
        if state is not None:
            self.milliseconds, self.selection, self.weights = (state[key] for key in ('ms', 'selection', 'weights'))
            if cuda != (self.milliseconds is not None):
                raise ValueError('Checkpoint CUDA timing availability differs')

    def record(self, record):
        if self.milliseconds is not None and record['step']:
            self.milliseconds += record['step_gpu_ms']
        record['cumulative_gpu_seconds'] = self.elapsed_seconds

    @property
    def elapsed_seconds(self):
        return None if self.milliseconds is None else self.milliseconds / 1000

    def eligible(self, record):
        return (self.milliseconds is not None and self.elapsed_seconds <= self.seconds and 'val_loss' in record
                and (self.selection is None or record['val_loss'] < self.selection['val_loss']))

    def select(self, record, weights):
        self.selection = {key: record[key] for key in CAP_FIELDS}
        self.weights = weights

    def state_dict(self):
        return dict(ms=self.milliseconds, selection=self.selection, weights=self.weights)

    def report(self):
        elapsed = self.elapsed_seconds
        selection = self.selection
        return dict(
            status='cuda-unavailable' if elapsed is None else 'observed',
            cap_seconds=self.seconds, observed_cuda_seconds=elapsed,
            unused_seconds=None if selection is None else self.seconds - selection['cumulative_gpu_seconds'],
            seconds_over_cap=None if elapsed is None else max(0.0, elapsed - self.seconds),
            selected=selection,
        )
