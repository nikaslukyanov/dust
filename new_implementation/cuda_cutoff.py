import math
import re

from checkpoint import check_tensors, tensor_map_sha256


CAP_FILE = 'best-cap.pt'
CAP_FIELDS = ('step', 'val_loss', 'draws', 'flops_executed', 'cumulative_gpu_seconds')
WEIGHT_DIGEST = 'cutoff_weights_sha256'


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
            duration = record['step_gpu_ms']
            if type(duration) not in (int, float) or not 0 < duration < math.inf:
                raise ValueError('Expected a positive finite CUDA update duration')
            self.milliseconds += duration
        record['cumulative_gpu_seconds'] = self.elapsed_seconds

    @property
    def elapsed_seconds(self):
        return None if self.milliseconds is None else self.milliseconds / 1000

    def eligible(self, record):
        return (self.milliseconds is not None and self.elapsed_seconds <= self.seconds and 'val_loss' in record
                and (self.selection is None or record['val_loss'] < self.selection['val_loss']))

    def select(self, record, weights):
        record[WEIGHT_DIGEST] = tensor_map_sha256(weights)
        self.selection = {key: record[key] for key in (*CAP_FIELDS, WEIGHT_DIGEST)}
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


def validate_cutoff(seconds, cuda, records, state=None, model_state=None):
    cutoff = ValidationCutoff(seconds, cuda)
    for row in records:
        charge = dict(row)
        cutoff.record(charge)
        if charge['cumulative_gpu_seconds'] != row['cumulative_gpu_seconds']:
            raise ValueError('Cumulative CUDA time differs from the committed updates')
        if cutoff.eligible(row):
            digest = row.get(WEIGHT_DIGEST)
            if not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None:
                raise ValueError('Eligible cutoff checkpoint has no valid weight digest')
            cutoff.selection = {key: row[key] for key in (*CAP_FIELDS, WEIGHT_DIGEST)}
        elif WEIGHT_DIGEST in row:
            raise ValueError('An ineligible cutoff checkpoint carries a weight digest')
    if state is not None or model_state is not None:
        if (not isinstance(state, dict) or state.keys() != {'ms', 'selection', 'weights'}
                or state['ms'] != cutoff.milliseconds or state['selection'] != cutoff.selection):
            raise ValueError('Checkpoint CUDA cutoff differs from committed history')
        if cutoff.selection is not None:
            check_tensors(state['weights'], model_state, 'cutoff weights')
            if tensor_map_sha256(state['weights']) != cutoff.selection[WEIGHT_DIGEST]:
                raise ValueError('Checkpoint cutoff weights differ from committed history')
        elif state['weights'] is not None:
            raise ValueError('Unexpected CUDA cutoff weights')
        cutoff.weights = state['weights']
    return cutoff
