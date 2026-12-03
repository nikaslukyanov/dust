"""Draw count over training (Track 2, method B round 2): adaptive sample size, not adaptive placement.

Method B as first built moves a fixed budget between parts of the model. This varies the budget over
time instead, as the adaptive-sampling literature does for SGD batch sizes (Byrd et al. 2012,
Bollapragada et al. 2018; literature/adaptive-allocation/): spend few draws while the gradient signal is
strong and more as it weakens. Every block's writer and hidden draws are scaled by one factor f(step);
the embedding, hubs, head, attention internals and scalars keep their recipe counts.

- ``ramp``: f rises linearly from ``start`` at step 1 to 1 at the last step.
- ``norm``: the norm test. With per-draw variance v and squared gradient norm |g|^2 (the split-half
  measurement, free), the draws needed for a fixed relative error are proportional to v / |g|^2.
  f = start * NSR_t / NSR_1, clipped to [start, 1], where NSR is pooled over the writer and hidden
  parameters and EMA-smoothed; it grows as the signal fades relative to the noise.

Counts round to multiples of world * nrep (at least one chunk). The factor a step runs is logged.
"""
from dataclasses import replace

KINDS = ('ramp', 'norm')
DIRECT = ('.attn.c_proj.weight', '.mlp.c_proj.weight', '.mlp.c_fc.weight')


class DrawSchedule:
    def __init__(self, base, kind, start, steps, world=1, ema=0.7):
        if kind not in KINDS:
            raise ValueError(f'kind must be one of {KINDS}')
        if not 0 < start <= 1:
            raise ValueError('start must be in (0, 1]')
        self.base, self.kind, self.start, self.steps, self.ema = base, kind, start, steps, ema
        self.quantum = world * base.nrep
        self.reference = None  # NSR at the first measurement
        self.average = None    # running NSR
        self.current = start   # norm: the factor the next step runs

    def factor(self, step):
        if self.kind == 'ramp':
            return self.start + (1 - self.start) * (step - 1) / max(1, self.steps - 1)
        return self.current

    def recipe(self, step):
        f, q = self.factor(step), self.quantum
        scale = lambda counts: [max(q, q * round(k * f / q)) for k in counts]
        return replace(self.base, writers=scale(self.base.writers), hidden=scale(self.base.hidden))

    def observe(self, statistics):
        """norm only: update the factor from the last estimate's split-half statistics."""
        if self.kind != 'norm':
            return
        rows = [row for name, row in statistics.items() if name.endswith(DIRECT)]
        if not rows:
            return
        variance = sum(row['variance'] for row in rows)
        signal = sum(row['signal'] for row in rows)
        nsr = variance / max(signal, 1e-3 * variance, 1e-30)  # a signal lost in noise reads as 1000x
        self.average = nsr if self.average is None else self.ema * self.average + (1 - self.ema) * nsr
        if self.reference is None:
            self.reference = self.average
        self.current = min(1.0, max(self.start, self.start * self.average / self.reference))

    def state_dict(self):
        return dict(reference=self.reference, average=self.average, current=self.current)

    def load_state_dict(self, state):
        self.reference, self.average, self.current = state['reference'], state['average'], state['current']
