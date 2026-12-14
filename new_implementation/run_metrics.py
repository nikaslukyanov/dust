"""Training-time metrics: the per-step record dust.py and baselines/backprop.py write to metrics.jsonl.

This wires the measurement stack into a training run; it computes nothing new. Each step's record says
what the update cost and how long it took, cumulatively, so held-out loss can be plotted against compute:

- ``flops`` / ``forward_equivalents``: cumulative analytic cost from accounting.analytic_cost (DUST) or
  3x a forward (backprop), summed over GPUs. Recomputed from the live Recipe every step, so a run whose
  allocation changes (adaptive allocation) is charged what it actually ran. ``flops`` counts attention
  as *needed* (causal + window keys, the comparison axis); ``flops_executed`` as the dense masked kernel
  runs it (all keys). See accounting's docstring. Runs before 2026-11-18 logged one hybrid count as
  ``flops`` and no ``flops_executed``.
- ``draws`` (cumulative perturbations, every group), ``population`` (the per-update K) and, for DUST,
  ``direct_forwards`` (the per-update forward evaluations by direct draws; fewer than the direct draws
  when groups share multiplexed passes).
- ``train_seconds`` / ``gpu_hours``: training-step time only. Evaluation, gradient probes and checkpoint
  writes are timed separately and excluded, so loss-vs-wall-clock does not charge a method for how often
  it was evaluated. ``elapsed_seconds`` is the honest total wall clock, everything included.
- ``step_host_ms`` (and ``step_gpu_ms`` + ``peak_memory_gib`` on CUDA) from accounting.measure.
- ``allocation``: the per-group draw counts, written on the first step and whenever they change.

``gradient_probe`` scores the estimate against backprop on a fixed held-out batch (gradient_check) without
disturbing training: it saves and restores the perturbation generator, so a probed run trains exactly
like an unprobed one.
"""
import json
from math import isclose
import sys
import time
from contextlib import contextmanager

import torch

from accounting import RunMeters, analytic_cost, block_flops, head_flops, measure, window_sizes

ALLOCATION_FIELDS = ('writers', 'hidden', 'hubs', 'embedding', 'head', 'local', 'nrep')
TRAINING_PHASES = frozenset(('clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars'))
HISTORY_TOTALS = ('flops', 'flops_executed', 'forward_equivalents', 'draws', 'train_seconds')


def nonnegative(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def duration_fits(duration, available):
    # Allow rounding from monotonic timestamp subtraction and cumulative sums.
    return duration <= available or isclose(duration, available, rel_tol=1e-12, abs_tol=1e-7)


def timing_totals_fit(totals, elapsed):
    scopes = ('train_seconds', 'eval_seconds', 'probe_seconds', 'checkpoint_seconds')
    timed = sum((totals[key] for key in scopes), 0.0)
    return duration_fits(timed, elapsed) and duration_fits(totals['allocation_seconds'], totals['train_seconds'])


def allocation(settings):
    """The draw counts of a Recipe (what adaptive allocation changes), as a JSON-ready dict."""
    return {name: getattr(settings, name) for name in ALLOCATION_FIELDS}


def dust_update_cost(settings, config, world=1, batch=8, suffix=True, multiplex=False, local_horizon=0,
                     local_credit='gamma', site_resume=False, shared0=False):
    """Cost of one DUST update from the Recipe, population-wide (all GPUs)."""
    cost = analytic_cost(settings, config, world=world, batch=batch, suffix=suffix, multiplex=multiplex,
                         local_horizon=local_horizon, local_credit=local_credit, site_resume=site_resume,
                         shared0=shared0)
    return dict(flops=cost.flops_total, flops_executed=cost.flops_total_executed,
                forward_equivalents=cost.forward_equivalents,
                draws=cost.total_draws, population=cost.population_K, direct_forwards=cost.direct_forwards)


def forward_flops(config, batch=8, count='needed'):
    """One clean forward over ``batch`` sequences, in accounting's conventions ('needed' or 'executed')."""
    tokens = batch * config.sequence_len
    return (sum(block_flops(tokens, w, config, count) for w in window_sizes(config))
            + head_flops(tokens, config))


def backprop_update_cost(config, batch=8):
    """One backprop update: forward + backward, the backward counted as 2 forwards (the standard 3x)."""
    return dict(flops=3 * forward_flops(config, batch), flops_executed=3 * forward_flops(config, batch, 'executed'),
                forward_equivalents=3.0, draws=0, population=0)


class TrainingLog:
    """Cumulative cost and time of a training run, one record per step; resumable via state_dict.

    ``update_cost(settings)`` returns one update's cost dict (dust_update_cost / backprop_update_cost with
    the run's config bound); it is cached per allocation, so it is not recomputed every step.
    """

    def __init__(self, update_cost, world=1, warmup=3):
        self.update_cost, self.world = update_cost, world
        self.meters = RunMeters(warmup=warmup)
        self.totals = dict(flops=0.0, flops_executed=0.0, forward_equivalents=0.0, draws=0, train_seconds=0.0,
                           eval_seconds=0.0, probe_seconds=0.0, checkpoint_seconds=0.0,
                           allocation_seconds=0.0)  # allocation: inside train_seconds, not on top of it
        self.elapsed_before = 0.0          # wall clock of earlier processes of a resumed run
        self.started = time.monotonic()
        self.last_allocation = None
        self._costs = {}

    def _cost(self, settings):
        key = json.dumps(allocation(settings), sort_keys=True) if settings is not None else None
        if key not in self._costs:
            self._costs[key] = self.update_cost(settings)
        return self._costs[key]

    @contextmanager
    def step(self):
        """Time one training update (CUDA events + host clock, warmup-aware) into the meters."""
        with measure(self.meters, 'step'):
            yield

    @contextmanager
    def timed(self, kind):
        """Time non-training work ('eval', 'probe', 'checkpoint') so it stays out of train_seconds."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.monotonic()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.totals[f'{kind}_seconds'] += time.monotonic() - start

    def elapsed(self):
        return self.elapsed_before + time.monotonic() - self.started

    def record(self, step, train_loss, settings=None):
        """The step's metrics record, after its update was timed with ``step()``."""
        cost = self._cost(settings)
        host_ms = self.meters.step_host_ms[-1]
        self.totals['flops'] += cost['flops']
        self.totals['flops_executed'] += cost['flops_executed']
        self.totals['forward_equivalents'] += cost['forward_equivalents']
        self.totals['draws'] += cost['draws']
        self.totals['train_seconds'] += host_ms / 1000
        record = dict(
            step=step, train_loss=train_loss,
            flops=self.totals['flops'], flops_executed=self.totals['flops_executed'],
            forward_equivalents=self.totals['forward_equivalents'],
            draws=self.totals['draws'], population=cost['population'],
            train_seconds=self.totals['train_seconds'],
            gpu_hours=self.totals['train_seconds'] * self.world / 3600,
            elapsed_seconds=self.elapsed(), step_host_ms=host_ms,
        )
        if 'direct_forwards' in cost:
            record['direct_forwards'] = cost['direct_forwards']
        if self.meters.step_gpu_ms:
            record['step_gpu_ms'] = self.meters.step_gpu_ms[-1]
            record['peak_memory_gib'] = self.meters.peak_memory_bytes / 1024 ** 3
        if settings is not None:
            current = allocation(settings)
            if current != self.last_allocation:
                record['allocation'] = current
                self.last_allocation = current
        return record

    def summary(self):
        return dict(**self.meters.summary(world=self.world), totals=dict(self.totals),
                    elapsed_seconds=self.elapsed())

    def state_dict(self):
        meters = self.meters
        return dict(
            totals=dict(self.totals), elapsed=self.elapsed(), last_allocation=self.last_allocation,
            meters=dict(warmup=meters.warmup, step_gpu_ms=list(meters.step_gpu_ms),
                        step_host_ms=list(meters.step_host_ms), eval_seconds=list(meters.eval_seconds),
                        peak_memory_bytes=meters.peak_memory_bytes),
        )

    def load_state_dict(self, state):
        self.totals.update(state['totals'])
        self.elapsed_before, self.started = state['elapsed'], time.monotonic()
        self.last_allocation = state['last_allocation']
        self.meters = RunMeters(**state['meters'])


def validate_completed_result(result, extra, *, world, test_enabled):
    fields = {'history', 'best_step', 'best_val', 'timing'}
    if test_enabled:
        fields.add('test_at_best_val')
    credit = extra.get('fingerprint', {}).get('local_credit', 'gamma')
    if credit != 'gamma':  # recorded only when changed
        fields.add('local_credit')
    if not isinstance(result, dict) or result.keys() != fields or result.get('local_credit', 'gamma') != credit:
        raise ValueError('Completed result has invalid fields')
    history = result['history']
    saved_history = extra['history']
    if not isinstance(history, list) or not 2 <= len(history) <= len(saved_history):
        raise ValueError('Completed result has invalid history length')
    if (json.dumps(history, sort_keys=True) != json.dumps(saved_history[:len(history)], sort_keys=True)
            or 'val_loss' not in history[-1]):
        raise ValueError('Completed result history disagrees with its checkpoint')
    best = min((row for row in history if 'val_loss' in row), key=lambda row: row['val_loss'])
    if (not nonnegative(result['best_val']) or type(result['best_step']) is not int
            or (result['best_step'], result['best_val']) != (best['step'], best['val_loss'])
            or (test_enabled and not nonnegative(result['test_at_best_val']))):
        raise ValueError('Completed result has invalid losses or best step')

    log = extra['log']
    host = [row['step_host_ms'] for row in history[1:]]
    gpu = [row['step_gpu_ms'] for row in history[1:] if 'step_gpu_ms' in row]
    meters = RunMeters(warmup=log['meters']['warmup'], step_host_ms=host, step_gpu_ms=gpu)
    expected = meters.summary(world=world)
    expected['peak_memory_gib'] = history[-1].get('peak_memory_gib', 0.0)
    timing = result['timing']
    elapsed = timing.get('elapsed_seconds') if isinstance(timing, dict) else None
    if (not isinstance(timing, dict) or timing.keys() != expected.keys() | {'totals', 'elapsed_seconds'}
            or any(type(timing[key]) is not type(value) or timing[key] != value
                   for key, value in expected.items())
            or not nonnegative(expected['peak_memory_gib']) or not nonnegative(elapsed)
            or not duration_fits(max(history[-1]['elapsed_seconds'], expected['wall_seconds']), elapsed)):
        raise ValueError('Completed result timing disagrees with its history')

    totals, saved_totals = timing['totals'], log['totals']
    if (not isinstance(totals, dict) or totals.keys() != saved_totals.keys()
            or any(not nonnegative(value) for value in totals.values())
            or not timing_totals_fit(totals, elapsed)
            or any(totals[key] != history[-1][key] for key in HISTORY_TOTALS)):
        raise ValueError('Completed result totals disagree with its history')
    if len(history) < len(saved_history):
        return

    # The last row precedes evaluation and the final save. The saved log is sampled during that save.
    final_checkpoint = totals['checkpoint_seconds'] - saved_totals['checkpoint_seconds']
    if (
        any(totals[key] != value for key, value in saved_totals.items() if key != 'checkpoint_seconds')
        or final_checkpoint < 0
        or not duration_fits(final_checkpoint, elapsed - history[-1]['elapsed_seconds'])
        or not duration_fits(log['elapsed'], elapsed)
    ):
        raise ValueError('Completed result timing disagrees with its checkpoint')


def gradient_probe(estimator, x, y, seeds=(0,), sync=False, precision='fp32', chunk=1):
    """Cosine and relative norm of DUST's estimate vs the backprop gradient, per group, on (x, y).

    With two or more ``seeds`` it also reports the estimator's variance and bias over them
    (gradient_check.estimate_statistics). The perturbation generator is restored afterwards, so the
    training run continues exactly as if the probe had not run. Costs one backprop pass plus one
    DUST estimate per seed. The reference is backpropagated ``chunk`` sequences at a time (1 by
    default), so the probe's memory stays near the training step's instead of a full-batch backward's.

    On CUDA the result also has ``peak_memory_gib``: the probe's own peak allocation. The step's
    ``peak_memory_gib`` cannot show it, because every measured step resets the peak counter.
    """
    import gradient_check as gc  # lazy: gradient_check imports dust, which imports this module

    cuda = x.is_cuda
    if cuda:
        torch.cuda.synchronize(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
    with estimator.preserve_estimation_state():
        reference, _ = gc.reference_gradients(estimator.model, x, y, precision=precision, chunk=chunk)
        if len(seeds) == 1:
            estimate, _ = gc.estimate_gradients(estimator, x, y, seed=seeds[0], sync=sync)
            report = gc.compare(reference, estimate)
            result = dict(**report['overall'], per_group={
                g: dict(cosine=m['cosine'], rel_norm=m['rel_norm']) for g, m in report['per_group'].items()})
        else:
            stats = gc.estimate_statistics(estimator, x, y, seeds, reference=reference, sync=sync)
            cosines = [m['cosine_mean'] for m in stats.values()]
            result = dict(mean_group_cosine=sum(cosines) / len(cosines), min_group_cosine=min(cosines),
                          seeds=len(seeds), per_group=stats)
        if cuda:
            torch.cuda.synchronize(x.device)
            result['peak_memory_gib'] = torch.cuda.max_memory_allocated(x.device) / 1024 ** 3
        return result
