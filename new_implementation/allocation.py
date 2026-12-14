"""Adaptive population allocation for separate and coded draws (methods B and D).

The shipped Recipe fixes how many draws each part of the model gets. This module re-decides it during
training from a measurement that costs no extra forward pass. It implements the two policies the
proposal names, both fed by the same split of a unit's draws into two independent halves a and b
(tasks/lessons/literature-findings.md, literature/adaptive-allocation/bibliography.md):

``variance`` (Neyman allocation). If unit i has per-draw variance v_i, its estimate from K_i draws has
error v_i / K_i. Minimizing the total error sum_i v_i / K_i under a budget sum_i c_i K_i = C gives

    K_i  proportional to  sigma_i / sqrt(c_i),        sigma_i = sqrt(v_i)

A unit's importance needs no separate weight: a large gradient already shows up as a large sigma_i.
v_i comes from the halves' disagreement, E|a - b|^2 = 4 v_i / K_i.

``agreement`` (gradient agreement; the norm test). Target equal relative error v_i / (K_i |g_i|^2)
across units, which corresponds to a shared moment-based proxy for the half-to-half cosine:

    K_i  proportional to  v_i / |g_i|^2

|g_i|^2 comes from the halves' inner product, E[a . b] = |g_i|^2. Using the mean inner product
and mean squared norms gives the cosine proxy rho / (rho + 1), with rho = |g_i|^2 K_i / (2 v_i).
The policy averages the moments over steps and is scale-free.

Both v_i and |g_i|^2 arrive already per draw (DUST.split_statistics), so units with different K_i are
comparable; comparing the variances of the K_i-averaged estimates would be wrong by a factor K_i each.

What is reallocated, one "unit" each: ``writers`` and ``hidden`` at every block ('writers.3',
'hidden.0') and ``embedding``. ``agreement`` also reallocates ``hubs`` ('hubs.2'): a hub's estimate is
not a weight gradient but the target the attention internals are scored against, so its noise is not
in the same units as the others' and only the scale-free policy can rank it. Head, the attention
internals and the scalars are never reallocated (cheap, and outside the population K).
In D each block's writers and hidden layer share one count. Their variances and signals are summed.
Each row is charged once per physical group under a draw budget, or once for the common suffix
under a FLOP budget.

Guards against the known failure modes:
- thrash: the measurements are EMA-smoothed, the allocation is recomputed every ``interval`` steps,
  and each recompute moves only ``rate`` of the way to the new target;
- mid-run bias: an allocation is used from the step after the one that measured it;
- floor: units keep two chunks or, for coded draws, two complete code sequences per GPU. The target
  is re-solved over units above their floors.
- rounding: counts use whole chunks and, where coded, whole sequences. Largest remainder spends
  the draw budget exactly. FLOP rounding can leave less than the cost of the cheapest increment.

No torch dependency: plain floats in, a Recipe out.
"""
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace

from accounting import block_flops, head_flops, window_sizes
from groups import layer_of, param_group

POLICIES = ('variance', 'agreement')
PER_BLOCK = ('writers', 'hidden', 'hubs')


def unit_of(name):
    """The allocation unit of a parameter name or a hub site ('o@3'), or None if it has none."""
    if name.startswith('o@'):
        return f'hubs.{layer_of(name)}'
    group = param_group(name)
    if group == 'embedding':
        return 'embedding'
    if group in ('writers', 'hidden'):
        return f'{group}.{layer_of(name)}'
    return None


def unit_counts(recipe, hubs=False):
    """Draws per unit in a Recipe; ``hubs`` adds the attention-output units."""
    groups = PER_BLOCK if hubs else PER_BLOCK[:2]
    counts = {f'{group}.{layer}': count for group in groups for layer, count in enumerate(getattr(recipe, group))}
    counts['embedding'] = recipe.embedding
    return counts


def with_counts(recipe, counts):
    """``recipe`` with the draws of the units in ``counts`` replaced; everything else unchanged."""
    layers = range(len(recipe.writers))
    changed = {group: [counts[f'{group}.{layer}'] for layer in layers]
               for group in PER_BLOCK if f'{group}.0' in counts}
    return replace(recipe, embedding=counts['embedding'], **changed)


def override_draws(recipe, specs, quantum):
    """``recipe`` with the draws set by ``specs`` ('embedding=20', 'hidden.0=28', ...): a fixed reallocation.

    Each count must be a positive multiple of ``quantum`` (GPUs x draws per pass). Units are those of
    unit_counts(recipe, hubs=True).
    """
    counts = unit_counts(recipe, hubs=True)
    for spec in specs:
        unit, sep, value = spec.partition('=')
        if not sep or unit not in counts:
            raise ValueError(f'{spec!r}: expected UNIT=N with UNIT one of {sorted(counts)}')
        try:
            n = int(value)
        except ValueError:
            raise ValueError(f'{spec!r}: N must be an integer') from None
        if n <= 0 or n % quantum:
            raise ValueError(f'{spec!r}: N must be a positive multiple of {quantum}')
        counts[unit] = n
    return with_counts(recipe, counts)


def draw_costs(config, batch=8, suffix=True):
    """FLOPs of one direct draw per unit, as accounting.analytic_cost charges it.

    A draw at block l reruns blocks l onward (the whole stack under full replay) plus the head; an
    embedding draw always reruns everything.
    """
    tokens = batch * config.sequence_len
    blocks = [block_flops(tokens, window, config) for window in window_sizes(config)]
    head = head_flops(tokens, config)
    costs = {}
    for layer in range(config.n_layer):
        cost = sum(blocks[layer if suffix else 0:]) + head
        for group in PER_BLOCK:
            costs[f'{group}.{layer}'] = cost
    costs['embedding'] = sum(blocks) + head
    return costs


def per_unit(value, units):
    return value if isinstance(value, Mapping) else dict.fromkeys(units, value)


def proportional(shares, budget, minimum, costs):
    """Real-valued draws proportional to ``shares`` with a scalar or per-unit floor.

    Pin units that fall below their floors and re-solve on the remaining budget.
    With every free share zero, free units get the same number of draws.
    """
    floors = per_unit(minimum, shares)
    floor_cost = sum(costs[unit] * floors[unit] for unit in shares)
    if budget < floor_cost:
        raise ValueError('The budget cannot cover the minimum draws')
    if budget == floor_cost:
        return {unit: float(floors[unit]) for unit in shares}

    free = dict(shares)
    remaining = budget
    while free:
        total = sum(share * costs[unit] for unit, share in free.items())
        if total > 0:
            draws = {unit: remaining * share / total for unit, share in free.items()}
        else:
            equal = remaining / sum(costs[unit] for unit in free)
            draws = dict.fromkeys(free, equal)
        low = [unit for unit in free if draws[unit] < floors[unit]]
        if not low:
            return {unit: draws.get(unit, float(floors[unit])) for unit in shares}
        for unit in low:
            free.pop(unit)
            remaining -= costs[unit] * floors[unit]
    return {unit: float(floors[unit]) for unit in shares}


def neyman(sigmas, budget, minimum, costs):
    """Draws minimizing sum sigma_i^2 / K_i on the budget: K_i proportional to sigma_i / sqrt(c_i)."""
    shares = {unit: sigma / math.sqrt(costs[unit]) for unit, sigma in sigmas.items()}
    return proportional(shares, budget, minimum, costs)


def apportion(target, budget, quantum, minimum, costs):
    """Round to the scalar or per-unit quantum without exceeding the budget.

    Round down first. Spend any remainder in descending order of draws lost to rounding.
    Continue while an increment fits. Ties follow the input order.
    """
    quanta = per_unit(quantum, target)
    floors = per_unit(minimum, target)
    counts = {unit: max(floors[unit], quanta[unit] * math.floor(draws / quanta[unit] + 1e-9))
              for unit, draws in target.items()}
    left = budget - sum(costs[unit] * count for unit, count in counts.items())
    slack = 1e-9 * budget if not isinstance(quantum, Mapping) else 0
    if left < -slack:
        raise ValueError('The rounded-down allocation exceeds the budget')
    order = sorted(counts, key=lambda unit: target[unit] - counts[unit], reverse=True)
    granted = True
    while granted:
        granted = False
        for unit in order:
            price = costs[unit] * quanta[unit]
            if price <= left + slack:
                counts[unit] += quanta[unit]
                left -= price
                granted = True
    return counts


@dataclass(frozen=True)
class AllocationUnit:
    members: tuple[str, ...]
    quantum: int
    minimum: int
    cost: int | float


def capped(target, low, high, budget, costs):
    """``target`` held within [low, high] per unit at the same total cost: clip, give the freed (or
    missing) budget to the units still inside their bounds in proportion to their targets, repeat."""
    fixed, result = {}, dict(target)
    for _ in range(len(target) + 1):
        free = [u for u in result if u not in fixed]
        spare = budget - sum(costs[u] * fixed[u] for u in fixed)
        current = sum(costs[u] * result[u] for u in free)
        if free and current > 0:
            for u in free:
                result[u] *= spare / current
        violations = {u: min(max(result[u], low[u]), high[u]) for u in free
                      if not low[u] <= result[u] <= high[u]}
        if not violations:
            break
        fixed.update(violations)
        result.update(violations)
    return result


class Allocator:
    """Holds the current draws per unit and re-decides them from the split-half measurement.

    Per training step: ``observe(estimator.split_statistics())``, then ``update(step)``; when that
    returns True, run the next step with ``recipe(settings)``. ``state_dict`` goes in the checkpoint.

    ``recipe``: the starting Recipe; its reallocated draws (or their cost, with ``costs``) are the
    budget. For separate draws, units below their floor are lifted to it at the start. Coded starts
    must already be legal and meet every floor.
    ``policy``: 'variance' or 'agreement' (see the module docstring).
    ``interval``: recompute every that many steps (0: never, measure only).
    ``ema``: weight of the old measurement in the running average (0: use only the latest step).
    ``rate``: fraction of the way each recompute moves toward the target (1: jump to it).
    ``minimum``: optional global floor in draws per physical group. Coded runs round up on each unit's
    lattice. Separate runs require a multiple of world * nrep and at least two chunks per GPU.
    ``code_order``: rows per code sequence. Ties each block's writers and hidden layer when set.
    ``weights``: parameter name -> factor on its noise and signal (the learning rate, to weigh the noise
    as the update sees it); missing names weigh 1. Only 'variance' depends on it across units.
    ``costs``: physical group -> cost of one draw (``draw_costs``), to fix a FLOP budget instead of a draw count.
    """

    def __init__(self, recipe, world=1, policy='variance', interval=4, ema=0.7, rate=0.5, minimum=None,
                 weights=None, costs=None, code_order=None, cap=None):
        if policy not in POLICIES:
            raise ValueError(f'policy must be one of {POLICIES}')
        if interval < 0 or not 0 <= ema < 1 or not 0 < rate <= 1:
            raise ValueError('need interval >= 0, 0 <= ema < 1 and 0 < rate <= 1')
        self.policy, self.interval, self.ema, self.rate = policy, interval, ema, rate
        self.weights = weights or {}
        self.code_order = code_order
        self.budget_kind = 'draws' if costs is None else 'flops'
        quantum = world * recipe.nrep
        physical = unit_counts(recipe, hubs=policy == 'agreement')
        members = {unit: (unit,) for unit in physical}
        if code_order is not None:
            if any(type(value) is not int or value < 1 for value in (code_order, world, recipe.nrep)):
                raise ValueError('Code order, world and chunk size must be positive integers')
            if recipe.nrep % code_order and code_order % recipe.nrep:
                raise ValueError('Chunk size must divide the code order or be a multiple of it')
            if recipe.writers != recipe.hidden:
                raise ValueError('Multiplexing needs equal writer and hidden draws in every block')
            if minimum is not None and (type(minimum) is not int or minimum < 1):
                raise ValueError('minimum must be a positive integer')
            members = {f'coded.{layer}': (f'writers.{layer}', f'hidden.{layer}')
                       for layer in range(len(recipe.writers))}
            members.update((unit, (unit,)) for unit in physical if unit.startswith('hubs.') or unit == 'embedding')
        elif minimum is not None and (minimum % quantum or minimum < 2 * quantum):
            raise ValueError(f'minimum must be a multiple of world * nrep = {quantum} and at least twice it')

        self.units = {}
        for unit, groups in members.items():
            step, floor = quantum, 2 * quantum
            if len(groups) == 2:
                step = world * math.lcm(recipe.nrep, code_order)
                floor = 2 * world * code_order
            floor = max(floor, minimum or 0)
            floor = step * ((floor + step - 1) // step)
            if costs is not None and any(group not in costs for group in groups):
                raise ValueError('costs must name every reallocated group')
            charge = len(groups) if costs is None else costs[groups[0]]
            self.units[unit] = AllocationUnit(groups, step, floor, charge)
        self.member_unit = {member: unit for unit, spec in self.units.items() for member in spec.members}
        self.costs = {unit: spec.cost for unit, spec in self.units.items()}
        counts = {unit: physical[spec.members[0]] for unit, spec in self.units.items()}
        for unit, spec in self.units.items():
            count = counts[unit]
            if (code_order is not None and type(count) is not int) or count % spec.quantum:
                raise ValueError(f'{unit} draws must be integer multiples of {spec.quantum}')

        # cap (round 2): keep each unit within [recipe / cap, recipe * cap] draws, so B adjusts the paper's
        # hand-tuned recipe instead of replacing it. None: uncapped (round 1).
        if cap is not None and cap < 1:
            raise ValueError('cap must be >= 1')
        self.cap, self.initial = cap, dict(counts)
        self.budget = sum(self.costs[unit] * count for unit, count in counts.items())
        self.ceiling = 1000 * sum(physical.values())
        if code_order is None:
            self.quantum, self.minimum = quantum, 2 * quantum if minimum is None else minimum
            if min(counts.values()) < self.minimum:
                counts = self._round(proportional(counts, self.budget, self.minimum, self.costs))
        else:
            self.quantum = {unit: spec.quantum for unit, spec in self.units.items()}
            self.minimum = {unit: spec.minimum for unit, spec in self.units.items()}
            for unit, count in counts.items():
                if count < self.minimum[unit]:
                    raise ValueError(f'{unit} starts at {count} draws and needs at least its minimum of '
                                     f'{self.minimum[unit]} draws')
        self.counts = counts
        self.variance = {}  # unit -> running average of the per-draw variance v
        self.signal = {}    # unit -> running average of the squared gradient norm |g|^2

    def _round(self, target):
        return apportion(target, self.budget, self.quantum, self.minimum, self.costs)

    def recipe(self, settings):
        """``settings`` carrying the current allocation in physical group names."""
        return with_counts(settings, {member: self.counts[unit] for member, unit in self.member_unit.items()})

    def observe(self, statistics):
        """Fold per-parameter split-half statistics into the averages for each allocation unit."""
        variance, signal, observed = {}, {}, set()
        for name, measured in statistics.items():
            member = unit_of(name)
            unit = self.member_unit.get(member)
            if unit is None:
                continue
            weight = self.weights.get(name, 1.0) ** 2
            variance[unit] = variance.get(unit, 0.0) + weight * measured['variance']
            signal[unit] = signal.get(unit, 0.0) + weight * measured['signal']
            observed.add(member)
        complete = self.counts
        if self.code_order is not None:
            complete = {unit for unit, spec in self.units.items() if all(m in observed for m in spec.members)
                        and math.isfinite(variance[unit]) and math.isfinite(signal[unit])}
        for average, sample in ((self.variance, variance), (self.signal, signal)):
            for unit, value in sample.items():
                if unit in complete and math.isfinite(value):
                    old = average.get(unit)
                    average[unit] = value if old is None else self.ema * old + (1 - self.ema) * value

    def sigmas(self):
        """Per-draw noise (standard deviation) per measured unit: what 'variance' allocates in proportion to."""
        return {unit: math.sqrt(max(value, 0.0)) for unit, value in self.variance.items()}

    def relative_noise(self):
        """v / |g|^2 per measured unit: what 'agreement' allocates in proportion to.

        It is the number of draws at which the unit's noise equals its signal. The signal estimate
        can come out zero or negative when it is lost in the noise; the ratio is then capped at 1000
        times the starting draw total ("needs far more than the whole budget") instead of dividing by
        nothing.
        """
        ratios = {}
        for unit, variance in self.variance.items():
            floor = variance / self.ceiling
            ratios[unit] = variance / max(self.signal.get(unit, 0.0), floor) if variance > 0 else 0.0
        return ratios

    def agreement(self):
        """Moment-based cosine proxy for a unit's two half estimates at its current draw count."""
        return {unit: 1 / (1 + 2 * ratio / self.counts[unit])
                for unit, ratio in self.relative_noise().items() if unit in self.counts}

    def target(self):
        """Real-valued draws the policy asks for from the current averages."""
        if self.policy == 'variance':
            sigmas = self.sigmas()
            return neyman({unit: sigmas[unit] for unit in self.counts}, self.budget, self.minimum, self.costs)
        ratios = self.relative_noise()
        return proportional({unit: ratios[unit] for unit in self.counts}, self.budget, self.minimum, self.costs)

    def update(self, step):
        """After ``step``: recompute the allocation if it is due. True if any count changed."""
        if not self.interval or step % self.interval or not set(self.counts) <= set(self.variance):
            return False
        target = self.target()
        if self.cap is not None:
            target = capped(target, {u: self.initial[u] / self.cap for u in target},
                            {u: self.initial[u] * self.cap for u in target}, self.budget, self.costs)
        blended = {unit: count + self.rate * (target[unit] - count) for unit, count in self.counts.items()}
        counts = self._round(blended)
        changed = counts != self.counts
        self.counts = counts
        return changed

    def layout(self):
        """Plain data identifying the coded allocation units and their budget."""
        return dict(code_order=self.code_order, budget=self.budget, budget_kind=self.budget_kind,
                    units={unit: dict(members=list(spec.members), quantum=spec.quantum,
                                      minimum=spec.minimum, cost=spec.cost)
                           for unit, spec in self.units.items()})

    def state_dict(self):
        state = dict(counts=dict(self.counts), variance=dict(self.variance), signal=dict(self.signal))
        if self.code_order is not None:
            state['layout'] = self.layout()
        return state

    def load_state_dict(self, state):
        if self.code_order is not None:
            self.validate_state(state)
        if set(state['counts']) != set(self.counts):
            raise ValueError('The checkpoint allocates different units than this run')
        self.counts = {unit: state['counts'][unit] for unit in self.counts}
        self.variance, self.signal = dict(state['variance']), dict(state['signal'])

    def validate_state(self, state):
        keys = {'counts', 'variance', 'signal'}
        if self.code_order is not None:
            keys.add('layout')
            if not isinstance(state, dict) or state.get('layout') != self.layout():
                raise ValueError('The checkpoint has a different coded allocation layout')
        if not isinstance(state, dict) or state.keys() != keys:
            raise ValueError('The checkpoint has invalid allocation state keys')
        counts, variance, signal = (state[key] for key in ('counts', 'variance', 'signal'))
        if not isinstance(counts, dict) or counts.keys() != self.units.keys():
            raise ValueError('The checkpoint allocates different units than this run')
        for unit, count in counts.items():
            spec = self.units[unit]
            if type(count) is not int or count < spec.minimum or count % spec.quantum:
                raise ValueError(f'The checkpoint count for {unit} violates its minimum or quantum')
        spent = sum(count * self.costs[unit] for unit, count in counts.items())
        if spent > self.budget or (self.budget_kind == 'draws' and spent != self.budget):
            raise ValueError('The checkpoint allocation violates the budget')
        for values in (variance, signal):
            if not isinstance(values, dict) or not values.keys() <= self.units.keys() or any(
                type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max
                for value in values.values()
            ):
                raise ValueError('The checkpoint has invalid allocation measurements')
        if variance.keys() != signal.keys():
            raise ValueError('The checkpoint must pair variance and signal measurements')
