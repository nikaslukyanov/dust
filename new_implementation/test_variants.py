"""CPU checks for the round-2 variants of methods B and C.

C: --multiplex-match-lr shrinks the coded estimate by exactly (1 - 1/nrep); --multiplex-hubs runs a
   rate-3/4 code (3 groups on 4 passes) whose decode is exact on a loss linear in the perturbations,
   skips the hubs phase, and charges no hub passes.
B: the allocator cap keeps every unit near its recipe count; the draw schedule ramps and follows the
   norm test; every variant trains end to end through the CLI.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'new_implementation'))

from allocation import Allocator  # noqa: E402
from dust import DUST, make_model  # noqa: E402
from multiplexing import hadamard  # noqa: E402
from schedule import DrawSchedule  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402


def toy_batch():
    rows = toy_data()[1][:4]
    return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def estimate(**options):
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    estimator = DUST(model, toy_recipe(scale=2), seed=5, multiplex='hadamard')
    for name, value in options.items():
        setattr(estimator, name, value)
    estimator.phase_seconds = {}
    try:
        gradients, valid, _ = estimator.estimate(*toy_batch())
    finally:
        estimator.close()
    return gradients, estimator.phase_seconds


def test_match_lr_shrinks_coded_estimates_exactly():
    plain, _ = estimate()
    matched, _ = estimate(multiplex_match_lr=True)
    shrink = 1 - 1 / toy_recipe(scale=2).nrep
    for layer in range(TOY_CONFIG.n_layer):
        for site in (f'transformer.h.{layer}.attn.c_proj', f'transformer.h.{layer}.mlp.c_fc'):
            name = site + '.weight'
            assert torch.allclose(matched[name], shrink * plain[name], rtol=1e-5, atol=1e-12), name


def test_dense_code_is_orthogonal_and_zero_sum():
    code = hadamard(4)[:, [1, 2, 3]]
    assert torch.equal(code.T @ code, 4 * torch.eye(3))
    assert torch.equal(code.sum(0), torch.zeros(3))


def test_hubs_on_coded_passes_skip_the_hubs_phase():
    gradients, phases = estimate(multiplex_hubs=True, multiplex_match_lr=True)
    assert all(torch.isfinite(g).all() for g in gradients.values())
    _, baseline = estimate(multiplex_match_lr=True)
    assert phases['hubs'] < 0.2 * baseline['hubs']  # no hub passes left, only the target averaging


def test_dense_decode_is_exact_on_a_linear_loss():
    """Three groups, each loss change linear in its own perturbation: the decode recovers each one."""
    code = hadamard(4)[:, [1, 2, 3]]
    effects = torch.tensor([0.7, -1.3, 0.4])           # each group's linear coefficient
    losses = code @ effects                             # L_m - L_0 over the 4 passes
    decoded = (code - code.mean(0)).T @ losses / 4
    assert torch.allclose(decoded, effects)


def counts_recipe():
    return toy_recipe(scale=4)


def test_cap_keeps_units_near_the_recipe():
    recipe = counts_recipe()
    allocator = Allocator(recipe, policy='variance', interval=1, rate=1.0, cap=2.0)
    start = dict(allocator.counts)
    units = list(start)
    # one unit extremely noisy: uncapped Neyman would hand it almost everything
    statistics_noise = {unit: (1e6 if unit == units[0] else 1.0) for unit in units}
    allocator.sigmas = lambda: statistics_noise
    allocator.variance = {unit: 1.0 for unit in units}
    allocator.update(1)
    slack = allocator.quantum
    for unit in units:
        assert allocator.counts[unit] <= 2 * allocator.initial[unit] + slack, unit
    assert allocator.counts[units[0]] > start[units[0]]


def test_ramp_schedule_goes_from_start_to_the_recipe():
    base = counts_recipe()
    schedule = DrawSchedule(base, 'ramp', 0.25, steps=10)
    first, last = schedule.recipe(1), schedule.recipe(10)
    assert last.writers == base.writers and last.hidden == base.hidden
    assert sum(first.writers) < 0.5 * sum(base.writers)
    assert first.hubs == base.hubs and first.embedding == base.embedding
    assert all(k % base.nrep == 0 and k >= base.nrep for k in first.writers)


def test_norm_schedule_grows_with_noise_to_signal_and_clips():
    schedule = DrawSchedule(counts_recipe(), 'norm', 0.25, steps=10, ema=0.0)
    row = lambda v, s: {'transformer.h.0.mlp.c_fc.weight': dict(variance=v, signal=s)}
    schedule.observe(row(1.0, 1.0))
    assert schedule.factor(2) == 0.25
    schedule.observe(row(2.0, 1.0))
    assert schedule.factor(3) == pytest.approx(0.5)
    schedule.observe(row(100.0, 1.0))
    assert schedule.factor(4) == 1.0


@pytest.mark.parametrize('flags', [
    ['--multiplex', 'hadamard', '--multiplex-match-lr'],
    ['--multiplex', 'hadamard', '--multiplex-match-lr', '--multiplex-hubs'],
    ['--draw-schedule', 'ramp', '--draw-start', '0.5'],
    ['--draw-schedule', 'norm', '--draw-start', '0.5'],
    ['--adaptive', '--allocation-cap', '2', '--allocation-objective', 'gradient'],
])
def test_variants_train_through_the_cli(tmp_path, flags):
    output = tmp_path / 'run'
    subprocess.run([sys.executable, str(ROOT / 'dust.py'), '--toy', '--device', 'cpu', '--output', str(output),
                    *flags], check=True, capture_output=True, cwd=ROOT)
    result = json.loads((output / 'result.json').read_text())
    assert result['test_at_best_val'] < 4.0
    records = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    if '--draw-schedule' in flags:
        factors = [r['draw_factor'] for r in records if 'draw_factor' in r]
        assert factors[0] == 0.5 and 0.5 <= factors[-1] <= 1.0
