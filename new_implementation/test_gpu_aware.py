"""CPU checks of site-level resume (F2) and block-0 pass sharing (C1); see tasks/BC_GPU_PLAN.md.

- F2 site-level resume: resuming inside a block equals resuming at its input (with every reward
  baseline), the start block's attention is skipped, and the FLOP accounting matches what runs.
- C1 block-0 pass sharing: per-row mixing scalars, the embedding and the scalars decoded from shared
  coded passes, the skipped phases, and the accounting.
- The noise-floor diagnostic (noise_floor.py) and apply()'s single finiteness check.

Run: python -m pytest new_implementation/test_gpu_aware.py
"""
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dust  # noqa: E402  (imports after the sys.path shim above)
import model as model_module  # noqa: E402
import test_accounting as accounting_checks  # noqa: E402
from accounting import analytic_cost  # noqa: E402
from gradient_check import reference_gradients  # noqa: E402
from noise_floor import noise_floor  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402

CPU = torch.device('cpu')
DATA = toy_data(steps=8)


def batch(rows=4):
    tokens = DATA[1][:rows]
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


# ---- F2: site-level resume ----------------------------------------------------------------------------

@pytest.mark.parametrize('layer', range(TOY_CONFIG.n_layer))
@pytest.mark.parametrize('sites', [
    ('attn.c_proj', 'mlp.c_proj'), ('mlp.c_fc',), ('o@',), ('mlp.c_proj',),
], ids=['writers', 'hidden', 'hub', 'mlp-out'])
def test_site_resume_equals_block_resume(layer, sites):
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, toy_recipe(), seed=3)
    try:
        x, y = batch()
        estimator.capture(x, y)
        names = [f'o@{layer}' if s == 'o@' else f'transformer.h.{layer}.{s}' for s in sites]
        n = estimator.settings.nrep
        width = lambda s: TOY_CONFIG.n_embd if s.startswith('o@') else estimator.outputs[s].shape[-1]
        estimator.jitter = {s: 0.2 * torch.randn(n * len(x), x.shape[1], width(s)) for s in names}
        expected = estimator.losses(x.repeat(n, 1), y.repeat(n, 1), estimator._resume(layer, names, n))
        estimator.site_resume = True
        resume = estimator._resume(layer, names, n)
        assert len(resume) == 5 and resume[3] == ('mlp' if sites[0].startswith('mlp') else 'proj')
        found = estimator.losses(x.repeat(n, 1), y.repeat(n, 1), resume)
        assert torch.allclose(found, expected, rtol=1e-6, atol=1e-6)
    finally:
        estimator.close()


def test_site_resume_falls_back_for_earlier_sites():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, toy_recipe(), site_resume=True)
    try:
        assert estimator.resume_entry(['transformer.h.1.attn.c_q'], 1) is None
        assert estimator.resume_entry(['transformer.h.1.mlp.c_fc', 'transformer.h.1.attn.c_k'], 1) is None
        assert estimator.resume_entry(['transformer.h.1.mlp.c_fc', 'transformer.h.2.attn.c_q'], 1) == 'mlp'
        assert estimator.resume_entry(['transformer.h.1.mlp.c_fc', 'o@1'], 1) == 'proj'
        assert estimator.resume_entry(['transformer.wte'], 0) is None
    finally:
        estimator.close()
    with pytest.raises(ValueError, match='site_resume'):
        dust.DUST(model, toy_recipe(), suffix=False, site_resume=True)


@pytest.mark.parametrize('multiplex, reward_baseline', [
    (None, 'mean'), (None, 'running'), (None, 'clean'), ('hadamard', 'mean'),
])
def test_site_resume_estimate_is_exact_and_skips_attention(multiplex, reward_baseline):
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    settings = toy_recipe(scale=2)
    results, calls = {}, {}
    for site_resume in (False, True):
        count = [0]
        hook = model.transformer.h[1].attn.c_q.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
        estimator = dust.DUST(model, settings, seed=9, multiplex=multiplex, site_resume=site_resume,
                              reward_baseline=reward_baseline)
        try:
            results[site_resume] = estimator.estimate(*batch())[0]
        finally:
            estimator.close()
            hook.remove()
        calls[site_resume] = count[0]
    for name, value in results[False].items():
        assert torch.allclose(results[True][name], value, rtol=1e-5, atol=1e-7), name
    # Block 1's attention runs for the clean pass, block-0 draws, local draws and so on, but not for
    # block 1's own writer, hidden and hub draws when they resume inside it.
    skipped = (settings.writers[1] + (0 if multiplex else settings.hidden[1] + settings.hubs[1])) // settings.nrep
    if multiplex:
        skipped += settings.hubs[1] // settings.nrep  # without multiplex_hubs, the hubs phase still resumes
    assert calls[False] - calls[True] == skipped


@pytest.mark.parametrize('config', [accounting_checks.FULL_WINDOWS, accounting_checks.SLIDING],
                         ids=['full-windows', 'sliding'])
def test_site_resume_accounting_matches_what_runs(monkeypatch, config):
    monkeypatch.setattr(model_module, 'attention', accounting_checks.matmul_attention)
    settings = accounting_checks.tiny_recipe()
    model = dust.make_model(config, CPU, seed=0)
    estimator = dust.DUST(model, settings, site_resume=True)
    try:
        with FlopCounterMode(display=False) as counter:
            estimator.estimate(*accounting_checks.tokens(config, 2))
    finally:
        estimator.close()
    counts = {name: sum(ops.values()) for name, ops in counter.get_flop_counts().items()}
    blocks = sum(v for k, v in counts.items() if re.fullmatch(r'GPT\.transformer\.h\.\d+|GPT\.lm_head', k))
    executed = blocks - sum(v for k, v in counts.items() if k.endswith('.ve_gate'))
    resumed = analytic_cost(settings, config, batch=2, site_resume=True, count='executed')
    plain = analytic_cost(settings, config, batch=2, count='executed')
    assert executed == accounting_checks.predicted_forward_flops(resumed)
    assert executed < accounting_checks.predicted_forward_flops(plain), 'negative control'


# ---- C1: block-0 pass sharing ---------------------------------------------------------------------------

def shared_recipe():
    return replace(toy_recipe(scale=4), writers=[16, 8, 8, 8], hidden=[16, 8, 8, 8])


def shared_estimator(model, seed=5, **options):
    estimator = dust.DUST(model, shared_recipe(), seed=seed, multiplex='hadamard', **options)
    estimator.multiplex_hubs = estimator.multiplex_shared0 = True
    return estimator


def test_mix_jitter_perturbs_each_row_on_its_own():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    x, y = batch(2)
    shift = torch.randn(2, 2, TOY_CONFIG.n_layer, generator=torch.Generator().manual_seed(4)) * 0.1
    model.mix_jitter = shift[:, 0], shift[:, 1]
    together = model(x, y, loss_reduction='none').view(2, -1)
    model.mix_jitter = None
    for row in range(2):
        with torch.no_grad():
            original = model.resid_lambdas.clone(), model.x0_lambdas.clone()
            model.resid_lambdas += shift[row, 0]
            model.x0_lambdas += shift[row, 1]
            alone = model(x[row:row + 1], y[row:row + 1], loss_reduction='none')
            model.resid_lambdas.copy_(original[0])
            model.x0_lambdas.copy_(original[1])
        assert torch.allclose(together[row], alone, rtol=1e-5, atol=1e-6)


def test_shared_passes_replace_the_embedding_and_scalar_phases(monkeypatch):
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = shared_estimator(model)
    monkeypatch.setattr(estimator, 'scalar_gradients', lambda *_: pytest.fail('scalars phase ran'))
    estimator.phase_seconds = {}
    try:
        gradients, _, _ = estimator.estimate(*batch())
    finally:
        estimator.close()
    assert set(gradients) == {name for name, _ in model.named_parameters()}
    assert set(estimator.phase_seconds) == {'clean', 'direct', 'hubs', 'head', 'local'}
    assert gradients['resid_lambdas'].shape == gradients['x0_lambdas'].shape == (TOY_CONFIG.n_layer,)


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def test_shared_passes_estimate_the_embedding_and_scalar_gradients():
    """Averaged over perturbation seeds, the coded embedding and scalar estimates point along backprop."""
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    x, y = batch(8)
    reference, _ = reference_gradients(model, x, y)
    valid = (y != -1).sum()
    totals = {}
    estimator = shared_estimator(model)
    try:
        for seed in range(24):
            estimator.generator.manual_seed(100 + seed)
            gradients, _, _ = estimator.estimate(x, y)
            for name in ('transformer.wte.weight', 'resid_lambdas', 'x0_lambdas'):
                totals[name] = totals.get(name, 0) + gradients[name] / valid
    finally:
        estimator.close()
    scalars = torch.cat([totals['resid_lambdas'], totals['x0_lambdas']])
    scalar_reference = torch.cat([reference['resid_lambdas'], reference['x0_lambdas']])
    assert cosine(scalars, scalar_reference) > 0.8
    used = reference['transformer.wte.weight'].abs().sum(1) > 0  # only the rows of tokens in the batch
    assert cosine(totals['transformer.wte.weight'][used], reference['transformer.wte.weight'][used]) > 0.5


def test_shared_sites_only_ride_block_zero():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    estimator = dust.DUST(model, shared_recipe(), multiplex='hadamard')
    try:
        estimator.capture(*batch())
        groups = [(['transformer.h.1.mlp.c_fc'], 0.2), (['transformer.wte'], 0.2)]
        with pytest.raises(ValueError, match='block 0'):
            estimator.multiplexed_errors(groups, 8, 1)
        with pytest.raises(ValueError, match='block 0'):
            estimator.multiplexed_errors([(['transformer.h.1.mlp.c_fc'], 0.2), ([dust.SCALARS], 0.03)], 8, 1)
        estimator.multiplex_shared0 = True
        with pytest.raises(ValueError, match='multiplex_hubs'):
            estimator.estimate(*batch())
    finally:
        estimator.close()


def test_shared_pass_accounting_drops_the_scalar_forwards():
    settings = shared_recipe()
    coded = replace(settings, hubs=[0] * 4, embedding=0)
    shared = analytic_cost(coded, TOY_CONFIG, multiplex=True, shared0=True)
    hubs_only = analytic_cost(coded, TOY_CONFIG, multiplex=True)
    assert shared.flops_per_group['scalars'] == 0 < hubs_only.flops_per_group['scalars']
    assert shared.flops_per_group['embedding'] == 0
    assert shared.flops_total < hubs_only.flops_total


# ---- training options ------------------------------------------------------------------------------------

def test_new_options_train_and_enter_the_fingerprint(tmp_path):
    training, validation, testing = DATA
    settings = shared_recipe()
    common = dict(steps=2, eval_interval=2, seed=42, device=CPU, echo=lambda _: None, checkpoint_interval=2)
    dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'c1', multiplex='hadamard',
               multiplex_hubs=True, multiplex_shared0=True, site_resume=True, **common)
    fingerprint = torch.load(tmp_path / 'c1' / 'state.pt', weights_only=False)['extra']['fingerprint']
    assert fingerprint['site_resume'] and fingerprint['multiplex_shared0']
    with pytest.raises(ValueError, match='differs'):
        dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'c1', multiplex='hadamard',
                   multiplex_hubs=True, resume=True, **dict(common, steps=4))
    with pytest.raises(ValueError, match='multiplex_shared0'):
        dust.train(TOY_CONFIG, settings, training, validation, testing, tmp_path / 'bad', multiplex='hadamard',
                   multiplex_shared0=True, **common)


def test_apply_names_the_non_finite_parameter():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    optimizer = dust.make_optimizer(model, toy_recipe())
    estimator = dust.DUST(model, toy_recipe())
    gradients = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
    gradients['transformer.h.2.mlp.c_fc.weight'][0, 0] = float('nan')
    before = {name: p.clone() for name, p in model.named_parameters()}
    try:
        with pytest.raises(FloatingPointError, match='transformer.h.2.mlp.c_fc.weight'):
            estimator.apply(gradients, torch.tensor(10), optimizer)
    finally:
        estimator.close()
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters()), 'no step taken'


# ---- E2: noise floor -----------------------------------------------------------------------------------

def test_noise_floor_measures_rounding_and_vanishes_without_it():
    model = dust.make_model(TOY_CONFIG, CPU, seed=0)
    x, y = batch(2)
    rounded = noise_floor(model, toy_recipe(), x, y, draws=2, layers=[0, 3])
    exact = noise_floor(model, toy_recipe(), x, y, draws=2, layers=[0, 3], bf16=False)
    for group in ('writers', 'hidden', 'hub'):
        for layer in (0, 3):
            assert 0 < rounded[group][layer]['floor'] < 1
            assert exact[group][layer]['floor'] == 0.0
            assert rounded[group][layer]['reward_std'] > 0


# ---- compare_runs: a configuration that skips a phase -------------------------------------------------

def test_compare_runs_reads_a_run_that_skips_a_phase():
    import compare_runs
    phases = dict.fromkeys(compare_runs.PHASES, 0.5)
    hubs = {phase: seconds for phase, seconds in phases.items() if phase != 'embedding'}  # --multiplex-hubs
    record = dict(step=1, train_loss=1.0, val_loss=1.0, forward_equivalents=2.0, flops=3.0, step_host_ms=4.0,
                  train_seconds=5.0)
    rows = [compare_runs.summarize(dict(records=[dict(record, phase_seconds=p)], config={}, result=dict(best_val=1.0)))
            for p in (phases, hubs)]
    assert rows[0]['  embedding s (median)'] == 0.5
    assert rows[1]['  embedding s (median)'] != rows[1]['  embedding s (median)'], 'nan for the skipped phase'
    assert rows[1]['  hubs s (median)'] == 0.5
