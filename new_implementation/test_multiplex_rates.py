"""Contract checks for explicit multiplexing code rates and frozen rate diagnostics."""
from dataclasses import replace
import json
import subprocess
import sys

import pytest
import torch

from test_multiplexing import CPU, ROOT, dust, experiment, normal
from multiplexing import codebook, cross_talk, decode, triple_products
from toy import TOY_CONFIG, toy_sequences


@pytest.fixture
def toy():
    config = replace(TOY_CONFIG, sequence_len=8)
    model = dust.make_model(config, CPU, 42).eval()
    rows = toy_sequences(3, 11, sequence_len=config.sequence_len)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    y[0, 2] = y[2, 3] = -1
    return model, x, y


@pytest.mark.parametrize('order,columns,alias', [(4, (1, 2, 3), 1), (8, (1, 2, 4), 0)])
def test_explicit_hadamard_recovers_linear_and_predicts_cross_curvature(order, columns, alias):
    code = codebook(3, columns=columns, order=order)
    assert code.shape == (order, 3)
    assert torch.equal(code.sum(0), torch.zeros(3))
    assert torch.equal(cross_talk(code), torch.eye(3))
    coefficients = torch.tensor([-2., 5., 7.])
    linear = 11 + code @ coefficients
    torch.testing.assert_close(decode(linear, code), coefficients)
    quadratic = 3 * code[:, 0] * code[:, 1] - 4 * code[:, 1].square()
    torch.testing.assert_close(decode(linear + quadratic, code), coefficients + torch.tensor([0, 0, 3 * alias]))
    assert triple_products(code)[2, 0, 1] == alias


def test_default_and_explicit_code_lengths():
    implicit = codebook(3, columns=(1, 2, 3))
    torch.testing.assert_close(implicit, codebook(3, columns=(1, 2, 3), order=8))
    torch.testing.assert_close(codebook(3, order=4), implicit[:4])
    assert codebook(3, 'rademacher', normal(42), order=4).shape == (4, 3)
    assert torch.equal(codebook(2), codebook(2, order=4, columns=(1, 2)))
    with pytest.raises(ValueError):
        codebook(3.0, order=4)
    with pytest.raises(ValueError):
        codebook(3, 'rademacher', lambda *_: torch.ones(4, 2), order=4)


@pytest.mark.parametrize('options', [
    {'order': 0}, {'order': 2}, {'order': 6}, {'order': 4.0},
    {'columns': (1, 2)}, {'columns': (1, 2, 2)}, {'columns': (1, 2, 0)},
    {'columns': (1, 2, 8)}, {'columns': (1, 2, 3.0)}, {'kind': 'rademacher', 'columns': (1, 2, 3)},
])
def test_codebook_rejects_invalid_shape(options):
    with pytest.raises(ValueError):
        codebook(3, noise=normal(42), **options)


def test_coded_boundary_rejects_malformed_sites_and_counts(toy):
    model, x, y = toy
    estimator = dust.DUST(model, experiment.experiment_recipe(2))
    first = 'transformer.h.1.attn.c_proj'
    groups = [([first], .2), (['o@1'], .2), (['transformer.h.2.mlp.c_fc'], .2)]
    try:
        estimator.capture(x, y)
        for invalid, passes, start, options in (
            ([], 8, 1, {}), ([([], .2)] + groups[1:], 8, 1, {}),
            ([(first, .2)] + groups[1:], 8, 1, {}),
            ([(groups[0][0], float('nan'))] + groups[1:], 8, 1, {}),
            ([(groups[0][0], 0)] + groups[1:], 8, 1, {}),
            ([(groups[0][0], -1)] + groups[1:], 8, 1, {}),
            ([(groups[0][0], 'bad')] + groups[1:], 8, 1, {}),
            ([([first, first], .2)] + groups[1:], 8, 1, {}),
            (groups + [([first], .2)], 8, 1, {}),
            ([(['o@01'], .2)] + groups[1:], 8, 1, {}),
            ([(['transformer.h.1.missing'], .2)] + groups[1:], 8, 1, {}),
            (groups, 0, 1, {}), (groups, -8, 1, {}), (groups, 2, 1, {'order': 4}),
            (groups, 8, 0, {}), (groups, 8, 4, {}), (groups, 8, 1, {'columns': (1, 2)}),
        ):
            before = estimator.generator.get_state()
            with pytest.raises(ValueError):
                estimator.multiplexed_errors(invalid, passes, start, **options)
            assert torch.equal(before, estimator.generator.get_state())
        estimator.settings = experiment.experiment_recipe(6)
        with pytest.raises(ValueError):
            estimator.multiplexed_errors(groups, 24, 1, order=4)
    finally:
        estimator.close()


@pytest.mark.parametrize('kind,order', [('hadamard', 4), ('hadamard', 8), ('rademacher', 4), ('rademacher', 8)])
def test_explicit_codes_agree_across_chunks_and_replays(toy, kind, order):
    model, x, y = toy
    sites = ['transformer.h.1.attn.c_proj', 'o@1', 'transformer.h.2.mlp.c_fc']
    results = []
    for nrep, suffix in ((2, True), (8, True), (8, False)):
        estimator = dust.DUST(model, experiment.experiment_recipe(nrep), suffix=suffix)
        try:
            estimator.capture(x, y)
            if nrep == 2:
                for site in sites[1:]:
                    # A real, isolated hub or next-block perturbation must change the scored loss.
                    width = model.config.n_embd if site == 'o@1' else model.config.n_embd * 4
                    noise = torch.randn(3, 8, width, generator=torch.Generator().manual_seed(7))
                    estimator.jitter = {site: 0.2 * noise}
                    perturbed = estimator.losses(x, y, (1, estimator.streams[1], estimator.streams[0]))
                    assert (estimator.clean_loss - perturbed).abs().max() > 1e-5
                estimator.jitter = {}
            values = estimator.multiplexed_errors([([site], 0.2) for site in sites], 24, 1, kind,
                                                  order=order, split=True)
            assert all(value.abs().max() > 0 for value in values.values())
            assert not estimator.jitter
            results.append((values, estimator.split, estimator.generator.get_state()))
        finally:
            estimator.close()
    for values, split, generator in results[1:]:
        assert torch.equal(generator, results[0][2])
        for site in sites:
            torch.testing.assert_close(values[site], results[0][0][site], atol=3e-6, rtol=1e-4)
            key = site if site == 'o@1' else site + '.weight'
            assert split[key][1] == (24 if order == 4 else 16)
            torch.testing.assert_close(split[key][0], results[0][1][key][0], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('order,nrep,coefficients', [(4, 2, (2, 3, 100)), (8, 8, (2, 3, 100))])
def test_explicit_split_excludes_only_final_sequence(toy, order, nrep, coefficients):
    model, x, y = toy
    estimator = dust.DUST(model, experiment.experiment_recipe(nrep), suffix=False)
    sites = ['o@0', 'o@1', 'transformer.h.1.mlp.c_fc']
    chunk_coefficients = iter(torch.tensor(coefficients).repeat_interleave(order).split(nrep))

    def noise(*shape):
        field = torch.zeros(shape)
        field[..., 0] = 1
        return field

    def losses(xs, ys, resume):
        scaled = sum(f * estimator.jitter[site][..., 0] for f, site in enumerate(sites, 1))
        return (scaled.view(nrep, len(x), x.shape[1]) * next(chunk_coefficients)[:, None, None]).view_as(ys)

    try:
        estimator.capture(x, y)
        estimator.clean_loss.zero_()
        estimator.noise, estimator.losses = noise, losses
        errors = estimator.multiplexed_errors([([site], .5) for site in sites], order * 3, 0,
                                              order=order, split=True)
        expected = torch.zeros_like(errors['o@1'])
        expected[..., 0] = 70
        torch.testing.assert_close(errors['o@1'], expected)
        values, paired = estimator.split['o@1']
        a, b = 4 * order, 6 * order
        assert paired == 2 * order
        torch.testing.assert_close(values, x.numel() * torch.tensor([(a - b)**2, a * b, a**2, b**2]).float())
    finally:
        estimator.close()


def test_hub_reference_is_the_chunked_mean_loss_input_derivative(toy, monkeypatch):
    from multiplex_rate_experiment import strict_rate_reference

    model, x, y = toy
    module = model.transformer.h[1].attn.c_proj
    seen = []
    with torch.enable_grad():
        handle = module.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
        model.requires_grad_(True)
        try:
            loss = model(x, y, loss_reduction='mean')
            oracle, = torch.autograd.grad(loss, seen[0])
        finally:
            handle.remove()
            model.requires_grad_(False)

    targets = ['transformer.h.1.attn.c_proj', 'o@1']
    full, _ = strict_rate_reference(model, x, y, targets, len(x))
    chunked, meta = strict_rate_reference(model, x, y, targets, 2)
    assert set(full) == {'transformer.h.1.attn.c_proj.weight', 'o@1'}
    assert meta['valid_targets'] == 22
    assert oracle.norm() > 0
    torch.testing.assert_close(chunked['o@1'], oracle)
    for name in full:
        torch.testing.assert_close(chunked[name], full[name])
    assert not module._forward_pre_hooks
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())

    def fail(*args):
        raise RuntimeError('interrupted backward')

    seen.clear()
    handle = module.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    try:
        monkeypatch.setattr(model.lm_head, 'forward', fail)
        with pytest.raises(RuntimeError, match='interrupted backward'):
            strict_rate_reference(model, x, y, targets, 2)
        assert len(seen) == 1 and not seen[0]._backward_hooks
        assert set(module._forward_pre_hooks) == {handle.id}
    finally:
        handle.remove()


@pytest.mark.parametrize('scheme,draws,directions,starts', [
    ('separate', 24, 24, {1: 48, 2: 24}),
    ('separate/3', 8, 8, {1: 16, 2: 8}),
    ('joint', 24, 24, {1: 24}),
    ('hadamard-4', 24, 6, {1: 24}),
    ('hadamard-8', 24, 3, {1: 24}),
    ('rademacher-4', 24, 6, {1: 24}),
    ('rademacher-8', 24, 3, {1: 24}),
])
def test_adjacent_work_ledger_matches_real_calls_and_fields(toy, monkeypatch, scheme, draws, directions, starts):
    from collections import Counter
    from multiplex_rate_experiment import estimate_rates, rate_groups, rate_work_counts

    model, x, y = toy
    estimator = dust.DUST(model, experiment.experiment_recipe(2))
    groups = rate_groups('adjacent-writers', 1, model.config.n_layer)
    starts_seen = Counter()
    calls, noise = estimator.losses, estimator.noise
    field_rows, signs = [], []

    def counted_losses(xs, ys, resume):
        starts_seen[resume[0]] += len(xs) // len(x)
        return calls(xs, ys, resume)

    def counted_noise(*shape):
        if len(shape) == 3:
            field_rows.append(shape[0] // len(x))
        else:
            signs.append(shape)
        return noise(*shape)

    try:
        estimator.capture(x, y)
        monkeypatch.setattr(estimator, 'losses', counted_losses)
        monkeypatch.setattr(estimator, 'noise', counted_noise)
        estimates = estimate_rates(estimator, groups, scheme, 24, .2, 22)
    finally:
        estimator.close()

    work = rate_work_counts(model.config, len(x), groups, 2, 24, scheme)
    assert set(estimates) == {
        'transformer.h.1.attn.c_proj.weight', 'transformer.h.1.mlp.c_proj.weight',
        'transformer.h.1.mlp.c_fc.weight',
        'transformer.h.2.attn.c_proj.weight', 'transformer.h.2.mlp.c_proj.weight',
    }
    assert starts_seen == starts
    assert len(signs) == (directions if scheme.startswith('rademacher') else 0)
    assert sum(field_rows) == directions * 5
    assert work['logical_suffix_rows'] == sum(starts.values())
    assert work['batched_suffix_calls'] == sum(starts.values()) // 2
    assert work['suffix_sequence_rows'] == sum(starts.values()) * 3
    # A draw evaluates three or two blocks plus a 12,582,912-FLOP head.
    assert work['suffix_flops'] == {
        'needed': 19_734_528 * starts[1] + 17_352_192 * starts.get(2, 0),
        'dense_executed': 19_808_256 * starts[1] + 17_399_808 * starts.get(2, 0),
    }
    assert [group['applied_draw_rows'] for group in work['per_group'].values()] == [draws] * 3
    assert [group['independent_gaussian_site_fields'] for group in work['per_group'].values()] == [
        2 * directions, directions, 2 * directions,
    ]


def test_rate_cli_dry_run_covers_all_groupings_and_leaves_no_output(tmp_path):
    script = ROOT / 'scripts/multiplex_rate_diagnostics.py'
    output = tmp_path / 'new'
    completed = subprocess.run([sys.executable, str(script), '--toy', '--output', str(output), '--dry-run'],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert len(plan['cells']) == 21
    assert plan['estimate_counts'] == {'retained': 168, 'warmup': 63}
    assert len(plan['method_order']) == 11
    assert len({row['seed'] for row in plan['method_order'] if not row['warmup']}) == 8
    assert not output.exists()

    invalid = subprocess.run([sys.executable, str(script), '--toy', '--output', str(output), '--layers', '3'],
                             capture_output=True, text=True)
    assert invalid.returncode == 2
    assert 'adjacent-writers' in invalid.stderr
    assert not output.exists()
