"""Priority 5 probe (marginal_allocation.py) on the CPU toy model.

Checks, each against an independent truth: the arm recipes (hand arithmetic), that every arm starts
from the same weights and momentum (repeat runs agree exactly, and the model is restored), that an
arm isolates its group (with a reference, every other group's gradient error equals the base's
exactly), and the summary arithmetic on hand-made records.

Run: python -m pytest new_implementation/test_marginal_allocation.py
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import marginal_allocation as ma  # noqa: E402
from dust import DUST, make_model, make_optimizer, recipe as make_recipe  # noqa: E402
from toy import TOY_CONFIG, toy_data, toy_recipe  # noqa: E402


def test_scaled_rounds_to_whole_chunks_with_a_floor():
    r = make_recipe('1M', 256)  # writers [38, 32, 16, 10, 6, 4, 2, 2], nrep 2
    half = ma.scaled(r, [f'writers.{l}' for l in range(8)], 0.5, 2)
    assert half.writers == [20, 16, 8, 6, 4, 2, 2, 2]  # 19 -> 10 chunks, 5 -> 3 chunks: half rounds up
    more = ma.scaled(r, ['writers.0', 'hubs.3'], 1.5, 2)
    assert more.writers[0] == 58 and more.writers[1:] == r.writers[1:]
    assert more.hubs[3] == 4 and more.hubs[:3] == r.hubs[:3] and more.hidden == r.hidden
    assert ma.scaled(r, ['embedding'], 1.5, 2).embedding == 16


def test_arms_are_legal_and_drop_no_ops():
    r = toy_recipe()  # late blocks have 2 draws: x0.5 stays at the floor
    table = ma.arms(r, TOY_CONFIG.n_layer)
    names = [name for name, *_ in table]
    assert names[0] == 'base' and 'writers.latex0.5' not in names and 'writers.latex1.5' in names
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    for _, _, _, arm in table:
        DUST(model, arm).close()  # the constructor checks chunk divisibility
    groups = ma.coarse_groups(8)
    assert sum(len(u) for u in groups.values()) == 25  # 8 x (writers, hidden, hubs) + embedding


@pytest.fixture(scope='module')
def setting():
    torch.manual_seed(0)
    training, validation, _ = toy_data(steps=4, batch=4, held_out=8)
    model = make_model(TOY_CONFIG, torch.device('cpu'), seed=0)
    r = toy_recipe()
    optimizer = make_optimizer(model, r)
    ma.advance(model, r, optimizer, training, 0, 2, 4, seed=1)  # nonzero momentum
    batch = training[8:12]
    return model, r, optimizer, batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), validation


def test_every_arm_starts_from_the_same_state(setting):
    model, r, optimizer, x, y, dev = setting
    before = ma.snapshot(model)
    momentum = [optimizer.state[p]['momentum_buffer'].clone() for p in model.parameters()]
    table = ma.arms(r, TOY_CONFIG.n_layer)[:3]
    first = ma.probe_state(model, r, optimizer, x, y, dev, [0], table, echo=lambda *_: None)
    second = ma.probe_state(model, r, optimizer, x, y, dev, [0], table, echo=lambda *_: None)
    assert [a['dev_loss'] for a in first] == [b['dev_loss'] for b in second]
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(torch.equal(m, optimizer.state[p]['momentum_buffer']) for m, p in zip(momentum, model.parameters()))


def test_an_arm_changes_only_its_own_groups_errors(setting):
    model, r, optimizer, x, y, dev = setting
    table = [arm for arm in ma.arms(r, TOY_CONFIG.n_layer) if arm[0] in ('base', 'embeddingx1.5', 'hubsx1.5')]
    records = ma.probe_state(model, r, optimizer, x, y, dev, [3], table, reference=True, echo=lambda *_: None)
    errors = {rec['arm']: rec['errors'] for rec in records}
    base, emb, hubs = errors['base'], errors['embeddingx1.5'], errors['hubsx1.5']
    assert emb['embedding'] != base['embedding']
    assert all(emb[g] == base[g] for g in base if g != 'embedding')
    # the hubs only feed the attention internals' targets
    internals = {'q', 'k', 'v', 'gate', 've'}
    assert any(hubs[g] != base[g] for g in internals if g in base)
    assert all(hubs[g] == base[g] for g in base if g not in internals)


def test_noise_differs_across_seeds(setting):
    model, r, optimizer, x, y, dev = setting
    records = ma.probe_state(model, r, optimizer, x, y, dev, [0, 1], ma.arms(r, 4)[:1], echo=lambda *_: None)
    assert records[0]['dev_loss'] != records[1]['dev_loss']


def test_summary_arithmetic():
    r = toy_recipe()
    table = [('base', None, 1.0, r), ('gx0.5', 'g', 0.5, r), ('gx1.5', 'g', 1.5, r), ('hx1.5', 'h', 1.5, r)]
    loss = {('base', 0): 5.0, ('gx0.5', 0): 5.3, ('gx1.5', 0): 4.9, ('hx1.5', 0): 5.1,
            ('base', 1): 6.0, ('gx0.5', 1): 6.1, ('gx1.5', 1): 5.9, ('hx1.5', 1): 6.0}
    seconds = {'base': 2.0, 'gx0.5': 1.0, 'gx1.5': 3.0, 'hx1.5': 2.5}
    records = [dict(arm=a, seed=s, dev_loss=v, seconds=seconds[a]) for (a, s), v in loss.items()]
    flops = {'base': 2e12, 'gx0.5': 1e12, 'gx1.5': 3e12, 'hx1.5': 2.5e12}
    out = ma.summarize(records, table, flops)
    g = out['g']['central']
    assert g['loss_drop'] == pytest.approx(0.3)  # mean of (5.3 - 4.9, 6.1 - 5.9)
    assert g['se'] == pytest.approx(math.sqrt(0.02) / math.sqrt(2))  # SD of (0.4, 0.2)
    assert g['gflops'] == pytest.approx(2000) and g['drop_per_tflop'] == pytest.approx(0.15)
    assert g['drop_per_second'] == pytest.approx(0.15)
    h = out['h']['central']  # one-sided: base is the low point
    assert h['loss_drop'] == pytest.approx(-0.05) and h['gflops'] == pytest.approx(500)
    assert out['g']['gx0.5']['dev_loss_delta'] == pytest.approx(0.2)


def test_an_arms_result_does_not_depend_on_the_arms_before_it(setting):
    model, r, optimizer, x, y, dev = setting
    table = ma.arms(r, TOY_CONFIG.n_layer)
    alone = ma.probe_state(model, r, optimizer, x, y, dev, [0], table[:1], echo=lambda *_: None)
    after = ma.probe_state(model, r, optimizer, x, y, dev, [0], table[1:3] + table[:1], echo=lambda *_: None)
    assert alone[0]['arm'] == after[-1]['arm'] == 'base'
    assert alone[0]['dev_loss'] == after[-1]['dev_loss']


def test_multi_step_trial_runs_all_updates_and_one_step_is_unchanged(setting):
    model, r, optimizer, x, y, dev = setting
    table = ma.arms(r, TOY_CONFIG.n_layer)[:2]
    one = ma.probe_state(model, r, optimizer, x, y, dev, [0], table, echo=lambda *_: None)
    again = ma.probe_state(model, r, optimizer, x, y, dev, [0], table, echo=lambda *_: None, later=())
    two = ma.probe_state(model, r, optimizer, x, y, dev, [0], table, echo=lambda *_: None, later=[(x, y)])
    assert [a['dev_loss'] for a in one] == [b['dev_loss'] for b in again]
    # independent truth: two stock updates by hand with the same streams give the same dev loss
    start, opt_start = ma.snapshot(model), __import__('copy').deepcopy(optimizer.state_dict())
    estimator = DUST(model, r, seed=0)
    try:
        for streams in (0, '0.1'):
            estimator.noise_streams = streams
            estimator.apply(*estimator.estimate(x, y)[:2], optimizer)
    finally:
        estimator.close()
    by_hand = ma.evaluate(model, dev, torch.device('cpu'))
    model.load_state_dict(start)
    optimizer.load_state_dict(opt_start)
    assert two[0]['arm'] == 'base' and two[0]['dev_loss'] == by_hand != one[0]['dev_loss']


def test_merge_pools_seeds_and_refuses_overlap(tmp_path):
    common = ['--toy', '--states', '1', '--seeds', '2', '--trial-steps', '2']
    ma.main(common + ['--output', str(tmp_path / 'a')])
    ma.main(common + ['--first-seed', '2', '--output', str(tmp_path / 'b')])
    merged = ma.merge([tmp_path / 'a', tmp_path / 'b'], tmp_path / 'm')
    records = merged['states']['1']['records']
    assert sorted({r['seed'] for r in records}) == [0, 1, 2, 3]
    assert len(records) == 4 * len(ma.arms(toy_recipe(), TOY_CONFIG.n_layer))
    with pytest.raises(ValueError, match='more than one run'):
        ma.merge([tmp_path / 'a', tmp_path / 'a'], tmp_path / 'm2')


def test_shift_arms_move_draws_at_equal_modeled_flops():
    from accounting import analytic_cost
    from model import GPTConfig
    r = make_recipe('1M', 256)  # embedding 10, hidden.0 38
    table = ma.shift_arms(r, [10, 20])
    assert [name for name, *_ in table] == ['base', 'shift10', 'shift20']
    for (_, _, _, changed), n in zip(table[1:], (10, 20)):
        assert changed.embedding == 10 + n and changed.hidden[0] == 38 - n
        assert changed.hidden[1:] == r.hidden[1:] and changed.writers == r.writers and changed.hubs == r.hubs
        # an embedding draw and a block-0 draw both rerun the whole stack: the cost must not move
        assert analytic_cost(changed, GPTConfig()).flops_total == analytic_cost(r, GPTConfig()).flops_total
    for bad in (3, 0, 38):  # not a chunk multiple, empty, would empty the donor
        with pytest.raises(ValueError):
            ma.shift_arms(r, [bad])


def test_compare_arithmetic():
    records = [dict(arm='base', seed=s, dev_loss=1.0, seconds=2.0) for s in range(3)]
    records += [dict(arm='shift10', seed=s, dev_loss=1.0 + d, seconds=2.5) for s, d in enumerate((-0.3, -0.1, 0.1))]
    c = ma.compare(records)['shift10']
    assert c['dev_loss_delta'] == pytest.approx(-0.1)
    assert c['se'] == pytest.approx(0.2 / math.sqrt(3))
    assert c['wins'] == 2 and c['seeds'] == 3 and c['seconds_delta'] == pytest.approx(0.5)


def test_shift_cli_scores_reserved_rows(tmp_path):
    out = ma.main(['--toy', '--states', '1', '--seeds', '2', '--trial-steps', '2', '--dev-rows', '4',
                   '--reserved', '--shifts', '2', '--output', str(tmp_path / 'run')])
    import json
    manifest = json.loads((tmp_path / 'run' / 'manifest.json').read_text())
    assert manifest['scored_rows'] == [4, 8] and set(manifest['arms']) == {'base', 'shift2'}
    assert out['states']['1']['summary']['shift2']['seeds'] == 2


def test_dust_draws_flag_sets_the_recipe(tmp_path):
    import json
    import subprocess
    root = Path(__file__).resolve().parent.parent
    run = lambda *a: subprocess.run([sys.executable, 'dust.py', '--toy', '--device', 'cpu', '--steps', '1', *a],
                                    cwd=root, capture_output=True, text=True, timeout=600)
    done = run('--draws', 'embedding=4', 'hidden.0=2', '--output', str(tmp_path / 'ok'))
    assert done.returncode == 0, done.stderr
    recipe = json.loads((tmp_path / 'ok' / 'config.json').read_text())['recipe']
    assert recipe['embedding'] == 4 and recipe['hidden'] == [2] + toy_recipe().hidden[1:]
    assert recipe['writers'] == toy_recipe().writers
    for bad in (['embedding=3'], ['bogus=2'], ['hidden.0=0']):
        failed = run('--draws', *bad, '--output', str(tmp_path / 'bad'))
        assert failed.returncode != 0 and '--draws' in failed.stderr
