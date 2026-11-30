"""Checks for roofline.py, all on CPU.

The strongest one runs a real DUST.estimate on a tiny model under torch's FlopCounterMode and requires
the model's matmul FLOPs to match what PyTorch actually executed, exactly: that pins the op inventory
(draw-chunk counts, row counts, which matmuls each phase runs) to dust.py. Bytes and kernel counts
cannot be measured on CPU; they are checked by hand on single ops here and by a GPU profile later.

Run: python -m pytest new_implementation/test_roofline.py
"""
from collections import Counter
from contextlib import contextmanager
import inspect
import json
from math import prod
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import roofline as rl  # noqa: E402  (imports after the sys.path shim above)
from accounting import attention_flops, block_flops, head_flops, window_sizes  # noqa: E402
from dust import DUST, Recipe, make_model, recipe  # noqa: E402
from model import GPTConfig  # noqa: E402
from new_implementation.toy import toy_recipe, toy_sequences  # noqa: E402

TINY = GPTConfig(sequence_len=64, n_layer=4, n_head=4, n_kv_head=4, n_embd=64)
FULL = GPTConfig()


def tiny_recipe():
    return Recipe(
        writers=[6, 4, 2, 2], hidden=[4, 4, 2, 2], hubs=[2, 2, 2, 4], embedding=2, head=32,
        local=dict(q=2, v=2, gate=2, k=2, ve=2), nrep=2, lr=0.1, momentum=0.9,
    )


def matmul_flops(ledgers):
    return sum(op.flops for ledger in ledgers.values() for op in ledger.ops.values() if op.kind == 'matmul')


SUFFIX_MODES = [False] + ([True] if 'suffix' in inspect.signature(DUST).parameters else [])


@pytest.mark.parametrize('suffix', SUFFIX_MODES)
def test_matmul_flops_match_a_real_estimate(suffix):
    """CPU SDPA does not report FLOPs, so attention is excluded on both sides; every mm/bmm must match."""
    model = make_model(TINY, torch.device('cpu'), seed=0)
    tokens = torch.randint(0, TINY.vocab_size, (2, TINY.sequence_len + 1), generator=torch.Generator().manual_seed(0))
    kwargs = dict(suffix=suffix) if 'suffix' in inspect.signature(DUST).parameters else {}
    estimator = DUST(model, tiny_recipe(), **kwargs)
    try:
        with FlopCounterMode(display=False) as counter:
            estimator.estimate(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous())
    finally:
        estimator.close()
    measured = counter.get_total_flops()
    assert matmul_flops(rl.update_ops(tiny_recipe(), TINY, batch=2, suffix=suffix)) == measured


def test_forward_matmuls_and_attention_match_accounting():
    """Same FLOP conventions as accounting.py: projections + MLP + head exactly (plus the tiny ve_gate),
    and the roofline's dense attention equals accounting's 'executed' count on every block."""
    tokens = 8 * FULL.sequence_len
    ops = rl._forward(FULL, tokens)
    windows = window_sizes(FULL)
    projections = sum(block_flops(tokens, w, FULL) - attention_flops(tokens, w, FULL) for w in windows)
    gates = sum(op.flops for op in ops if op.name == 'attn.ve_gate matmul')
    assert sum(op.flops for op in ops if op.kind == 'matmul') - gates == projections + head_flops(tokens, FULL)
    dense = [op.flops for op in ops if op.kind == 'attention']
    for flops, window in zip(dense, windows):
        assert flops == attention_flops(tokens, window, FULL, count='executed')
        assert flops > attention_flops(tokens, window, FULL, count='needed')


def test_single_ops_by_hand():
    rows, n = 32768, 512  # one K=256 draw chunk: nrep 2 * batch 8 * 2048 tokens
    cast, matmul = rl._linear('mlp.c_fc', rows, n, 4 * n)
    assert matmul.flops == 2 * rows * n * 4 * n
    assert matmul.nbytes == (rows * n + n * 4 * n + rows * 4 * n) * 2
    assert cast.nbytes == n * 4 * n * (4 + 2)
    # ~400 FLOP/byte: right of the A100's ~200 bf16 ridge, so the GEMM is compute-bound
    assert matmul.flops / matmul.nbytes > rl.A100_40GB.ridge('bf16') > 150
    noise = rl._ew('noise', rows * n, 2)
    assert noise.nbytes == rows * n * 2 and noise.flops / noise.nbytes < 1


def test_suffix_only_skips_blocks_before_the_start():
    tokens = 8 * FULL.sequence_len
    full = rl._forward(FULL, tokens)
    from_zero = rl._forward(FULL, tokens, start=0)
    # forward_from(0) skips only the token embedding lookup and its norm
    skipped = sum(op.nbytes for op in full) - sum(op.nbytes for op in from_zero)
    assert skipped == tokens * FULL.n_embd * 2 * 2 * 2
    flops = [sum(op.flops for op in rl._forward(FULL, tokens, start=s)) for s in range(FULL.n_layer)]
    assert flops == sorted(flops, reverse=True) and len(set(flops)) == FULL.n_layer
    cached = rl.roofline(recipe('1M', 256), FULL, suffix=True)['total']
    replay = rl.roofline(recipe('1M', 256), FULL, suffix=False)['total']
    assert cached.flops < replay.flops and cached.roofline_s < replay.roofline_s


def test_draw_counts_and_world_split():
    settings = recipe('1M', 4096)  # the paper runs it on 4 GPUs
    chunks = sum(w // settings.nrep * 2 + h // settings.nrep for w, h in zip(settings.writers, settings.hidden))
    one = rl.update_ops(settings, FULL, world=1)
    assert one['direct'].ops['noise'].kernels == chunks  # one randn per site per chunk
    four = rl.update_ops(settings, FULL, world=4)
    assert four['direct'].ops['noise'].kernels * 4 == chunks
    assert four['clean'].ops['lm_head matmul'].flops == one['clean'].ops['lm_head matmul'].flops
    with pytest.raises(ValueError):  # 1024 draws on 2 GPUs leave per-block counts dust.py rejects
        rl.update_ops(recipe('1M', 1024), FULL, world=2)


def test_host_syncs():
    """8 scalar rewards ([y != -1] indexing), the train-loss readout (2), one finite check per parameter."""
    ledgers = rl.update_ops(recipe('1M', 256), FULL)
    syncs = sum(op.syncs for ledger in ledgers.values() for op in ledger.ops.values())
    assert syncs == 8 + 2 + len(rl._parameters(FULL))


def test_parameter_count_matches_the_model():
    model = make_model(TINY, torch.device('cpu'), seed=0)
    assert sum(e for e, _ in rl._parameters(TINY)) == sum(p.numel() for p in model.parameters())
    assert len(rl._parameters(TINY)) == len(list(model.parameters()))


def test_math_attention_moves_more_bytes_for_the_same_flops():
    efficient = rl.roofline(recipe('1M', 256), FULL, attention='efficient')['total']
    math = rl.roofline(recipe('1M', 256), FULL, attention='math')['total']
    assert math.nbytes > 2 * efficient.nbytes
    assert abs(math.flops - efficient.flops) / efficient.flops < 0.01  # mask add + softmax are ~1 FLOP/elt


def test_roofline_invariants_and_report():
    report = rl.roofline(recipe('1M', 256), FULL)
    for phase in [*report['phases'].values(), report['total']]:
        assert max(phase.compute_s, phase.memory_s) <= phase.roofline_s * (1 + 1e-9)
        assert phase.roofline_s <= (phase.compute_s + phase.memory_s) * (1 + 1e-9)
        assert phase.predicted_s == max(phase.roofline_s, phase.launch_s)
        assert phase.regime in ('launch', 'bandwidth', 'compute')
    assert report['phases'].keys() == set(rl.PHASES)
    assert 0 < report['predicted_mfu'] < 1 and 0 < report['weight_byte_share'] < 1
    assert 'total' in rl.format_report(report)
    json.dumps({**report, 'phases': {k: asdict(v) for k, v in report['phases'].items()},
                'total': asdict(report['total'])})


def test_regime_classification():
    assert rl._regime(roofline_s=1.0, launch_s=2.0, bandwidth_s=0.0) == 'launch'
    assert rl._regime(roofline_s=1.0, launch_s=0.1, bandwidth_s=0.8) == 'bandwidth'
    assert rl._regime(roofline_s=1.0, launch_s=0.1, bandwidth_s=0.2) == 'compute'


def test_mfu_and_amdahl():
    assert rl.mfu(312e12, 1.0, hardware=rl.A100_40GB) == pytest.approx(1.0)
    assert rl.mfu(156e12, 2.0, hardware=rl.A100_40GB) == pytest.approx(0.25)
    assert rl.mfu(362.05e12, 1.0) == pytest.approx(1.0)  # default: the L40S every run uses
    assert rl.HARDWARE['l40s'] is rl.L40S
    assert rl.amdahl({'a': 0.5, 'b': 0.5}, {'a': 2}) == pytest.approx(1 / 0.75)
    assert rl.amdahl({'a': 0.9, 'b': 0.1}, {'a': float('inf')}) == pytest.approx(10)
    assert rl.amdahl_limit(0.9) == pytest.approx(10)
    with pytest.raises(ValueError):
        rl.amdahl({'a': 0.5}, {})


def measure_estimate(settings, *, split=False, multiplex=None, world=1, suffix=True):
    """Count native matmuls and selected tensor operations for B, C, and D."""
    model = make_model(TINY, torch.device('cpu'), seed=42)
    estimator = DUST(model, settings, world=world, suffix=suffix, multiplex=multiplex)
    estimator.measure_split = split
    tokens = toy_sequences(2, 42)
    counts = Counter()
    phase = None

    @contextmanager
    def mark_phase(name, *, timed=True):
        nonlocal phase
        phase = name
        try:
            yield
        finally:
            phase = None

    def count_calls(method, key):
        original = getattr(estimator, method)

        def counted(*args, **kwargs):
            counts[phase, method, *key(*args, **kwargs)] += 1
            return original(*args, **kwargs)

        setattr(estimator, method, counted)

    class TensorCalls(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func._schema.name
            if phase in ('direct', 'embedding', 'hubs') and name in ('aten::stack', 'aten::mean', 'aten::index_add_'):
                shape = tuple(args[0][0].shape if name == 'aten::stack' else args[0].shape)
                counts[phase, name, shape] += 1
            if phase == 'direct' and name in ('aten::zeros_like', 'aten::add_', 'aten::div', 'aten::sum'):
                counts[phase, name, tuple(args[0].shape)] += 1
            if phase == 'direct' and name == 'aten::bmm':
                counts[phase, name, tuple(args[0].shape), tuple(args[1].shape)] += 1
            return func(*args, **(kwargs or {}))

    estimator.phase = mark_phase
    count_calls('losses', lambda x, y, resume=None, streams=None: (x.shape[0], resume[0] if resume else -1))
    count_calls('noise', lambda *shape, **kwargs: (shape,))
    count_calls('reassemble', lambda site, error: ())
    count_calls('_record_split', lambda halves, paired_rows: (paired_rows,))
    try:
        with TensorCalls(), FlopCounterMode(display=False) as counter:
            estimate = estimator.estimate(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous())
        return estimate, counter.get_total_flops(), counts
    finally:
        estimator.close()


def count_phase(calls, phase, method):
    return sum(count for key, count in calls.items() if key[:2] == (phase, method))


def test_estimate_scope_retains_readout_and_preserves_default_update():
    settings = toy_recipe(scale=2)
    update = rl.update_ops(settings, TINY)
    estimate = rl.update_ops(settings, TINY, scope='estimate')
    assert tuple(update) == rl.PHASES
    assert tuple(estimate) == (*rl.PHASES[:-1], 'readout')
    assert set(estimate['readout'].ops) == {'train-loss readout'}
    assert estimate['readout'].ops['train-loss readout'] == update['apply'].ops['train-loss readout']
    assert set(update['apply'].ops) == {'train-loss readout', 'gradient normalize', 'finite check', 'sgd momentum step'}
    report = rl.roofline(settings, TINY, split=True, scope='estimate')
    assert report['settings']['scope'] == 'estimate' and report['settings']['split']
    assert 'split_statistics host readout' in report['settings']['excluded']
    assert 'Python allocator decisions' in report['settings']['excluded']
    assert 'apply' not in report['phases']
    with pytest.raises(ValueError, match='scope'):
        rl.update_ops(settings, TINY, scope='train')


def test_split_native_counts_tensors_and_logical_bytes():
    settings = toy_recipe(scale=2)
    baseline, base_flops, base_calls = measure_estimate(settings)
    split, split_flops, split_calls = measure_estimate(settings, split=True)
    ops = rl.update_ops(settings, TINY, batch=2, split=True)
    assert split_flops - base_flops == 75_497_472
    assert matmul_flops(ops) == split_flops == 9_183_039_488
    for name in baseline[0]:
        torch.testing.assert_close(baseline[0][name], split[0][name], rtol=0, atol=0)
    assert baseline[1:] == split[1:]
    assert count_phase(base_calls, 'direct', 'losses') == count_phase(split_calls, 'direct', 'losses') == 24
    assert base_calls['direct', 'reassemble'] == 12 and split_calls['direct', 'reassemble'] == 36
    assert base_calls['embedding', 'reassemble'] == 1 and split_calls['embedding', 'reassemble'] == 3
    assert count_phase(split_calls, 'direct', 'aten::stack') == 12
    assert count_phase(split_calls, 'hubs', 'aten::stack') == 4
    assert count_phase(split_calls, 'embedding', 'aten::index_add_') == 3
    direct = ops['direct'].ops
    assert sum(prod(key[2]) * count for key, count in base_calls.items()
               if key[:2] == ('direct', 'noise')) == direct['noise'].flops == 1_179_648
    assert direct['weight-gradient matmul'].kernels == 12
    extra = direct['split weight-gradient matmul']
    assert (extra.flops, extra.nbytes, extra.kernels, extra.precision) == (75_497_472, 4_325_376, 24, 'tf32')
    assert direct['split half init'].nbytes == 1_572_864
    assert direct['split half accumulation'].nbytes == 7_077_888
    assert direct['split statistics'].kernels == 120
    assert ops['embedding'].ops['split embedding-gradient init'].nbytes == 2_097_152
    assert ops['embedding'].ops['split embedding-gradient scatter-add'].nbytes == 196_608
    assert ops['hubs'].ops['split statistics'].kernels == 40
    assert not any(op.kind == 'matmul' and op.name.startswith('split ') for op in ops['hubs'].ops.values())


def test_split_odd_last_chunk_and_one_chunk_sites():
    settings = replace(tiny_recipe(), head=64)
    ops = rl.update_ops(settings, TINY, batch=2, split=True, scope='estimate')
    _, flops, calls = measure_estimate(settings, split=True)
    assert matmul_flops(ops) == flops == 6_047_010_816
    assert count_phase(calls, 'direct', 'losses') == 13
    assert calls['direct', 'reassemble'] == 24 and calls['embedding', 'reassemble'] == 1
    assert 'split half init' not in ops['embedding'].ops
    assert ops['direct'].ops['split half accumulation'].kernels == 12
    assert ops['hubs'].ops['split half accumulation'].kernels == 2


@pytest.mark.parametrize(('nrep', 'kind', 'expected_flops', 'chunks', 'rng_calls', 'noise_elements', 'sign_elements'), [
    (2, 'hadamard', 6_639_980_544, 12, 18, 294_912, 0),
    (2, 'rademacher', 6_639_980_544, 12, 18, 294_912, 48),
    (8, 'hadamard', 9_388_965_888, 4, 24, 393_216, 0),
    (8, 'rademacher', 9_388_965_888, 4, 24, 393_216, 64),
])
def test_coded_passes_match_native_counts(nrep, kind, expected_flops, chunks, rng_calls, noise_elements, sign_elements):
    settings = toy_recipe(scale=2)
    if nrep == 8:
        settings = replace(settings, writers=[8] * 4, hidden=[8] * 4, hubs=[8] * 4, embedding=8,
                           head=128, local={key: 8 for key in settings.local}, nrep=8)
    _, flops, calls = measure_estimate(settings, multiplex=kind)
    ops = rl.update_ops(settings, TINY, batch=2, multiplex=kind, scope='estimate')['direct'].ops
    assert flops == expected_flops
    assert count_phase(calls, 'direct', 'losses') == ops['lm_head matmul'].kernels == chunks
    assert {key[2] for key in calls if key[:2] == ('direct', 'losses')} == {2 * nrep}
    assert sorted({key[3] for key in calls if key[:2] == ('direct', 'losses')}) == [0, 1, 2, 3]
    assert calls['direct', 'reassemble'] == ops['weight-gradient matmul'].kernels == 12
    assert count_phase(calls, 'direct', 'aten::stack') == 5 * chunks
    assert calls['direct', 'aten::mean', (4, 2)] == ops['code center'].kernels // 2 == (24 if nrep == 2 else 32)
    fields = {key[2]: count for key, count in calls.items()
              if key[:2] == ('direct', 'noise') and len(key[2]) == 3}
    assert sum(fields.values()) == ops['noise'].kernels == rng_calls
    assert sum(prod(shape) * count for shape, count in fields.items()) == ops['noise'].flops == noise_elements
    assert calls['direct', 'noise', (4, 2)] * 8 == sign_elements
    if sign_elements:
        assert ops['Rademacher signs'].flops == sign_elements
    else:
        assert ops['Hadamard code copy'].nbytes == 128
    assert ops['coded field stack'].kernels == 3 * chunks
    assert ops['coded field stack'].nbytes == (1_179_648 if nrep == 2 else 1_572_864) * 4
    assert matmul_flops(rl.update_ops(settings, TINY, batch=2, multiplex=kind)) == expected_flops
    report = rl.roofline(settings, TINY, batch=2, multiplex=kind)
    assert report['settings']['coded_direct'] == (
        dict(passes=24, chunks=12, code_sequences=6, group_draws=48,
             independent_group_directions=12, noise_fields=18) if nrep == 2 else
        dict(passes=32, chunks=4, code_sequences=8, group_draws=64,
             independent_group_directions=16, noise_fields=24)
    )
    if nrep == 8:
        assert all(not name.startswith('split ') for ledger in rl.update_ops(settings, TINY, split=True).values()
                   for name in ledger.ops)


@pytest.mark.parametrize(('world', 'suffix', 'separate', 'split', 'coded'), [
    (1, False, 10_114_961_408, 10_190_458_880, 7_294_816_256),
    (2, True, 8_165_396_480, 8_240_893_952, 5_697_835_008),
])
def test_world_two_and_full_replay_native_matmuls(world, suffix, separate, split, coded):
    settings = toy_recipe(scale=2)
    if world == 2:
        settings = replace(settings, writers=[16, 16, 8, 8], hidden=[16, 16, 8, 8], hubs=[8] * 4,
                           embedding=8, local={key: 4 for key in settings.local})
    for expected, variant in [(separate, {}), (split, {'split': True}), (coded, {'multiplex': 'hadamard'})]:
        _, measured, calls = measure_estimate(settings, world=world, suffix=suffix, **variant)
        assert matmul_flops(rl.update_ops(settings, TINY, world, batch=2, suffix=suffix, **variant)) == measured == expected
        if not suffix:
            assert {key[3] for key in calls if key[:2] == ('direct', 'losses')} == {-1}


@pytest.mark.parametrize('kind', ['hadamard', 'rademacher'])
@pytest.mark.parametrize(('nrep', 'passes', 'world', 'suffix', 'paired_rows', 'additions', 'partial_slices'), [
    (1, (8, 4, 4, 4), 1, True, {8: 1}, 8, 0),
    (2, (8, 8, 4, 4), 2, True, {8: 2}, 8, 0),
    (4, (4, 4, 4, 4), 1, True, {}, 0, 0),
    (4, (12, 8, 4, 4), 1, False, {8: 2}, 4, 0),
    (8, (8, 24, 16, 8), 1, True, {8: 2, 16: 1, 24: 1}, 10, 6),
    (12, (12, 12, 12, 12), 1, True, {8: 4}, 8, 8),
], ids=['singleton', 'world-two', 'no-pairs', 'full-replay-odd', 'crossing', 'crossing-with-odd-tail'])
def test_coded_split_matches_native(kind, nrep, passes, world, suffix, paired_rows, additions, partial_slices):
    chunk = nrep * world
    settings = replace(toy_recipe(), writers=[k * world for k in passes], hidden=[k * world for k in passes],
                       nrep=nrep, hubs=[2 * chunk] * 4, embedding=2 * chunk, head=16 * chunk)
    settings = replace(settings, local=dict.fromkeys(settings.local, chunk))
    native_args = dict(multiplex=kind, world=world, suffix=suffix)
    model_args = dict(batch=2, scope='estimate', **native_args)
    baseline, base_flops, base_calls = measure_estimate(settings, **native_args)
    estimate, flops, calls = measure_estimate(settings, split=True, **native_args)
    ops = rl.update_ops(settings, TINY, split=True, **model_args)
    base_ops = rl.update_ops(settings, TINY, **model_args)
    assert estimate[1:] == baseline[1:]
    for name, gradient in estimate[0].items():
        torch.testing.assert_close(gradient, baseline[0][name], atol=0, rtol=0)
    for method in ('losses', 'noise'):
        assert {k: v for k, v in calls.items() if k[1] == method} == {
            k: v for k, v in base_calls.items() if k[1] == method}
    assert count_phase(calls, 'direct', 'losses') == sum(passes) // nrep
    assert {key[3] for key in calls if key[:2] == ('direct', 'losses')} == ({0, 1, 2, 3} if suffix else {-1})
    assert {k[2]: v for k, v in calls.items() if k[:2] == ('direct', '_record_split')} == paired_rows

    direct = ops['direct'].ops
    assert {k: op for k, op in direct.items() if not k.startswith('split ')} == base_ops['direct'].ops
    assert matmul_flops(ops) - matmul_flops(base_ops) == flops - base_flops
    if nrep == 1:
        # The ledger's singleton contractions execute as tensor multiplies on this CPU.
        singleton_ops = {'reward-weighted noise', 'head reward-weighted noise', 'local score-weighted noise'}
        singleton_flops = sum(op.flops for ledger in ops.values() for op in ledger.ops.values()
                              if op.name in singleton_ops)
        assert matmul_flops(ops) == flops + singleton_flops
    else:
        assert matmul_flops(ops) == flops

    tokens, width = 128, 64
    site_elements = tokens * (width + width + 4 * width)
    paired_layers = sum(paired_rows.values())
    assert calls['direct', 'reassemble'] - base_calls['direct', 'reassemble'] == 6 * paired_layers
    extra = calls - base_calls
    assert count_phase(extra, 'direct', 'aten::zeros_like') == 6 * paired_layers
    assert count_phase(extra, 'direct', 'aten::add_') == 3 * additions
    assert count_phase(extra, 'direct', 'aten::sum') == 12 * paired_layers
    assert count_phase(extra, 'direct', 'aten::stack') == 3 * paired_layers
    assert count_phase(extra, 'direct', 'aten::div') == 3 * partial_slices
    if not paired_layers:
        assert direct == base_ops['direct'].ops
        return

    assert direct['split half init'].nbytes == 2 * paired_layers * site_elements * 4
    assert direct['split half accumulation'].nbytes == additions * site_elements * 12
    assert direct['split half accumulation'].kernels == 3 * additions
    assert direct['split weight-gradient matmul'].kernels == 6 * paired_layers
    assert direct['split weight-gradient matmul'].flops == 4 * tokens * 9 * width**2 * paired_layers
    assert direct['split statistics'].kernels == 30 * paired_layers
    assert direct['split statistics'].nbytes == 4 * (16 * 9 * width**2 + 12 * 3) * paired_layers
    if partial_slices:
        assert extra['direct', 'aten::bmm', (tokens, 1, 4), (tokens, 4, width)] == 2 * partial_slices
        assert extra['direct', 'aten::bmm', (tokens, 1, 4), (tokens, 4, 4 * width)] == partial_slices
        contraction = direct['split reward-weighted noise']
        assert (contraction.flops, contraction.nbytes, contraction.kernels) == (
            8 * site_elements * partial_slices,
            (5 * site_elements + 12 * tokens) * 2 * partial_slices,
            3 * partial_slices,
        )
        cast_and_divide = direct['split contribution']
        assert cast_and_divide.nbytes == 14 * site_elements * partial_slices
        assert cast_and_divide.kernels == 6 * partial_slices
    else:
        assert 'split reward-weighted noise' not in direct and 'split contribution' not in direct


def test_rejects_invalid_world_and_coding_recipes():
    settings = toy_recipe(scale=2)
    with pytest.raises(ValueError, match='GPU count'):
        rl.update_ops(settings, TINY, world=2, split=True)
    with pytest.raises(ValueError, match='equal'):
        rl.update_ops(tiny_recipe(), TINY, multiplex='hadamard')
    with pytest.raises(ValueError, match='code sequences'):
        rl.update_ops(replace(settings, writers=[6] * 4, hidden=[6] * 4), TINY, multiplex='hadamard')
    with pytest.raises(ValueError, match='code sequences'):
        rl.update_ops(replace(settings, nrep=6, writers=[12] * 4, hidden=[12] * 4, hubs=[6] * 4,
                              embedding=6, head=96, local={key: 6 for key in settings.local}),
                      TINY, multiplex='hadamard')
    with pytest.raises(ValueError, match='multiplex'):
        rl.update_ops(settings, TINY, multiplex='other')
