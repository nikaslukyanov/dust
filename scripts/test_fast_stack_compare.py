"""fast_stack_compare.py on synthetic runs: the protocol's rules and its consistency checks.

Run: python -m pytest scripts/test_fast_stack_compare.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_stack_compare as compare  # noqa: E402

STEPS = 12
SOURCES = dict(upstream=('m2', 'd2'), base=('m1', 'd1'), relu2=('m2', 'd1'), head=('m2', 'd2'), stack=('m2', 'd2'))
TIMES = dict(upstream=9300, base=4000, relu2=3350, head=3150, stack=3050)


def write(root, seed, arm, *, step_ms, final, config=None, head_ms=280.0):
    """A run whose validation loss falls linearly from 8 to ``final`` and whose steps all take step_ms."""
    folder = root / f'seed{seed}' / arm
    folder.mkdir(parents=True)
    model, code = SOURCES[arm]
    settings = dict(dict(seed=seed, steps=STEPS, model_sha256=model, source_sha256=code), **compare.EXPECTED[arm])
    if not settings['site_resume']:
        del settings['site_resume']  # dust.py records the flag only when it is on
    settings.update(config or {})
    records = [dict(step=0, val_loss=8.0, train_seconds=0.0)]
    for step in range(1, STEPS + 1):
        record = dict(step=step, train_seconds=step * step_ms / 1000, step_host_ms=step_ms, step_gpu_ms=step_ms,
                      flops_executed=step * 1e12, peak_memory_gib=6.6,
                      phase_seconds=dict(direct=(step_ms - head_ms) / 1000, head=head_ms / 1000))
        if step % 2 == 0:
            record['val_loss'] = 8.0 + (final - 8.0) * step / STEPS
        if step % 6 == 0:
            record['probe'] = dict(mean_group_cosine=0.3, per_group=dict(head=dict(cosine=0.94)))
        records.append(record)
    best = min(r['val_loss'] for r in records if 'val_loss' in r)
    (folder / 'config.json').write_text(json.dumps(settings))
    (folder / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    (folder / 'result.json').write_text(json.dumps(dict(best_val=best, best_step=STEPS, test_at_best_val=best - 0.01)))


def campaign(root, losses=None, times=None, **overrides):
    """Five seeds. losses[arm] is a per-seed list of offsets added to that seed's base loss."""
    losses, times = losses or {}, dict(TIMES, **(times or {}))
    for index, seed in enumerate(compare.SEEDS):
        for arm in compare.ARMS:
            offset = losses.get(arm, [0.0] * 5)[index]
            write(root, seed, arm, step_ms=times[arm] + seed, final=6.02 + 0.01 * index + offset,
                  head_ms=280.0 if arm in ('upstream', 'base', 'relu2') else 74.0, **overrides.get(arm, {}))
    return compare.compare(root)


def test_passes_when_every_change_saves_time_at_the_same_loss(tmp_path):
    noise = [0.001, -0.002, 0.0015, -0.0005, 0.002]  # the size of run-to-run drift
    report = campaign(tmp_path, losses=dict(head=noise, stack=noise[::-1], upstream=[0.06] * 5))
    decisions = list(report['decisions'].values())
    assert decisions[0].startswith('pass') and decisions[1].startswith('pass') and decisions[2].startswith('yes')
    combined = report['paired']['stack - base']['step_time_relative']
    assert combined['lower'] == 5 and combined['mean'] == pytest.approx(-950 / 4044, rel=1e-2)
    assert report['runs']['seed42/head']['phases']['head'] == pytest.approx(0.074)
    assert report['paired']['head - relu2']['probe_head_cosine']['mean'] == 0
    assert 'decisions' in compare.text(report) and 'head' in compare.text(report)


def test_a_loss_change_fails_the_head_phase_whatever_its_speed(tmp_path):
    report = campaign(tmp_path, losses=dict(head=[0.02, 0.025, 0.018, 0.022, 0.021]))
    assert report['decisions']['1. head phase (head vs relu2)'].startswith('fail: loss changed')


def test_one_seed_far_off_is_inconclusive_not_a_pass(tmp_path):
    report = campaign(tmp_path, losses=dict(stack=[0.0, 0.0, 0.015, 0.0, 0.0]))  # mean 0.003, one seed over 0.01
    assert report['decisions']['2. combined (stack vs base)'].startswith('inconclusive: loss inconclusive')


def test_a_saving_that_is_not_on_every_seed_does_not_pass(tmp_path):
    for index, seed in enumerate(compare.SEEDS):
        for arm in compare.ARMS:
            slow = 400 if (arm, seed) == ('head', 44) else 0  # head slower than relu2 on one seed
            write(tmp_path, seed, arm, step_ms=TIMES[arm] + slow, final=6.02 + 0.01 * index)
    report = compare.compare(tmp_path)
    assert report['paired']['head - relu2']['step_time_relative']['lower'] == 4
    assert report['decisions']['1. head phase (head vs relu2)'].startswith('inconclusive: loss unchanged, not faster')


def test_savings_that_do_not_add_up_are_reported(tmp_path):
    report = campaign(tmp_path, times=dict(stack=3400))
    assert report['decisions']['3. savings add up'].startswith('no: combined saving 14.')


def test_seconds_to_target_uses_the_base_loss_plus_the_margin(tmp_path):
    report = campaign(tmp_path)
    # Linear curves from 8 to 6.02: the target 6.04 is first met at the last evaluation.
    assert report['runs']['seed42/stack']['seconds_to_target'] == pytest.approx(STEPS * (3050 + 42) / 1000)
    assert campaign(tmp_path / 'worse', losses=dict(stack=[0.03] * 5))['runs']['seed42/stack']['seconds_to_target'] is None


@pytest.mark.parametrize('arm, config, message', [
    ('base', dict(reward_baseline='mean'), 'reward_baseline'),
    ('head', dict(site_resume=True), 'site_resume'),
    ('upstream', dict(fast=True), 'fast'),
    ('relu2', dict(model_sha256='m1'), 'base and relu2 must differ in model.py'),
    ('head', dict(source_sha256='d1'), 'relu2 and head must share model.py and differ in dust.py'),
    ('stack', dict(source_sha256='d3'), 'head and stack must run the same source'),
])
def test_rejects_an_arm_that_ran_the_wrong_configuration_or_source(tmp_path, arm, config, message):
    with pytest.raises(ValueError, match=message):
        campaign(tmp_path, **{arm: dict(config=config)})


def test_gpu_samples_are_cut_per_arm(tmp_path):
    campaign(tmp_path)
    folder = tmp_path / 'seed42'
    (folder / 'arm-times.csv').write_text('arm,start,end\nbase,2026/12/14 08:00:00,2026/12/14 08:00:03\n'
                                          'stack,2026/12/14 08:00:03,2026/12/14 08:00:05\n')
    (folder / 'gpu-samples.csv').write_text(
        'timestamp, utilization.gpu [%], utilization.memory [%], memory.used [MiB], power.draw [W], temperature.gpu\n'
        + ''.join(f'2026/12/14 08:00:0{second}.123, {use}, 40, 7000, {watts}, 60\n'
                  for second, use, watts in ((0, 98, 280.0), (1, 100, 290.0), (2, 99, 285.0), (3, 90, 250.0), (4, 92, 254.0))))
    runs = compare.compare(tmp_path)['runs']
    assert runs['seed42/base']['gpu_utilisation'] == pytest.approx(99.0) and runs['seed42/base']['gpu_samples'] == 3
    assert runs['seed42/stack']['gpu_power_w'] == pytest.approx(252.0)
    assert runs['seed42/stack']['train_energy_wh'] == pytest.approx(252.0 * STEPS * 3.092 / 3600)
    assert 'gpu_utilisation' not in runs['seed43/base'], 'no samples for that seed'
