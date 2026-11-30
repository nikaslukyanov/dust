import json
from hashlib import sha256

import pytest

import verify_final_training as verify


CASES = [{'name': 'control', 'control': None},
         {'name': 'treatment', 'control': 'control', 'match': 'matched'}]


def test_paired_reductions_are_means_of_seed_reductions():
    seconds = [(1, 2), (9, 9), (10, 20)]
    seeds = [dict(seed=seed, cases={
        name: {'metrics': dict(training_seconds=value, best_step=seed)}
        for name, value in zip(('treatment', 'control'), times, strict=True)
    }) for seed, times in enumerate(seconds)]
    comparison, = verify.compare_cases(seeds, CASES)
    assert comparison['match'] == 'matched'
    assert [seed['reduction_percent']['training_seconds'] for seed in comparison['seeds']] == [50, 0, 50]
    assert comparison['reduction_percent']['training_seconds']['mean'] == pytest.approx(100 / 3)


def training_fixture():
    settings = dict(steps=5, warmup_steps=3, evaluation_interval=2, batch_size=8, world=1,
                    model=dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8,
                               n_kv_head=8, n_embd=512, window_pattern='SSSL'))
    records = []
    seconds = 0
    for step, ms in enumerate([0, 1000, 1000, 1000, 10, 30]):
        seconds += ms / 1000
        row = dict(step=step, train_seconds=seconds, gpu_hours=seconds / 3600,
                   draws=0, flops=3350628139008 * step, flops_executed=4329327034368 * step,
                   forward_equivalents=3.0 * step)
        if step:
            row.update(population=0, train_loss=4, step_host_ms=ms, step_gpu_ms=ms,
                       elapsed_seconds=seconds, peak_memory_gib=1)
        if step != 3:
            row['val_loss'] = {0: 5, 1: 4, 2: 2, 4: 3, 5: 2}[step]
        records.append(row)
    totals = {key: records[-1][key] for key in
              ('draws', 'flops', 'flops_executed', 'forward_equivalents', 'train_seconds')}
    result = dict(best_val=2, best_step=2, test_at_best_val=2.2,
                  history=[dict(step=0, val_loss=5), *records[1:]],
                  timing=dict(totals=dict(totals, allocation_seconds=0, eval_seconds=1,
                                         checkpoint_seconds=0, probe_seconds=0),
                              warmup_discarded=3, steps_kept=2, wall_seconds=seconds,
                              elapsed_seconds=seconds + 1, gpu_hours=seconds / 3600, peak_memory_gib=1,
                              host_p10_ms=12, host_median_ms=20, host_p90_ms=28,
                              gpu_p10_ms=12, gpu_median_ms=20, gpu_p90_ms=28))
    return records, result, dict(method='backprop', allocation=None), settings


def test_training_recomputes_warmup_quantiles_and_first_minimum():
    report = verify.summarize_run(*training_fixture(), peak_memory=True)
    metrics = report['metrics']
    assert [metrics[key] for key in ('host_p10_ms', 'host_median_ms', 'host_p90_ms')] == [12, 20, 28]
    assert metrics['training_seconds'] == pytest.approx(3.04)
    assert metrics['analytic_executed_flops'] == 21646635171840
    assert (metrics['best_step'], metrics['best_val'], metrics['test_at_best_val']) == (2, 2, 2.2)


def test_later_validation_tie_is_rejected():
    records, result, case, settings = training_fixture()
    result['best_step'] = 5
    with pytest.raises(ValueError, match='first minimum'):
        verify.summarize_run(records, result, case, settings)


@pytest.mark.parametrize(('mutation', 'message'), [
    ('missing_step', 'training updates'), ('nan', 'invalid'), ('forged_work', 'flops'),
    ('forged_timing', 'host_median_ms'),
])
def test_rejects_incomplete_or_forged_scalar_evidence(mutation, message):
    records, result, case, settings = training_fixture()
    if mutation == 'missing_step':
        records.pop()
    elif mutation == 'nan':
        records[2]['train_loss'] = float('nan')
    elif mutation == 'forged_work':
        records[2]['flops'] += 123456
    else:
        result['timing']['host_median_ms'] += 5
    with pytest.raises(ValueError, match=message):
        verify.summarize_run(records, result, case, settings)


def test_missing_seed_does_not_change_the_expected_roster():
    campaign = verify.CAMPAIGNS['d-training']
    runs = verify.expected_runs(campaign)
    assert [run['seed'] for run in runs] == [95, 96, 97]
    with pytest.raises(ValueError, match='seed/case roster'):
        verify.check_roster(campaign, runs[:-1])


def test_a_modified_original_fails_even_with_a_locally_updated_seal(tmp_path):
    files = {'seed-42/case/metrics.jsonl': b'{"step":0}\n'}
    folder = tmp_path / 'seed-42/case'
    folder.mkdir(parents=True)
    (folder / 'metrics.jsonl').write_bytes(files['seed-42/case/metrics.jsonl'])
    seal = folder / 'complete.json'
    seal.write_text(json.dumps({'metrics.jsonl': sha256((folder / 'metrics.jsonl').read_bytes()).hexdigest()}))
    expected = {*files, 'seed-42/case/complete.json'}
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text(''.join(f'{sha256((tmp_path / path).read_bytes()).hexdigest()}  {path}\n'
                            for path in sorted(expected)))
    original = sha256(sums.read_bytes()).hexdigest()
    verify.check_inventory(tmp_path, expected, original)
    (folder / 'metrics.jsonl').write_text('{"step":1}\n')
    seal.write_text(json.dumps({'metrics.jsonl': sha256((folder / 'metrics.jsonl').read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match='checksum differs'):
        verify.check_inventory(tmp_path, expected, original)
    (folder / 'unexpected.log').touch()
    with pytest.raises(ValueError, match='file roster'):
        verify.check_inventory(tmp_path, expected, original)


def test_inventory_requires_a_regular_campaign_directory(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'SHA256SUMS').write_bytes(b'')
    alias = tmp_path / 'alias'
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='regular campaign directory'):
        verify.check_inventory(alias, set(), sha256(b'').hexdigest())
