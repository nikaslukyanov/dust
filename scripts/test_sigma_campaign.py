import pytest

from ab_experiment import selected_plan


TOY_EVIDENCE = dict(
    protocol_sha256='f' * 64, selection_sha256='a' * 64, summary_sha256='b' * 64, decision='inconclusive',
    training=dict(gpu_time_cap_seconds=600.0, validation_margin=0.01, seeds=[42, 43, 44]),
    cases=dict(stock={'kind': 'stock'}, fixed={'kind': 'fixed', 'scales': [0.2] * 4},
               adaptive=dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1,
                             minimum_valid_observations=1)),
)


def test_sigma_campaign_preserves_stock_recipe_and_disables_test():
    plan = selected_plan(True, matrix='p1-sigma', sigma_evidence=TOY_EVIDENCE)
    assert plan['seeds'] == [42, 43, 44]
    assert not plan['test_enabled']
    assert plan['settings']['test_sequences'] == 0
    assert [case['name'] for case in plan['cases']] == ['stock', 'fixed', 'adaptive']
    assert [case['sigma'] for case in plan['cases']] == list(TOY_EVIDENCE['cases'].values())
    assert all(case['allocation'] is None and case['initial_recipe'] == plan['cases'][0]['requested_recipe']
               for case in plan['cases'])
    with pytest.raises(ValueError, match='seeds'):
        selected_plan(True, seeds=[42], matrix='p1-sigma', sigma_evidence=TOY_EVIDENCE)


@pytest.mark.parametrize('wrong', ['source', 'commit', 'manifest', 'train', 'mode'])
def test_native_promotion_requires_the_frozen_environment(tmp_path, monkeypatch, wrong):
    from ab_experiment import validate_sigma_promotion
    from verify_data import sha256

    monkeypatch.setattr('ab_experiment.ROOT', tmp_path)
    path = tmp_path / 'dust.py'
    path.write_text('frozen source')
    commit = 'b' * 40
    data = dict(manifest_sha256='manifest', tokenizer_sha256='tokenizer', files={'train_1M.pt': 'train'})
    evidence = dict(decision='pass', mode='l40s', data=dict(data, files=dict(data['files'])),
                    source=dict(commit=commit, files={'dust.py': sha256(path)}))
    validate_sigma_promotion(evidence, data, commit)
    if wrong == 'source':
        path.write_text('new source')
    elif wrong == 'commit':
        commit = 'a' * 40
    elif wrong == 'manifest':
        data['manifest_sha256'] = 'new manifest'
    elif wrong == 'train':
        data['files']['train_1M.pt'] = 'new training tokens'
    else:
        evidence['mode'] = 'cpu-toy'
    with pytest.raises(ValueError, match='frozen'):
        validate_sigma_promotion(evidence, data, commit)


def test_retry_cost_reuses_archived_metrics_before_first_checkpoint(tmp_path):
    from ab_experiment import capture_retry_work, read_json

    run = tmp_path / 'stock'
    run.mkdir()
    first = tmp_path / '.interrupted-stock-first'
    (first / 'case').mkdir(parents=True)
    (first / 'case' / 'metrics.jsonl').write_text(
        '{"step": 0, "val_loss": 9}\n{"step": 1, "step_host_ms": 25.5, "step_gpu_ms": 20}\n{"step":2'
    )
    second = tmp_path / '.interrupted-stock-second'
    (second / 'case').mkdir(parents=True)
    capture_retry_work(run, '', 0, archive=first)
    capture_retry_work(run, '', 0, archive=first)
    capture_retry_work(run, '', 0, archive=second)
    known, unknown = read_json(run / 'retry-work.json')
    assert (known['steps'], known['host_ms'], known['cuda_ms'], known['partial_last_record']) == ([1], 25.5, 20, True)
    assert known['unrecorded_work'] == 'unknown'
    assert (unknown['steps'], unknown['host_ms'], unknown['cuda_ms']) == ([], None, None)
