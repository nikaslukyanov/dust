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


@pytest.mark.parametrize('wrong', ['source', 'commit', 'inventory', 'manifest', 'train', 'mode'])
def test_native_promotion_requires_the_frozen_environment(tmp_path, monkeypatch, wrong):
    from ab_experiment import validate_sigma_promotion
    from verify_data import sha256

    monkeypatch.setattr('ab_experiment.ROOT', tmp_path)
    monkeypatch.setattr('ab_experiment.frozen_sigma_source_names', lambda: ('dust.py',))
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
    elif wrong == 'inventory':
        evidence['source']['files'].clear()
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


@pytest.mark.parametrize('artifact_location', ['omitted', 'missing', 'unverified', 'changed', 'verified'])
def test_staged_prepare_verifies_frozen_gate(tmp_path, monkeypatch, artifact_location):
    import subprocess
    import sys

    import torch
    from ab_experiment import ROOT, prepare_gpu, selected_plan, write_json
    from dust import GPTConfig
    from gpu_diagnostics import source_identity
    from sigma_experiment import SOURCE_FILES
    from verify_data import sha256

    source = source_identity(extra_files=SOURCE_FILES)
    evidence = dict(
        mode='l40s', decision='pass', protocol_sha256='f' * 64, selection_sha256='a' * 64,
        summary_sha256='b' * 64, source={key: source[key] for key in ('commit', 'files')},
        training=dict(gpu_time_cap_seconds=600, validation_margin=0.01, seeds=[42, 43, 44]),
        cases=dict(stock=dict(kind='stock'), fixed=dict(kind='fixed', scales=[0.2] * GPTConfig().n_layer),
                   adaptive=dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1,
                                 minimum_valid_observations=1)),
    )
    plan = selected_plan(False, matrix='p1-sigma', sigma_evidence=evidence)
    settings = plan['settings']
    data = tmp_path / 'data'
    data.mkdir()
    names = {'train_1M.pt': settings['train_sequences'], 'val.pt': settings['validation_sequences'], 'test.pt': 1}
    for name, count in names.items():
        torch.save(torch.zeros((count, settings['model']['sequence_len'] + 1), dtype=torch.int16), data / name)
    files = {name: sha256(data / name) for name in names}
    tokenizer = sha256(ROOT / 'tokenizer/tokenizer.json')
    manifest = data / 'manifest.json'
    write_json(manifest, dict(tokenizer_sha256=tokenizer, files={name: dict(sha256=digest) for name, digest in files.items()}))
    evidence['data'] = dict(manifest_sha256=sha256(manifest), tokenizer_sha256=tokenizer, files=files)
    output = tmp_path / 'launch'
    output.mkdir()
    launch = dict(commit=source['commit'], matrix='p1-sigma', seeds=[42, 43, 44], sigma_evidence=evidence)
    if artifact_location != 'omitted':
        artifact_path = tmp_path / 'candidate-frozen-proof'
        if artifact_location == 'unverified':
            artifact_path.mkdir()
            write_json(artifact_path / 'summary.json', {'decision': 'pass'})
        launch['sigma_evidence_directory'] = str(artifact_path)
    write_json(output / 'launch.json', launch)
    if artifact_location == 'verified':
        monkeypatch.setattr('ab_experiment.read_sigma_evidence', lambda _: evidence)
        prepare_gpu(output, data)
        assert (output / 'manifest.json').exists()
        return
    if artifact_location == 'changed':
        monkeypatch.setattr('ab_experiment.read_sigma_evidence',
                            lambda _: dict(evidence, summary_sha256='c' * 64))
        with pytest.raises(ValueError, match='differs from the launch'):
            prepare_gpu(output, data)
    else:
        command = [sys.executable, 'scripts/ab_experiment.py', 'prepare', '--output', str(output), '--data-dir', str(data)]
        run = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
        assert run.returncode == 2, run.stderr
    assert not (output / 'manifest.json').exists()
