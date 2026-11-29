import json
import shutil

import pytest
import torch

from ab_experiment import run_case
from campaign_matrix import campaign_plan
import dust
from toy import toy_sequences


def checkpoint(folder):
    return torch.load(folder / 'state.pt', weights_only=True, map_location='cpu')


def files(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def untimed(folder):
    return [
        {key: value for key, value in row.items()
         if key not in ('elapsed_seconds', 'train_seconds', 'gpu_hours', 'step_host_ms', 'phase_seconds')}
        for row in map(json.loads, (folder / 'metrics.jsonl').read_text().splitlines())
    ]


@pytest.fixture(scope='module')
def pilot_case():
    plan = campaign_plan('b-pilot', toy=True)
    case = next(case for case in plan['cases'] if case['name'] == 'variance-gradient-i1')
    order = torch.randperm(320, generator=torch.Generator().manual_seed(82))
    rows = toy_sequences(320, 0)[order], toy_sequences(32, 1), None
    metadata = dict(case=case, seed=81, settings=plan['settings'], test_enabled=False)
    return metadata, rows


def run(folder, pilot_case):
    metadata, rows = pilot_case
    run_case(folder, metadata, rows, torch.device('cpu'))


@pytest.fixture(scope='module')
def interrupted(tmp_path_factory, pilot_case):
    output = tmp_path_factory.mktemp('first-pilot-checkpoint')
    save = dust.save_state

    def stop_after_save(*args, **kwargs):
        save(*args, **kwargs)
        raise InterruptedError

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(dust, 'save_state', stop_after_save)
        with pytest.raises(InterruptedError):
            run(output, pilot_case)
    state = checkpoint(output)
    assert state['step'] == 1
    assert state['settings'] != pilot_case[0]['case']['initial_recipe']
    return output


def test_validation_only_trains_without_evaluating_test_rows(tmp_path, pilot_case):
    metadata, rows = pilot_case
    messages = []
    output = tmp_path / 'run'
    result = dust.train(
        dust.GPTConfig(**metadata['settings']['model']), dust.Recipe(**metadata['case']['initial_recipe']),
        *rows, output, steps=2, eval_interval=2, seed=81, checkpoint_interval=1,
        metadata=metadata, echo=messages.append,
    )
    assert 'test_at_best_val' not in result
    assert 'test:' not in messages[-1]
    assert checkpoint(output)['extra']['fingerprint']['test_enabled'] is False
    before = files(output)
    for testing, config in ((rows[1], metadata), (None, dict(metadata, seed=82))):
        with pytest.raises(ValueError, match='checkpoint'):
            dust.train(
                dust.GPTConfig(**metadata['settings']['model']), dust.Recipe(**metadata['case']['initial_recipe']),
                *rows[:2], testing, output, steps=2, eval_interval=2, seed=81, checkpoint_interval=1,
                metadata=config, resume=True,
            )
        assert files(output) == before


@pytest.fixture(scope='module')
def uninterrupted(tmp_path_factory, pilot_case):
    output = tmp_path_factory.mktemp('full-pilot-case')
    run(output, pilot_case)
    return output


@pytest.mark.parametrize('tail', [b'{"step":', b'{"step":\xff'], ids=['ascii', 'utf8'])
def test_resume_restores_the_next_recipe_and_ignores_torn_tail(tmp_path, pilot_case, interrupted,
                                                              uninterrupted, tail):
    output = shutil.copytree(interrupted, tmp_path / 'resumed')
    with (output / 'metrics.jsonl').open('ab') as stream:
        stream.write(tail)
    torch.save({}, output / 'best.pt')
    run(output, pilot_case)

    expected, resumed = checkpoint(uninterrupted), checkpoint(output)
    for key in ('model', 'optimizer', 'generator', 'torch_rng', 'allocator_state', 'settings'):
        torch.testing.assert_close(resumed[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(
        torch.load(output / 'best.pt', weights_only=True), torch.load(uninterrupted / 'best.pt', weights_only=True),
        rtol=0, atol=0,
    )
    assert untimed(output) == untimed(uninterrupted)
    assert (output / 'complete.json').is_file()
    before = files(output)
    run(output, pilot_case)
    assert files(output) == before


@pytest.mark.parametrize(('key_path', 'value', 'message'), [
    (('settings', 'embedding'), 6, 'next step'),
    (('allocator_state', 'counts'), {}, 'units'),
    (('allocator_state', 'counts', 'embedding'), 2, 'minimum'),
    (('allocator_state', 'counts', 'embedding'), 101, 'quantum'),
    (('allocator_state', 'counts', 'embedding'), 100, 'budget'),
    (('allocator_state', 'variance', 'embedding'), float('nan'), 'measurements'),
    (('allocator_state', 'signal'), {}, 'pair'),
    (('extra', 'accounting_version'), 'unknown', 'accounting'),
    (('world',), 2, 'rank'),
    (('rank',), 1, 'rank'),
    (('step',), 0, 'step'),
    (('extra', 'history'), [], 'history'),
    (('extra', 'best'), -1, 'best'),
    (('extra', 'best_state'), {}, 'best'),
    (('extra', 'log', 'totals', 'draws'), 1, 'draws'),
    (('extra', 'log', 'last_allocation'), None, 'last allocation'),
    (('extra', 'fingerprint', 'data_sha256'), 'wrong', 'configuration or data'),
    (('extra', 'fingerprint', 'metadata_sha256'), 'wrong', 'configuration or data'),
    (('model',), {}, 'model'),
    (('optimizer', 'param_groups'), [], 'optimizer'),
    (('optimizer', 'state', 0, 'momentum_buffer'), torch.zeros(1), 'optimizer'),
])
def test_invalid_checkpoint_leaves_every_artifact_untouched(tmp_path, pilot_case, interrupted,
                                                            key_path, value, message):
    output = shutil.copytree(interrupted, tmp_path / 'corrupt')
    state = checkpoint(output)
    field = state
    for key in key_path[:-1]:
        field = field[key]
    field[key_path[-1]] = value
    torch.save(state, output / 'state.pt')
    with (output / 'metrics.jsonl').open('ab') as stream:
        stream.write(b'{"step":\xff')
    before = files(output)
    with pytest.raises((ValueError, RuntimeError), match=message):
        run(output, pilot_case)
    assert files(output) == before
