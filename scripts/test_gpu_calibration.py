import json
import shlex

import pytest

from test_gpu_diagnostics import cli


CASES = ('stock', 'matched', 'split', 'hadamard', 'rademacher')


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('toy', [False, True], ids=['l40s', 'toy'])
def test_calibration_plan_keeps_matched_work(case, toy, tmp_path):
    from gpu_diagnostics import diagnostic_plan, parse_args

    args = ['calibrate', '--case', case, '--output', str(tmp_path / 'unused')]
    if toy:
        args.append('--toy')
    plan = diagnostic_plan(parse_args(args))
    workload, = plan['recipes']
    settings = workload['recipe']
    multiplex = case if case in ('hadamard', 'rademacher') else None
    assert plan['options'] == dict(case=case, warmup=3, repeats=5)
    assert plan['execution']['split'] is (case == 'split')
    assert plan['execution']['multiplex'] == multiplex
    assert plan['execution']['active'] == 1
    assert plan['execution']['suffix'] is True
    assert plan['execution']['world'] == 1
    assert plan['execution']['perturbation_rng'] == dict(initial_seed=45, reseed_before_estimate=False)
    assert plan['config']['batch_size'] == 8
    assert settings == workload['requested_recipe']
    assert settings['nrep'] == 2
    if toy:
        assert plan['config']['sequence_len'] == 64
        assert workload['scale'] == 2
        assert settings['writers'] == settings['hidden'] == [8, 8, 4, 4]
        assert settings['hubs'] == [4, 4, 4, 4]
        assert settings['embedding'] == 4
        assert settings['head'] == 64
        population, total_draws, shared_passes = 68, 172, 24
    else:
        assert plan['config']['sequence_len'] == 2048
        assert workload['population'] == 256
        writers = [38, 32, 16, 10, 6, 4, 2, 2] if case == 'stock' else [36, 32, 16, 8, 8, 4, 4, 4]
        hubs = [6, 6, 4, 2, 2, 2, 2, 2] if case == 'stock' else [4, 4, 4, 2, 2, 2, 2, 2]
        assert settings['writers'] == settings['hidden'] == writers
        assert settings['hubs'] == hubs
        assert settings['embedding'] == 10
        assert settings['head'] == 1024
        assert settings['local'] == dict(q=2, v=20, gate=6, k=12, ve=8)
        assert (settings['lr'], settings['momentum'], settings['gamma']) == (0.25, 0.95, 0.98)
        population, total_draws, shared_passes = 256, 1616, 112
    costs = workload['analytic_cost']
    assert set(costs) == {'needed', 'dense_executed'}
    for count, cost in costs.items():
        assert cost['count'] == ('executed' if count == 'dense_executed' else count)
        assert cost['population_K'] == population
        assert cost['total_draws'] == total_draws
        assert cost['direct_forwards'] == population - (shared_passes if multiplex else 0)
    expected_code = dict(passes=shared_passes, chunks=shared_passes // 2,
                         code_sequences=shared_passes // 4, group_draws=2 * shared_passes,
                         independent_group_directions=shared_passes // 2, noise_fields=3 * shared_passes // 4)
    assert workload['coded_direct'] == (expected_code if multiplex else None)
    hypotheses = workload['detailed_roofline_hypotheses']
    assert set(hypotheses) == {'efficient', 'math'}
    for report in hypotheses.values():
        assert report['settings']['scope'] == 'estimate'
        assert report['hardware']['dram_bytes_per_s'] == 864e9
        assert 'split_statistics host readout' in report['settings']['excluded']
        assert 'readout' in report['phases']
        assert 'apply' not in report['phases']


def test_calibration_dry_runs_write_nothing_and_forward_case(tmp_path):
    output = tmp_path / 'calibration output'
    data = tmp_path / 'training data'
    checkpoint = tmp_path / 'frozen model.pt'
    arguments = ['calibrate', '--case', 'split', '--output', output, '--data-dir', data,
                 '--checkpoint', checkpoint, '--seed', 11, '--warmup', 0, '--repeats', 2, '--dry-run']
    direct = cli(*arguments)
    launcher = cli(*arguments, script='launch_diagnostics.py')
    assert direct.returncode == launcher.returncode == 0, (direct.stderr, launcher.stderr)
    *plan, sbatch, inner = launcher.stdout.splitlines()
    assert json.loads(direct.stdout) == json.loads('\n'.join(plan))
    forwarded = ['calibrate', '--output', str(output / 'diagnostics'), '--seed', '11',
                 '--checkpoint', str(checkpoint), '--case', 'split', '--warmup', '0', '--repeats', '2']
    assert shlex.split(sbatch)[-len(forwarded):] == forwarded
    assert shlex.split(inner)[1:] == ['scripts/gpu_diagnostics.py', *forwarded, '--data-dir', '$scratch']
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('invalid, expected', [
    (['--case', 'bad'], "argument --case: invalid choice: 'bad'"),
    (['--active', '2'], 'unrecognized arguments: --active 2'),
    (['--warmup', '-1'], '--warmup must be non-negative'),
    (['--repeats', '0'], '--repeats must be positive'),
])
def test_calibration_rejects_invalid_options(tmp_path, capsys, invalid, expected):
    from gpu_diagnostics import main

    with pytest.raises(SystemExit) as error:
        main(['calibrate', '--case', 'stock', '--output', str(tmp_path / 'unused'), *invalid])
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
