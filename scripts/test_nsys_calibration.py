from contextlib import contextmanager, closing
import hashlib
import json
import os
from pathlib import Path
import shlex
import sqlite3
import sys

import pytest

from new_implementation.test_nsys_trace import drain_export, export  # noqa: F401
from test_gpu_diagnostics import ROOT, cli, read_json


def test_nsys_dry_runs_preserve_argv_and_write_nothing(tmp_path):
    output, data, checkpoint, nsys = (tmp_path / name for name in
                                      ('paired output', 'frozen data', 'model #.pt', 'custom nsys'))
    common = ['--case', 'split', '--data-dir', data, '--checkpoint', checkpoint,
              '--seed', '11', '--warmup', '0', '--repeats', '2', '--nsys', nsys, '--dry-run']
    local = cli('--output', output, *common, script='nsys_calibration.py')
    launcher = cli('--output', output, *common, script='launch_nsys.py')
    child = cli('capture-nsys', '--output', output, *common[:-3], '--dry-run')
    assert local.returncode == launcher.returncode == child.returncode == 0, (
        local.stderr, launcher.stderr, child.stderr)
    plan = json.loads(local.stdout)
    commands = plan['commands']
    assert commands['ordinary'][:4] == [
        sys.executable, str(ROOT / 'scripts/gpu_diagnostics.py'), 'calibrate', '--output']
    assert commands['ordinary'][4] == str(output / 'ordinary')
    profile = commands['profile']
    assert profile[:10] == [str(nsys), 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                           '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--output',
                           str(output / 'capture'), sys.executable]
    assert profile[10:14] == [
        str(ROOT / 'scripts/gpu_diagnostics.py'), 'capture-nsys', '--output', str(output / 'capture')]
    assert profile[14:] == commands['ordinary'][5:]
    assert commands['export'] == [str(nsys), 'export', '--type=sqlite', '--output',
                                  str(output / 'capture.sqlite'), str(output / 'capture.nsys-rep')]
    assert commands['reduce'][-4:] == [
        '--nsys-sqlite', str(output / 'capture.sqlite'), '--output', str(output / 'trace-summary.json')]
    assert json.loads(child.stdout)['execution']['collector'] == 'nsight-systems'
    *_, sbatch, staged = launcher.stdout.splitlines()
    submitted = shlex.split(sbatch)
    assert submitted[0] == 'sbatch'
    assert submitted[6:9] == [str(data), 'nsys', '--output']
    assert submitted[9] == str(output / 'nsys')
    assert shlex.split(staged)[1:3] == ['scripts/nsys_calibration.py', '--output']
    assert shlex.split(staged)[-2:] == ['--data-dir', '$scratch']
    assert str(nsys) in shlex.split(staged)
    assert list(tmp_path.iterdir()) == []


def test_nsys_child_has_no_cpu_capture(tmp_path):
    output = tmp_path / 'capture'
    run = cli('capture-nsys', '--case', 'stock', '--output', output,
              env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    assert run.returncode == 1
    assert 'exactly one visible CUDA GPU' in run.stderr
    assert read_json(output / 'result.json')['status'] == 'failed'


def test_opt_in_nvtx_preserves_estimate_and_labels_split_readout(monkeypatch):
    import torch
    from dust import DUST, make_model
    from toy import TOY_CONFIG, toy_recipe, toy_sequences

    names = []
    open_ranges = []

    @contextmanager
    def label(name):
        names.append(name)
        open_ranges.append(name)
        try:
            yield
        finally:
            assert open_ranges.pop() == name

    monkeypatch.setattr(torch.cuda.nvtx, 'range', label)
    model = make_model(TOY_CONFIG, torch.device('cpu'), 11).eval()
    estimator = DUST(model, toy_recipe(scale=2), seed=11)
    estimator.measure_split = True
    rows = toy_sequences(2, 11)
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    state = estimator.generator.get_state()
    try:
        baseline, _, baseline_loss = estimator.estimate(x, y)
        assert estimator.split_statistics()
        assert names == []
        end_state = estimator.generator.get_state()
        estimator.generator.set_state(state)
        estimator.nvtx_phases = True
        captured, _, captured_loss = estimator.estimate(x, y)
        assert names == [f'dust/{phase}' for phase in
                         ('clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars', 'readout')]
        assert estimator.split_statistics()
        assert names[-1] == 'dust/split_readout'
        assert captured_loss == baseline_loss
        assert torch.equal(end_state, estimator.generator.get_state())
        for name, gradient in captured.items():
            assert torch.equal(gradient, baseline[name])
        assert not open_ranges
    finally:
        estimator.close()


@pytest.mark.parametrize('fault', [None, 'start', 'estimate', 'drain', 'stop'])
def test_capture_has_one_estimate_and_restores_nvtx(monkeypatch, fault):
    import torch
    from gpu_diagnostics import capture_nsys_estimate

    events, stack = [], []

    def stage(name):
        events.append(name)
        if name == fault:
            raise RuntimeError(name)

    @contextmanager
    def label(name):
        events.append(f'enter {name}')
        stack.append(name)
        try:
            yield
        finally:
            assert stack.pop() == name
            events.append(f'exit {name}')

    class Estimator:
        device = torch.device('cuda:0')
        nvtx_phases = False

        def nvtx_range(self, name):
            assert self.nvtx_phases
            return label(f'dust/{name}')

        def estimate(self, x, y):
            assert self.nvtx_phases and stack == ['dust/estimate']
            stage('estimate')
            return 'gradients', 'tokens', 'loss'

    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: stage('drain' if stack else 'sync'))
    monkeypatch.setattr(torch.cuda.profiler, 'start', lambda: stage('start'))
    monkeypatch.setattr(torch.cuda.profiler, 'stop', lambda: stage('stop'))
    estimator = Estimator()
    if fault:
        with pytest.raises(RuntimeError, match=fault):
            capture_nsys_estimate(estimator, None, None)
    else:
        assert capture_nsys_estimate(estimator, None, None) == ('gradients', 'tokens', 'loss')
    assert not estimator.nvtx_phases
    assert not stack
    complete = ['sync', 'start', 'enter dust/estimate', 'estimate', 'enter dust/capture_drain',
                'drain', 'exit dust/capture_drain', 'exit dust/estimate', 'stop']
    expected = {
        'start': complete[:2],
        'estimate': complete[:4] + complete[-2:],
    }.get(fault, complete)
    assert events == expected


@pytest.fixture
def external_commands(tmp_path, drain_export, monkeypatch):
    import nsys_calibration

    source = tmp_path / 'source'
    scripts = source / 'scripts'
    scripts.mkdir(parents=True)
    (scripts / 'summarize_trace.py').symlink_to(ROOT / 'scripts/summarize_trace.py')
    monkeypatch.setattr(nsys_calibration, 'ROOT', source)
    monkeypatch.setenv('FIXTURE_SQLITE', str(drain_export))
    (scripts / 'gpu_diagnostics.py').write_text("""
import json
import os
from pathlib import Path
import sys

command, _, directory = sys.argv[1:4]
out = Path(directory)
out.mkdir()
fault = os.environ.get('FIXTURE_FAULT')
capture = command == 'capture-nsys'
assert capture == bool(os.environ.get('FIXTURE_INJECTED'))
digest = 'a' * 64
rng_hash = 'b' * 64
manifest = dict(
    command=command, mode='l40s', config={'batch_size': 8}, seed=42,
    options={'case': 'stock', 'warmup': 0, 'repeats': 1},
    source={'commit': 'commit', 'files': {'dust.py': digest}}, data={'tensor_sha256': digest},
    runtime={'device': 'cuda:0', 'torch': '2.10.0+cu128'},
    model_state={'sha256': digest}, recipes=[{'recipe': {'nrep': 2}}],
    execution={'collector': 'nsight-systems' if capture else 'kineto', 'precision': 'bf16'},
)
if capture and fault in ('source', 'data', 'runtime', 'model_state', 'recipes', 'execution'):
    manifest[fault] = 'different'
(out / 'manifest.json').write_text(json.dumps(manifest))
result = dict(command=command, status='complete', model_state_sha256_after=digest)
if capture:
    result['capture_nsys'] = dict(
        pre_capture_rng_sha256='c' * 64 if fault == 'rng' else rng_hash,
        replayed_estimates=1, clean_loss=1.0, estimate_validated=True,
    )
    if fault == 'child-failed':
        result['status'] = 'failed'
    if fault == 'model-after':
        result['model_state_sha256_after'] = 'c' * 64
else:
    result['calibration'] = dict(
        pre_capture_rng_sha256=rng_hash, ordinary_timing=dict(
            host_ms=[0.000015], cuda_event_ms=[0.00001], host_median_ms=0.000015, gpu_median_ms=0.00001),
        sdpa={'observed_backends': ['math']},
    )
    for name in ('trace.json', 'trace-summary.json', 'comparison.json', 'profile.txt'):
        (out / name).write_text('fixture')
(out / 'result.json').write_text(json.dumps(result))
""")
    executable = tmp_path / 'fake nsys'
    executable.write_text(f'#!{sys.executable}\n' + """
import os
from pathlib import Path
import shutil
import subprocess
import sys

command = sys.argv[1]
fault = os.environ.get('FIXTURE_FAULT')
if command == '--version':
    print('NVIDIA Nsight Systems version 2023.3.3.42-233333266658v0')
elif command == 'profile':
    prefix, *child = sys.argv[8:]
    subprocess.run(child, env=dict(os.environ, FIXTURE_INJECTED='yes'), check=True)
    if fault != 'missing-report':
        Path(prefix + '.nsys-rep').write_bytes(b'raw report')
    if fault == 'profile-failed':
        print('profile error', file=sys.stderr)
        sys.exit(9)
elif command == 'export':
    path = Path(sys.argv[4])
    if fault == 'export-failed':
        path.write_bytes(b'partial')
        sys.exit(7)
    if fault == 'bad-sqlite':
        path.write_bytes(b'not sqlite')
    elif fault != 'missing-sqlite':
        shutil.copyfile(os.environ['FIXTURE_SQLITE'], path)
else:
    raise ValueError(command)
""")
    executable.chmod(0o755)
    return nsys_calibration, executable


def test_nsys_pair_reduces_sqlite_and_receipts_all_artifacts(tmp_path, external_commands):
    workflow, executable = external_commands
    output = tmp_path / 'paired evidence'
    args = ['--case', 'stock', '--warmup', '0', '--repeats', '1',
            '--output', str(output), '--nsys', str(executable)]
    assert workflow.main(args) == 0
    receipt_path = output / 'completion.json'
    receipt = read_json(receipt_path)
    assert receipt['status'] == 'complete'
    assert receipt['nsys_version'] == 'NVIDIA Nsight Systems version 2023.3.3.42-233333266658v0'
    assert receipt['ordinary_timing']['host_ms'] == [0.000015]
    assert receipt['capture']['estimate_window_ns'] == 30
    assert receipt['capture']['estimate_window_over_ordinary_host_median'] == pytest.approx(2)
    assert receipt['capture']['estimate_window_over_ordinary_cuda_event_median'] == pytest.approx(3)
    assert receipt['capture']['sdpa_backend'] is None
    assert receipt['capture']['modeled_comparison'] is None
    summary = read_json(output / 'trace-summary.json')
    assert summary['input']['format'] == 'nsys-sqlite'
    window, = summary['windows']
    assert window['final_device_drain']['api_return_value'] == 0
    assert window['devices'][0]['work']['kernel']['union_ns'] == 7
    assert receipt['artifacts_sha256'] == {
        str(file.relative_to(output)): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in output.rglob('*') if file.is_file() and file != receipt_path
    }
    assert {'ordinary/result.json', 'capture/result.json', 'capture.nsys-rep', 'capture.sqlite',
            'trace-summary.json', 'commands/profile.json', 'commands/export.json', 'commands/reduce.json',
            'commands/ordinary.json', 'commands/version.json'} <= receipt['artifacts_sha256'].keys()
    assert read_json(output / 'commands/profile.json')['returncode'] == 0
    prior = receipt_path.read_bytes()
    assert workflow.main(args) == 1
    assert receipt_path.read_bytes() == prior


@pytest.mark.parametrize(('fault', 'retained'), [
    ('source', 'capture/result.json'), ('data', 'capture/manifest.json'), ('runtime', 'capture/manifest.json'),
    ('model_state', 'capture/manifest.json'), ('recipes', 'capture/manifest.json'),
    ('execution', 'capture/manifest.json'), ('rng', 'capture/result.json'),
    ('model-after', 'capture/result.json'), ('child-failed', 'capture/result.json'),
    ('missing-report', 'commands/profile.json'), ('profile-failed', 'capture.nsys-rep'),
    ('missing-sqlite', 'commands/export.json'), ('export-failed', 'capture.sqlite'),
    ('bad-sqlite', 'commands/reduce.json'), ('failed-drain', 'trace-summary.json'),
    ('missing-link', 'trace-summary.json'),
])
def test_nsys_pair_retains_partial_evidence(tmp_path, monkeypatch, capsys, external_commands,
                                            drain_export, fault, retained):
    workflow, executable = external_commands
    monkeypatch.setenv('FIXTURE_FAULT', fault)
    with closing(sqlite3.connect(drain_export)) as db, db:
        if fault == 'failed-drain':
            db.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET returnValue=900 WHERE nameId=6')
        if fault == 'missing-link':
            db.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=99')
    output = tmp_path / 'incomplete'
    assert workflow.main(['--case', 'stock', '--warmup', '0', '--repeats', '1',
                          '--output', str(output), '--nsys', str(executable)]) == 1
    assert not (output / 'completion.json').exists()
    assert (output / retained).is_file()
    assert (output / 'ordinary/result.json').is_file()
    assert capsys.readouterr().err
