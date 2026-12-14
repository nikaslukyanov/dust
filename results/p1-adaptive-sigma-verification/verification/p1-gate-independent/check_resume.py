"""Check the documented launcher resume and one-field prepared-state corruptions."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

repo = Path.cwd()
sys.path[:0] = [str(repo / 'scripts'), str(repo)]
import ab_experiment as experiment
import launch_ab

root = Path(sys.argv[1]).resolve()
old = Path(sys.argv[2]).resolve() / 'staged-gate-fixture'
data = old / 'data'
positive = root / 'positive-synthetic'
source = root / 'archived-probe' / 'source'
submitted = root / 'synthetic-native-launch'
login = root / 'synthetic-login-checkout'
submitted_launch = submitted / 'launch.json'
submitted_record = experiment.read_json(submitted_launch)
proof = submitted_record['sigma_evidence_directory']


def run_sub(args, cwd, diagnostic):
    result = subprocess.run([sys.executable, *args], cwd=cwd, text=True, capture_output=True, timeout=60)
    assert result.returncode == 2 and diagnostic in result.stderr, result.stderr
    print(result.stderr.strip(), flush=True)


def try_seed():
    return ['scripts/ab_experiment.py', 'run', '--seed', '42', '--output', str(positive), '--data-dir', str(data)]


def change_one_file(path, mutate, expected):
    saved = path.read_bytes()
    try:
        value = json.loads(saved)
        mutate(value)
        print(f'Changed one field in {path.name}', flush=True)
        experiment.write_json(path, value)
        run_sub(try_seed(), source, expected)
        assert not (positive / 'seed-42').exists()
    finally:
        path.write_bytes(saved)


change_one_file(positive / 'launch.json', lambda record: record['sigma_evidence'].update(summary_sha256='0' * 64),
                'Launch plan differs from the experiment manifest')
change_one_file(positive / 'manifest.json', lambda record: record['source']['files'].update({'dust.py': '0' * 64}),
                'Source differs from the experiment manifest')

ready = submitted / 'environment.ready'
ready.touch()
argv = ['launch_ab', '--matrix', 'p1-sigma', '--sigma-evidence', proof, '--output', str(submitted)]


def checkout_git(*args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def try_resume():
    log = io.StringIO()
    with (
        patch.object(launch_ab, 'ROOT', login),
        patch.object(launch_ab, 'git', side_effect=checkout_git),
        patch.object(launch_ab.shutil, 'which', return_value='/synthetic/sbatch'),
        patch.object(launch_ab, 'submit', return_value='90001') as scheduled,
        patch.object(experiment, 'read_sigma_evidence', return_value=submitted_record['sigma_evidence']) as reader,
        patch.object(sys, 'argv', argv),
        redirect_stderr(log),
    ):
        try:
            launch_ab.main()
        except SystemExit as error:
            assert error.code == 2
            assert scheduled.call_count == 0
            print(log.getvalue().strip(), flush=True)
        else:
            assert scheduled.call_count == 3
            assert [entry.args[0][-1] for entry in scheduled.call_args_list] == ['42', '43', '44']
            print('Synthetic resume verified proof and submitted only the three seed jobs.', flush=True)
        reader.assert_called_once_with(Path(proof))
    return log.getvalue()


assert try_resume() == ''
saved = submitted_launch.read_bytes()
try:
    experiment.write_json(submitted_launch, dict(submitted_record, sigma_evidence_directory=str(root / 'missing-proof')))
    assert 'incompatible launch settings or source commit' in try_resume()
finally:
    submitted_launch.write_bytes(saved)

print('Documented live resume with absent real proof exits before the scheduler.', flush=True)
run_sub(['scripts/launch_ab.py', '--matrix', 'p1-sigma', '--sigma-evidence', str(root / 'missing-proof'),
         '--output', str(submitted)], repo, 'protocol.json')
