#!/usr/bin/env python3
"""Replay the public native gate with real receipts and a separate synthetic pass fixture."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

repo = Path.cwd()
sys.path[:0] = [str(repo / 'scripts'), str(repo)]
import ab_experiment as experiment
import launch_ab
from gpu_diagnostics import source_identity
from sigma_experiment import SOURCE_FILES

output = Path(sys.argv[1]).resolve()
output.mkdir()
previous = Path(sys.argv[2]).resolve()
old_fixture = previous / 'staged-gate-fixture'
frozen = previous / 'frozen-verified'
data = old_fixture / 'data'
old = old_fixture / 'complete-synthetic-envelope'
launch = experiment.read_json(old / 'launch.json')
source = source_identity(extra_files=SOURCE_FILES)
launch['commit'] = source['commit']
launch['sigma_evidence']['source'] = {key: source[key] for key in ('commit', 'files')}
fake_native = launch['sigma_evidence']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public(name, cwd, arguments, marker, exit_code=2):
    argv = [sys.executable, *arguments]
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=90)
    (output / f'{name}.log').write_text(
        f'CWD {cwd}\nARGV {argv!r}\nEXIT {result.returncode}\n' + result.stdout + result.stderr
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert marker in result.stdout + result.stderr, result.stdout + result.stderr
    print(name, result.returncode, marker, flush=True)


def staged(name, body, cwd, marker):
    folder = output / name
    folder.mkdir()
    experiment.write_json(folder / 'launch.json', body)
    public(name, cwd, ['scripts/ab_experiment.py', 'prepare', '--output', str(folder),
                       '--data-dir', str(data)], marker)
    assert sorted(path.name for path in folder.iterdir()) == ['launch.json']


def observe_seed(batch, cwd, marker):
    name = batch.name + '-direct-seed'
    public(name, cwd, ['scripts/ab_experiment.py', 'run', '--seed', '42', '--output', str(batch),
                       '--data-dir', str(data)], marker)
    assert sorted(path.name for path in batch.iterdir()) == ['launch.json', 'manifest.json']


# Use the real git archive and the archive's CLI, as Slurm does.
archive_batch = output / 'archived-probe'
launch_ab.snapshot(archive_batch, launch)
staged_source = archive_batch / 'source'
assert not (staged_source / '.git').exists()
for name in ('scripts/ab_experiment.py', 'scripts/launch_ab.py', 'scripts/sigma_experiment.py'):
    assert digest(staged_source / name) == digest(repo / name)

claimed_only = output / 'summary-only'
claimed_only.mkdir()
experiment.write_json(claimed_only / 'summary.json', {'decision': 'pass'})
for name, location, marker in (
    ('omitted', None, 'absolute frozen evidence directory'),
    ('relative', '../frozen-verified', 'absolute frozen evidence directory'),
    ('missing', str(output / 'does-not-exist'), 'protocol.json'),
    ('unverified', str(claimed_only), 'protocol.json'),
):
    record = deepcopy(launch)
    if location is not None:
        record['sigma_evidence_directory'] = location
    staged(name, record, staged_source, marker)

cpu_protocol_before = digest(frozen / 'protocol.json')
cpu_summary_before = digest(frozen / 'summary.json')
public('cpu-frozen-summary-replay', staged_source,
       ['scripts/sigma_experiment.py', 'summarize', '--output', str(frozen)], 'inconclusive', exit_code=0)
cpu_evidence = experiment.read_sigma_evidence(frozen)
assert cpu_evidence['mode'] == 'cpu-toy' and cpu_evidence['decision'] == 'inconclusive'
assert cpu_evidence['source']['commit'] != launch['commit']
assert cpu_evidence['protocol_sha256'] == cpu_protocol_before
assert cpu_evidence['summary_sha256'] == cpu_summary_before
record = dict(launch, sigma_evidence_directory=str(frozen))
staged('cpu-proof-with-native-envelope', record, staged_source, 'differs from the launch record')
staged('cpu-proof-as-recorded', dict(record, sigma_evidence=cpu_evidence), staged_source, 'requires a passing frozen gate')
cpu_live = output / 'cpu-live-launch'
public('cpu-proof-live-launch', repo, ['scripts/launch_ab.py', '--matrix', 'p1-sigma', '--sigma-evidence', str(frozen),
                                       '--output', str(cpu_live)], 'requires a passing frozen gate')
assert not cpu_live.exists()

tampered = output / 'tampered-frozen-copy'
shutil.copytree(frozen, tampered)
tampered_record = dict(launch, sigma_evidence_directory=str(tampered))
summary = experiment.read_json(tampered / 'summary.json')
experiment.write_json(tampered / 'summary.json', dict(summary, decision='pass'))
staged('tampered-cpu-summary', tampered_record, staged_source, 'Saved summary differs')
shutil.copyfile(frozen / 'summary.json', tampered / 'summary.json')
roster = experiment.read_json(tampered / 'roster.json')
case_result = tampered / roster[0]['directory'] / 'result.json'
with case_result.open('ab') as stream:
    stream.write(b'\n')
staged('tampered-frozen-member', tampered_record, staged_source, 'result hash differs')
assert digest(frozen / 'protocol.json') == cpu_protocol_before
assert digest(frozen / 'summary.json') == cpu_summary_before

# A genuinely old artifact that the former public command produced must fail at the seed CLI.
old_batch = output / 'published-by-old-prepare'
old_batch.mkdir()
for name in ('launch.json', 'manifest.json'):
    shutil.copyfile(old / name, old_batch / name)
observe_seed(old_batch, staged_source, 'Source differs from the experiment manifest')

# Stub only the frozen evidence reader for the positive native wiring exercise.
# The rest of the setup path still uses the archived source and real data hashing.
def synthetic_setup(name, mutate_envelope=None, mutate_reader=None, marker=None):
    folder = output / name
    folder.mkdir()
    record = deepcopy(launch)
    record['sigma_evidence_directory'] = str(claimed_only)
    if mutate_envelope is not None:
        mutate_envelope(record['sigma_evidence'])
    parsed = deepcopy(record['sigma_evidence'])
    if mutate_reader is not None:
        mutate_reader(parsed)
    experiment.write_json(folder / 'launch.json', record)
    argv = ['scripts/ab_experiment.py', 'prepare', '--output', str(folder), '--data-dir', str(data)]
    with (output / f'{name}.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        print('Synthetic verified-evidence reader. Real staged manifest and data validation.')
        print(argv)
        with patch.object(sys, 'argv', argv), patch.object(experiment, 'ROOT', staged_source), \
                patch.object(experiment, 'read_sigma_evidence', return_value=parsed) as reader:
            try:
                experiment.main()
            except SystemExit as error:
                print('EXIT', error.code)
                assert error.code == 2
            else:
                print('EXIT 0')
            reader.assert_called_once_with(claimed_only)
    log = (output / f'{name}.log').read_text()
    manifest = folder / 'manifest.json'
    if marker is None:
        assert 'EXIT 0' in log and manifest.is_file()
        assert experiment.read_json(manifest)['sigma_evidence'] == record['sigma_evidence']
    else:
        assert 'EXIT 2' in log and marker in log, log
        assert sorted(path.name for path in folder.iterdir()) == ['launch.json']
    print(name, 'passed synthetic assertion', flush=True)
    return folder


synthetic_setup('changed-protocol-digest', mutate_reader=lambda e: e.update(protocol_sha256='1' * 64),
                marker='Frozen sigma evidence differs from the launch record')
synthetic_setup('changed-selection-digest', mutate_reader=lambda e: e.update(selection_sha256='2' * 64),
                marker='Frozen sigma evidence differs from the launch record')
synthetic_setup('changed-summary-digest', mutate_reader=lambda e: e.update(summary_sha256='3' * 64),
                marker='Frozen sigma evidence differs from the launch record')
synthetic_setup('missing-source-file', lambda e: e['source']['files'].pop('dust.py'),
                marker='Training source inventory differs')
synthetic_setup('extra-source-file', lambda e: e['source']['files'].update({'README.md': digest(repo / 'README.md')}),
                marker='Training source inventory differs')
synthetic_setup('wrong-source-hash', lambda e: e['source']['files'].update({'dust.py': '0' * 64}),
                marker='training source differs')
synthetic_setup('wrong-source-commit', lambda e: e['source'].update(commit='0' * 40),
                marker='Training source commit differs')
synthetic_setup('wrong-token-hash', lambda e: e['data']['files'].update({'train_1M.pt': '0' * 64}),
                marker='Training data differs')
synthetic_setup('wrong-data-manifest-hash', lambda e: e['data'].update(manifest_sha256='0' * 64),
                marker='Training data differs')
synthetic_setup('wrong-tokenizer-hash', lambda e: e['data'].update(tokenizer_sha256='0' * 64),
                marker='Training data differs')
synthetic_setup('wrong-cpu-mode', lambda e: e.update(mode='cpu-toy'), marker='passing L40S frozen gate')
matching = synthetic_setup('positive-synthetic')
observe_seed(matching, staged_source, 'requires exactly one visible CUDA GPU')

# The real launcher resolves a relative evidence path and archives that binding.
# Slurm and the positive native reader are simulated.
login = output / 'synthetic-login-checkout'
login.mkdir()
(login / 'data').symlink_to(data, target_is_directory=True)
(login / '.git').symlink_to(repo / '.git')
python_marker = login / '.venv/baseline-cu128/bin/python'
python_marker.parent.mkdir(parents=True)
python_marker.touch()
run = output / 'synthetic-native-launch'
relative = Path(os.path.relpath(claimed_only, repo))
commands = []


def record_submit(command, dry_run):
    assert not dry_run
    commands.append(command)
    return str(90000 + len(commands))


def checkout_git(*args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


with (
    patch.object(launch_ab, 'ROOT', login),
    patch.object(launch_ab, 'git', side_effect=checkout_git),
    patch.object(launch_ab.shutil, 'which', return_value='/synthetic/sbatch'),
    patch.object(launch_ab, 'submit', side_effect=record_submit),
    patch.object(experiment, 'read_sigma_evidence', return_value=fake_native) as reader,
    patch.object(sys, 'argv', ['launch_ab', '--matrix', 'p1-sigma', '--sigma-evidence', str(relative),
                               '--output', str(run)]),
):
    launch_ab.main()
    reader.assert_called_once_with(relative)
record = experiment.read_json(run / 'launch.json')
assert record == dict(launch, sigma_evidence_directory=str(claimed_only))
assert len(commands) == 4 and [item[-1] for item in commands] == ['ab-p1-sigma', '42', '43', '44']
assert all('--dependency=afterok:90001' in command for command in commands[1:])
assert digest(run / 'source/scripts/ab_experiment.py') == digest(repo / 'scripts/ab_experiment.py')
(output / 'synthetic-launch-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
print('synthetic launcher archived absolute evidence path and built one setup plus three dependent seed jobs')
