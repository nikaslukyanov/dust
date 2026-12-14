"""Seal and run paired validation-only cases using occupancy_experiment.

Run this from a pinned git worktree. Keep protocol, cases, ledger and scorer
commands outside the editable candidate scope. Pin --protocol-sha256 in those
commands; changing the candidate never changes that hash. No test data is read.
"""
import time

PROCESS_START = time.monotonic()

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

import occupancy_experiment as runner
from occupancy_ledger import AttemptLedger
from completion_clock import CompletedCheckpoint, select_checkpoint
from quality_protocol import student_t95

ROOT = runner.ROOT
ARMS = {'P': (8, 'gamma'), 'B': (4, 'gamma'), 'E': (8, 'exact')}
TRAINING_SHA256 = 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'
DEVELOPMENT_SHA256 = '8d123afe426b7789a47e7959a17f912ee58436941fa02e32bf4662373cf1e52c'
TOKENIZER_SHA256 = 'a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7'
CONFIRMATION_SHA256 = '21501653eb2397ad2a99b1f96ce6bfd9c8f2760fc5b87607684c69d84d3fc5a1'


def validate_candidate(candidate):
    if (not isinstance(candidate, dict) or candidate.keys() != {'batch_size', 'local_credit'}
            or type(candidate['batch_size']) is not int or candidate['batch_size'] not in (4, 8)
            or candidate['local_credit'] not in ('gamma', 'exact')):
        raise ValueError('Invalid candidate: only batch_size 4/8 and local_credit gamma/exact are editable')
    return candidate


def source_identity():
    identity = runner.identity(runner.toy_configuration())
    files = dict(identity['source'])
    files['scripts/hillclimb_campaign.py'] = runner.sha256(Path(__file__))
    return dict(commit=identity['commit'], files=files, contract='pinned-git-worktree')


def evaluation_rows(config):
    batch = config['batch_size']
    first = config['options'].get('first_eval_step', 1)
    return [0] + [step * batch for step in range(1, config['steps'] + 1)
                  if step == first or step % config['eval_interval'] == 0 or step == config['steps']]


def make_protocol(template, *, rows=488, phase='development', controls=('P', 'B', 'E')):
    runner.validate_configuration(template)
    if (phase not in ('development', 'confirmation') or not controls
            or len(set(controls)) != len(controls) or set(controls) - ARMS.keys()):
        raise ValueError('Invalid phase or comparison roster')
    if type(rows) is not int or rows < 8 or rows % 8:
        raise ValueError('Training rows must be a positive multiple of eight')
    if not template['toy']:
        from dust import GPTConfig, recipe
        if (rows != 488 or template['model'] != asdict(GPTConfig())
                or template['recipe'] != asdict(recipe('1M', 256)) or not template['fast']
                or template['training']['count'] != rows):
            raise ValueError('Native campaign requires the full fixed 1M population256 recipe and fast execution')
        expected_validation = DEVELOPMENT_SHA256 if phase == 'development' else CONFIRMATION_SHA256
        for key, expected_hash, count in (('training', TRAINING_SHA256, 488),
                                          ('validation', expected_validation, 544)):
            spec = template[key]
            if spec['sha256'] != expected_hash or spec['offset'] != 0 or spec['count'] != count:
                raise ValueError(f'Unapproved {phase} {key} data role or row partition')
        if runner.sha256(ROOT / 'tokenizer/tokenizer.json') != TOKENIZER_SHA256:
            raise ValueError('Unapproved tokenizer identity')
    elif phase != 'development' or template['fast']:
        raise ValueError('Toy campaigns are uncompiled development checks only')
    source = source_identity()
    if not template['toy']:
        runner.require_committed_source(source['files'], source['commit'])
    base = deepcopy(template)
    base['options'] = dict(suffix=True, local_credit='gamma', first_eval_step=1)
    return dict(version=1, phase=phase, seeds=[1201, 1202] if phase == 'development' else [2201, 2202, 2203],
                controls=list(controls), source=source, template=base, rows=rows,
                data_roles=dict(training='updates-only', validation='checkpoint-selection-only', test='forbidden'),
                cadence=dict(unit='training-rows', initial=True, first=8, interval=16, final=rows),
                selection='earliest-strict-minimum-completed-within-cap',
                budget=dict(total_seconds=21600, reserved_seconds=10800, close_seconds=1),
                cache_policy='fresh-per-attempt', training_order='torch.randperm(seed+1)',
                failure_policy=dict(retain_all_attempts=True, algorithmic_retries=0,
                                    infrastructure_resumes=1, explicit_reason_required=True),
                recipe_label='toy-check-only' if base['toy'] else '1M-population256-full-fixed')


def case_configurations(protocol, candidate):
    validate_candidate(candidate)
    cases = {}
    for arm, (batch, credit) in dict(ARMS, C=(candidate['batch_size'], candidate['local_credit'])).items():
        config = deepcopy(protocol['template'])
        config.update(steps=protocol['rows'] // batch, batch_size=batch, eval_interval=16 // batch)
        config['options'].update(local_credit=credit, first_eval_step=8 // batch)
        runner.validate_configuration(config)
        cases[arm] = config
    return cases


def write_seal(path, protocol):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(dict(protocol=protocol, sha256=runner.json_hash(protocol)), stream, sort_keys=True, indent=2)
        stream.write('\n')
    path.chmod(0o444)


def read_protocol(path, expected_sha256=None, *, phase=None):
    sealed = json.loads(Path(path).read_text())
    protocol = sealed['protocol']
    if (sealed.keys() != {'protocol', 'sha256'} or runner.json_hash(protocol) != sealed['sha256']
            or (expected_sha256 is not None and sealed['sha256'] != expected_sha256)):
        raise ValueError('Protocol seal differs from the locked scorer command')
    if phase is not None and phase != protocol['phase']:
        raise ValueError('Requested phase differs from sealed protocol')
    if protocol['source'] != source_identity():
        raise ValueError('Frozen source/scorer changed')
    expected = make_protocol(protocol['template'], rows=protocol['rows'], phase=protocol['phase'],
                             controls=protocol['controls'])
    if protocol != expected:
        raise ValueError('Frozen protocol has unsupported configuration edits')
    for key in ('training', 'validation') if not protocol['template']['toy'] else ():
        spec = protocol['template'][key]
        if runner.sha256(spec['path']) != spec['sha256']:
            raise ValueError('Frozen data identity changed')
    return protocol


def assignments(protocol, candidate, directory):
    configs = case_configurations(protocol, candidate)
    arms = ['P', 'B', 'E', 'C']
    for index, seed in enumerate(protocol['seeds']):
        order = arms[index:] + arms[:index]
        for arm in order:
            config = dict(configs[arm], seed=seed)
            label = arm if arm != 'C' else 'C-' + runner.json_hash(candidate)
            yield arm, seed, config, Path(directory) / 'cases' / f'{label}-seed-{seed}'


def bind_case(output, config):
    """Bind before launch; the runner owns the output directory and its resume state."""
    path = output.parent / f'{output.name}.configuration.json'
    value = runner.identity(config)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Immutable case configuration changed')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
        path.chmod(0o444)
    return value


def execute_case(protocol, config, output, directory, *, resume_reason=None,
                 preparation_start=None, start_boundary='supervise-entry'):
    preparation_start = time.monotonic() if preparation_start is None else preparation_start
    if source_identity() != protocol['source']:
        raise ValueError('Frozen source/scorer changed')
    bind_case(output, config)
    ledger_path = Path(directory) / 'attempts.jsonl'
    if ledger_path.exists():
        with AttemptLedger(ledger_path, scope='cpu-wall' if config['toy'] else 'gpu-occupancy',
                           **protocol['budget']) as ledger:
            attempts = [a for a in ledger.attempts.values() if a['case'] == str(output.resolve())]
            if attempts and attempts[-1]['status'] in ('failed', 'running'):
                raise ValueError('Failed or running case requires closure; automatic retries are forbidden')
            if attempts and attempts[-1]['status'] == 'interrupted':
                if not resume_reason or not resume_reason.strip() or len(attempts) != 1:
                    raise ValueError('One infrastructure resume requires an explicit reason and single prior attempt')
                evidence = output.parent / f'{output.name}.infrastructure-resume.json'
                value = dict(prior_attempt_id=attempts[-1]['attempt_id'], reason=resume_reason)
                if evidence.exists():
                    if json.loads(evidence.read_text()) != value:
                        raise ValueError('Infrastructure resume evidence changed')
                else:
                    with evidence.open('x') as stream:
                        json.dump(value, stream, sort_keys=True)
                        stream.write('\n')
                    evidence.chmod(0o444)
    return runner.supervise(config, output, ledger_path, phase=protocol['phase'],
                            preparation_start=preparation_start, start_boundary=start_boundary, **protocol['budget'])


def run_campaign(protocol, candidate, directory, *, dry_run=False, protocol_path=None, candidate_path=None):
    results = []
    for arm, seed, config, output in assignments(protocol, candidate, directory):
        command = [sys.executable, '-B', str(Path(__file__).resolve()), 'run',
                   '--protocol', str(protocol_path or Path(directory) / 'protocol.json'),
                   '--protocol-sha256', runner.json_hash(protocol),
                   '--candidate', str(candidate_path or Path(directory) / 'candidate.json'),
                   '--phase', protocol['phase'], '--case', f'{arm}:{seed}']
        if dry_run:
            results.append(dict(arm=arm, seed=seed, output=str(output), config=config,
                                command=shlex.join(command)))
        else:
            if config['toy']:
                result = execute_case(protocol, config, output, directory)
            else:
                environment = dict(os.environ)
                environment.pop('DUST_ALLOCATION_START_MONOTONIC', None)
                environment['DUST_CASE_START_MONOTONIC'] = str(time.monotonic())
                child = subprocess.run(command, env=environment, capture_output=True, text=True)
                result = json.loads(child.stdout) if child.stdout else dict(status='failed', error=child.stderr)
            results.append(dict(arm=arm, seed=seed, **result))
    return results


def paired_summary(cases, seeds, controls):
    lookup = {(row['arm'], row['seed']): row for row in cases}
    if len(lookup) != len(cases):
        raise ValueError('Duplicate assigned cases')
    comparisons = {}
    all_valid = True
    for control in controls:
        differences = []
        used_seeds = []
        for seed in seeds:
            pair = [lookup.get((arm, seed)) for arm in ('C', control)]
            if any(row is None or row['status'] not in ('completed', 'capped') or row.get('selected') is None for row in pair):
                all_valid = False
                continue
            difference = pair[0]['selected']['validation_loss'] - pair[1]['selected']['validation_loss']
            if not math.isfinite(difference):
                raise ValueError('Nonfinite paired outcome')
            used_seeds.append(seed)
            differences.append(difference)
        stats = student_t95(differences) if differences else dict(n=0, mean=None, sample_sd=None, ci95=None)
        comparisons[control] = dict(seeds=used_seeds, differences=differences, **stats)
    metric = max(row['mean'] for row in comparisons.values()) if all_valid else None
    return dict(metric=metric, comparisons=comparisons, cases=cases,
                interpretation='negative favors candidate; CPU toy is not quality evidence')


def verify_case(config, output, ledger, phase):
    frozen = runner.identity(config)
    config_hash = runner.json_hash(frozen)
    binding = output.parent / f'{output.name}.configuration.json'
    if not binding.exists():
        return dict(status='missing', selected=None)
    if json.loads(binding.read_text()) != frozen:
        raise ValueError('Immutable case configuration changed')
    attempts = [a for a in ledger.attempts.values() if a['case'] == str(output.resolve())]
    if any(a['phase'] != phase for a in attempts):
        raise ValueError('Case ledger phase differs from protocol')
    if len(attempts) > 1:
        evidence = output.parent / f'{output.name}.infrastructure-resume.json'
        if (len(attempts) != 2 or attempts[0]['status'] != 'interrupted' or not evidence.exists()):
            raise ValueError('Attempt roster violates frozen retry policy')
        note = json.loads(evidence.read_text())
        if (note.keys() != {'prior_attempt_id', 'reason'} or note['prior_attempt_id'] != attempts[0]['attempt_id']
                or not isinstance(note['reason'], str) or not note['reason'].strip()):
            raise ValueError('Invalid infrastructure resume evidence')
    occupied = ledger.prior(str(output.resolve()), config_hash)
    records = runner.completed_records(output, config_hash, config)
    if any(row['completed_seconds'] > occupied for row in records):
        raise ValueError('Checkpoint completion exceeds charged occupancy')
    expected_steps = [row // config['batch_size'] for row in evaluation_rows(config)]
    if [row['step'] for row in records] != expected_steps[:len(records)]:
        raise ValueError('Completed checkpoint violates frozen token cadence')
    marker = output / 'case-completed.json'
    result_file = output / 'result.json'
    status = attempts[-1]['status'] if attempts else 'missing'
    if status == 'capped' and (not attempts or
            not math.isclose(sum(a['charged_seconds'] for a in attempts[:-1]) + attempts[-1]['limit_seconds'],
                             config['cap_seconds'], rel_tol=0, abs_tol=1e-8)):
        raise ValueError('Capped attempt did not receive its full case cap')
    if marker.exists():
        expected_marker = dict(configuration_sha256=config_hash, completed=records)
        if status == 'capped':
            expected_marker['status'] = status
        if (json.loads(marker.read_text()) != expected_marker
                or not result_file.exists() or not attempts or status not in ('completed', 'capped')):
            raise ValueError('Incomplete or incompatible completed case')
        result = json.loads(result_file.read_text())
        if ('test_at_best_val' in result or result.get('occupancy', {}).get('completed') != records
                or result.get('local_credit', 'gamma') != config['options']['local_credit']):
            raise ValueError('Result differs from verified validation receipts')
        if status == 'capped' and result != runner.capped_result(records, config_hash, config):
            raise ValueError('Capped result differs from verified validation receipts')
    elif status in ('completed', 'capped'):
        raise ValueError('Completed attempt lacks a durable case seal')
    eligible = [row for row in records if row['completed_seconds'] <= config['cap_seconds']]
    selected_record = select_checkpoint([CompletedCheckpoint(**row) for row in records],
                        cap_seconds=config['cap_seconds'], configuration_sha256=config_hash,
                        scope='cpu-wall' if config['toy'] else 'gpu-occupancy')
    selected = asdict(selected_record) if selected_record is not None else None
    if status in ('completed', 'capped') and selected is None:
        status = 'no-eligible-checkpoint'
    metrics = []
    if records:
        metrics = [json.loads(line) for line in
                   (output / 'completed' / f"{records[-1]['step']:08d}" / 'metrics.jsonl').read_text().splitlines()]
    if any(any(key.lower().startswith('test') for key in row) for row in metrics):
        raise ValueError('Test metrics are forbidden')
    totals = {key: metrics[-1].get(key) if metrics else None
              for key in ('draws', 'flops', 'flops_executed', 'train_seconds', 'peak_memory_gib')}
    return dict(status=status, selected=selected, eligible_count=len(eligible), truncated=status == 'capped',
                telemetry_scope='completed-checkpoint-prefix-only',
                completed_rows=[row['step'] * config['batch_size'] for row in records],
                occupied_attempt_seconds=occupied, attempts=[dict(attempt_id=a['attempt_id'], status=a['status'],
                    charged_seconds=a.get('charged_seconds')) for a in attempts],
                completed_prefix_metrics=totals,
                start_boundary=metrics[0].get('occupancy_start_boundary') if metrics else None)


def summarize(protocol, candidate, directory):
    directory = Path(directory)
    path = directory / 'attempts.jsonl'
    if not path.exists():
        raise ValueError('Campaign has no occupancy ledger')
    with AttemptLedger(path, scope='cpu-wall' if protocol['template']['toy'] else 'gpu-occupancy',
                       **protocol['budget']) as ledger:
        if any(a['status'] == 'running' for a in ledger.attempts.values()):
            raise ValueError('Partially completed campaign has a running attempt')
        cases = [dict(arm=arm, seed=seed, **verify_case(config, output, ledger, protocol['phase']))
                 for arm, seed, config, output in assignments(protocol, candidate, directory)]
        result = paired_summary(cases, protocol['seeds'], protocol['controls'])
        result.update(protocol_sha256=runner.json_hash(protocol), candidate=candidate,
                      phase=protocol['phase'], scope=ledger.header['scope'],
                      total_occupied_attempt_seconds=sum(a['charged_seconds'] for a in ledger.attempts.values()))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'summary', 'score'))
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--protocol-sha256')
    parser.add_argument('--phase', choices=('development', 'confirmation'), default='development')
    parser.add_argument('--template', type=Path)
    parser.add_argument('--rows', type=int, default=488)
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--cap-seconds', type=float)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--case', help='Run one assigned ARM:SEED case')
    parser.add_argument('--resume-infrastructure-reason', help='One bounded interrupted-case resume; requires --case')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        preparation_start, start_boundary = PROCESS_START, 'case-process-entry'
        if args.case:
            starts = []
            for name, label in (('DUST_ALLOCATION_START_MONOTONIC', 'allocation-wrapper'),
                                ('DUST_CASE_START_MONOTONIC', 'case-dispatch')):
                if name in os.environ:
                    value = float(os.environ[name])
                    if not runner.finite(value) or value > time.monotonic():
                        raise ValueError('Invalid same-host monotonic allocation/case start')
                    starts.append((value, label))
            if starts:
                preparation_start, start_boundary = min(starts)
        if args.command == 'prepare':
            if args.toy == (args.template is not None):
                raise ValueError('Choose exactly one of --toy or --template')
            if args.cap_seconds is None:
                raise ValueError('A numeric --cap-seconds must be explicitly frozen')
            template = runner.toy_configuration() if args.toy else json.loads(args.template.read_text())
            template['cap_seconds'] = args.cap_seconds
            protocol = make_protocol(template, rows=args.rows, phase=args.phase)
            candidate = dict(batch_size=4, local_credit='exact')
            validate_candidate(candidate)
            args.candidate.parent.mkdir(parents=True, exist_ok=True)
            with args.candidate.open('x') as stream:
                json.dump(candidate, stream, sort_keys=True)
                stream.write('\n')
            write_seal(args.protocol, protocol)
            print(json.dumps(dict(protocol_sha256=runner.json_hash(protocol), candidate=candidate)))
            return
        if not args.protocol_sha256:
            raise ValueError('--protocol-sha256 is required in the locked scorer command')
        protocol = read_protocol(args.protocol, args.protocol_sha256, phase=args.phase)
        candidate = validate_candidate(json.loads(args.candidate.read_text()))
        directory = args.protocol.resolve().parent
        if args.command == 'run':
            if args.case:
                cases = [(arm, seed, config, output) for arm, seed, config, output in
                         assignments(protocol, candidate, directory) if f'{arm}:{seed}' == args.case]
                if len(cases) != 1:
                    raise ValueError('Unknown assigned case')
                arm, seed, config, output = cases[0]
                if args.dry_run:
                    result = dict(arm=arm, seed=seed, config=config, output=str(output))
                else:
                    result = execute_case(protocol, config, output, directory,
                                          resume_reason=args.resume_infrastructure_reason,
                                          preparation_start=preparation_start, start_boundary=start_boundary)
            else:
                if args.resume_infrastructure_reason:
                    raise ValueError('Infrastructure resume requires one explicit --case')
                result = run_campaign(protocol, candidate, directory, dry_run=args.dry_run,
                                      protocol_path=args.protocol.resolve(), candidate_path=args.candidate.resolve())
            print(json.dumps(result, allow_nan=False, indent=2))
            outcomes = result if isinstance(result, list) else [result]
            if not args.dry_run and any(row['status'] not in ('completed', 'capped') for row in outcomes):
                sys.exit(1)
        else:
            result = summarize(protocol, candidate, directory)
            if args.output:
                args.output.write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + '\n')
            if args.command == 'score':
                if result['metric'] is None or not math.isfinite(result['metric']):
                    raise ValueError('Required paired cases are incomplete or failed; no finite score')
                print(json.dumps(dict(metric=result['metric']), allow_nan=False))
            else:
                print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
