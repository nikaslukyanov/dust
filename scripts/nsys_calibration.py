"""Pair an ordinary DUST calibration with a separate Nsight Systems estimate."""
import json
import math
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__' and '--dry-run' in sys.argv[1:]:
    sys.dont_write_bytecode = True

from ab_experiment import write_json
from gpu_diagnostics import ROOT, diagnostic_arguments, diagnostic_plan, error_details, parse_args
from verify_data import sha256


def paired_plan(args, output):
    plan = diagnostic_plan(args)
    shared = [*diagnostic_arguments(plan), '--data-dir', plan['data_dir']]
    diagnostic = [sys.executable, str(ROOT / 'scripts/gpu_diagnostics.py')]
    capture = str(output / 'capture')
    nsys = str(args.nsys.resolve())
    return dict(calibration=plan, commands=dict(
        version=[nsys, '--version'],
        ordinary=[*diagnostic, 'calibrate', '--output', str(output / 'ordinary'), *shared],
        profile=[nsys, 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                 '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--output', capture,
                 *diagnostic, 'capture-nsys', '--output', capture, *shared],
        export=[nsys, 'export', '--type=sqlite', '--output', str(output / 'capture.sqlite'),
                str(output / 'capture.nsys-rep')],
        reduce=[sys.executable, '-S', str(ROOT / 'scripts/summarize_trace.py'),
                '--nsys-sqlite', str(output / 'capture.sqlite'), '--output', str(output / 'trace-summary.json')],
    ))


def execute(output, name, argv):
    directory = output / 'commands'
    receipt_path = directory / f'{name}.json'
    stdout, stderr = (directory / f'{name}.{stream}' for stream in ('stdout', 'stderr'))
    receipt = dict(argv=argv, cwd=str(Path.cwd()), returncode=None,
                   stdout=str(stdout.relative_to(output)), stderr=str(stderr.relative_to(output)))
    write_json(receipt_path, receipt)
    try:
        with stdout.open('xb') as logs, stderr.open('xb') as errors:
            completed = subprocess.run(argv, stdout=logs, stderr=errors, check=False)
        receipt['returncode'] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f'{name} exited with status {completed.returncode}. See {stderr}')
    except (OSError, RuntimeError, KeyboardInterrupt) as error:
        receipt['error'] = error_details(error)
        raise
    finally:
        write_json(receipt_path, receipt)


def require_artifact(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Missing or empty artifact: {path}')


def read_completed(directory, *, command, collector):
    manifest = json.loads((directory / 'manifest.json').read_text())
    result = json.loads((directory / 'result.json').read_text())
    if result['status'] != 'complete':
        raise ValueError(f'{directory}: {command} result is {result["status"]}')
    if (manifest['command'] != command or result['command'] != command or manifest['mode'] != 'l40s'
            or manifest['execution']['collector'] != collector):
        raise ValueError(f'{directory}: unexpected command, device mode, or collector')
    model_hash = manifest['model_state']['sha256']
    if not model_hash or model_hash != result['model_state_sha256_after']:
        raise ValueError(f'{directory}: frozen model hash mismatch')
    return manifest, result


def paired_evidence(ordinary, captured, options):
    ordinary_manifest, ordinary_result = ordinary
    capture_manifest, capture_result = captured
    for field in ('source', 'runtime', 'data', 'model_state', 'config', 'seed', 'recipes', 'options'):
        if ordinary_manifest[field] != capture_manifest[field]:
            raise ValueError(f'Capture {field} does not match ordinary calibration')
    if ordinary_manifest['options'] != options:
        raise ValueError('Diagnostic options do not match the requested calibration')
    execution = [{key: value for key, value in manifest['execution'].items() if key != 'collector'}
                 for manifest in (ordinary_manifest, capture_manifest)]
    if execution[0] != execution[1]:
        raise ValueError('Capture execution does not match ordinary calibration')
    calibration = ordinary_result['calibration']
    capture = capture_result['capture_nsys']
    rng_hash = calibration['pre_capture_rng_sha256']
    if not rng_hash or rng_hash != capture['pre_capture_rng_sha256']:
        raise ValueError('Capture perturbation RNG state does not match ordinary calibration')
    if (capture['estimate_validated'] is not True or not math.isfinite(capture['clean_loss'])
            or capture['replayed_estimates'] != options['warmup'] + options['repeats']):
        raise ValueError('Captured estimate or prelude did not validate')
    timing = calibration['ordinary_timing']
    for clock, median in (('host_ms', 'host_median_ms'), ('cuda_event_ms', 'gpu_median_ms')):
        if (len(timing[clock]) != options['repeats']
                or not all(math.isfinite(ms) and ms > 0 for ms in [*timing[clock], timing[median]])):
            raise ValueError(f'Expected {options["repeats"]} positive ordinary samples in {clock}')
    return timing


def capture_observation(summary, timing):
    windows = summary['windows']
    if summary['status'] != 'complete' or len(windows) != 1:
        raise ValueError(f'Incomplete Nsight trace. See trace-summary.json. {summary["reasons"]}')
    window, = windows
    if (window['scope'] != 'estimate_window' or window['duration_ns'] <= 0
            or window['status'] != 'complete' or len(window['devices']) != 1):
        raise ValueError('Expected one complete Nsight estimate window on one GPU')
    drain = window['final_device_drain']
    if drain['reason'] is not None or drain.get('api_return_value') != 0:
        raise ValueError(f'Incomplete Nsight final device drain. See trace-summary.json. {drain["reason"]}')
    elapsed_ns = window['duration_ns']
    return dict(
        trace_summary='trace-summary.json', estimate_window_ns=elapsed_ns,
        estimate_window_over_ordinary_host_median=elapsed_ns / 1e6 / timing['host_median_ms'],
        estimate_window_over_ordinary_cuda_event_median=elapsed_ns / 1e6 / timing['gpu_median_ms'],
        timing_scope='The Nsight window includes profiler overhead and the final device drain. '
                     'Ordinary host and CUDA event clocks have different boundaries. '
                     'Host API durations describe CPU work and can overlap GPU activity. '
                     'A hardware bottleneck requires separate evidence.',
        split_readout_scope='Split accumulation runs inside the estimate. '
                            'The separate split statistics host readout is outside the estimate.',
        sdpa_backend=None, modeled_comparison=None,
    )


def run(output, plan):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'commands').mkdir()
    write_json(output / 'plan.json', plan)
    commands = plan['commands']
    execute(output, 'version', commands['version'])
    version = (output / 'commands/version.stdout').read_text().strip()
    if not version:
        raise ValueError('Nsight Systems did not report its version')
    execute(output, 'ordinary', commands['ordinary'])
    ordinary = read_completed(output / 'ordinary', command='calibrate', collector='kineto')
    for name in ('trace.json', 'trace-summary.json', 'comparison.json', 'profile.txt'):
        require_artifact(output / 'ordinary' / name)
    execute(output, 'profile', commands['profile'])
    require_artifact(output / 'capture.nsys-rep')
    capture = read_completed(output / 'capture', command='capture-nsys', collector='nsight-systems')
    options = plan['calibration']['options']
    timing = paired_evidence(ordinary, capture, options)
    execute(output, 'export', commands['export'])
    require_artifact(output / 'capture.sqlite')
    execute(output, 'reduce', commands['reduce'])
    summary = json.loads((output / 'trace-summary.json').read_text())
    observation = capture_observation(summary, timing)
    artifacts = {path.relative_to(output).as_posix(): sha256(path)
                 for path in sorted(output.rglob('*')) if path.is_file()}
    if summary['input']['sha256'] != artifacts['capture.sqlite']:
        raise ValueError('Nsight SQLite changed during reduction')
    write_json(output / 'completion.json', dict(
        schema_version=1, status='complete', case=options['case'], nsys_version=version,
        ordinary_timing=timing, capture=observation, artifacts_sha256=artifacts,
    ))


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv, paired=True)
    output = args.output.resolve()
    plan = paired_plan(args, output)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    try:
        run(output, plan)
        return 0
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
