"""Apply a locked paired quality protocol to an explicit roster of diagnostic outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from ab_experiment import ROOT, write_json
from quality_protocol import QualityRun, compare_quality
from verify_data import sha256


def read_json(path):
    def reject_constant(value):
        raise ValueError(f'{path}: nonfinite JSON value {value}')

    content = path.read_bytes()
    return json.loads(content, parse_constant=reject_constant), hashlib.sha256(content).hexdigest()


def read_quality_run(directory, case, checkpoint, batch):
    manifest, manifest_sha = read_json(directory / 'manifest.json')
    result, result_sha = read_json(directory / 'result.json')
    receipt, receipt_sha = read_json(directory / 'receipt.json')
    if receipt['schema_version'] != 1:
        raise ValueError(f'{directory}: expected a schema-1 quality receipt')
    if receipt['manifest_sha256'] != manifest_sha or result.get('manifest_sha256') != manifest_sha:
        raise ValueError(f'{directory}: manifest hash differs from the completed run')
    if receipt['result_sha256'] != result_sha:
        raise ValueError(f'{directory}: result hash differs from the completed run')
    return (QualityRun(case, checkpoint, batch, manifest, result),
            dict(manifest_sha256=manifest_sha, result_sha256=result_sha, receipt_sha256=receipt_sha))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True, help='Checksum recorded before held-out evaluation.')
    parser.add_argument('--roster', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f'{args.output}: choose a new report path')
        protocol, protocol_sha = read_json(args.protocol)
        if protocol_sha != args.protocol_sha256:
            raise ValueError('Protocol checksum differs from the locked checksum')
        common = protocol['common']
        locked_source = common['source']['files']
        sources = ['new_implementation/quality_protocol.py', 'scripts/compare_quality.py']
        gpu_source = 'new_implementation/native_gpu.py'
        if 'expected_gpu' in common or gpu_source in locked_source:
            sources.append(gpu_source)
        for path in sources:
            if locked_source.get(path) != sha256(ROOT / path):
                raise ValueError(f'{path}: comparison source differs from the protocol')
        roster, roster_sha = read_json(args.roster)
        runs, artifacts = [], []
        for entry in roster:
            directory = (args.roster.parent / entry['directory']).resolve()
            run, hashes = read_quality_run(directory, entry['case'], entry['checkpoint'], entry['batch'])
            runs.append(run)
            artifacts.append(dict(**entry, **hashes))
        report = compare_quality(protocol, runs)
        write_json(args.output, dict(**report, protocol_sha256=protocol_sha, roster_sha256=roster_sha,
                                     artifacts=artifacts))
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1
    print(f'{report["decision"]} ({args.output})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
