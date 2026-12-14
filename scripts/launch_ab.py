"""Launch an experiment campaign on one Insomnia L40S per seed."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

if __name__ == '__main__' and '--dry-run' in sys.argv[1:]:
    sys.dont_write_bytecode = True

from campaign_matrix import CAMPAIGN_SEEDS, DEFAULT_SEEDS, P1_SIGMA, data_files, validate_seeds

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def submission(batch, script, log, *args, dependency=None):
    command = ['sbatch', '--parsable', f'--output={batch / log}']
    if dependency is not None:
        command.append(f'--dependency=afterok:{dependency}')
    return [*command, str(batch / 'source' / 'scripts' / script), str(ROOT), str(batch), *args]


def submit(command, dry_run):
    print(shlex.join(command), flush=True)
    if dry_run:
        return 'DRYRUN'
    return subprocess.check_output(command, text=True).strip().split(';')[0]


def snapshot(batch, launch, *, allow_existing=True):
    if batch.exists():
        if not allow_existing:
            raise ValueError(f'{batch}: choose a new launch directory')
        if json.loads((batch / 'launch.json').read_text()) != launch:
            raise ValueError(f'{batch}: incompatible launch settings or source commit')
        return

    batch.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ab-launch-', dir=batch.parent) as stage:
        pending = Path(stage) / 'batch'
        source = pending / 'source'
        source.mkdir(parents=True)
        with tempfile.TemporaryFile() as archive:
            subprocess.run(['git', '-C', str(ROOT), 'archive', launch['commit']], stdout=archive, check=True)
            archive.seek(0)
            subprocess.run(['tar', '-x', '-C', str(source)], stdin=archive, check=True)
        (pending / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
        pending.rename(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--matrix', choices=CAMPAIGN_SEEDS, help='Use a sealed campaign plan.')
    parser.add_argument('--sigma-evidence', type=Path, help='Completed frozen sigma comparison directory.')
    parser.add_argument('--dry-run', action='store_true', help='Print the matrix and shell-safe commands.')
    args = parser.parse_args()
    batch = (args.output or ROOT / f'runs/ab-gpu-{datetime.now():%Y%m%d-%H%M%S}').resolve()
    defaults = CAMPAIGN_SEEDS.get(args.matrix, DEFAULT_SEEDS)
    seeds = list(defaults) if args.seeds is None else args.seeds

    try:
        evidence = None
        if args.matrix == P1_SIGMA:
            from ab_experiment import read_sigma_evidence

            if args.sigma_evidence is None:
                raise ValueError('P1 requires --sigma-evidence')
            evidence = read_sigma_evidence(args.sigma_evidence)
            if evidence['mode'] == 'cuda':
                raise ValueError('The Slurm launcher requests L40S GPUs. Prepare and run directly for other GPUs.')
            if not args.dry_run and evidence['decision'] != 'pass':
                raise ValueError('Native P1 training requires a passing frozen gate')
        elif args.sigma_evidence is not None:
            raise ValueError('--sigma-evidence requires the p1-sigma matrix')
        if args.matrix is None:
            validate_seeds(seeds)
        elif tuple(seeds) != defaults:
            raise ValueError(f'{args.matrix} fixes the seeds to {list(defaults)}')
        if args.dry_run:
            from ab_experiment import selected_plan

            toy_preview = evidence is not None and evidence['mode'] == 'cpu-toy'
            plan = selected_plan(toy_preview, args.seeds, matrix=args.matrix, sigma_evidence=evidence)
            seeds = plan['seeds']
            print(json.dumps(plan, indent=2))
        else:
            if shutil.which('sbatch') is None:
                raise ValueError('Run this command on an Insomnia login node')
            if git('status', '--porcelain'):
                raise ValueError('Commit changes before launching a source snapshot')
            required = [f'data/{name}' for name in (*data_files(args.matrix), 'manifest.json')]
            required.append('.venv/baseline-cu128/bin/python' if args.matrix
                            else '.venv/wheelhouse-cu128/wheels.ready')
            for name in required:
                if not (ROOT / name).is_file():
                    raise ValueError(f'Missing {name}')
            launch = dict(commit=git('rev-parse', 'HEAD'), seeds=seeds)
            if args.matrix is not None:
                launch['matrix'] = args.matrix
            if evidence is not None:
                from ab_experiment import validate_sigma_promotion, verified_data

                validate_sigma_promotion(evidence, verified_data(ROOT / 'data', args.matrix), launch['commit'])
                launch['sigma_evidence'] = evidence
                launch['sigma_evidence_directory'] = str(args.sigma_evidence.resolve())
            snapshot(batch, launch)

        setup = None
        if args.dry_run or not (batch / 'environment.ready').is_file():
            track = f'ab-{args.matrix}' if args.matrix else 'ab'
            setup = submit(submission(batch, 'setup_baseline_gpu.sbatch', 'setup-%j.log', track), args.dry_run)
        for seed in seeds:
            if not args.dry_run:
                (batch / f'seed-{seed}').mkdir(exist_ok=True)
            submit(submission(batch, 'ab_gpu.sbatch', f'seed-{seed}/job-%j.log', str(seed),
                              dependency=setup), args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
