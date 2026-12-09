"""Drive the verifier against the archived CPU evidence and corrupted copies."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify_frozen import digest, read

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
ARCHIVE = HERE / 'cpu-proof/runs/frozen-public'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify(folder):
    return subprocess.run([sys.executable, '-B', str(HERE / 'verify_frozen.py'), '--source', str(SOURCE),
                           '--run', str(folder), '--cpu-archive', '--output', str(folder.parent / 'report.json')],
                          capture_output=True, text=True)


class ArchivedCLI(unittest.TestCase):
    def test_complete_archive(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            run = Path(directory) / 'run'
            shutil.copytree(ARCHIVE, run)
            proc = verify(run)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = read(run.parent / 'report.json')
            self.assertTrue(report['verified'])
            self.assertEqual(report['decision'], 'inconclusive')
            self.assertEqual(report['actual_cost_by_role']['heldout']['estimates'], 90)
            self.assertEqual(report['actual_cost_by_role']['heldout_warmups']['estimates'], 18)
            self.assertEqual(report['discarded_attempts'], 1)

    def test_missing_and_duplicate_artifacts_fail(self):
        for mutation in ('missing', 'duplicate', 'corrupt'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(dir=HERE) as directory:
                run = Path(directory) / 'run'
                shutil.copytree(ARCHIVE, run)
                roster = read(run / 'roster.json')
                result = run / roster[0]['directory'] / 'result.json'
                if mutation == 'missing':
                    result.unlink()
                elif mutation == 'duplicate':
                    write(run / 'roster.json', roster + roster[:1])
                else:
                    result.write_text('{corrupt json')
                proc = verify(run)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn('Public integrity reader failed', proc.stderr)
                self.assertFalse(read(run.parent / 'report.json')['verified'])

    def test_rehashed_wrong_raw_error_fails_independent_math(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            run = Path(directory) / 'run'
            shutil.copytree(ARCHIVE, run)
            case = run / read(run / 'roster.json')[0]['directory']
            result = read(case / 'result.json')
            result['quality']['populations'][0]['samples'][0]['per_matrix'][
                'transformer.h.0.mlp.c_fc.weight']['squared_error'] *= 2
            write(case / 'result.json', result)
            receipt = read(case / 'receipt.json')
            receipt['result_sha256'] = digest(case / 'result.json')
            write(case / 'receipt.json', receipt)
            completion = read(case.parent / 'complete.json')
            for name in ('result', 'receipt'):
                completion[f'{case.name}/{name}.json'] = digest(case / f'{name}.json')
            write(case.parent / 'complete.json', completion)
            (run / 'summary.json').unlink()
            public = subprocess.run([sys.executable, '-B', str(SOURCE / 'scripts/sigma_experiment.py'),
                                     'summarize', '--output', str(run)], capture_output=True, text=True)
            self.assertEqual(public.returncode, 0, public.stderr)
            independent = verify(run)
            self.assertNotEqual(independent.returncode, 0)
            self.assertIn('relative_squared_error', independent.stderr)
            self.assertFalse(read(run.parent / 'report.json')['verified'])


if __name__ == '__main__':
    unittest.main()
