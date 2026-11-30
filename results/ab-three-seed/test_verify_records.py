import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from verify_records import compare_seeds, percentile, read_archive, selected_checkpoint, verify_campaign


class ArchiveTest(unittest.TestCase):
    def read_members(self, members):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / 'records.tar.gz'
            with tarfile.open(path, 'w:gz') as archive:
                for name, value in members:
                    member = tarfile.TarInfo(name)
                    if value is None:
                        member.type = tarfile.SYMTYPE
                        member.linkname = 'records.json'
                        archive.addfile(member)
                    else:
                        member.size = len(value)
                        archive.addfile(member, io.BytesIO(value))
            return read_archive(path, {'records.json'})

    def test_regular_member(self):
        self.assertEqual(self.read_members([('records.json', b'{}')]), {'records.json': b'{}'})

    def test_rejects_wrong_member_set_or_type(self):
        for members in ([], [('records.json', None)], [('records.json', b'{}'), ('../extra', b'{}')],
                        [('records.json', b'{}'), ('records.json', b'{}')]):
            with self.subTest(members=members):
                with self.assertRaises(ValueError):
                    self.read_members(members)


class ArithmeticTest(unittest.TestCase):
    records = [
        {'step': 0, 'val_loss': 7.0},
        {'step': 1, 'val_loss': 5.0},
        {'step': 2, 'val_loss': 5.0},
        {'step': 3, 'val_loss': 6.0},
    ]
    result = {'best_step': 1, 'best_val': 5.0, 'test_at_best_val': 5.25}

    def test_selects_first_tied_validation_minimum(self):
        self.assertEqual(selected_checkpoint(self.records, self.result), self.result)

    def test_rejects_test_association_with_wrong_step(self):
        with self.assertRaises(ValueError):
            selected_checkpoint(self.records, dict(self.result, best_step=2))

    def test_interpolates_percentiles(self):
        for fraction, expected in ((0.1, 1.6), (0.5, 5.5), (0.9, 8.7)):
            with self.subTest(fraction=fraction):
                self.assertAlmostEqual(percentile([9, 1, 3, 8], fraction), expected)

    def test_compares_within_seed_before_aggregating(self):
        seeds = [
            {'seed': seed, 'cases': {'fixed': {'metrics': {'training_seconds': control}},
                                   'adaptive': {'metrics': {'training_seconds': treatment}}}}
            for seed, control, treatment in ((42, 10, 5), (43, 20, 30), (44, 40, 20))
        ]
        comparison = compare_seeds(seeds, 'adaptive', 'fixed')
        self.assertEqual(comparison['delta'], {'training_seconds':
                         {'n': 3, 'mean': -5, 'sample_std': 15, 'minimum': -20, 'maximum': 10}})
        reduction = comparison['reduction_percent']['training_seconds']
        self.assertAlmostEqual(reduction['mean'], 50 / 3)
        self.assertAlmostEqual(reduction['sample_std'], 57.735026918962575)
        self.assertEqual((reduction['minimum'], reduction['maximum']), (-50, 50))


class CampaignEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.directory = Path(self.scratch.name) / 'campaign'
        source = Path(__file__).resolve().parent
        shutil.copytree(source, self.directory, ignore=shutil.ignore_patterns('__pycache__'))

    def refresh_checksum(self, name):
        checksum = hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
        inventory = self.directory / 'SHA256SUMS'
        lines = inventory.read_text().splitlines()
        inventory.write_text(''.join(f'{checksum}  {name}\n' if line.endswith(f'  {name}')
                                     else f'{line}\n' for line in lines))

    def test_accepts_complete_campaign(self):
        report = verify_campaign(self.directory)
        self.assertEqual((report['completed_cases'], report['updates']), (21, 1281))
        self.assertEqual(len(report['summary']['comparisons']), 4)
        self.assertAlmostEqual(report['resources']['failed_gpu_hours'], 5713 / 3600)
        self.assertAlmostEqual(report['resources']['replacement_gpu_hours'], 6524 / 3600)

    def test_rejects_missing_receipt_and_corrupt_archive(self):
        receipt = self.directory / 'checkpoints.json'
        saved = receipt.read_bytes()
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_campaign(self.directory)
        receipt.write_bytes(saved)

        name = 'campaign-records.tar.gz'
        with (self.directory / name).open('ab') as stream:
            stream.write(b'corrupt')
        self.refresh_checksum(name)
        with self.assertRaises(ValueError):
            verify_campaign(self.directory)

    def test_rejects_reindexed_mixed_checkpoint_receipt(self):
        path = self.directory / 'checkpoints.json'
        receipt = json.loads(path.read_bytes())
        receipt['cases'][0]['generator_sha256'] = receipt['cases'][-1]['generator_sha256']
        path.write_text(json.dumps(receipt))
        self.refresh_checksum(path.name)
        with self.assertRaises(ValueError):
            verify_campaign(self.directory)

    def assert_cli_rejects_reindexed_evidence(self, name):
        self.refresh_checksum(name)
        script = Path(__file__).with_name('verify_records.py')
        saved_audit = self.directory / 'independent-audit.json'
        original_audit = saved_audit.read_bytes()
        result = subprocess.run([sys.executable, '-B', str(script), str(self.directory)],
                                capture_output=True)
        self.assertEqual(result.returncode, 1, f'CLI accepted substituted {name}')
        self.assertEqual(result.stdout, b'')
        self.assertEqual(saved_audit.read_bytes(), original_audit)

    def test_rejects_reindexed_slurm_accounting(self):
        path = self.directory / 'slurm-accounting.txt'
        original = path.read_text()
        for label, changed in (
            ('elapsed only', original.replace('|1921|', '|2921|', 1)),
            ('elapsed and timestamps', original.replace('T22:59:52|1921|', 'T23:16:32|2921|')),
        ):
            with self.subTest(label=label):
                path.write_text(changed)
                self.assert_cli_rejects_reindexed_evidence(path.name)

    def test_rejects_reindexed_audit_log_with_duplicate_case(self):
        path = self.directory / 'job-14166896.log'
        path.write_text(path.read_text().replace('Verified full checkpoint 42 fixed\n',
                                                 'Verified full checkpoint 44 fixed\n', 1))
        self.assert_cli_rejects_reindexed_evidence(path.name)


if __name__ == '__main__':
    unittest.main()
