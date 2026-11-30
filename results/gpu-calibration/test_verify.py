import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import verify
from trace_audit import Event, occupancy, owning_api


class CalibrationAuditTests(unittest.TestCase):
    def test_five_samples_use_interpolated_timing_quantiles(self):
        actual = verify.timing_quantiles([8, 2, 1, 4, 3])
        self.assertEqual(actual, {'median': 3, 'p10': 1.4, 'p90': 6.4, 'range': [1, 8]})

    def test_overlaps_are_counted_once_and_touching_intervals_have_no_gap(self):
        total, partition, gaps = occupancy([
            (0, 6, 'kernel'), (2, 5, 'kernel'), (4, 8, 'memory'),
            (8, 9, 'memory'), (11, 13, 'memory'),
        ])
        self.assertEqual((total, partition, gaps), (11, {'kernel': 4, 'overlap': 2, 'memory': 5}, [2]))

    def test_issue_ownership_uses_same_thread_enclosure(self):
        outer = Event(0, 0, 9, 1, 1, 'cuda_runtime', 'cudaLaunchKernel', {})
        inner = Event(1, 2, 4, 1, 1, 'cuda_driver', 'cuLaunchKernel', {})
        self.assertEqual(owning_api([inner, outer]), outer)
        with self.assertRaisesRegex(ValueError, 'ambiguous CUDA issuer'):
            owning_api([inner._replace(tid=2), outer])

    def test_refreshed_inventory_cannot_substitute_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = json.loads((verify.EVIDENCE / 'identity.json').read_text())
            identity['files']['stock/result.json']['sha256'] = '0' * 64
            (root / 'identity.json').write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, 'pinned inventory'):
                verify.read_inventory(root)

    def test_accounting_has_its_own_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            accounting = (verify.EVIDENCE / 'packaging/slurm-accounting.txt').read_text()
            (root / 'slurm-accounting.txt').write_text(accounting.replace('12|64G', '8|64G', 1))
            with self.assertRaisesRegex(ValueError, 'slurm-accounting.txt'):
                verify.check_accounting(root)

    def test_missing_case_is_rejected_before_reading_traces(self):
        inventory = verify.read_inventory(verify.EVIDENCE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for member in inventory['files']:
                if member.startswith('stock/'):
                    continue
                path = root / (member + '.gz' if Path(member).name in verify.COMPRESSED else member)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with self.assertRaisesRegex(ValueError, 'missing or unexpected capture files'):
                verify.check_capture(root, inventory)

    def test_manifest_from_another_case_is_rejected(self):
        inventory = verify.read_inventory(verify.EVIDENCE)
        manifest = verify.EVIDENCE / 'capture/matched/manifest.json'
        with self.assertRaisesRegex(ValueError, 'manifest.json'):
            verify.verify_member(manifest, inventory['files']['stock/manifest.json'])

    def test_member_digest_applies_to_original_gzip_payload(self):
        original = b'{"traceEvents": []}\n'
        expected = {'bytes': len(original), 'sha256': sha256(original).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.json.gz'
            path.write_bytes(gzip.compress(original, mtime=0))
            verify.verify_member(path, expected)
            path.write_bytes(gzip.compress(original.replace(b'[]', b'{}'), mtime=0))
            with self.assertRaisesRegex(ValueError, 'trace.json.gz'):
                verify.verify_member(path, expected)
            path.write_bytes(gzip.compress(original, mtime=0)[:-3])
            with self.assertRaisesRegex(ValueError, 'trace.json.gz'):
                verify.verify_member(path, expected)


if __name__ == '__main__':
    unittest.main()
