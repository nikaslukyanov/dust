from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


DIRECTORY = Path(__file__).resolve().parent


class ArithmeticTest(unittest.TestCase):
    def test_first_validation_minimum_and_percentiles(self):
        from verify_archive import percentile, selected_validation

        rows = [dict(step=step, val_loss=loss) for step, loss in enumerate((7, 5, 5, 6))]
        self.assertEqual(selected_validation(rows), (1, 5))
        for q, expected in ((0.1, 1.6), (0.5, 5.5), (0.9, 8.7)):
            self.assertAlmostEqual(percentile([9, 1, 3, 8], q), expected)

    def test_cached_suffix_work_under_both_attention_conventions(self):
        from verify_archive import update_work

        settings = dict(batch_size=1, world=1, model=dict(sequence_len=4, n_layer=2, n_embd=2,
                        n_head=1, n_kv_head=1, vocab_size=256, window_pattern='SSS'))
        recipe = dict(writers=[2, 4], hidden=[4, 2], hubs=[2, 2], embedding=2,
                      head=2, local=dict(q=2, ve=2))
        # Needed block costs are 456 and 464. Dense blocks each cost 512.
        # Each direct layer has eight draws and every draw pays the 4096-FLOP head.
        expected = dict(draws=34, population=18, direct_forwards=18, flops=180800,
                        flops_executed=184448, forward_equivalents=180800 / 5016)
        self.assertEqual(update_work(recipe, settings), expected)

    def test_pairs_costs_within_seed_before_aggregating(self):
        from verify_archive import paired_comparison

        treatment = {81: dict(training_seconds=5), 82: dict(training_seconds=30)}
        control = {81: dict(training_seconds=10), 82: dict(training_seconds=20)}
        paired = paired_comparison(treatment, control)
        self.assertEqual(paired['seeds'], [
            dict(seed=81, delta=dict(training_seconds=-5), reduction_percent=dict(training_seconds=50)),
            dict(seed=82, delta=dict(training_seconds=10), reduction_percent=dict(training_seconds=-50)),
        ])
        self.assertEqual(paired['delta']['training_seconds']['mean'], 2.5)
        self.assertAlmostEqual(paired['delta']['training_seconds']['sample_std'], 10.606601717798213)
        self.assertEqual(paired['reduction_percent']['training_seconds']['mean'], 0)


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from verify_archive import read_evidence

        cls.members = read_evidence(DIRECTORY)

    def check_manifest_mutation(self, change, message):
        from verify_archive import verify_evidence

        members = self.members.copy()
        manifest = json.loads(members['compact/manifest.json'])
        change(manifest)
        members['compact/manifest.json'] = json.dumps(manifest).encode()
        with self.assertRaisesRegex(ValueError, message):
            verify_evidence(members)

    def test_rejects_missing_and_duplicate_cases_and_seeds(self):
        for key, message in (('cases', 'case roster'), ('runs', 'seed roster')):
            for operation in ('missing', 'duplicate'):
                with self.subTest(key=key, operation=operation):
                    def change(manifest):
                        rows = manifest[key]
                        if operation == 'missing':
                            rows.pop()
                        else:
                            rows[-1] = rows[0]
                    self.check_manifest_mutation(change, message)

    def test_rejects_mismatched_controls(self):
        def change(manifest):
            cases = {case['name']: case for case in manifest['cases']}
            cases['b256-uniform']['control'] = 'b128-tilted'
        self.check_manifest_mutation(change, 'control')

    def check_history_mutation(self, change, message):
        from verify_archive import verify_history

        path = 'compact/seed-81/variance-update-i4/'
        config = json.loads(self.members[path + 'config.json'])
        rows = [json.loads(line) for line in self.members[path + 'metrics.jsonl'].splitlines()]
        result = json.loads(self.members[path + 'result.json'])
        change(rows, result)
        result['history'] = [dict(step=0, val_loss=rows[0]['val_loss']), *rows[1:]]
        with self.assertRaisesRegex(ValueError, message):
            verify_history(config, rows, result)

    def test_rejects_invalid_history(self):
        mutations = (
            (lambda rows, _: rows.pop(5), 'steps'),
            (lambda rows, _: rows.__setitem__(5, deepcopy(rows[4])), 'steps'),
            (lambda rows, _: rows[1].update(test_at_best_val=0.0), 'test'),
            (lambda rows, _: rows[1].update({'test.pt': 0.0}), 'test'),
            (lambda rows, _: rows[2].update(train_loss=-1), 'train_loss'),
            (lambda rows, _: rows[2].update(step_gpu_ms=float('inf')), 'step_gpu_ms'),
            (lambda rows, _: rows[2].update(elapsed_seconds=float('inf')), 'elapsed_seconds'),
            (lambda rows, _: rows[2].update(flops=rows[2]['flops'] + 256), 'flops'),
            (lambda rows, _: rows[2].update(flops_executed=rows[2]['flops_executed'] + 2), 'flops_executed'),
            (lambda rows, _: rows[3].update(allocation_noise={}, allocation_agreement={}), 'interval'),
            (lambda rows, _: rows[5].pop('allocation'), 'previous decision'),
            (lambda rows, _: rows[2].update(allocation=None), 'previous decision'),
            (lambda rows, _: rows[2]['phase_seconds'].update(clean=0.0), 'phase_seconds'),
            (lambda rows, _: rows[5]['allocation']['hubs'].__setitem__(0, 6), 'policy'),
            (lambda rows, _: rows[5]['allocation']['writers'].__setitem__(0, 3), 'minimum or quantum'),
            (lambda _, result: result['timing'].update(gpu_median_ms=0), 'gpu_median_ms'),
            (lambda _, result: result.update(best_step=14), 'first validation minimum'),
        )
        for change, message in mutations:
            with self.subTest(message=message):
                self.check_history_mutation(change, message)

    def test_rejects_incompatible_checkpoint_receipts(self):
        from verify_archive import verify_evidence

        mutations = (
            (lambda cases: cases.pop(), 'checkpoint roster'),
            (lambda cases: cases[-1].update(seed=81), 'checkpoint roster'),
            (lambda cases: cases[0].update(receipt_sha256='0' * 64), 'completion receipt'),
            (lambda cases: cases[0]['checksums'].update({'state.pt': '0' * 64}), 'completion receipt'),
            (lambda cases: cases[0]['fingerprint'].update(metadata_sha256='0' * 64), 'fingerprint'),
            (lambda cases: cases[0]['optimizer_momentum_indices'].pop(), 'momentum'),
            (lambda cases: cases[7]['next_recipe'].update(embedding=8), 'policy draw budget'),
        )
        for change, message in mutations:
            with self.subTest(message=message):
                members = self.members.copy()
                audit = json.loads(members['checkpoints.json'])
                change(audit['cases'])
                members['checkpoints.json'] = json.dumps(audit).encode()
                with self.assertRaisesRegex(ValueError, message):
                    verify_evidence(members)


class StandaloneTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name) / 'copy'
        shutil.copytree(DIRECTORY, self.directory, ignore=shutil.ignore_patterns('__pycache__'))

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, '-OB', str(self.directory / 'verify_archive.py'), *args],
            cwd=self.directory.parent, capture_output=True,
        )

    def test_standalone_cli_reproduces_both_summaries_without_writes(self):
        import tarfile

        def snapshot():
            return {item.name: (sha256(item.read_bytes()).digest(), item.stat().st_mtime_ns)
                    for item in self.directory.iterdir() if item.is_file()}

        before = snapshot()
        output = self.invoke()
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(output.stdout, (self.directory / 'paired-summary.json').read_bytes())
        report = json.loads(output.stdout)
        self.assertEqual((report['cases'], report['updates'], report['validation_records']), (30, 480, 300))
        self.assertEqual(len(report['comparisons']), 13)
        self.assertEqual(report['draws_per_update'], dict(head=1024, local=328, scalars=8, B128=1488, B256=1616))
        self.assertIn('final_val', report['comparisons'][0]['delta'])

        output = self.invoke('--official-summary', str(self.directory))
        self.assertEqual(output.returncode, 0, output.stderr)
        with tarfile.open(self.directory / 'evidence.tar.gz') as archive:
            self.assertEqual(output.stdout, archive.extractfile('summary.json').read())
        self.assertEqual(snapshot(), before)

    def test_rejects_changed_inventory_even_under_optimization(self):
        inventory = self.directory / 'SHA256SUMS'
        inventory.write_bytes(inventory.read_bytes() + b'\n')
        output = self.invoke()
        self.assertEqual(output.returncode, 1)
        self.assertIn(b'inventory', output.stderr)
        self.assertEqual(output.stdout, b'')

    def test_rejects_substituted_originals_even_after_resealing(self):
        inventory = self.directory / 'SHA256SUMS'
        original_inventory = inventory.read_text()
        for name in ('evidence.tar.gz', 'source.tar.gz'):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b'changed')
                checksum = sha256(path.read_bytes()).hexdigest()
                inventory.write_text(''.join(f'{checksum}  {name}\n' if row.endswith(f'  {name}')
                                             else f'{row}\n' for row in original_inventory.splitlines()))
                output = self.invoke()
                self.assertEqual(output.returncode, 1)
                self.assertIn(b'inventory', output.stderr)
                self.assertEqual(output.stdout, b'')
                path.write_bytes(original)

    def test_rejects_changed_original_under_pinned_inventory(self):
        path = self.directory / 'source.tar.gz'
        path.write_bytes(path.read_bytes() + b'changed')
        output = self.invoke()
        self.assertEqual(output.returncode, 1)
        self.assertIn(b'source.tar.gz', output.stderr)
        self.assertEqual(output.stdout, b'')


if __name__ == '__main__':
    unittest.main()
