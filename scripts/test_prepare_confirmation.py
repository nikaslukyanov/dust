import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.prepare_confirmation import prepare_confirmation


class Tokenizer:
    def token_to_id(self, token):
        return 0

    def encode(self, text):
        return SimpleNamespace(ids=[int(text)] * 2048)


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / 'original'
        self.original.mkdir()
        self.output = self.root / 'confirmation'
        self.source = dict(corpus='HuggingFaceFW/fineweb', subset='sample-10BT',
                           revision='a' * 40, tokenizer_sha256='b' * 64)
        self.plan = dict(skipped_documents=1, training_tokens=4098, held_out_tokens=2049, held_out_sequences=1,
                         train_sequences={'1M': 1, '10M': 2})
        files = {}
        for name, values in [('train_1M.pt', [1]), ('train_10M.pt', [1, 2]),
                             ('val.pt', [3]), ('test.pt', [4])]:
            rows = torch.tensor([[0] + [value] * 2048 for value in values], dtype=torch.int32)
            path = self.original / name
            torch.save(rows, path)
            files[name] = dict(sequences=len(rows), prediction_tokens=len(rows) * 2048,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest = {key: self.source[key] for key in ('corpus', 'subset', 'tokenizer_sha256')}
        manifest.update(skipped_documents=1, files=files)
        (self.original / 'manifest.json').write_text(json.dumps(manifest))

    def prepare(self, values=(9, 1, 2, 3, 4, 5), **kwargs):
        return prepare_confirmation(iter({'text': str(value)} for value in values), Tokenizer(),
                                    self.original, self.output, self.source, sequences=1,
                                    plan=self.plan, **kwargs)

    def test_known_fresh_selection_and_provenance(self):
        receipt = self.prepare((9, 1, 2, 3, 4, 3, 5))
        rows = torch.load(self.output / 'confirmation.pt', weights_only=True)
        self.assertEqual(rows.tolist(), [[0] + [5] * 2048])
        self.assertEqual(receipt['boundaries']['confirmation'], [5, 7])
        self.assertEqual(receipt['duplicate_documents_skipped'], 1)
        self.assertEqual(receipt['documents'][6]['sha256'], hashlib.sha256(b'5').hexdigest())
        self.assertIn('not recorded', receipt['historical_revision'])
        self.assertEqual(self.prepare(values=()), receipt)

    def test_deterministic_and_completed_reuse(self):
        receipt = self.prepare()
        self.assertEqual(self.prepare(values=()), receipt)
        first_digest = receipt['confirmation']['tensor_sha256']
        self.output = self.root / 'other'
        self.assertEqual(self.prepare()['confirmation']['tensor_sha256'], first_digest)

    def test_source_mismatch(self):
        self.source['tokenizer_sha256'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'tokenizer_sha256'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_existing_split_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'val.pt.*replay'):
            self.prepare((9, 1, 2, 8, 4, 5))
        self.assertFalse(self.output.exists())

    def test_missing_declared_original_rejected(self):
        (self.original / 'train_10M.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'missing original'):
            self.prepare()

    def test_partial_output_rejected(self):
        self.output.mkdir()
        (self.output / 'confirmation.pt').write_bytes(b'partial')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.prepare()

    def test_reuse_rejects_changed_source_or_corrupt_tensor(self):
        self.prepare()
        self.source['revision'] = 'c' * 40
        with self.assertRaisesRegex(ValueError, 'source'):
            self.prepare()
        self.source['revision'] = 'a' * 40
        (self.output / 'confirmation.pt').write_bytes(b'partial')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.prepare()

    def test_incomplete_receipt_rejected(self):
        self.prepare()
        path = self.output / 'receipt.json'
        receipt = json.loads(path.read_text())
        del receipt['documents']
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.prepare()

    def test_truncated_document_receipt_rejected(self):
        self.prepare()
        path = self.output / 'receipt.json'
        receipt = json.loads(path.read_text())
        receipt['documents'].pop()
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.prepare()

    def assert_receipt_rejected(self, mutate):
        self.prepare()
        path = self.output / 'receipt.json'
        receipt = json.loads(path.read_text())
        mutate(receipt)
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'receipt|provenance|original'):
            self.prepare(values=())

    def test_reuse_rejects_missing_selection_flags(self):
        self.assert_receipt_rejected(lambda r: [d.pop('selected') for d in r['documents']])

    def test_reuse_rejects_false_confirmation_selection(self):
        self.assert_receipt_rejected(lambda r: r['documents'][-1].update(selected=False))

    def test_reuse_rejects_wrong_duplicate_count(self):
        self.assert_receipt_rejected(lambda r: r.update(duplicate_documents_skipped=999))

    def test_reuse_rejects_wrong_original_tensor_identity(self):
        self.assert_receipt_rejected(
            lambda r: r['verified_originals']['val.pt'].update(tensor_sha256='0' * 64))

    def test_reuse_rejects_wrong_confirmation_token_count(self):
        self.assert_receipt_rejected(lambda r: r['confirmation'].update(prediction_tokens=0))

    def test_reuse_rejects_wrong_skip_boundary(self):
        def corrupt(receipt):
            receipt['boundaries']['skip'] = [0, 0]
            receipt['boundaries']['train'] = [0, 3]
            receipt['documents'][0]['phase'] = 'train'
        self.assert_receipt_rejected(corrupt)

    def test_reuse_rejects_wrong_historical_revision(self):
        self.assert_receipt_rejected(lambda r: r.update(historical_revision='a' * 40))

    def test_reuse_rejects_wrong_confirmation_sequence_count(self):
        self.assert_receipt_rejected(lambda r: r['confirmation'].update(sequences=2))

    def test_reuse_rejects_malformed_boundary(self):
        self.assert_receipt_rejected(lambda r: r['boundaries'].update(train=None))

    def test_reuse_rejects_non_boolean_selection(self):
        self.assert_receipt_rejected(lambda r: r['documents'][-1].update(selected=1))

    def test_unsaved_training_pool_suffix_is_excluded(self):
        (self.original / 'train_10M.pt').unlink()
        path = self.original / 'manifest.json'
        manifest = json.loads(path.read_text())
        del manifest['files']['train_10M.pt']
        path.write_text(json.dumps(manifest))
        receipt = self.prepare((9, 1, 2, 3, 4, 2, 5))
        rows = torch.load(self.output / 'confirmation.pt', weights_only=True)
        self.assertEqual(rows[0, 1].item(), 5)
        self.assertEqual(receipt['duplicate_documents_skipped'], 1)

    def test_unpinned_revision_rejected(self):
        self.source['revision'] = 'main'
        with self.assertRaisesRegex(ValueError, 'pinned'):
            self.prepare()

    def test_insufficient_replay_stream(self):
        with self.assertRaisesRegex(ValueError, 'insufficient.*train'):
            self.prepare((9, 1))
        self.assertFalse(self.output.exists())

    def test_insufficient_stream(self):
        with self.assertRaisesRegex(ValueError, 'insufficient.*confirmation'):
            self.prepare((9, 1, 2, 3, 4, 4))
        self.assertFalse(self.output.exists())

    def test_duplicate_within_confirmation_is_skipped(self):
        receipt = prepare_confirmation(iter({'text': str(v)} for v in (9, 1, 2, 3, 4, 5, 5, 6)),
                                       Tokenizer(), self.original, self.output, self.source,
                                       sequences=2, plan=self.plan)
        rows = torch.load(self.output / 'confirmation.pt', weights_only=True)
        self.assertEqual(rows[:, 1].tolist(), [5, 6])
        self.assertEqual(receipt['duplicate_documents_skipped'], 1)


if __name__ == '__main__':
    unittest.main()
