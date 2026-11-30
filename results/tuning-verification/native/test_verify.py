"""Known-answer arithmetic and corruption checks for the native tuning archive."""

import gzip
from hashlib import sha256
import json
import os
from math import sqrt
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify import HERE as ARCHIVE
from tuning_metrics import candidate, choose, paired_loss, training_work


B_CASE = 'seed-91/b128-tilted-lr0.175-m0.90'


def checkpoint(step, loss, flops):
    return dict(step=step, val_loss=loss, flops_executed=flops)


class ArithmeticTests(unittest.TestCase):
    def test_first_minimum_limits_and_declared_candidate_ties(self):
        first = dict(name='first', initial_recipe=dict(lr=0.175, momentum=0.90))
        second = dict(name='second', initial_recipe=dict(lr=0.25, momentum=0.95))
        seeds = [
            dict(seed=91, cases={name: dict(validation_checkpoints=rows) for name, rows in (
                ('first', [checkpoint(0, 3, 0), checkpoint(1, 2, 8), checkpoint(2, 2, 12),
                           checkpoint(4, 1, 18), checkpoint(6, 0, 20)]),
                ('second', [checkpoint(0, 3, 0), checkpoint(4, 1.5, 18)]),
            )}),
            dict(seed=92, cases={name: dict(validation_checkpoints=rows) for name, rows in (
                ('first', [checkpoint(0, 5, 0), checkpoint(1, 4, 8), checkpoint(2, 4, 12),
                           checkpoint(4, 3, 20), checkpoint(6, 0, 24)]),
                ('second', [checkpoint(0, 5, 0), checkpoint(4, 2.5, 18)]),
            )}),
        ]
        options = [candidate(case, seeds, step_cap=4) for case in (first, second)]
        self.assertEqual([row['mean_best_val'] for row in options], [2.0, 2.0])
        self.assertEqual(choose(options)['case'], 'first')
        capped = candidate(first, seeds, step_cap=4, flops_cap=12)
        self.assertEqual(capped, dict(case='first', lr=0.175, momentum=0.90, mean_best_val=3.0, seeds=[
            dict(seed=91, step=1, val_loss=2, flops_executed=8, unused_flops=4),
            dict(seed=92, step=1, val_loss=4, flops_executed=8, unused_flops=4),
        ]))
        self.assertEqual(candidate(first, seeds, step_cap=4, flops_cap=18)['mean_best_val'], 2.5)

    def test_paired_differences_and_sample_standard_deviation(self):
        control = dict(case='control', seeds=[dict(seed=91, val_loss=3), dict(seed=92, val_loss=5)])
        treatment = dict(case='treatment', seeds=[dict(seed=91, val_loss=3.5), dict(seed=92, val_loss=3.5)])
        self.assertEqual(paired_loss(treatment, control), dict(
            seeds=[dict(seed=91, delta_val_loss=0.5), dict(seed=92, delta_val_loss=-1.5)],
            delta=dict(n=2, mean=-0.5, sample_std=sqrt(2), minimum=-1.5, maximum=0.5),
        ))
        treatment['seeds'].reverse()
        with self.assertRaisesRegex(ValueError, 'paired seeds'):
            paired_loss(treatment, control)

    def test_coded_rows_share_one_suffix_with_both_draws_charged(self):
        settings = dict(batch_size=1, world=1, model=dict(
            sequence_len=2, n_layer=1, n_embd=2, n_head=1, n_kv_head=1,
            vocab_size=256, window_pattern='L',
        ))
        full = dict(writers=[4], hidden=[4], hubs=[2], embedding=3, head=1, local={'q': 2})
        half = dict(full, writers=[2], hidden=[2])
        expected_fixed = dict(draws=24, population=13, direct_forwards=13,
                              flops=70040, flops_executed=70304, forward_equivalents=70040 / 2264)
        expected_coded = dict(draws=24, population=13, direct_forwards=9,
                              flops=60984, flops_executed=61216, forward_equivalents=60984 / 2264)
        self.assertEqual(training_work(full, settings, False), expected_fixed)
        self.assertEqual(training_work(full, settings, True), expected_coded)
        self.assertEqual(training_work(half, settings, False),
                         dict(expected_coded, draws=20, population=9))
        with self.assertRaisesRegex(ValueError, 'writer and hidden'):
            training_work(dict(full, hidden=[2]), settings, True)


def cli(directory, *, optimized=False):
    options = ['-O'] if optimized else []
    return subprocess.run([sys.executable, '-IB', *options, str(ARCHIVE / 'verify.py'), str(directory)],
                          capture_output=True, check=False)


def copy_or_link(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def encode_json(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def read_json(path):
    return json.loads(path.read_bytes())


def replace_file(path, content):
    path.unlink()
    path.write_bytes(content)


def reseal(archive, edits):
    for name, content in edits.items():
        replace_file(archive / name, content)
    inventory = archive / 'SHA256SUMS'
    entries = [row.split('  ', 1) for row in inventory.read_text().splitlines()]
    replace_file(inventory, ''.join(
        f'{sha256(edits[name]).hexdigest() if name in edits else digest}  {name}\n' for digest, name in entries
    ).encode())


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.copy = Path(temporary)
        self.archive = self.copy / 'archive'
        shutil.copytree(ARCHIVE / 'archive', self.archive, copy_function=copy_or_link)

    def require_rejection(self, message):
        run = cli(self.copy, optimized=True)
        self.assertEqual(run.returncode, 1, run.stderr.decode())
        self.assertIn(message, run.stderr.decode())
        self.assertEqual(run.stdout, b'')

    def test_real_cli_reproduces_report_with_and_without_optimization(self):
        for optimized in (False, True):
            run = cli(ARCHIVE, optimized=optimized)
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            self.assertEqual(run.stdout, (ARCHIVE / 'summary.json').read_bytes())

    def test_missing_native_artifacts(self):
        for name in ('b-optimizer/campaign/' + B_CASE + '/metrics.jsonl',
                     'b-optimizer/campaign/selection.json', 'audit/b-optimizer.json'):
            path = self.archive / name
            original = path.read_bytes()
            with self.subTest(name=name):
                path.unlink()
                self.require_rejection(name)
                path.write_bytes(original)

    def test_compact_record_hash(self):
        path = f'b-optimizer/campaign/{B_CASE}/config.json'
        replace_file(self.archive / path, b'{}')
        self.require_rejection('archive checksum differs: ' + path)

    def test_resealed_sources_and_prepared_data(self):
        source = 'b-optimizer/source.tar.gz'
        original = (self.archive / source).read_bytes()
        reseal(self.archive, {source: gzip.compress(b'changed tar')})
        self.require_rejection('original source tar checksum differs')
        reseal(self.archive, {source: original})

        path = 'b-optimizer/campaign/manifest.json'
        manifest = read_json(self.archive / path)
        manifest['data']['files']['train_1M.pt'] = 'a' * 64
        reseal(self.archive, {path: encode_json(manifest)})
        self.require_rejection('prepared data, loaded tensors or seed permutations differ')

    def test_resealed_failed_audit(self):
        path = 'audit/c-retune.json'
        receipt = read_json(self.archive / path)
        receipt['status'] = 'fail'
        reseal(self.archive, {path: encode_json(receipt)})
        self.require_rejection('native CPU audit did not pass')

    def reseal_b_audit(self, receipt):
        path = 'audit/b-optimizer.json'
        log = 'audit/b-optimizer-14177024.log'
        content = encode_json(receipt)
        stdout = (self.archive / log).read_text().splitlines()
        stdout[-1] = f'{sha256(content).hexdigest()}  b-optimizer.json'
        reseal(self.archive, {path: content, log: ('\n'.join(stdout) + '\n').encode()})

    def test_resealed_checkpoint_choice(self):
        receipt = read_json(self.archive / 'audit/b-optimizer.json')
        receipt['cases'][0]['best_step'] -= 2
        self.reseal_b_audit(receipt)
        self.require_rejection('CPU audit updates or best validation checkpoint differs')

    def test_resealed_training_work(self):
        folder = f'b-optimizer/campaign/{B_CASE}'
        rows = [json.loads(line) for line in (self.archive / folder / 'metrics.jsonl').read_bytes().splitlines()]
        rows[1]['flops_executed'] += 1
        result = read_json(self.archive / folder / 'result.json')
        result['history'][1] = rows[1]
        files = {
            'metrics.jsonl': ''.join(json.dumps(row) + '\n' for row in rows).encode(),
            'result.json': encode_json(result),
        }
        complete = read_json(self.archive / folder / 'complete.json')
        complete.update({name: sha256(data).hexdigest() for name, data in files.items()})
        files['complete.json'] = encode_json(complete)
        reseal(self.archive, {f'{folder}/{name}': content for name, content in files.items()})
        self.require_rejection('update 1: cumulative flops_executed differs')

    def test_resealed_paired_summary(self):
        path = 'c-retune/campaign/summary.json'
        summary = read_json(self.archive / path)
        summary['comparisons'][0]['delta']['best_val']['mean'] += 0.1
        reseal(self.archive, {path: encode_json(summary)})
        self.require_rejection('recomputed official summary differs')

    def test_resealed_resource_cap(self):
        path = 'b-optimizer/campaign/selection.json'
        selection = read_json(self.archive / path)
        selection['resource_bound']['flops_cap'] += 1
        reseal(self.archive, {path: encode_json(selection)})
        self.require_rejection('recomputed selection differs')

    def test_resealed_inventory_cannot_replace_original_audit(self):
        receipt = read_json(self.archive / 'audit/b-optimizer.json')
        receipt['cases'][0]['stats']['state.pt']['inode'] += 1
        self.reseal_b_audit(receipt)
        self.require_rejection('original CPU audit receipt digest differs')


if __name__ == '__main__':
    unittest.main()
