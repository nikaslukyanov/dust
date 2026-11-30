"""Known-answer arithmetic and corruption checks for the native tuning archive."""

import json
import os
from math import sqrt
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify import candidate, choose, paired_loss, training_work


ARCHIVE = Path(__file__).resolve().parent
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


class ArchiveTests(unittest.TestCase):
    def test_real_cli_reproduces_report_with_and_without_optimization(self):
        for optimized in (False, True):
            run = cli(ARCHIVE, optimized=optimized)
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            self.assertEqual(run.stdout, (ARCHIVE / 'summary.json').read_bytes())

    def test_missing_native_artifacts(self):
        for path in ('b-optimizer/campaign/' + B_CASE + '/metrics.jsonl',
                     'b-optimizer/campaign/selection.json', 'audit/b-optimizer.json'):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as directory:
                copy = Path(directory)
                shutil.copytree(ARCHIVE / 'archive', copy / 'archive', copy_function=os.link)
                (copy / 'archive' / path).unlink()
                run = cli(copy, optimized=True)
                self.assertEqual(run.returncode, 1, run.stderr.decode())
                self.assertIn(path, run.stderr.decode())
                self.assertEqual(run.stdout, b'')


if __name__ == '__main__':
    unittest.main()
