"""Known-answer fixtures for the independent frozen gate."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import verify_frozen as verifier
from verify_frozen import build_comparisons, compare_report, interval, matrix_error


def sample(seed, value, cuda):
    return dict(seed=seed, per_matrix=dict(
        a=dict(ref_norm=2, squared_error=4 * value, relative_squared_error=value),
        b=dict(ref_norm=4, squared_error=16 * value, relative_squared_error=value),
    ), host_ms=2 * cuda, cuda_event_ms=cuda)


def fixture():
    seeds = [1, 2, 3]
    offsets = {'init': ['rows-80', 'rows-88'], 'trained': ['rows-80', 'rows-88']}
    cells = []
    for point, batches in offsets.items():
        for index, batch in enumerate(batches):
            for arm, error, time in (
                ('stock', 16, 10), ('fixed', 15, 10), ('adaptive', 1, 9),
            ):
                # Per-seed CUDA ratios are (9+25)/(10+30)=0.85, not mean(0.9, 25/30).
                rows = [sample(seed, error + (seed if arm == 'adaptive' else 0),
                               time + (16 if arm == 'adaptive' else 20) * index) for seed in seeds]
                cells.append((point, batch, arm, rows))
    return cells, offsets, seeds


def build(cells, offsets, seeds):
    return build_comparisons(cells, offsets, seeds, ['a', 'b'], native=True,
                             quality_minimum=0, cost_maximum=1.05)


class VerifyFrozen(unittest.TestCase):
    def test_json_rejects_duplicate_keys_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / 'sample.json'
            for content in ('{"seed":1,"seed":2}', '{"quality":NaN}', '{"quality":Infinity}', '{"quality":1e999}'):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    verifier.read(path)

    def test_declared_selection_ties(self):
        scores = {key: {'a': 2, 'b': 2} for key in ('0.2', '0.1', '0.4', '1', '0', '2')}
        self.assertEqual(verifier.select_controls(scores, ['a', 'b'], ['1', '0', '2']), ([0.2, 0.2], '1'))
        scores['0.1']['b'] = 1
        scores['0']['a'] = 1
        self.assertEqual(verifier.select_controls(scores, ['a', 'b'], ['1', '0', '2']), ([0.2, 0.1], '0'))

    def test_controller_raw_counts_and_strict_threshold(self):
        treatment = dict(kind='ema', decay=0.5, low=0.35, high=0.65, minimum_valid_observations=1,
                         update_interval=1)
        prior = [(0.2, None)]
        for step, (used, previous, zero, ema, next_sigma) in enumerate(
            [(0.2, None, 14, 0.7, 0.4), (0.4, 0.7, 0, 0.35, 0.4), (0.4, 0.35, 0, 0.175, 0.2)], 1,
        ):
            block = dict(block=0, draws=2, used_sigma=used, prior_ema=previous, zero_count=zero,
                         valid_count=20, ema=ema, next_sigma=next_sigma)
            prior = verifier.check_sigma([block], treatment, [2], 10, prior, step, [0.1, 0.2, 0.4])
            self.assertEqual(prior, [(next_sigma, ema)])
        block['valid_count'] = 19
        with self.assertRaises(AssertionError):
            verifier.check_sigma([block], treatment, [2], 10, [(0.4, 0.35)], 3, [0.1, 0.2, 0.4])

    def test_matrix_weights_are_equal(self):
        cells, offsets, seeds = fixture()
        for point, batch, arm, rows in cells:
            if arm == 'adaptive':
                for row in rows:
                    row['per_matrix']['a'].update(squared_error=4, relative_squared_error=1)
                    row['per_matrix']['b'].update(squared_error=144, relative_squared_error=9)
        comparisons, _ = build(cells, offsets, seeds)
        self.assertEqual(comparisons[0]['improvement']['mean'], 11)

    def test_intervals(self):
        self.assertEqual(interval([1, 2, 3]), dict(n=3, mean=2, sample_sd=1,
                         ci95=[2-4.303/math.sqrt(3), 2+4.303/math.sqrt(3)]))
        answer = interval([1, 2, 3, 4, 5])
        self.assertAlmostEqual(answer['ci95'][0], 3-2.776/math.sqrt(2), places=14)
        self.assertAlmostEqual(answer['ci95'][1], 3+2.776/math.sqrt(2), places=14)

    def test_known_comparisons(self):
        decisions, verdict = build(*fixture())
        self.assertEqual(verdict, 'pass')
        self.assertEqual(len(decisions), 4)
        self.assertEqual(decisions[0]['improvement']['mean'], 13)
        self.assertEqual(decisions[0]['cuda_cost_ratio']['ci95'], [0.85, 0.85])
        self.assertEqual(decisions[0]['paired_by_seed'][0]['batches']['rows-80']['cuda_cost_ratio'], 0.9)

    def test_incomplete_changed_duplicate_or_nonfinite(self):
        for change, message in (
            ('missing', 'Missing'), ('duplicate', 'Duplicate'), ('point', 'Unexpected'),
            ('seed', 'Perturbation'), ('duplicate seed', 'Perturbation'), ('nan', 'finite'),
            ('infinity', 'finite'), ('zero', 'positive'), ('few', 'three'),
        ):
            with self.subTest(change=change):
                cells, offsets, seeds = fixture()
                if change == 'missing':
                    cells.pop()
                elif change == 'duplicate':
                    cells.append(cells[0])
                elif change == 'point':
                    cells.append(('other', *cells[0][1:]))
                elif change == 'seed':
                    cells[0][3][0]['seed'] = 99
                elif change == 'duplicate seed':
                    cells[0][3][0]['seed'] = 2
                elif change == 'nan':
                    cells[0][3][0]['cuda_event_ms'] = math.nan
                elif change == 'infinity':
                    cells[0][3][0]['cuda_event_ms'] = math.inf
                elif change == 'zero':
                    cells[0][3][0]['cuda_event_ms'] = 0
                else:
                    seeds.pop()
                    for *_, rows in cells:
                        rows.pop()
                with self.assertRaisesRegex(ValueError, message):
                    build(cells, offsets, seeds)

    def test_changed_summary(self):
        comparisons, _ = build(*fixture())
        altered = deepcopy(comparisons)
        altered[0]['cuda_cost_ratio']['ci95'][1] = 0.99
        with self.assertRaisesRegex(ValueError, 'ci95'):
            compare_report(comparisons, altered, 'comparisons')
        altered = deepcopy(comparisons)
        altered[0]['paired_by_seed'][1]['seed'] = 99
        with self.assertRaisesRegex(ValueError, 'seed'):
            compare_report(comparisons, altered, 'comparisons')

    def test_raw_sse_cross_check(self):
        row = sample(1, 3, 5)
        row['per_matrix']['b']['relative_squared_error'] = 4
        with self.assertRaisesRegex(ValueError, 'relative_squared_error'):
            matrix_error(row, 'b')

    def test_cost_failure_and_interval_overlap(self):
        cells, offsets, seeds = fixture()
        _, verdict = build(cells, offsets, seeds)
        self.assertEqual(verdict, 'pass')
        for point, batch, arm, rows in cells:
            if (point, arm) == ('trained', 'adaptive'):
                for item, value in zip(rows, [7, 10, 14], strict=True):
                    item['cuda_event_ms'] = value if batch == 'rows-80' else 3 * value
        decisions, verdict = build(cells, offsets, seeds)
        self.assertEqual([row['decision'] for row in decisions], ['pass', 'pass', 'inconclusive', 'inconclusive'])
        self.assertEqual(verdict, 'inconclusive')
        for point, batch, arm, rows in cells:
            if (point, arm) == ('trained', 'adaptive'):
                for item in rows:
                    item['cuda_event_ms'] = 11 if batch == 'rows-80' else 33
        decisions, verdict = build(cells, offsets, seeds)
        self.assertEqual([row['decision'] for row in decisions], ['pass', 'pass', 'fail', 'fail'])
        self.assertEqual(verdict, 'fail')


if __name__ == '__main__':
    unittest.main()
