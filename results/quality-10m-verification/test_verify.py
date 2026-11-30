import unittest
from pathlib import Path

from extract_figure5 import paper_fits
from verify import compare_paper, verify_matrix_statistics, verify_result, verify_seed_summary, verify_timing

HERE = Path(__file__).resolve().parent


class VerifyQualityTest(unittest.TestCase):
    def test_seed_summary_uses_sample_sd_and_counts_defined_values(self):
        verify_seed_summary(dict(mean=.25, sample_sd=.25, n=3), [0, .25, .5, None], "cosine")
        verify_seed_summary(dict(mean=.5, sample_sd=None, n=1), [None, .5], "cosine")
        verify_seed_summary(dict(mean=None, sample_sd=None, n=0), [None], "cosine")
        with self.assertRaises(ValueError):
            verify_seed_summary(dict(mean=.25, sample_sd=.204124, n=3), [0, .25, .5], "cosine")

    def test_timing_uses_linear_percentiles(self):
        samples = [
            dict(host_ms=40, cuda_event_ms=50),
            dict(host_ms=10, cuda_event_ms=20),
            dict(host_ms=20, cuda_event_ms=30),
        ]
        timing = dict(host_median_ms=20, host_p10_ms=12, host_p90_ms=36,
                      gpu_median_ms=30, gpu_p10_ms=22, gpu_p90_ms=46)
        verify_timing(timing, samples)
        with self.assertRaises(ValueError):
            verify_timing(dict(timing, gpu_p10_ms=20), samples)

    def test_matrix_statistics_bind_variance_error_and_bias(self):
        # A scalar reference of 2 and estimates 1, 3, 5 give mean 3 and sample variance 4.
        matrices = [dict(ref_norm=2, est_norm=value, cosine=1) for value in (1, 3, 5)]
        stats = dict(seed_count=3, coordinates=1, empirical_bias_norm=1,
                     sample_variance_per_coordinate=4, standard_error_norm=(4 / 3) ** .5)
        verify_matrix_statistics(stats, matrices, 1, "matrix")
        for wrong in (dict(stats, standard_error_norm=2), dict(stats, empirical_bias_norm=2)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                verify_matrix_statistics(wrong, matrices, 1, "matrix")

    def test_paper_comparison_has_signed_offsets_and_adjacent_directions(self):
        def population(k, signed_mean):
            series = {name: dict(cosine=dict(mean=signed_mean, sample_sd=.05, n=3))
                      for name in ("mlp", "q", "k", "v", "head")}
            return dict(population=k, summary=dict(per_layer_type=series))

        populations = [population(256, -.125), population(1024, .5), population(4096, .25)]
        paper = {k: dict.fromkeys(("mlp", "q", "k", "v", "head"), fit)
                 for k, fit in ((256, .125), (1024, .125), (4096, .375))}
        rows, trends = compare_paper(populations, paper)
        self.assertEqual(rows[0], dict(population=256, layer_type="mlp", local_mean=-.125,
                                      local_sample_sd=.05, paper_fit=.125, difference=-.25))
        self.assertEqual(trends["mlp"], [
            dict(from_population=256, to_population=1024, local="increase", paper="flat"),
            dict(from_population=1024, to_population=4096, local="decrease", paper="increase"),
        ])

    def test_published_ordinates(self):
        fits = paper_fits((HERE.parents[1] / "literature/general/dust_qlabs_webpage.html").read_bytes())
        self.assertEqual(list(fits), [256, 1024, 4096, 16384])
        self.assertAlmostEqual(fits[256]["mlp"], .094480, places=6)
        self.assertAlmostEqual(fits[16384]["head"], .985669, places=6)


class VerifyProtocolTest(unittest.TestCase):
    def test_partial_result_cannot_proceed_to_scalar_verification(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            verify_result({"status": "partial"}, {})


if __name__ == "__main__":
    unittest.main()
