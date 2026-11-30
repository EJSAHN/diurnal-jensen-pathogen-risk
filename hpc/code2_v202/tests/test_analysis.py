"""Regression examples for support matching and explicit metric denominators."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('analyze_global', Path(__file__).parents[1] / 'analyze_global.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class MatchedAnalysisTests(unittest.TestCase):
    def test_month_mask_precedes_collapse_and_incomplete_season_is_rejected(self):
        ref = np.full((2, 12, 1, 1), np.nan)
        est = ref.copy()
        ref[:, :2, 0, 0] = [.1, .9]
        est[:, 0, 0, 0] = .1
        weights = np.zeros((12, 1)); weights[:2] = 1
        r, e = analysis.collapse_months_paired([ref, est], weights, min_weight_coverage=.5)
        np.testing.assert_allclose(r, e)
        r, e = analysis.collapse_months_paired([ref, est], weights)
        self.assertTrue(np.isnan(r).all() and np.isnan(e).all())

    def test_missing_sibling_is_paired_before_center_average(self):
        ref = np.array([.1, .9, .2])[:, None, None]
        est = np.array([.1, np.nan, .2])[:, None, None]
        r, e = analysis.paired_centers([ref, est], ['A', 'A', 'B'], ['A', 'B'])
        np.testing.assert_allclose(r, e)
        self.assertAlmostEqual(r[0, 0, 0], .1)

    def test_period_model_pairing_prevents_artificial_sign_reversal(self):
        hist = np.array([.1, .9])[:, None, None]
        future = np.array([.2, np.nan])[:, None, None]
        hist, future = analysis.paired_arrays(hist, future)
        delta, _, n = analysis.weighted_ens_stats(future - hist, np.ones(2))
        self.assertAlmostEqual(delta.item(), .1)
        self.assertEqual(n.item(), 1)

    def test_all_missing_union_is_unavailable_not_zero(self):
        empty = np.full((2, 1, 1), np.nan)
        result = analysis.evaluate_crop_matrix(empty, empty, empty, empty, np.array([100.]), np.ones(2))
        self.assertTrue(np.isnan(result['union_pct_area_any_strong_rev']))
        self.assertEqual(result['n_observed_cell_sp_pairs'], 0)
        self.assertEqual(result['eligible_observed_ha'], 0)
        self.assertEqual(result['union_pct_area_any_strong_rev_denominator_ha'], 0)

    def test_global_rate_uses_eligible_area_not_total_crop_area(self):
        rows = pd.DataFrame([
            dict(group='x', total_host_crop_ha=100, eligible_observed_ha=1, metric_numerator=100, metric_denominator_ha=1),
            dict(group='x', total_host_crop_ha=1, eligible_observed_ha=1, metric_numerator=0, metric_denominator_ha=1),
        ])
        result = analysis.rollup_additive(rows, ['group']).iloc[0]
        self.assertAlmostEqual(result['metric'], 50.)
        self.assertEqual(result['metric_denominator_ha'], 2.)

    def test_center_metric_uses_paired_siblings_and_consensus_matches_mean(self):
        hist = np.array([.1, .9, .2])[:, None, None]
        est = np.array([.1, np.nan, .2])[:, None, None]
        values = analysis.paired_centers([hist, hist*0+.02, est, est*0+.02], ['A', 'A', 'B'], ['A', 'B'])
        result = analysis.evaluate_crop_matrix(*values, np.ones(1), np.ones(2))
        self.assertAlmostEqual(result['aw_ens_hist_mae'], 0.)
        delta = np.array([.02]*6+[-.12]*2)[:, None, None]
        _, strong = analysis.strong_consensus_mask(np.array([[.2]]), delta, delta.mean(axis=0), np.ones(8))
        self.assertFalse(strong.item())


if __name__ == '__main__':
    unittest.main()
