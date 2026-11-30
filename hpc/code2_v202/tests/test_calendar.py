"""Offline calendar regression tests; run with unittest discovery from package root."""
import datetime as dt
from pathlib import Path
import sys
import unittest

import cftime
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calendar_utils as cal


class CalendarTests(unittest.TestCase):
    def test_noleap_selects_exact_daily_mask(self):
        dates = cal.expected_dates_like(cftime.DatetimeNoLeap(2000, 1, 1), 2000, 2000)
        weights = np.zeros((365, 2))
        weights[14:47, 0] = 1
        weights[:, 1] = np.linspace(0, 1, 365)
        np.testing.assert_allclose(cal.map_daily_weights(dates, weights), weights, atol=3e-8)

    def test_leap_and_360_day_preserve_month_anchors(self):
        weights = np.zeros((365, 1)); weights[31:59] = 1
        for example, expected_length, expected_feb in [
            (cftime.DatetimeGregorian(2000, 1, 1), 366, 29),
            (cftime.Datetime360Day(2000, 1, 1), 360, 30),
            (cftime.DatetimeNoLeap(2000, 1, 1), 365, 28),
        ]:
            with self.subTest(calendar=example.calendar):
                dates = cal.expected_dates_like(example, 2000, 2000)
                actual = cal.map_daily_weights(dates, weights)[:, 0]
                self.assertEqual(len(dates), expected_length)
                self.assertAlmostEqual(float(actual.sum()), expected_feb)
                np.testing.assert_allclose(actual, [float(d.month == 2) for d in dates], atol=1e-12)

    def test_fractional_translation_preserves_within_month_integral(self):
        weights = np.zeros((365, 1)); weights[31:45, 0] = 1
        for example, feb_days in [(cftime.DatetimeGregorian(2000, 1, 1), 29),
                                   (cftime.Datetime360Day(2000, 1, 1), 30)]:
            dates = cal.expected_dates_like(example, 2000, 2000)
            actual = cal.map_daily_weights(dates, weights)[:, 0]
            self.assertAlmostEqual(float(actual.sum()) * 28 / feb_days, 14, places=5)
            self.assertTrue(np.all((actual >= 0) & (actual <= 1)))

    def test_generic_cftime_preserves_calendar(self):
        dates = cal.expected_dates_like(cftime.datetime(2000, 1, 1, calendar='360_day'), 2000, 2000)
        self.assertEqual(len(dates), 360)
        self.assertEqual(dates[59].day, 30)

    def test_missing_calendar_is_not_annual_fallback(self):
        weights = np.ones((365, 3)); weights[:, 1] = np.nan; weights[4, 2] = np.nan
        dates = [dt.date(2001, 1, 1), dt.date(2001, 6, 1)]
        actual = cal.map_daily_weights(dates, weights)
        np.testing.assert_array_equal(actual[:, 0], 1)
        self.assertTrue(np.isnan(actual[:, 1:]).all())

    def test_prefix_path_equals_direct_path(self):
        weights = np.zeros((365, 2)); weights[100:199, 0] = 0.5; weights[:, 1] = np.nan
        clean = np.nan_to_num(weights)
        prefix = np.vstack((np.zeros((1, 2)), np.cumsum(clean, axis=0)))
        dates = cal.expected_dates_like(cftime.Datetime360Day(2001, 1, 1), 2001, 2001)
        np.testing.assert_allclose(cal.map_daily_weights(dates, weights, prefix),
                                   cal.map_daily_weights(dates, weights), equal_nan=True)

    def test_consecutive_days_use_calendar_arithmetic(self):
        for dates, expected in [
            ([dt.date(1999, 12, 31), dt.date(2000, 1, 1), dt.date(2000, 1, 3)], [True, False]),
            ([cftime.Datetime360Day(2001, 2, 30), cftime.Datetime360Day(2001, 3, 1)], [True]),
            ([cftime.DatetimeNoLeap(2000, 2, 28), cftime.DatetimeNoLeap(2000, 3, 1)], [True]),
        ]:
            np.testing.assert_array_equal(cal.consecutive_day_mask(dates), expected)

    def test_hour_slots_must_be_regular_unique_and_in_range(self):
        self.assertTrue(cal.check_regular_three_hour_day(np.arange(0, 24, 3)))
        self.assertTrue(cal.check_regular_three_hour_day(np.arange(1, 24, 3)))
        for bad in [[0, 3, 6, 9, 12, 15, 18, 22], [0, 0, 3, 6, 9, 12, 15, 18],
                    [0, 3, 6, 9, 12, 15, 18], [-3, 0, 3, 6, 9, 12, 15, 18]]:
            self.assertFalse(cal.check_regular_three_hour_day(bad))

    def test_modern_gregorian_calendar_equivalence_and_rejection(self):
        # Post-1582 (e.g., 1985-2100): standard, gregorian, proleptic_gregorian are date-identical
        for alias in ('standard', 'gregorian', 'proleptic_gregorian', 'Gregorian'):
            self.assertEqual(cal.canonical_calendar_family(alias, 1985), 'gregorian_modern')
        # Pre-1583: gregorian vs proleptic_gregorian remain distinct
        self.assertNotEqual(cal.canonical_calendar_family('gregorian', 1500),
                            cal.canonical_calendar_family('proleptic_gregorian', 1500))
        # Genuine mismatches remain distinct
        self.assertNotEqual(cal.canonical_calendar_family('noleap', 1985),
                            cal.canonical_calendar_family('gregorian', 1985))
        self.assertNotEqual(cal.canonical_calendar_family('360_day', 1985),
                            cal.canonical_calendar_family('proleptic_gregorian', 1985))


if __name__ == '__main__':
    unittest.main(verbosity=2)
