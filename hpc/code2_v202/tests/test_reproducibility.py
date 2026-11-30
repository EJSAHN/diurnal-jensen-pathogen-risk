"""Offline unit tests for tools/compare_v201_v202_raw_v2.py strict bit-for-bit raw verifier."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_v201_v202_raw_v2", PACKAGE / "tools" / "compare_v201_v202_raw_v2.py")
cmp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp_mod)


class ReproducibilityVerifierTests(unittest.TestCase):
    def test_bit_exact_raw_passes_and_single_bit_drift_or_missing_key_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "v201.npz"
            p2 = Path(td) / "v202.npz"
            p3 = Path(td) / "v202_drift.npz"
            p4 = Path(td) / "v202_missing_key.npz"
            raw = np.array([[0.125, np.nan], [0.75, 0.5]], dtype=np.float32)
            bc_nan = np.full_like(raw, np.nan)
            bc_ok = np.array([[0.2, 0.3], [0.6, 0.4]], dtype=np.float32)

            np.savez_compressed(p1, schema_version=np.asarray("2.0.1_exact_daily"),
                                annual_hist_therm_3hr=raw, annual_hist_therm_3hr_bc=bc_nan)
            np.savez_compressed(p2, schema_version=np.asarray("2.0.2_exact_daily"),
                                annual_hist_therm_3hr=raw, annual_hist_therm_3hr_bc=bc_ok)
            raw_drift = raw.copy()
            raw_drift[0, 0] = np.nextafter(raw_drift[0, 0], np.float32(1.0))
            np.savez_compressed(p3, schema_version=np.asarray("2.0.2_exact_daily"),
                                annual_hist_therm_3hr=raw_drift, annual_hist_therm_3hr_bc=bc_ok)
            np.savez_compressed(p4, schema_version=np.asarray("2.0.2_exact_daily"),
                                annual_hist_therm_3hr=raw, extra_raw_key=raw, annual_hist_therm_3hr_bc=bc_ok)

            ok = cmp_mod.compare_npz(p1, p2)
            self.assertTrue(ok["all_raw_bit_exact"])
            self.assertTrue(ok["raw_key_sets_identical"])
            self.assertEqual(ok["bc_mean_finite_frac_v201"], 0.0)
            self.assertEqual(ok["bc_mean_finite_frac_v202"], 1.0)

            bad = cmp_mod.compare_npz(p1, p3)
            self.assertFalse(bad["all_raw_bit_exact"])
            self.assertEqual(bad["n_mismatches_total"], 1)

            asym = cmp_mod.compare_npz(p1, p4)
            self.assertFalse(asym["raw_key_sets_identical"])
            self.assertFalse(asym["all_raw_bit_exact"])


if __name__ == "__main__":
    unittest.main()
