"""Offline regression tests for preparation, provenance and failure reporting."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("code2_control_tested", PACKAGE / "code2_control.py")
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class CalendarTests(unittest.TestCase):
    def test_wrapping_endpoints_and_missing_subcells(self):
        active, valid = control.daily_calendar_mask(
            np.array([365., 1., np.nan, 10.]), np.array([2., 1., 20., 10.]))
        self.assertEqual(active[0].sum(), 3)
        self.assertTrue(active[0, [0, 1, 364]].all())
        self.assertEqual(active[1].sum(), 1)
        self.assertFalse(valid[2])
        self.assertEqual(active[3].sum(), 1)
        weights = control.aggregate_daily_subcells(active, valid, np.array([0, 0, 1, 2]), 4)
        self.assertEqual(weights.shape, (365, 4))
        self.assertEqual(weights.dtype, np.float16)
        self.assertEqual(weights[0, 0], 1)
        self.assertEqual(weights[1, 0], .5)
        self.assertTrue(np.isnan(weights[:, 1]).all())
        self.assertTrue(np.isnan(weights[:, 3]).all())

    def test_union_precedes_subcell_average(self):
        a, va = control.daily_calendar_mask(np.array([1., 2.]), np.array([1., 2.]))
        b, vb = control.daily_calendar_mask(np.array([2., 1.]), np.array([2., 1.]))
        union = control.aggregate_daily_subcells(a | b, va | vb, np.array([0, 0]), 1)
        self.assertTrue((union[:2] == 1).all())
        separate_mean = (control.aggregate_daily_subcells(a, va, np.array([0, 0]), 1)
                         + control.aggregate_daily_subcells(b, vb, np.array([0, 0]), 1)) / 2
        self.assertTrue((separate_mean[:2] == .5).all())


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cache_rejects_changed_input_and_corruption(self):
        source = self.root / "input.json"
        source.write_text("first")
        output, metadata = self.root / "data.npz", self.root / "data.json"
        fingerprint = control.cache_fingerprint("test", (source,))
        control.save_npz_atomic(output, example=np.array([1]))
        control.save_cache_metadata(metadata, output, fingerprint, {})
        self.assertTrue(control.cache_is_valid(output, metadata, fingerprint))
        source.write_text("changed")
        self.assertFalse(control.cache_is_valid(output, metadata, control.cache_fingerprint("test", (source,))))
        output.write_bytes(b"corrupt")
        self.assertFalse(control.cache_is_valid(output, metadata, fingerprint))

    def test_freeze_preserves_source_tests_and_validation(self):
        source = self.root / "source"
        for folder in ("data", "tests", "validation", "tests/__pycache__"):
            (source / folder).mkdir(parents=True, exist_ok=True)
        (source / "a.py").write_text("original")
        (source / "data/x.csv").write_text("x")
        (source / "tests/test_x.py").write_text("test")
        (source / "tests/__pycache__/x.pyc").write_bytes(b"unused")
        (source / "validation/results.json").write_text("{}")
        run = self.root / "run"
        run.mkdir()
        frozen, manifest = control.freeze_package(source, run)
        (source / "a.py").write_text("edited after submission")
        self.assertEqual((frozen / "a.py").read_text(), "original")
        self.assertTrue((frozen / "tests/test_x.py").exists())
        self.assertTrue((frozen / "validation/results.json").exists())
        self.assertFalse((frozen / "tests/__pycache__").exists())
        self.assertEqual(manifest["sha256"]["a.py"], control.sha256_file(frozen / "a.py"))

    def test_failure_replaces_running_and_analysis_path(self):
        run = self.root / "run"
        task = run / "gcm_outputs/task_00_status.json"
        control.save_json(task, {"status": "RUNNING"})
        args = argparse.Namespace(run_dir=str(run), phase="gcm", task_index=0, detail="failure")
        control.cmd_mark_failure(args)
        self.assertEqual(json.loads(task.read_text())["status"], "FAILED")
        args.phase = "analyze"
        control.cmd_mark_failure(args)
        self.assertEqual(json.loads((run / "analysis/analyze_status.json").read_text())["status"], "FAILED")

    def test_complete_requires_every_planned_output(self):
        run = self.root / "run"
        (run / "gcm_outputs").mkdir(parents=True)
        (run / "package").mkdir()
        control.save_json(run / "run_metadata.json", {"run_id": "TEST", "n_gcms": 2, "package_dir": str(run / "package")})
        control.save_json(run / "prepare_status.json", {"status": "READY"})
        control.save_json(run / "analysis/analyze_status.json", {"status": "DONE"})
        for index in (0, 1):
            control.save_json(run / f"gcm_outputs/task_{index:02d}_status.json", {"status": "DONE"})
        (run / "gcm_outputs/task_00_global_1deg_12mo.npz").write_bytes(b"fixture")
        args = argparse.Namespace(project_root=str(self.root), run_dir=str(run))
        with contextlib.redirect_stdout(io.StringIO()):
            control.cmd_collect(args)
        self.assertEqual(json.loads((run / "collect_summary.json").read_text())["overall_status"], "PARTIAL")
        (run / "gcm_outputs/task_01_global_1deg_12mo.npz").write_bytes(b"fixture")
        with contextlib.redirect_stdout(io.StringIO()):
            control.cmd_collect(args)
        self.assertEqual(json.loads((run / "collect_summary.json").read_text())["overall_status"], "COMPLETE")

    def test_prepare_snapshots_inputs_under_lock(self):
        run = self.root / "run"
        run.mkdir()
        (self.root / "runtime").mkdir()
        control.save_json(self.root / "runtime/tools_code2.json", {"python": "/fixture/python"})
        pairs = []
        for stem in ("crop", "monthly", "daily", "era5"):
            npz, meta = self.root / (stem + ".npz"), self.root / (stem + ".json")
            npz.write_bytes(stem.encode())
            meta.write_text("{}")
            pairs.append((npz, meta))
        with patch.object(control, "_build_cropgrids", return_value=pairs[0]), \
             patch.object(control, "_build_ggcmi_monthly_weights", return_value=pairs[1]), \
             patch.object(control, "_build_ggcmi_daily_calendars", return_value=pairs[2]), \
             patch.object(control, "_build_era5_benchmark", return_value=pairs[3]), \
             contextlib.redirect_stdout(io.StringIO()):
            control.cmd_prepare(argparse.Namespace(project_root=str(self.root), run_dir=str(run)))
        status = json.loads((run / "prepare_status.json").read_text())
        self.assertEqual(status["status"], "READY")
        pairs[0][0].write_bytes(b"changed shared cache")
        self.assertEqual(Path(status["cropgrids_npz"]).read_bytes(), b"crop")
        self.assertEqual(Path(status["ggcmi_daily_npz"]).parent, run / "prepared_data")
        self.assertEqual(Path(status["tools_json"]), run / "runtime_tools.json")


class Era5SupportTests(unittest.TestCase):
    def test_complete_slots_are_sorted_and_incomplete_days_drop(self):
        times = np.array(["2000-01-01T18:00", "2000-01-01T00:00", "2000-01-01T12:00",
                          "2000-01-01T06:00", "2000-01-02T00:00", "2000-01-02T06:00"],
                         dtype="datetime64[ns]")
        indices, diagnostics = control.era5_complete_day_indices(times, 2000, 2000)
        np.testing.assert_array_equal(indices, [1, 3, 2, 0])
        self.assertEqual(diagnostics["expected_days"], 366)
        self.assertEqual(diagnostics["complete_days"], 1)
        self.assertEqual(diagnostics["incomplete_present_days"], 1)
        self.assertEqual(diagnostics["missing_dates"], 364)

    def test_duplicate_shifted_and_fractional_slots_rejected(self):
        bad_slots = [
            ["00:00", "06:00", "12:00", "12:00"],
            ["01:00", "07:00", "13:00", "19:00"],
            ["00:00", "06:01", "12:00", "18:00"],
            ["00:00:00", "06:00:00", "12:00:01", "18:00:00"],
        ]
        for slots in bad_slots:
            with self.subTest(slots=slots):
                times = np.array(["2001-01-01T" + slot for slot in slots], dtype="datetime64[ns]")
                with self.assertRaises(ValueError):
                    control.era5_complete_day_indices(times, 2001, 2001)

    def test_monthly_climatology_needs_ninety_percent_native_days(self):
        expected = control.gregorian_expected_month_days(1985, 2014)
        self.assertEqual(expected.sum(), 10957)
        self.assertEqual(expected[1], 847)  # seven Gregorian leap days in this period
        counts = np.column_stack([expected, np.ceil(.9 * expected),
                                  np.ones(12), np.ceil(.9 * expected) - 1]).astype(np.int64)
        original_counts = counts.copy()
        means, coverage, eligible = control.covered_monthly_climatology(10. * counts, counts, expected)
        self.assertTrue(eligible[:, :2].all())
        self.assertFalse(eligible[:, 2:].any())
        np.testing.assert_allclose(means[:, :2], 10.)
        self.assertTrue(np.isnan(means[:, 2:]).all())
        self.assertTrue((coverage[:, 2:] < .9).all())
        np.testing.assert_array_equal(counts, original_counts)

    def test_era5_24_slot_hourly_complete_day_selection_and_validation(self):
        # One complete 24-hour day (2000-01-01) + one incomplete day (2000-01-02, only 23 hours)
        day1 = [f"2000-01-01T{h:02d}:00" for h in range(24)]
        day2 = [f"2000-01-02T{h:02d}:00" for h in range(23)]
        times = np.array(day1 + day2, dtype="datetime64[ns]")
        indices, diag = control.era5_complete_day_indices(times, 2000, 2000, slots_per_day=24)
        self.assertEqual(len(indices), 24)
        np.testing.assert_array_equal(indices, np.arange(24))
        self.assertEqual(diag["slots_per_day"], 24)
        self.assertEqual(diag["complete_days"], 1)
        self.assertEqual(diag["incomplete_present_days"], 1)
        # Malformed 24-slot day (minute offset) MUST be rejected
        bad_day = [f"2000-01-01T{h:02d}:00" for h in range(23)] + ["2000-01-01T23:30"]
        with self.assertRaises(ValueError):
            control.era5_complete_day_indices(np.array(bad_day, dtype="datetime64[ns]"), 2000, 2000, slots_per_day=24)


if __name__ == "__main__":
    unittest.main()
