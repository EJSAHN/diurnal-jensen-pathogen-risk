"""Unit tests for the v2 local mean-solar day windows (post-review UTC-day fix).

UT4a  Synthetic UTC series whose value encodes the local solar hour: every returned day must start at
      local hour 0 and end at local hour 23, for western, eastern, zero and large offsets.
UT4b  Returned local dates must match the local calendar date of each window.
UT4c  "utc" mode must reproduce the original v1 behaviour bit-for-bit.
UT4d  Every calendar month of 1995-2024 must remain represented after trimming.
UT4e  Smoke test: compute_site_daily_matrices() runs on a synthetic 30-year site in both modes,
      and a mid-afternoon UTC boundary (lon -105) changes daily Tmin/Tmax/DTR as expected.
"""
from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd

dj = import_module("02_diurnal_jensen_lib")


def synthetic_utc_series(lon: float, dates: pd.DatetimeIndex) -> np.ndarray:
    n = 24 * len(dates)
    utc_hour = np.arange(n) % 24
    off = dj.solar_offset_hours(lon)
    return ((utc_hour + off) % 24 * 100).astype(np.int16)


def run() -> dict:
    out = {}
    dates = pd.date_range("1995-01-01", "2024-12-31", freq="D")

    # UT4a + UT4b
    for lon in (-119.79, -75.21, -6.45, 0.0, 26.62, 105.75, 147.37, 179.9, -179.9):
        x = synthetic_utc_series(lon, dates)
        seg, ddates, off = dj.to_daily_windows(x, lon, dates, mode="local_solar")
        days = seg.reshape(-1, 24)
        assert np.all(days[:, 0] == 0) and np.all(days[:, 23] == 2300), f"window misaligned at lon {lon}"
        expected_n = len(dates) - (0 if off == 0 else 1)
        assert days.shape[0] == expected_n == len(ddates), f"day count wrong at lon {lon}"
        start = (-off) % 24 if off != 0 else 0
        first_utc_ts = dates[0] + pd.Timedelta(hours=start)
        assert (first_utc_ts + pd.Timedelta(hours=off)).normalize() == ddates[0], f"date label wrong at lon {lon}"
        out[f"UT4ab_lon_{lon:+.2f}"] = {"offset_h": off, "n_days": int(days.shape[0]), "first_local_date": str(ddates[0].date())}

    # UT4c
    x = synthetic_utc_series(-75.0, dates)
    seg, ddates, off = dj.to_daily_windows(x, -75.0, dates, mode="utc")
    assert off == 0 and np.array_equal(seg, x) and ddates.equals(dates)
    out["UT4c_utc_mode_identity"] = "PASS"

    # UT4d
    for lon in (-110.0, 140.0):
        _, ddates, _ = dj.to_daily_windows(synthetic_utc_series(lon, dates), lon, dates, mode="local_solar")
        ym = set(zip(ddates.year, ddates.month))
        assert len(ym) == 360, f"missing months at lon {lon}"
        assert set(ddates.year) == set(range(1995, 2025))
    out["UT4d_all_360_months_present"] = "PASS"

    # UT4e smoke test with patched validation engine
    v = import_module("04_locked_external_validation")
    rng = np.random.default_rng(7)
    lon, lat = -105.0, 38.0
    off = dj.solar_offset_hours(lon)
    n_h = 24 * len(dates)
    utc_hour = np.arange(n_h) % 24
    local_hour = (utc_hour + off) % 24
    local_day_idx = (np.arange(n_h) + off) // 24 + 1
    seasonal = 10.0 + 12.0 * np.sin(2 * np.pi * (local_day_idx % 365 - 110) / 365.0)
    synoptic = rng.normal(0, 2.5, len(dates) + 2)[local_day_idx]
    diurnal = 6.0 * np.cos(2 * np.pi * (local_hour - 15) / 24.0)
    temp = seasonal + synoptic + diurnal
    c100 = np.round(temp * 100).astype(np.int16)

    sp = pd.DataFrame({"t_min": [5.0, 2.0], "t_opt": [25.0, 18.0], "t_max": [32.0, 30.0]})
    t_lo = float(np.floor(c100.min() / 100) - 2)
    t_hi = float(np.ceil(c100.max() / 100) + 2)
    lut, i_lo = v.build_exact_lut(t_lo, t_hi, sp, a=1.0)
    res = {}
    for mode in ("utc", "local_solar"):
        seg, ddates, _ = dj.to_daily_windows(c100, lon, dates, mode=mode)
        est_map, climate, *_ = v.compute_site_daily_matrices(
            seg, lat, ddates, lut, i_lo, (1.86, -0.17, 2.20), (1.86, -0.17, 2.20)
        )
        res[mode] = {
            "mean_dtr_c": round(climate["mean_dtr_c"], 3),
            "mean_diurnal_asym_c": round(climate["mean_diurnal_asym_c"], 3),
            "frontal_day_pct": round(climate["frontal_day_pct"], 2),
            "mae_30yr_dmid_sp0": round(float(abs(est_map["dmid"][:, 0].mean() - est_map["hourly"][:, 0].mean())), 5),
        }
    assert res["local_solar"]["mean_dtr_c"] < res["utc"]["mean_dtr_c"]
    assert abs(res["local_solar"]["mean_dtr_c"] - 12.0) < 0.05
    out["UT4e_smoke_lon_-105"] = res
    return out


if __name__ == "__main__":
    results = run()
    print(json.dumps(results, indent=2))
    res_dir = PROJECT_ROOT / "results"
    if res_dir.exists():
        (res_dir / "day_window_unit_tests.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("ALL DAY-WINDOW TESTS PASSED")
