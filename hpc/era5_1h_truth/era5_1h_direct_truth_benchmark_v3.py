#!/usr/bin/env python3
"""CODE2 v2.0.2 Post-Hoc ERA5 1-Hourly Direct-Truth Estimator Benchmark (v3).

Directly benchmarks temporal aggregation estimators (month, d24, dmid, gc3, gc3m,
pl48) AND sub-daily sampling subsets (8pt_p0/p1/p2 3-hourly, 4pt_6h 6-hourly) against
EXACT 24-point 1-hourly ERA5 truth (1985-2014, 10,957 days) on the exact same
WeatherBench2 ARCO-ERA5 1h store, land-cell mapping, Beta TPC LUT, month-gate
(>=20 valid days/month), and curated-48 pathogen strata as CODE2 v2.0.2.

Key scientific purpose:
  - Directly resolves the critique that comparing CMIP6 3hr-based GC3-M error
    (0.0021) against ERA5 3h-vs-1h sampling error (0.0033) mixes datasets, host
    panels, and estimands.
  - Evaluates every estimator against BOTH exact 24-point (1h) truth AND 8-point
    (3h) truth on IDENTICAL ERA5 1h support, under BOTH UTC-day and Local-Solar-day
    definitions, across primary_9crops_70pairs, all_10crops_71pairs,
    aboveground_plus_floral, soil_or_seedling, illustrative_3_rusts, IN/SG, and
    the 48-curve function-only cropland benchmark.
  - Saves compact (n_crop x 48) annual estimator arrays to
    era5_1h_direct_truth_arrays_v3.npz so future stratum checks need zero GCS re-streaming.
  - Strictly non-destructive: writes ONLY to --out-dir (default:
    <run-dir>/era5_1h_direct_truth_v3) and refuses to modify frozen v2.0.2 directories.

Caveat documented transparently:
  - Daily extrema here are 24-point hourly discrete extrema (Tmin_24h, Tmax_24h)
    from 1.5-deg conservatively regridded ERA5 1h, which are narrower than
    continuous station thermometer Tmin/Tmax (quantified separately in the local
    GHCN-Daily / ASOS empirical audit).
"""
from __future__ import annotations

import argparse
import calendar
import datetime
import gc
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from panel_decision_utils import (
    ANNUAL_CROPS_8,
    CROPS_10,
    CROPS_9_PRIMARY,
    MIN_CELL_COVERAGE,
    MIN_VALID_DAYS_PER_MONTH,
    assert_safe_output_dir,
    build_curated_crop_hosts,
    build_exact_lut,
    build_stratum_masks,
    cell_metric,
    eval_daily_estimators,
    eval_rates_lut,
    load_and_validate_decision_table,
    now_utc,
    per_pathogen_spatial_r,
    rollup_additive,
    save_json,
)

ERA5_WB2_ZARR = "weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"
CELL_BLOCK = 128

CANONICAL_MONTH_LENGTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=int)
CANONICAL_MONTH_STARTS = np.r_[0, np.cumsum(CANONICAL_MONTH_LENGTHS)[:-1]]

UTC_ESTIMATORS = (
    "24hr_utc",
    "8pt_p0_utc",
    "8pt_p1_utc",
    "8pt_p2_utc",
    "4pt_6h_utc",
    "month_utc",
    "d24_utc",
    "dmid_utc",
    "gc3_utc",
    "gc3m_utc",
    "pl48_utc",
)
LOC_ESTIMATORS = (
    "24hr_loc",
    "8pt_p0_loc",
    "month_loc",
    "d24_loc",
    "dmid_loc",
    "gc3_loc",
    "gc3m_loc",
    "pl48_loc",
)
ALL_ESTIMATORS = UTC_ESTIMATORS + LOC_ESTIMATORS

CROP_STRATA_KEYS = (
    "aboveground_plus_floral",
    "aboveground_only",
    "floral_only",
    "aboveground_plus_floral_IN",
    "aboveground_plus_floral_SG",
    "mixed_organ",
    "soil_or_seedling",
    "special_vascular_vector_water",
    "illustrative_3_rusts",
    "IN_only",
    "SG_only",
    "exclude_cliff_lt3c",
)

FUNC48_STRATA_KEYS = (
    "func48_all_retained",
    "func48_IN_26",
    "func48_SG_22",
    "func48_legacy_complex_3",
    "func48_aboveground_plus_floral_24",
    "func48_mixed_organ_5",
    "func48_soil_or_seedling_13",
    "func48_special_3",
    "func48_exclude_cliff_46",
)


def solar_doy_gregorian(dates: list[datetime.date]) -> np.ndarray:
    """Canonical 365-day within-month interval midpoint solar DOY (exact match to gcm_worker._solar_doy)."""
    months = np.array([d.month - 1 for d in dates], dtype=int)
    days = np.array([d.day for d in dates], dtype=float)
    native_lengths = np.array([calendar.monthrange(d.year, d.month)[1] for d in dates], dtype=float)
    width = CANONICAL_MONTH_LENGTHS[months] / native_lengths
    left = CANONICAL_MONTH_STARTS[months] + (days - 1.0) * width
    right = CANONICAL_MONTH_STARTS[months] + days * width
    return (left + right) * 0.5 + 0.5


def era5_complete_day_indices(time_values, date_start: datetime.date, date_stop_exclusive: datetime.date, slots_per_day: int = 24):
    """Select complete UTC days in [date_start, date_stop_exclusive) with exact 24 hourly UTC slots."""
    values = np.asarray(time_values, dtype="datetime64[ns]")
    if values.ndim != 1 or np.any(np.isnat(values)):
        raise ValueError("ERA5 time coordinate must be 1D with no NaT")
    start = np.datetime64(date_start.isoformat())
    stop = np.datetime64(date_stop_exclusive.isoformat())
    indices = np.flatnonzero((values >= start) & (values < stop))
    indices = indices[np.argsort(values[indices], kind="stable")]
    selected = values[indices]
    if len(np.unique(selected)) != len(selected):
        raise ValueError("ERA5 time coordinate contains duplicate timestamps")
    dates = selected.astype("datetime64[D]")
    unique_dates, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    if np.any(counts > slots_per_day):
        raise ValueError(f"ERA5 date contains more than {slots_per_day} samples")
    complete = indices[counts[inverse] == slots_per_day]
    if len(complete):
        times_d = values[complete].reshape(-1, slots_per_day)
        offsets = (times_d - times_d[:, :1].astype("datetime64[D]")).astype("timedelta64[ns]").astype(np.int64)
        step_hr = 24 // slots_per_day
        expected = np.arange(0, 24, step_hr, dtype=np.int64) * 3_600_000_000_000
        bad = np.flatnonzero(np.any(offsets != expected, axis=1))
        if len(bad):
            day = str(times_d[bad[0], 0].astype("datetime64[D]"))
            raise ValueError(f"ERA5 malformed complete day {day}: require exact {slots_per_day}-slot UTC grid")
    expected_days = (date_stop_exclusive - date_start).days
    complete_dates = [
        datetime.date.fromisoformat(np.datetime_as_string(v, unit="D"))
        for v in values[complete[::slots_per_day]]
    ]
    diag = {
        "slots_per_day": int(slots_per_day),
        "expected_days": int(expected_days),
        "complete_days": int(len(complete) // slots_per_day),
        "incomplete_present_days": int(np.count_nonzero(counts < slots_per_day)),
        "missing_dates": int(expected_days - len(unique_dates)),
        "dropped_total_days": int(expected_days - len(complete) // slots_per_day),
    }
    return complete, complete_dates, diag


def run_era5_1h_accumulation(
    year_reader: Callable[[int], tuple[np.ndarray, list[datetime.date], dict]],
    y_start: int,
    y_end: int,
    u_lat: np.ndarray,
    u_lon: np.ndarray,
    lut: np.ndarray,
    i_lo: int,
    min_coverage: float = MIN_CELL_COVERAGE,
    cell_block: int = CELL_BLOCK,
    progress_cb: Callable[[int, dict], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Pure numerical ERA5 1-hourly accumulation engine over [y_start, y_end].

    year_reader(yr) returns (t_buf_days_24_u, buf_dates, slot_diag) where:
      - t_buf_days_24_u has shape (n_buf_days, 24, n_u) float32 in deg C
      - buf_dates is a sorted list of datetime.date of length n_buf_days
        containing all complete UTC days of yr, PLUS optional 1-day pre-halo
        (yr-1)-12-31 and/or 1-day post-halo (yr+1)-01-01 for exact local-solar
        day boundary windows across year transitions.
      - UTC estimators strictly use days with d.year == yr only!
      - Local-solar estimators strictly use local calendar days with d_loc.year == yr
        whose full 24-hour UTC window [j*24 - offset, j*24 - offset + 24) lies inside
        t_buf on consecutive UTC days!

    Returns (ann_means_u, ann_counts_u, diagnostics) where:
      - ann_means_u[est] has shape (n_u, n_s) float32 (NaN if below min_coverage)
      - ann_counts_u[est] has shape (n_u,) int32
    """
    n_u = len(u_lat)
    n_s = lut.shape[1]
    expected_days = (datetime.date(y_end + 1, 1, 1) - datetime.date(y_start, 1, 1)).days

    sums = {k: np.zeros((n_u, n_s), dtype=np.float64) for k in ALL_ESTIMATORS}
    cnts = {k: np.zeros(n_u, dtype=np.int32) for k in ALL_ESTIMATORS}

    audit_years = {y_start, (y_start + y_end) // 2, y_end}
    diag_utc = {
        "gc3m_clipped_cell_days": 0,
        "gc3m_total_cell_days": 0,
        "gc3m_mean_resid_sum_c": 0.0,
        "pl_audit_sampled_cell_days": 0,
        "pl_audit_abs_48_vs_96_sum": 0.0,
        "pl_audit_abs_48_vs_96_max": 0.0,
        "pl_audit_abs_96_vs_192_sum": 0.0,
        "pl_audit_abs_96_vs_192_max": 0.0,
    }
    diag_loc = dict(diag_utc)

    # Integer longitude solar-time offsets in [-12, +12] hours: LST = UTC + offset
    offsets = np.rint((((np.asarray(u_lon, dtype=np.float64) + 180.0) % 360.0) - 180.0) / 15.0).astype(int)
    unique_offsets = sorted(set(int(o) for o in offsets.tolist()))
    offset_cols = {off: np.where(offsets == off)[0] for off in unique_offsets}

    slot_diags_by_year = {}
    utc_month_gate_removed = 0
    loc_month_gate_removed = 0
    loc_gap_days_skipped = 0

    for yr in range(y_start, y_end + 1):
        t_buf, buf_dates, sdiag = year_reader(yr)
        slot_diags_by_year[str(yr)] = sdiag
        n_buf = len(buf_dates)
        if n_buf == 0:
            continue
        if t_buf.shape != (n_buf, 24, n_u):
            raise ValueError(f"Year {yr}: unexpected t_buf shape {t_buf.shape}, expected {(n_buf, 24, n_u)}")

        # Map exact in-year UTC dates
        in_yr_idx = [j for j, d in enumerate(buf_dates) if d.year == yr]
        if not in_yr_idx:
            continue
        yr_dates = [buf_dates[j] for j in in_yr_idx]
        yr_months = np.array([d.month - 1 for d in yr_dates], dtype=int)
        t_yr = t_buf[in_yr_idx]  # (n_d_yr, 24, n_u)
        fin_utc = np.all(np.isfinite(t_yr), axis=1)  # (n_d_yr, n_u)

        # ---- 1. UTC-day accumulation (exact >=20 valid days/month gate matching gcm_worker.py) ----
        for mi in range(12):
            dm = np.where(yr_months == mi)[0]
            if not len(dm):
                continue
            v0 = fin_utc[dm]  # (n_dm, n_u)
            enough = v0.sum(axis=0) >= MIN_VALID_DAYS_PER_MONTH
            vm = v0 & enough[None, :]
            utc_month_gate_removed += int((v0 & ~vm).sum())

            these_dates = [yr_dates[j] for j in dm]
            doys = solar_doy_gregorian(these_dates)
            t_mo = t_yr[dm]  # (n_dm, 24, n_u)
            t_mo_safe = np.where(vm[:, None, :], t_mo, 0.0)
            t_mean_d = t_mo_safe.mean(axis=1)  # (n_dm, n_u)
            t_min_d = np.where(vm[:, None, :], t_mo, np.inf).min(axis=1)
            t_max_d = np.where(vm[:, None, :], t_mo, -np.inf).max(axis=1)
            t_min_d = np.where(vm, t_min_d, 0.0)
            t_max_d = np.where(vm, t_max_d, 0.0)
            mean_month = np.where(vm, t_mean_d, 0.0).sum(axis=0) / np.maximum(vm.sum(axis=0), 1)
            do_audit = (yr in audit_years) and (mi in (0, 3, 6, 9))

            for c0 in range(0, n_u, cell_block):
                c1 = min(c0 + cell_block, n_u)
                v = vm[:, c0:c1]  # (n_dm, nc)
                if not np.any(v):
                    continue
                sub_t = t_mo[:, :, c0:c1]
                r24_acc = np.zeros((len(dm), c1 - c0, n_s), dtype=np.float32)
                r8_p0 = np.zeros_like(r24_acc)
                r8_p1 = np.zeros_like(r24_acc)
                r8_p2 = np.zeros_like(r24_acc)
                r4_6h = np.zeros_like(r24_acc)

                for h in range(24):
                    rh = eval_rates_lut(lut, i_lo, sub_t[:, h, :], v)
                    r24_acc += rh
                    mod3 = h % 3
                    if mod3 == 0:
                        r8_p0 += rh
                    elif mod3 == 1:
                        r8_p1 += rh
                    else:
                        r8_p2 += rh
                    if h % 6 == 0:
                        r4_6h += rh

                daily_est = eval_daily_estimators(
                    lut,
                    i_lo,
                    t_mean_d[:, c0:c1],
                    t_min_d[:, c0:c1],
                    t_max_d[:, c0:c1],
                    v,
                    u_lat[c0:c1],
                    doys,
                    diag=diag_utc,
                    audit=do_audit,
                )
                r_month = eval_rates_lut(lut, i_lo, np.broadcast_to(mean_month[c0:c1], v.shape), v)

                batch_utc = {
                    "24hr_utc": r24_acc * np.float32(1.0 / 24.0),
                    "8pt_p0_utc": r8_p0 * np.float32(0.125),
                    "8pt_p1_utc": r8_p1 * np.float32(0.125),
                    "8pt_p2_utc": r8_p2 * np.float32(0.125),
                    "4pt_6h_utc": r4_6h * np.float32(0.25),
                    "month_utc": r_month,
                    "d24_utc": daily_est["d24"],
                    "dmid_utc": daily_est["dmid"],
                    "gc3_utc": daily_est["gc3"],
                    "gc3m_utc": daily_est["gc3m"],
                    "pl48_utc": daily_est["pl48"],
                }
                v_cnt = v.sum(axis=0, dtype=np.int32)
                for k, arr in batch_utc.items():
                    sums[k][c0:c1] += np.where(v[:, :, None], arr, 0.0).sum(axis=0, dtype=np.float64)
                    cnts[k][c0:c1] += v_cnt

        # ---- 2. Local-Solar-day accumulation (exact 1h integer longitude offset, LST = UTC + offset) ----
        # Flat hourly buffer for consecutive-day slicing
        flat_buf = t_buf.reshape(n_buf * 24, n_u)
        total_buf_hours = n_buf * 24

        for off in unique_offsets:
            cols_all = offset_cols[off]
            if not len(cols_all):
                continue
            # Build exact valid local dates in yr for this offset
            valid_loc_entries = []
            for j_buf in in_yr_idx:
                h0 = j_buf * 24 - off
                h1 = h0 + 24
                if h0 < 0 or h1 > total_buf_hours:
                    loc_gap_days_skipped += len(cols_all)
                    continue
                d_start = h0 // 24
                d_end = (h1 - 1) // 24
                if d_end > d_start and buf_dates[d_end] != buf_dates[d_start] + datetime.timedelta(days=1):
                    loc_gap_days_skipped += len(cols_all)
                    continue
                valid_loc_entries.append((buf_dates[j_buf], h0))

            if not valid_loc_entries:
                continue
            loc_dates_yr = [e[0] for e in valid_loc_entries]
            loc_h0 = np.array([e[1] for e in valid_loc_entries], dtype=np.int64)
            loc_months = np.array([d.month - 1 for d in loc_dates_yr], dtype=int)

            for mi in range(12):
                dm = np.where(loc_months == mi)[0]
                if not len(dm):
                    continue
                these_dates = [loc_dates_yr[j] for j in dm]
                doys = solar_doy_gregorian(these_dates)
                h_grid = loc_h0[dm, None] + np.arange(24, dtype=np.int64)[None, :]  # (n_dm, 24)
                do_audit = (yr in audit_years) and (mi in (0, 3, 6, 9))

                for k0 in range(0, len(cols_all), cell_block):
                    cols = cols_all[k0 : min(k0 + cell_block, len(cols_all))]
                    seg = flat_buf[h_grid][:, :, cols]  # (n_dm, 24, nc_sub)
                    v0 = np.all(np.isfinite(seg), axis=1)  # (n_dm, nc_sub)
                    enough = v0.sum(axis=0) >= MIN_VALID_DAYS_PER_MONTH
                    v = v0 & enough[None, :]
                    loc_month_gate_removed += int((v0 & ~v).sum())
                    if not np.any(v):
                        continue

                    seg_safe = np.where(v[:, None, :], seg, 0.0)
                    t_mean_l = seg_safe.mean(axis=1)
                    t_min_l = np.where(v, np.where(v[:, None, :], seg, np.inf).min(axis=1), 0.0)
                    t_max_l = np.where(v, np.where(v[:, None, :], seg, -np.inf).max(axis=1), 0.0)
                    mean_mo_l = np.where(v, t_mean_l, 0.0).sum(axis=0) / np.maximum(v.sum(axis=0), 1)

                    r24_l = np.zeros((len(dm), len(cols), n_s), dtype=np.float32)
                    r8_l = np.zeros_like(r24_l)
                    for h in range(24):
                        rh = eval_rates_lut(lut, i_lo, seg[:, h, :], v)
                        r24_l += rh
                        if h % 3 == 0:
                            r8_l += rh

                    daily_l = eval_daily_estimators(
                        lut,
                        i_lo,
                        t_mean_l,
                        t_min_l,
                        t_max_l,
                        v,
                        u_lat[cols],
                        doys,
                        diag=diag_loc,
                        audit=do_audit,
                    )
                    r_mo_l = eval_rates_lut(lut, i_lo, np.broadcast_to(mean_mo_l, v.shape), v)

                    batch_loc = {
                        "24hr_loc": r24_l * np.float32(1.0 / 24.0),
                        "8pt_p0_loc": r8_l * np.float32(0.125),
                        "month_loc": r_mo_l,
                        "d24_loc": daily_l["d24"],
                        "dmid_loc": daily_l["dmid"],
                        "gc3_loc": daily_l["gc3"],
                        "gc3m_loc": daily_l["gc3m"],
                        "pl48_loc": daily_l["pl48"],
                    }
                    v_cnt = v.sum(axis=0, dtype=np.int32)
                    for k, arr in batch_loc.items():
                        sums[k][cols] += np.where(v[:, :, None], arr, 0.0).sum(axis=0, dtype=np.float64)
                        cnts[k][cols] += v_cnt

        del t_buf, t_yr, flat_buf
        gc.collect()
        if progress_cb is not None:
            progress_cb(yr, sdiag)

    # Finalize annual means with coverage gate
    ann_means_u: dict[str, np.ndarray] = {}
    cells_below_cov = {}
    for k in ALL_ESTIMATORS:
        cnt = cnts[k]
        elig = cnt >= (min_coverage * expected_days)
        cells_below_cov[k] = int((~elig).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_arr = np.where(elig[:, None], sums[k] / np.maximum(cnt[:, None], 1), np.nan).astype(np.float32)
        ann_means_u[k] = mean_arr

    def _finalize_diag(d: dict) -> dict:
        out_d = dict(d)
        tot = max(1, out_d["gc3m_total_cell_days"])
        out_d["gc3m_clip_pct"] = round(100.0 * out_d["gc3m_clipped_cell_days"] / tot, 4)
        out_d["gc3m_mean_preserv_mae_c"] = round(out_d.pop("gc3m_mean_resid_sum_c") / tot, 6)
        samp = max(1, out_d["pl_audit_sampled_cell_days"] * n_s)
        for a, b in ((48, 96), (96, 192)):
            key = f"pl_audit_abs_{a}_vs_{b}"
            out_d[key + "_mean"] = round(out_d.pop(key + "_sum") / samp, 7)
            out_d[key + "_max"] = round(out_d[key + "_max"], 7)
        return out_d

    diagnostics = {
        "y_start": int(y_start),
        "y_end": int(y_end),
        "expected_days": int(expected_days),
        "min_cell_coverage": float(min_coverage),
        "min_valid_days_per_month": int(MIN_VALID_DAYS_PER_MONTH),
        "n_unique_cells": int(n_u),
        "n_species": int(n_s),
        "utc_month_gate_removed_cell_days": int(utc_month_gate_removed),
        "loc_month_gate_removed_cell_days": int(loc_month_gate_removed),
        "loc_gap_cell_days_skipped": int(loc_gap_days_skipped),
        "cells_below_coverage": cells_below_cov,
        "min_valid_days_24hr_utc": int(cnts["24hr_utc"].min()) if n_u else 0,
        "min_valid_days_24hr_loc": int(cnts["24hr_loc"].min()) if n_u else 0,
        "utc_estimator_diagnostics": _finalize_diag(diag_utc),
        "loc_estimator_diagnostics": _finalize_diag(diag_loc),
        "utc_slot_diagnostics_by_year": slot_diags_by_year,
    }
    return ann_means_u, cnts, diagnostics


def _eval_pair_matrix(
    est_cs: np.ndarray, ref_cs: np.ndarray, w_cell: np.ndarray, active_threshold: float = 0.01
) -> dict:
    """Exact paired finite + active (ref >= active_threshold) metrics matching cell_metric."""
    fin = np.isfinite(est_cs) & np.isfinite(ref_cs)
    active = fin & (ref_cs >= active_threshold)
    diff = est_cs - ref_cs
    abs_err = np.abs(diff)
    sq_err = diff * diff

    out: dict = {}
    for key, mat in [
        ("aw_mae", abs_err),
        ("aw_signed_bias", diff),
        ("aw_mse", sq_err),
        ("aw_mean_ref", ref_cs),
        ("aw_mean_est", est_cs),
    ]:
        val, num, den = cell_metric(mat, active, w_cell)
        out[key], out[key + "_numerator"], out[key + "_denominator_ha"] = val, num, den

    out["aw_rmse"] = float(np.sqrt(out["aw_mse"])) if np.isfinite(out["aw_mse"]) and out["aw_mse"] >= 0 else float("nan")
    obs_cell = np.any(fin, axis=1)
    out["eligible_observed_ha"] = float(w_cell[obs_cell].sum())
    out["total_host_crop_ha"] = float(w_cell[np.isfinite(w_cell) & (w_cell > 0)].sum())
    out["n_active_cell_sp_pairs"] = int(active.sum())
    out["n_observed_cell_sp_pairs"] = int(fin.sum())
    r_med, r_q25, r_q75, r_pool = per_pathogen_spatial_r(est_cs, ref_cs, active)
    out["spatial_r_per_sp_median"] = r_med
    out["spatial_r_per_sp_q25"] = r_q25
    out["spatial_r_per_sp_q75"] = r_q75
    out["spatial_r_pooled"] = r_pool
    return out


def summarize_era5_1h_benchmarks(
    ann_means_crop: dict[str, np.ndarray],
    dec_df: pd.DataFrame,
    retained_48_idx: np.ndarray,
    ha_by_crop: dict[str, np.ndarray],
    total_10crops_ha: np.ndarray,
    total_9crops_ha: np.ndarray,
    active_threshold: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize ERA5 1h direct-truth benchmarks across all curated crop panels, strata,
    and 48-curve function-only rollups against BOTH 24h (1h truth) and 8pt (3h subset).

    ann_means_crop[est] has shape (n_crop, 48) aligned with retained_48_idx.
    """
    n_c = len(total_10crops_ha)
    unweighted_cells = np.ones(n_c, dtype=np.float64)
    global_to_pos48 = {int(g): i for i, g in enumerate(retained_48_idx)}
    strata_masks = build_stratum_masks(dec_df)
    hosts = build_curated_crop_hosts(dec_df, CROPS_10)

    # All (day_convention, reference_name, ref_key, estimator_keys) comparison suites
    suites = [
        (
            "utc_day",
            "era5_24hr_1h_truth",
            "24hr_utc",
            ("8pt_p0_utc", "8pt_p1_utc", "8pt_p2_utc", "4pt_6h_utc", "month_utc", "d24_utc", "dmid_utc", "gc3_utc", "gc3m_utc", "pl48_utc"),
        ),
        (
            "utc_day",
            "era5_8pt_p0_3h_subset",
            "8pt_p0_utc",
            ("month_utc", "d24_utc", "dmid_utc", "gc3_utc", "gc3m_utc", "pl48_utc"),
        ),
        (
            "local_solar_day",
            "era5_24hr_1h_truth",
            "24hr_loc",
            ("8pt_p0_loc", "month_loc", "d24_loc", "dmid_loc", "gc3_loc", "gc3m_loc", "pl48_loc"),
        ),
        (
            "local_solar_day",
            "era5_8pt_p0_3h_subset",
            "8pt_p0_loc",
            ("month_loc", "d24_loc", "dmid_loc", "gc3_loc", "gc3m_loc", "pl48_loc"),
        ),
    ]

    per_crop_rows = []
    stratum_crop_rows = []
    per_species_rows = []
    func48_rows = []

    for day_conv, ref_label, ref_key, est_keys in suites:
        ref_full = ann_means_crop[ref_key].astype(np.float64)
        for est_key in est_keys:
            est_full = ann_means_crop[est_key].astype(np.float64)

            # 1. Per-crop & exact cell-level strata
            for cr in CROPS_10:
                sp_glob = hosts[cr]
                cells = np.where(ha_by_crop[cr] > 10.0)[0]
                if not len(cells) or not len(sp_glob):
                    continue
                pos48 = np.array([global_to_pos48[int(g)] for g in sp_glob], dtype=int)
                w = ha_by_crop[cr][cells]
                est_m = est_full[cells][:, pos48]
                ref_m = ref_full[cells][:, pos48]

                mc = _eval_pair_matrix(est_m, ref_m, w, active_threshold=active_threshold)
                per_crop_rows.append(
                    dict(
                        day_convention=day_conv,
                        reference_truth=ref_label,
                        reference_key=ref_key,
                        estimator=est_key,
                        crop=cr,
                        n_species=int(len(sp_glob)),
                        **mc,
                    )
                )

                for st_key in CROP_STRATA_KEYS:
                    keep = strata_masks[st_key][sp_glob]
                    if not np.any(keep):
                        continue
                    ms = _eval_pair_matrix(est_m[:, keep], ref_m[:, keep], w, active_threshold=active_threshold)
                    stratum_crop_rows.append(
                        dict(
                            day_convention=day_conv,
                            reference_truth=ref_label,
                            reference_key=ref_key,
                            estimator=est_key,
                            crop=cr,
                            stratum=st_key,
                            n_species=int(keep.sum()),
                            **ms,
                        )
                    )

            # 2. Function-only 48-curve cropland benchmark (all 48 retained curves incl. 3 legacy complexes)
            for w_label, w_vec in [
                ("total_9crops_excl_coffee_ha", total_9crops_ha),
                ("total_10crops_ha", total_10crops_ha),
                ("unweighted_active_cells", unweighted_cells),
            ]:
                for f_key in FUNC48_STRATA_KEYS:
                    keep48 = strata_masks[f_key][retained_48_idx]
                    if not np.any(keep48):
                        continue
                    mf = _eval_pair_matrix(est_full[:, keep48], ref_full[:, keep48], w_vec, active_threshold=active_threshold)
                    func48_rows.append(
                        dict(
                            day_convention=day_conv,
                            reference_truth=ref_label,
                            reference_key=ref_key,
                            estimator=est_key,
                            crop_scope=f"function_only_48curves_{w_label}",
                            panel_stratum=f_key,
                            n_curves=int(keep48.sum()),
                            **mf,
                        )
                    )

            # 3. Per-species breakdown for all 48 retained curves (weighted by total_9crops_excl_coffee_ha)
            for pos_i, sp_g in enumerate(retained_48_idx):
                sr = dec_df.iloc[int(sp_g)]
                msp = _eval_pair_matrix(
                    est_full[:, pos_i : pos_i + 1],
                    ref_full[:, pos_i : pos_i + 1],
                    total_9crops_ha,
                    active_threshold=active_threshold,
                )
                per_species_rows.append(
                    dict(
                        day_convention=day_conv,
                        reference_truth=ref_label,
                        reference_key=ref_key,
                        estimator=est_key,
                        species_index=int(sp_g),
                        species_clean=str(sr["species_clean"]),
                        display_name=str(sr["display_name"]),
                        process=str(sr["process"]),
                        process_group=str(sr["process_group"]),
                        use_scope=str(sr["use_scope"]),
                        retained_crop_pairs=str(sr["retained_crop_pairs"]) if pd.notna(sr["retained_crop_pairs"]) else "",
                        upper_margin_c=float(sr["upper_margin_c"]),
                        is_cliff_lt3c=int(sr["is_cliff_lt3c"]),
                        **msp,
                    )
                )

    df_crop = pd.DataFrame(per_crop_rows)
    df_st = pd.DataFrame(stratum_crop_rows)
    df_sp = pd.DataFrame(per_species_rows)
    df_f48 = pd.DataFrame(func48_rows)

    grp = ["day_convention", "reference_truth", "reference_key", "estimator"]
    rollup_parts = []
    for scope_name, crops_sel in [
        ("primary_9crops_70pairs", CROPS_9_PRIMARY),
        ("all_10crops_71pairs", CROPS_10),
        ("annual_8crops_67pairs", ANNUAL_CROPS_8),
    ]:
        sub = df_crop[df_crop["crop"].isin(crops_sel)]
        if not sub.empty:
            r = rollup_additive(sub, grp)
            r["crop_scope"] = scope_name
            r["panel_stratum"] = "all_curated_crop_attributed"
            rollup_parts.append(r)

    if not df_st.empty:
        for scope_name, crops_sel in [("primary_9crops", CROPS_9_PRIMARY), ("all_10crops", CROPS_10)]:
            sub = df_st[df_st["crop"].isin(crops_sel)]
            if not sub.empty:
                r = rollup_additive(sub, grp + ["stratum"])
                r["crop_scope"] = scope_name
                r["panel_stratum"] = r.pop("stratum")
                rollup_parts.append(r)

    if not df_f48.empty:
        rollup_parts.append(df_f48)

    df_rollup = pd.concat(rollup_parts, ignore_index=True)
    if not df_rollup.empty:
        df_rollup["aw_rmse"] = np.where(
            np.isfinite(df_rollup["aw_mse"]) & (df_rollup["aw_mse"] >= 0),
            np.sqrt(df_rollup["aw_mse"]),
            np.nan,
        )
        # Add convenience % MAE reduction vs month / d24 / dmid within each (day_convention, reference_truth, crop_scope, panel_stratum)
        base_cols = ["day_convention", "reference_truth", "crop_scope", "panel_stratum"]
        for ref_prefix, col_out in [("month_", "pct_mae_reduction_vs_month"), ("d24_", "pct_mae_reduction_vs_d24"), ("dmid_", "pct_mae_reduction_vs_dmid")]:
            base_rows = df_rollup[df_rollup["estimator"].str.startswith(ref_prefix)][base_cols + ["aw_mae"]].rename(
                columns={"aw_mae": f"_base_{ref_prefix}"}
            )
            df_rollup = df_rollup.merge(base_rows, on=base_cols, how="left")
            bcol = f"_base_{ref_prefix}"
            df_rollup[col_out] = np.where(
                np.isfinite(df_rollup[bcol]) & (df_rollup[bcol] > 0),
                100.0 * (1.0 - df_rollup["aw_mae"] / df_rollup[bcol]),
                np.nan,
            )
            df_rollup = df_rollup.drop(columns=[bcol])

    return df_rollup, df_crop, df_sp


def main() -> None:
    import gcsfs
    import xarray as xr

    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument(
        "--decision-csv",
        default=str(SCRIPT_DIR / "inputs" / "PATHOGEN_51_PANEL_DECISION.csv"),
        help="Path to PATHOGEN_51_PANEL_DECISION.csv",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to <run-dir>/era5_1h_direct_truth_v3; NEVER overwrites v2.0.2 dirs)",
    )
    ap.add_argument("--y-start", type=int, default=1985)
    ap.add_argument("--y-end", type=int, default=2014)
    ap.add_argument("--min-coverage", type=float, default=MIN_CELL_COVERAGE)
    args = ap.parse_args()

    if not 0.90 <= args.min_coverage <= 1.0:
        ap.error("min-coverage must be in [0.90, 1.0]")

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (run_dir / "era5_1h_direct_truth_v3").resolve()
    assert_safe_output_dir(run_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = json.loads((run_dir / "prepare_status.json").read_text(encoding="utf-8"))
    if prep.get("status") != "READY":
        raise RuntimeError("Run-local prepared inputs are not READY.")

    decision_csv = Path(args.decision_csv).resolve()
    worker_sp_csv = run_dir / "inputs" / "curated_51_pathogens_v2.csv"
    dec_df, dec_summary = load_and_validate_decision_table(decision_csv, worker_sp_csv)

    retained_48_idx = np.where(dec_df["is_retained_curve"].to_numpy(dtype=bool))[0]
    sp48_df = dec_df.iloc[retained_48_idx].reset_index(drop=True)
    lut48, i_lo = build_exact_lut(sp48_df)

    crop_npz_path = Path(prep["cropgrids_npz"])
    if not crop_npz_path.is_file():
        raise FileNotFoundError(f"Missing cropgrids_npz: {crop_npz_path}")
    crop = dict(np.load(crop_npz_path, allow_pickle=False))
    lat_1d = crop["lat_1deg"].astype(np.float64)
    lon_1d = crop["lon_1deg"].astype(np.float64)
    act_r, act_c = np.where(crop["total_10crops_ha"] > 100.0)
    c_lat = lat_1d[act_r]
    c_lon = lon_1d[act_c]

    # PREFLIGHT: verify cell ordering and v2.0.2 cross-check keys BEFORE hours of streaming
    era5_v202_path = Path(prep.get("era5_npz", ""))
    crosscheck_keys = ["era5_ann_therm_24hr", "era5_ann_therm_8hr_p0", "era5_ann_therm_8hr_p1", "era5_ann_therm_8hr_p2", "era5_ann_therm_6hr"]
    if not era5_v202_path.is_file():
        raise FileNotFoundError(f"v2.0.2 ERA5 benchmark npz required for cross-check gate: {era5_v202_path}")
    with np.load(era5_v202_path, allow_pickle=False) as e5_pre:
        if "act_r" in e5_pre.files and "act_c" in e5_pre.files:
            if not (np.array_equal(e5_pre["act_r"].astype(int), act_r) and np.array_equal(e5_pre["act_c"].astype(int), act_c)):
                raise ValueError("Cropland cell ordering differs from v2.0.2 ERA5 benchmark npz; refusing to run.")
        for k_old in crosscheck_keys:
            if k_old not in e5_pre.files:
                raise KeyError(f"Cross-check key {k_old} missing in {era5_v202_path}")
            if e5_pre[k_old].shape != (len(act_r), 51):
                raise ValueError(f"Cross-check key {k_old} has shape {e5_pre[k_old].shape}, expected {(len(act_r), 51)}")
    print(f"[era5_1h_v3] PREFLIGHT OK: cell ordering and {len(crosscheck_keys)} v2.0.2 cross-check keys verified", flush=True)

    ha_by_crop = {cr: crop[f"ha_{cr}"][act_r, act_c].astype(np.float64) for cr in CROPS_10}
    total_10crops_ha = crop["total_10crops_ha"][act_r, act_c].astype(np.float64)
    total_9crops_ha = sum(ha_by_crop[cr] for cr in CROPS_9_PRIMARY)

    # Open WeatherBench2 ARCO-ERA5 1h Zarr (exact same store & land-cell mapping as code2_control.py)
    gcs = gcsfs.GCSFileSystem(token="anon")
    ds = xr.open_zarr(gcs.get_mapper(ERA5_WB2_ZARR), consolidated=True)
    e_lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    e_lon = np.asarray(ds["longitude"].values, dtype=np.float64) % 360.0
    lsm = np.asarray(ds["land_sea_mask"].transpose("latitude", "longitude").values, dtype=np.float64)

    land_r, land_c = np.where(lsm >= 0.5)
    lr_rad = np.radians(e_lat[land_r])
    lc_rad = np.radians(e_lon[land_c])
    land_xyz = np.column_stack([np.cos(lr_rad) * np.cos(lc_rad), np.cos(lr_rad) * np.sin(lc_rad), np.sin(lr_rad)])

    cr_rad = np.radians(c_lat)
    cc_rad = np.radians(c_lon % 360.0)
    crop_xyz = np.column_stack([np.cos(cr_rad) * np.cos(cc_rad), np.cos(cr_rad) * np.sin(cc_rad), np.sin(cr_rad)])

    nearest_land_idx = np.empty(len(act_r), dtype=np.int32)
    for i0 in range(0, len(act_r), 512):
        i1 = min(i0 + 512, len(act_r))
        nearest_land_idx[i0:i1] = np.argmax(crop_xyz[i0:i1] @ land_xyz.T, axis=1)

    crop_e_ilat = land_r[nearest_land_idx]
    crop_e_ilon = land_c[nearest_land_idx]
    uniq_pairs, crop_to_uniq = np.unique(np.column_stack([crop_e_ilat, crop_e_ilon]), axis=0, return_inverse=True)
    u_ilat, u_ilon = uniq_pairs[:, 0], uniq_pairs[:, 1]
    u_lat = e_lat[u_ilat]
    u_lon = e_lon[u_ilon]
    n_u = len(u_ilat)
    print(
        f"[era5_1h_v3] Mapped {len(act_r)} 1-deg cropland cells -> {n_u} unique ERA5 land cells (lsm>=0.5) | "
        f"{len(retained_48_idx)} curated curves | {args.y_start}-{args.y_end}",
        flush=True,
    )

    time_vals = ds["time"].values
    da_t = ds["2m_temperature"].transpose("time", "latitude", "longitude")

    def _read_gcs_retry(sel_idx: np.ndarray, label: str) -> np.ndarray:
        sel_arg = (
            slice(int(sel_idx[0]), int(sel_idx[-1]) + 1)
            if (len(sel_idx) > 1 and np.all(np.diff(sel_idx) == 1))
            else sel_idx
        )
        last_exc = None
        for att in range(4):
            try:
                full = da_t.isel(time=sel_arg).values
                sub = full[:, u_ilat, u_ilon].astype(np.float32)
                del full
                return sub
            except Exception as exc:
                last_exc = exc
                ws = 5 * (2 ** att)
                print(f"  [WARN] ERA5 GCS retry {att+1}/4 for {label} ({exc}); sleeping {ws}s", flush=True)
                time.sleep(ws)
        raise RuntimeError(f"ERA5 GCS read failed for {label}: {last_exc}") from last_exc

    def year_reader(yr: int) -> tuple[np.ndarray, list[datetime.date], dict]:
        # Include 1-day pre-halo (yr-1)-12-31 and 1-day post-halo (yr+1)-01-01 when available
        d_start = datetime.date(yr, 1, 1) - datetime.timedelta(days=1)
        d_stop = datetime.date(yr + 1, 1, 1) + datetime.timedelta(days=1)
        idx_buf, buf_dates, _ = era5_complete_day_indices(time_vals, d_start, d_stop, slots_per_day=24)
        _, _, sdiag_yr = era5_complete_day_indices(time_vals, datetime.date(yr, 1, 1), datetime.date(yr + 1, 1, 1), slots_per_day=24)
        if not len(idx_buf):
            return np.empty((0, 24, n_u), dtype=np.float32), [], sdiag_yr
        t_blk = _read_gcs_retry(idx_buf, f"era5_1h_t_{yr}") - np.float32(273.15)
        return t_blk.reshape(len(buf_dates), 24, n_u), buf_dates, sdiag_yr

    def progress_cb(yr: int, sdiag: dict) -> None:
        if yr in (args.y_start, args.y_end) or (yr % 5 == 0):
            print(
                f"  [era5_1h_v3] Finished {yr} ({time.time() - t0:.1f}s) | complete_days={sdiag['complete_days']}",
                flush=True,
            )

    ann_means_u, ann_cnts_u, acc_diag = run_era5_1h_accumulation(
        year_reader=year_reader,
        y_start=args.y_start,
        y_end=args.y_end,
        u_lat=u_lat,
        u_lon=u_lon,
        lut=lut48,
        i_lo=i_lo,
        min_coverage=args.min_coverage,
        progress_cb=progress_cb,
    )
    ds.close()

    # Map unique ERA5 land cells back to 9,287 1-deg cropland cells
    ann_means_crop = {k: ann_means_u[k][crop_to_uniq] for k in ALL_ESTIMATORS}
    ann_cnts_crop = {k: ann_cnts_u[k][crop_to_uniq] for k in ALL_ESTIMATORS}

    # Built-in cross-check against cached v2.0.2 era5_1deg_1985_2014_benchmark_v202.npz
    v202_crosscheck = {}
    era5_v202_path = Path(prep.get("era5_npz", ""))
    if era5_v202_path.is_file() and args.y_start == 1985 and args.y_end == 2014:
        with np.load(era5_v202_path, allow_pickle=False) as e5:
            pairs_check = [
                ("24hr_utc", "era5_ann_therm_24hr"),
                ("8pt_p0_utc", "era5_ann_therm_8hr_p0"),
                ("8pt_p1_utc", "era5_ann_therm_8hr_p1"),
                ("8pt_p2_utc", "era5_ann_therm_8hr_p2"),
                ("4pt_6h_utc", "era5_ann_therm_6hr"),
            ]
            for k_new, k_old in pairs_check:
                if k_old in e5:
                    old_48 = e5[k_old][:, retained_48_idx].astype(np.float64)
                    new_48 = ann_means_crop[k_new].astype(np.float64)
                    fin = np.isfinite(old_48) & np.isfinite(new_48)
                    max_d = float(np.max(np.abs(new_48[fin] - old_48[fin]))) if np.any(fin) else float("nan")
                    v202_crosscheck[k_new] = {
                        "v202_key": k_old,
                        "n_finite_compared": int(fin.sum()),
                        "max_abs_diff": round(max_d, 8) if np.isfinite(max_d) else None,
                    }

    # HARD GATE: the 24/8/4-point UTC truths must reproduce the frozen v2.0.2 ERA5 benchmark
    CROSSCHECK_TOL = 1e-5
    crosscheck_pass = bool(len(v202_crosscheck) == 5) and all(
        (v["n_finite_compared"] > 0) and (v["max_abs_diff"] is not None) and (v["max_abs_diff"] <= CROSSCHECK_TOL)
        for v in v202_crosscheck.values()
    )
    print(f"[era5_1h_v3] v2.0.2 cross-check pass={crosscheck_pass} (tol={CROSSCHECK_TOL}): {v202_crosscheck}", flush=True)
    run_status = "DONE" if crosscheck_pass else "DONE_CROSSCHECK_FAILED"

    df_rollup, df_crop, df_sp = summarize_era5_1h_benchmarks(
        ann_means_crop=ann_means_crop,
        dec_df=dec_df,
        retained_48_idx=retained_48_idx,
        ha_by_crop=ha_by_crop,
        total_10crops_ha=total_10crops_ha,
        total_9crops_ha=total_9crops_ha,
    )

    df_rollup.to_csv(out_dir / "era5_1h_direct_truth_rollup_v3.csv", index=False, lineterminator="\n")
    df_crop.to_csv(out_dir / "era5_1h_direct_truth_per_crop_v3.csv", index=False, lineterminator="\n")
    df_sp.to_csv(out_dir / "era5_1h_direct_truth_per_species_v3.csv", index=False, lineterminator="\n")

    # Save compact (n_crop, 48) float32 arrays for instant offline future slicing
    npz_payload = {
        "act_r": act_r.astype(np.int16),
        "act_c": act_c.astype(np.int16),
        "retained_species_indices": retained_48_idx.astype(np.int16),
        "species_clean": np.array(sp48_df["species_clean"].astype(str).tolist(), dtype=str),
        "expected_days": np.asarray(acc_diag["expected_days"], dtype=np.int32),
    }
    for k in ALL_ESTIMATORS:
        npz_payload[f"ann_{k}"] = ann_means_crop[k].astype(np.float32)
        npz_payload[f"cnt_{k}"] = ann_cnts_crop[k].astype(np.int32)
    np.savez_compressed(out_dir / "era5_1h_direct_truth_arrays_v3.npz", **npz_payload)

    with pd.ExcelWriter(out_dir / "ERA5_1H_DIRECT_TRUTH_V3_SUMMARY.xlsx", engine="openpyxl") as xw:
        for sheet, frame in [
            ("Direct_Truth_Rollups", df_rollup),
            ("Per_Crop_ERA5_1h", df_crop),
            ("Per_Species_48Curves", df_sp),
        ]:
            if not frame.empty:
                frame.to_excel(xw, sheet_name=sheet[:31], index=False)

    verdict = {
        "script": "era5_1h_direct_truth_benchmark_v3.py",
        "package_version": "2.0.2_posthoc_v3",
        "status": run_status,
        "v202_crosscheck_pass": crosscheck_pass,
        "v202_crosscheck_tolerance": CROSSCHECK_TOL,
        "source_run_dir": str(run_dir),
        "output_dir": str(out_dir),
        "era5_source": f"gs://{ERA5_WB2_ZARR}",
        "period": f"{args.y_start}-{args.y_end}",
        "daily_extrema_caveat": (
            "Daily Tmin/Tmax/Tmean are derived from 24-point hourly ERA5 values (discrete 1h extrema on 1.5-deg "
            "conservatively regridded land cells), which are slightly narrower than continuous thermometer Tmin/Tmax."
        ),
        "decision_manifest": dec_summary,
        "accumulation_diagnostics": acc_diag,
        "v202_era5_benchmark_crosscheck": v202_crosscheck,
        "elapsed_seconds": round(time.time() - t0, 1),
        "finished_utc": now_utc(),
    }
    save_json(out_dir / "era5_1h_direct_truth_verdict.json", verdict)
    save_json(
        out_dir / "era5_1h_direct_truth_status.json",
        dict(status=run_status, finished_utc=verdict["finished_utc"], elapsed_seconds=verdict["elapsed_seconds"]),
    )
    print(f"ERA5_1H_DIRECT_TRUTH_V3_STATUS={run_status} | elapsed={verdict['elapsed_seconds']}s | out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
