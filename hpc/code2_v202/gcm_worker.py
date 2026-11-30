#!/usr/bin/env python3
"""Per-GCM worker: paired finite daily support and direct daily season integration.

Monthly diagnostic arrays coexist with direct annual and GGCMI scenario summaries.
Calendar translation is explicit; clipped GC3-M is not universally mean-preserving,
and PL48 is a finite quadrature approximation without a universal error bound.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import s3fs
import xarray as xr
from calendar_utils import (CALENDAR_TRANSLATION, canonical_calendar_family, canonical_intervals,
                            map_daily_weights, expected_dates_like, consecutive_day_mask,
                            check_regular_three_hour_day)

# Locked v2 pilot temperature-calibrated continuous C^0 Parton-Logan parameters
PL_TEMP_PARAMS = (2.6893, 0.9154, 2.0756)
GC3_NODES = np.cos(np.array([1.0, 3.0, 5.0]) * math.pi / 6.0)  # (+sqrt(3)/2, 0, -sqrt(3)/2)

PERIODS = (
    ("hist", "historical", 1985, 2014),
    ("ssp245", "ssp245", 2071, 2100),
    ("ssp585", "ssp585", 2071, 2100),
)

THERM_RAW_ESTS = ("3hr", "month", "d24_gcm", "dmid_gcm", "gc3_gcm", "gc3m_gcm", "pl_gcm", "3hr_loc", "d24_loc", "gc3_loc", "gc3m_loc", "pl_loc")
THERM_BC_ESTS = ("3hr_bc", "month_bc", "d24_bc", "gc3_bc", "gc3m_bc", "pl_bc")
HYGRO_ESTS = ("3hr_coupled_85", "3hr_decoupled_85", "daily_naive_85", "3hr_coupled_ramp", "3hr_decoupled_ramp", "daily_naive_ramp",
              "6hr_coupled_85", "6hr_decoupled_85", "6hr_daily_naive_85", "6hr_coupled_ramp", "6hr_decoupled_ramp", "6hr_daily_naive_ramp")
MIN_CELL_COVERAGE = 0.90
CELL_BLOCK = 128

MIN_VALID_DAYS_PER_MONTH = 20  # Month requires >= 20 valid days for monthly-mean estimator


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_exact_lut(sp_df: pd.DataFrame, t_lo: float = -60.0, t_hi: float = 65.0) -> tuple[np.ndarray, int]:
    """0.01 C lookup table (float32) for Yan-Hunt Beta TPC (a=1.0)."""
    i_lo = int(round(t_lo * 100.0))
    i_hi = int(round(t_hi * 100.0))
    temps = np.arange(i_lo, i_hi + 1, dtype=np.float64)[:, None] / 100.0
    t_min = sp_df["t_min"].to_numpy(dtype=np.float64)[None, :]
    t_opt = sp_df["t_opt"].to_numpy(dtype=np.float64)[None, :]
    t_max = sp_df["t_max"].to_numpy(dtype=np.float64)[None, :]
    b = (t_opt - t_min) / (t_max - t_opt)
    inside = (temps > t_min) & (temps < t_max)
    u = np.where(inside, temps - t_min, 1.0)
    v = np.where(inside, t_max - temps, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (t_max - t_opt)) + b * np.log(u / (t_opt - t_min))), 0.0)
    return np.clip(r, 0.0, 1.0).astype(np.float32), i_lo


def daylength_hours(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Vectorized Forsythe (1995) daylength for lat (n_cells,) and doy (n_days,)."""
    theta = 0.2163108 + 2.0 * np.arctan(0.9671396 * np.tan(0.00860 * (doy[:, None] - 186.0)))
    phi = np.arcsin(0.39795 * np.cos(theta))
    lat_r = np.radians(np.clip(lat_deg[None, :], -65.0, 65.0))
    arg = (math.sin(math.radians(0.8333)) + np.sin(lat_r) * np.sin(phi)) / (np.cos(lat_r) * np.cos(phi))
    return np.clip(24.0 - (24.0 / math.pi) * np.arccos(np.clip(arg, -1.0, 1.0)), 4.0, 20.0)


def parton_logan_48pt_unit(lat_deg: np.ndarray, doy: np.ndarray, a_lag: float, b_lag: float, c_decay: float, n_points: int = 48) -> np.ndarray:
    """Continuous C^0 v2 Parton-Logan dimensionless diurnal waveform at 48 half-hourly midpoints
    (0.25, 0.75, ..., 23.75 h). Returns (n_days, n_cells, 48) float32.
    This finite midpoint quadrature has no universal convergence error bound."""
    dl = daylength_hours(lat_deg, doy)  # (D, C)
    t_sr = 12.0 - 0.5 * dl
    t_ss = 12.0 + 0.5 * dl
    t_min_h = np.clip(t_sr + b_lag, 0.25, t_ss - 1.0)
    denom_day = np.maximum(dl + 2.0 * a_lag - 2.0 * b_lag, 2.0)
    nl_eff = np.maximum((24.0 - t_ss) + t_min_h, 2.0)
    s_ss = np.sin(math.pi * np.clip((t_ss - t_min_h) / denom_day, 0.0, 1.0))

    if n_points < 1:
        raise ValueError("PL quadrature needs positive n_points")
    hrs = ((np.arange(n_points, dtype=np.float64) + 0.5) * (24.0 / n_points))[None, None, :]
    tmin3 = t_min_h[:, :, None]
    tss3 = t_ss[:, :, None]
    is_day = (hrs >= tmin3) & (hrs <= tss3)
    s_day = np.sin(math.pi * np.clip((hrs - tmin3) / denom_day[:, :, None], 0.0, 1.0))
    t_after = np.where(hrs > tss3, hrs - tss3, (24.0 - tss3) + hrs)
    z_night = np.clip(t_after / nl_eff[:, :, None], 0.0, 1.0)
    exp_full = math.exp(-c_decay)
    decay = (np.exp(-c_decay * z_night) - exp_full) / (1.0 - exp_full)
    s_night = s_ss[:, :, None] * decay
    return np.where(is_day, s_day, s_night).astype(np.float32)


def rh_from_tas_huss_masked(t_c: np.ndarray, q_kgkg: np.ndarray, p_sfc_pa: np.ndarray) -> np.ndarray:
    """Relative humidity (%) from T (C), specific humidity (kg/kg), and surface pressure (Pa),
    strictly preserving NaN whenever any input is non-finite."""
    fin = (np.isfinite(t_c) & np.isfinite(q_kgkg) & np.isfinite(p_sfc_pa)
           & (p_sfc_pa > 20000.0) & (q_kgkg >= 0.0) & (q_kgkg <= 0.1))
    t_safe = np.where(fin, t_c, 0.0)
    q_safe = np.where(fin, np.clip(q_kgkg, 0.0, 0.1), 0.0)
    p_safe = np.where(fin, p_sfc_pa, 101325.0)
    es = 610.94 * np.exp((17.625 * t_safe) / np.maximum(t_safe + 243.04, 1.0))
    e = (q_safe * p_safe) / (0.622 + 0.378 * q_safe)
    rh = np.clip(100.0 * e / np.maximum(es, 1.0), 0.0, 100.0)
    return np.where(fin, rh, np.nan).astype(np.float32)


def eval_lut_masked_sum(lut: np.ndarray, i_lo: int, temps_dc: np.ndarray, valid_dc: np.ndarray) -> np.ndarray:
    """Strictly masked LUT sum over axis 0: invalid entries contribute 0 to sum and MUST NOT be
    included in caller's denominator! temps_dc & valid_dc have shape (D, C); returns (C, S) float64."""
    n_d, n_c = temps_dc.shape
    n_grid, n_s = lut.shape
    out = np.zeros((n_c, n_s), dtype=np.float64)
    for c0 in range(0, n_c, 256):
        c1 = min(c0 + 256, n_c)
        acc = np.zeros((c1 - c0, n_s), dtype=np.float64)
        for d0 in range(0, n_d, 128):
            d1 = min(d0 + 128, n_d)
            vm = valid_dc[d0:d1, c0:c1]
            if not np.any(vm):
                continue
            sub = np.where(vm, temps_dc[d0:d1, c0:c1], 0.0)
            idx = np.clip(np.round(sub * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
            vals = lut[idx] * vm.astype(np.float32)[:, :, None]
            acc += vals.sum(axis=0, dtype=np.float64)
        out[c0:c1] = acc
    return out


def open_zarr_s3(fs: s3fs.S3FileSystem, zstore: str) -> xr.Dataset:
    path = zstore.replace("s3://", "").rstrip("/")
    tc = xr.coders.CFDatetimeCoder(use_cftime=True)
    return xr.open_zarr(fs.get_mapper(path), consolidated=True, decode_times=tc)


def read_isel_retry(da: xr.DataArray, idx: np.ndarray, u_ilat: np.ndarray, u_ilon: np.ndarray, label: str, retries: int = 4) -> np.ndarray:
    """Read (T, nlat, nlon) slice from S3 Zarr with exponential backoff and extract unique cells."""
    last_exc = None
    for attempt in range(retries):
        try:
            full = da.isel(time=idx).values
            sub = full[:, u_ilat, u_ilon].astype(np.float32)
            del full
            return sub
        except Exception as exc:
            last_exc = exc
            wait_s = 5 * (2 ** attempt)
            print(f"    [WARN] S3 retry {attempt + 1}/{retries} for {label} ({exc}); sleeping {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed S3 read for {label} after {retries} retries: {last_exc}") from last_exc


def map_gcm_land_cells(
    gcm_lat: np.ndarray, gcm_lon: np.ndarray, sftlf: np.ndarray, crop_npz: dict, sites_df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Map active 1-deg CROPGRIDS cropland cells AND 36 held-out sites to nearest LAND GCM cell
    (native fx/sftlf >= 0.5, spherical chord distance — NEVER snaps coastal cropland to ocean!)."""
    sft = np.asarray(sftlf, dtype=np.float64)
    if sft.ndim == 3:
        sft = sft[0]
    if np.nanmax(sft) > 1.5:
        sft = sft / 100.0
    land_r, land_c = np.where(np.isfinite(sft) & (sft >= 0.5))
    if len(land_r) < 50:
        land_r, land_c = np.where(np.isfinite(sft) & (sft > 0.05))

    g_lon_360 = gcm_lon % 360.0
    lr_rad = np.radians(gcm_lat[land_r])
    lc_rad = np.radians(g_lon_360[land_c])
    land_xyz = np.column_stack([np.cos(lr_rad) * np.cos(lc_rad), np.cos(lr_rad) * np.sin(lc_rad), np.sin(lr_rad)])

    def snap_points(lats_deg: np.ndarray, lons_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        la_r = np.radians(lats_deg)
        lo_r = np.radians(lons_deg % 360.0)
        pts = np.column_stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)])
        best = np.empty(len(lats_deg), dtype=np.int32)
        dist_km = np.empty(len(lats_deg), dtype=np.float64)
        for i0 in range(0, len(lats_deg), 512):
            i1 = min(i0 + 512, len(lats_deg))
            dots = np.clip(pts[i0:i1] @ land_xyz.T, -1.0, 1.0)
            j = np.argmax(dots, axis=1)
            best[i0:i1] = j
            dist_km[i0:i1] = 6371.0 * np.arccos(dots[np.arange(i1 - i0), j])
        return land_r[best], land_c[best], dist_km

    lat_1d = crop_npz["lat_1deg"].astype(np.float64)
    lon_1d = crop_npz["lon_1deg"].astype(np.float64)
    act_r, act_c = np.where(crop_npz["total_10crops_ha"] > 100.0)
    crop_ilat, crop_ilon, crop_dist_km = snap_points(lat_1d[act_r], lon_1d[act_c])
    site_ilat, site_ilon, site_dist_km = snap_points(
        sites_df["req_lat"].to_numpy(dtype=np.float64), sites_df["req_lon"].to_numpy(dtype=np.float64)
    )

    all_pairs = np.vstack([np.column_stack([crop_ilat, crop_ilon]), np.column_stack([site_ilat, site_ilon])])
    uniq_pairs, inv = np.unique(all_pairs, axis=0, return_inverse=True)
    n_crop = len(act_r)
    crop_to_uniq = inv[:n_crop]
    site_to_uniq = inv[n_crop:]
    u_sft = sft[uniq_pairs[:, 0], uniq_pairs[:, 1]]
    diag = {
        "n_gcm_land_cells": int(len(land_r)),
        "n_unique_matched_land_cells": int(len(uniq_pairs)),
        "mean_crop_snap_km": round(float(crop_dist_km.mean()), 1),
        "p95_crop_snap_km": round(float(np.percentile(crop_dist_km, 95)), 1),
        "max_crop_snap_km": round(float(crop_dist_km.max()), 1),
        "min_matched_sftlf": round(float(np.nanmin(u_sft)), 3),
        "mean_matched_sftlf": round(float(np.nanmean(u_sft)), 3),
    }
    return uniq_pairs[:, 0], uniq_pairs[:, 1], act_r, act_c, crop_to_uniq, site_to_uniq, diag


def load_native_amon_ps(fs: s3fs.S3FileSystem, zstore: str, y0: int, y1: int, u_ilat: np.ndarray, u_ilon: np.ndarray) -> np.ndarray:
    """Compute 12-month climatological native surface pressure (12, n_uniq) in Pa from Amon/ps."""
    ds = open_zarr_s3(fs, zstore)
    yrs = np.asarray(ds["time"].dt.year.values)
    mos = np.asarray(ds["time"].dt.month.values)
    idx = np.where((yrs >= y0) & (yrs <= y1))[0]
    if len(np.unique(yrs[idx]*100+mos[idx])) != len(idx):
        raise ValueError("Duplicate Amon pressure month")
    if len(idx) < 12:
        raise RuntimeError(f"Insufficient Amon/ps months in {y0}-{y1}: {len(idx)}")
    ps_vals = read_isel_retry(ds["ps"], idx, u_ilat, u_ilon, f"Amon_ps_{y0}-{y1}")
    ds.close()
    ps_mon = np.full((12, len(u_ilat)), np.nan, dtype=np.float32)
    m_sel = mos[idx]
    for mi in range(1, 13):
        mm = m_sel == mi
        if np.any(mm):
            block = ps_vals[mm]
            finite = np.isfinite(block) & (block > 20000.0)
            count = finite.sum(axis=0)
            ps_mon[mi - 1] = np.where(count >= MIN_CELL_COVERAGE * (y1-y0+1),
                                      np.where(finite, block, 0).sum(axis=0)/np.maximum(count,1), np.nan).astype(np.float32)
    return ps_mon


def compute_gcm_hist_monthly_t(
    fs: s3fs.S3FileSystem, day_tas_store: str, y0: int, y1: int, u_ilat: np.ndarray, u_ilon: np.ndarray
) -> np.ndarray:
    """Quickly compute GCM 1985-2014 12-month mean temperature (12, n_uniq) in C for ERA5 bias correction."""
    ds = open_zarr_s3(fs, day_tas_store)
    yrs = np.asarray(ds["time"].dt.year.values)
    mos = np.asarray(ds["time"].dt.month.values)
    t_sum = np.zeros((12, len(u_ilat)), dtype=np.float64)
    t_cnt = np.zeros((12, len(u_ilat)), dtype=np.int64)
    for b0 in range(y0, y1 + 1):
        b1 = b0
        idx = np.where((yrs >= b0) & (yrs <= b1))[0]
        if len(idx) == 0:
            continue
        vals = read_isel_retry(ds["tas"], idx, u_ilat, u_ilon, f"hist_clim_tas_{b0}-{b1}") - np.float32(273.15)
        mb = mos[idx]
        for mi in range(1, 13):
            sel = mb == mi
            if not np.any(sel):
                continue
            sub = vals[sel]
            fin = np.isfinite(sub)
            t_sum[mi - 1] += np.where(fin, sub, 0.0).sum(axis=0, dtype=np.float64)
            t_cnt[mi - 1] += fin.sum(axis=0, dtype=np.int64)
    native_expected = expected_dates_like(_date_only(ds["time"].values[0]), y0, y1)
    expected_per_month = np.bincount([d.month-1 for d in native_expected], minlength=12)[:, None]
    ds.close()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(t_cnt >= MIN_CELL_COVERAGE*expected_per_month, t_sum / np.maximum(t_cnt,1), np.nan).astype(np.float32)


def _map_sorted_keys(keys: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Order-safe mapping; duplicate timestamps are ambiguous and rejected."""
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate timestamp keys")
    u_keys, first_idx = np.unique(keys, return_index=True)  # np.unique returns sorted unique keys!
    pos = np.searchsorted(u_keys, targets)
    assert np.all(pos < len(u_keys)) and np.array_equal(u_keys[pos], targets), "Timestamp key lookup failed"
    return first_idx[pos]


def benchmark_3hr_ps_vs_amon_ps(
    fs: s3fs.S3FileSystem, stores: dict, ps3_store: str, ps_amon_hist: np.ndarray,
    u_ilat: np.ndarray, u_ilon: np.ndarray, lut: np.ndarray, i_lo: int
) -> dict:
    """Direct 3-year (2000-2002) benchmark comparing native 3hr/ps vs Amon/ps for RH & hygro_coupled_85."""
    ds_t = open_zarr_s3(fs, stores["3hr_historical_tas"])
    ds_q = open_zarr_s3(fs, stores["3hr_historical_huss"])
    ds_p = open_zarr_s3(fs, ps3_store)
    y0, y1 = 2000, 2002
    kt, _, _, _, _ = _time_keys_3hr(ds_t)
    kq, _, _, _, _ = _time_keys_3hr(ds_q)
    kp, _, _, _, _ = _time_keys_3hr(ds_p)
    mt = (kt >= y0 * 1000000) & (kt < (y1 + 1) * 1000000)
    common = np.intersect1d(np.intersect1d(kt[mt], kq), kp)
    it = _map_sorted_keys(kt, common)
    iq = _map_sorted_keys(kq, common)
    ip = _map_sorted_keys(kp, common)
    mos = (common // 10000) % 100 - 1
    t3 = read_isel_retry(ds_t["tas"], it, u_ilat, u_ilon, "ps_bench_tas") - np.float32(273.15)
    q3 = read_isel_retry(ds_q["huss"], iq, u_ilat, u_ilon, "ps_bench_huss")
    p3 = read_isel_retry(ds_p["ps"], ip, u_ilat, u_ilon, "ps_bench_ps3")
    for d in (ds_t, ds_q, ds_p):
        d.close()
    rh_3p = rh_from_tas_huss_masked(t3, q3, p3)
    rh_am = rh_from_tas_huss_masked(t3, q3, ps_amon_hist[mos])
    fin = np.isfinite(rh_3p) & np.isfinite(rh_am)
    rh_mae = float(np.mean(np.abs(rh_3p[fin] - rh_am[fin])))
    w85_agree = float(np.mean((rh_3p[fin] >= 85.0) == (rh_am[fin] >= 85.0))) * 100.0
    # Exact 3-year mean absolute difference in hygro_coupled_85 across 51 pathogens on 256-cell sample
    sub_c = np.linspace(0, len(u_ilat) - 1, min(256, len(u_ilat)), dtype=np.int32)
    n_grid, n_s = lut.shape
    fin_s = fin[:, sub_c]
    idx_s = np.clip(np.round(np.where(fin_s, t3[:, sub_c], 0.0) * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
    diff_sum = np.zeros((len(sub_c), n_s), dtype=np.float64)
    for step0 in range(0, len(common), 256):
        step1 = min(step0 + 256, len(common))
        r_b = lut[idx_s[step0:step1]] * fin_s[step0:step1, :, None].astype(np.float32)
        dw = (rh_3p[step0:step1, sub_c] >= 85.0).astype(np.float32) - (rh_am[step0:step1, sub_c] >= 85.0).astype(np.float32)
        diff_sum += (r_b * dw[:, :, None]).sum(axis=0, dtype=np.float64)
    cnt_c = fin_s.sum(axis=0, dtype=np.float64)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_abs_diff = float(np.nanmean(np.where(cnt_c > 0, np.abs(diff_sum / cnt_c), np.nan)))
    return {
        "n_matched_3hr_steps_2000_2002": int(len(common)),
        "rh_mae_pct_3hrps_vs_amonps": round(rh_mae, 4),
        "rh85_gate_agreement_pct": round(w85_agree, 3),
        "hygro_coupled_85_mean_abs_diff": round(mean_abs_diff, 6),
    }


def _time_keys_3hr(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for component in ("minute", "second", "microsecond"):
        value = getattr(ds["time"].dt, component, None)
        if value is not None and np.any(np.asarray(value.values) != 0):
            raise ValueError("3hr timestamps must fall on exact whole hours")
    yr = np.asarray(ds["time"].dt.year.values, dtype=np.int64)
    mo = np.asarray(ds["time"].dt.month.values, dtype=np.int64)
    dy = np.asarray(ds["time"].dt.day.values, dtype=np.int64)
    hr = np.asarray(ds["time"].dt.hour.values, dtype=np.int64)
    doy = np.asarray(ds["time"].dt.dayofyear.values, dtype=np.int64)
    key = yr * 1000000 + mo * 10000 + dy * 100 + hr
    return key, yr, mo, dy, doy


def _time_keys_day(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yr = np.asarray(ds["time"].dt.year.values, dtype=np.int64)
    mo = np.asarray(ds["time"].dt.month.values, dtype=np.int64)
    dy = np.asarray(ds["time"].dt.day.values, dtype=np.int64)
    doy = np.asarray(ds["time"].dt.dayofyear.values, dtype=np.int64)
    key = yr * 10000 + mo * 100 + dy
    return key, yr, mo, doy


def _rates(lut, i_lo, temp, valid):
    """Daily response arrays; missing inputs never become valid zero responses."""
    safe = np.clip(np.where(valid, temp, 0.0), i_lo/100.0, (i_lo+len(lut)-1)/100.0)
    idx = np.rint(safe * 100).astype(np.int32) - i_lo
    return np.where(valid[..., None], lut[idx], 0.0)


def _daily_models(lut, i_lo, mean, low, high, valid, lat, doy, diag=None, audit=False):
    mid, span = (low + high) * 0.5, np.maximum(high - low, 0.0)
    raw_alpha = np.where(valid, (2.0 / math.sqrt(3.0)) * (mid - mean) / np.maximum(span, 1e-4), 0.0)
    alpha = np.clip(raw_alpha, -1.0 / 3.0, 1.0 / 3.0)
    upper = _rates(lut, i_lo, mid + span * GC3_NODES[0] * 0.5, valid)
    center = _rates(lut, i_lo, mid, valid)
    lower = _rates(lut, i_lo, mid + span * GC3_NODES[2] * 0.5, valid)
    out = {"d24": _rates(lut, i_lo, mean, valid), "dmid": center,
           "gc3": (upper + center + lower) / 3.0,
           "gc3m": (1/3-alpha[..., None])*upper + center/3 + (1/3+alpha[..., None])*lower}
    wave = parton_logan_48pt_unit(lat, doy, *PL_TEMP_PARAMS)
    acc = np.zeros_like(center)
    for h in range(48):
        acc += _rates(lut, i_lo, low + span * wave[:, :, h], valid)
    out["pl"] = acc / 48.0
    if audit and diag is not None and np.any(valid):
        positions = np.argwhere(valid)
        sample = positions[np.unique([0, len(positions)-1])]
        dd, cc = sample[:, 0], sample[:, 1]
        estimates = {48: out["pl"][dd,cc]}
        for resolution in (96,192):
            wave_audit = parton_logan_48pt_unit(lat[cc], doy[dd], *PL_TEMP_PARAMS, n_points=resolution)
            waveform = wave_audit[np.arange(len(sample)),np.arange(len(sample))]
            response = np.zeros((len(sample),lut.shape[1]),np.float64)
            for h in range(resolution):
                response += _rates(lut,i_lo,low[dd,cc]+span[dd,cc]*waveform[:,h],np.ones(len(sample),bool))
            estimates[resolution] = response/resolution
        diag["pl_audit_sampled_cell_days"] += len(sample)
        for a,b in ((48,96),(96,192)):
            difference = np.abs(estimates[a]-estimates[b])
            key = f"pl_audit_abs_{a}_vs_{b}"
            diag[key+"_sum"] += float(difference.sum())
            diag[key+"_max"] = max(diag[key+"_max"],float(difference.max()))
    if diag is not None:
        diag["gc3m_gcm_clipped_cell_days"] += int((valid & (np.abs(raw_alpha) > 1/3)).sum())
        diag["gc3m_gcm_total_cell_days"] += int(valid.sum())
        reconstructed = mid - math.sqrt(3.0) * span * alpha / 2.0
        diag["gc3m_gcm_mean_resid_sum_c"] += float(np.where(valid, np.abs(reconstructed-mean), 0).sum(dtype=np.float64))
    return out


def _date_only(value):
    if isinstance(value, np.datetime64):
        return value.astype('datetime64[D]').astype(object)
    return value.replace(hour=0, minute=0, second=0, microsecond=0) if hasattr(value, 'hour') else value


def _solar_doy(dates):
    """365-day solar phase, with month anchors preserved in leap/360-day calendars."""
    lo, hi = canonical_intervals(dates)
    return (lo + hi) * 0.5 + 0.5


def _calendar_name(ds):
    value = ds["time"].values[0]
    return str(getattr(value, "calendar", ds["time"].encoding.get("calendar", "standard")))


class ExactSeasonAccumulator:
    """Integrate per-day responses before temporal reduction, only for crop/host pairs."""
    def __init__(self, contexts, expected_dates, n_species):
        self.states = []
        self.methods = THERM_RAW_ESTS + THERM_BC_ESTS + HYGRO_ESTS
        # Native dates are mapped to a canonical 365-day calendar within each month.
        # Summing translated weights over every expected date gives the coverage denominator.
        lo, hi = canonical_intervals(expected_dates)
        coeff = np.zeros(365, dtype=np.float64)
        for left, right in zip(lo, hi):
            for j in range(int(np.floor(left)), min(365, int(np.ceil(right)))):
                coeff[j] += max(0.0, min(right, j+1)-max(left, j)) / (right-left)
        for ctx in contexts or []:
            cells = np.asarray(ctx["cells"], dtype=np.int64)
            species = np.asarray(ctx["species"], dtype=np.int64)
            weights = np.asarray(ctx["weights"])
            if weights.shape != (365, len(cells)):
                raise ValueError(f"Invalid calendar dimensions for {ctx['name']}: {weights.shape}")
            finite = np.all(np.isfinite(weights), axis=0)
            expected = np.where(finite, coeff @ np.nan_to_num(weights, nan=0.0).astype(np.float64), np.nan)
            st = dict(ctx, cells=cells, species=species, expected=expected,
                      sums={k: np.zeros((len(cells), len(species)), dtype=np.float64) for k in self.methods},
                      counts={k: np.zeros(len(cells), dtype=np.float64) for k in self.methods})
            st["buckets"] = {}
            for c0 in range(0, int(np.max(ctx["unique"])) + 1 if len(cells) else 0, CELL_BLOCK):
                ix = np.where((ctx["unique"] >= c0) & (ctx["unique"] < c0 + CELL_BLOCK))[0]
                if len(ix):
                    st["buckets"][c0] = ix
            self.states.append(st)

    def add(self, dates, c0, responses, masks, unique_indices=None):
        # unique_indices supports local-solar longitude subsets within a unique-cell block.
        for st in self.states:
            ix = st["buckets"].get(c0)
            if ix is None or not len(st["species"]):
                continue
            loc = st["unique"][ix] - c0
            if unique_indices is not None:
                lookup = {int(v): j for j, v in enumerate(unique_indices)}
                keep = np.array([int(v) in lookup for v in st["unique"][ix]])
                ix = ix[keep]
                if not len(ix):
                    continue
                loc = np.array([lookup[int(v)] for v in st["unique"][ix]])
            weight = map_daily_weights(dates, st["weights"][:, ix])
            for key, response in responses.items():
                weighted_valid = np.where(masks[key][:, loc] & np.isfinite(weight), weight, 0.0)
                vals = response[:, loc][:, :, st["species"]]
                st["sums"][key][ix] += np.einsum('dc,dcs->cs', weighted_valid, vals, dtype=np.float64, optimize=True)
                st["counts"][key][ix] += weighted_valid.sum(axis=0, dtype=np.float64)

    def export(self, sink):
        diagnostics = {}
        for st in self.states:
            prefix = f"season_{st['name']}_"
            sink[prefix + "expected_days"] = st["expected"].astype(np.float32)
            diagnostics[st["name"]] = {}
            for key in self.methods:
                count = st["counts"][key]
                eligible = (st["expected"] > 0) & (count >= MIN_CELL_COVERAGE * st["expected"])
                kind = "hygro" if key in HYGRO_ESTS else "therm"
                sink[prefix + kind + "_" + key] = np.where(eligible[:, None], st["sums"][key] / np.maximum(count[:, None], 1e-30), np.nan).astype(np.float32)
                sink[prefix + "count_" + key] = count.astype(np.float32)
                diagnostics[st["name"]][key] = int((~eligible).sum())
        return diagnostics


def process_period(
    fs, stores, exp_name, y_start, y_end, u_ilat, u_ilon, u_lat, u_lon,
    ps_mon_pa, bc_shift_mon, lut, i_lo, season_context=None, exact_sink=None,
):
    """One-year reads; common cell-date support precedes every raw thermal sum.

    Exact annual and seasonal outputs are written into exact_sink. Monthly arrays
    are retained as diagnostics and are not used to reconstruct growing seasons.
    The local-solar sensitivity has its own identically paired 3hr_loc reference.
    """
    n_c, n_s = len(u_ilat), lut.shape[1]
    datasets = [open_zarr_s3(fs, stores[f"{freq}_{exp_name}_{var}"])
                for freq, var in [("3hr", "tas"), ("3hr", "huss"), ("day", "tas"), ("day", "tasmin"), ("day", "tasmax")]]
    ds_3t, ds_3q, ds_dt, ds_dn, ds_dx = datasets
    cal_by_input = {
        k: _calendar_name(ds)
        for k, ds in zip(("3hr_tas", "3hr_huss", "day_tas", "day_tasmin", "day_tasmax"), datasets)
    }
    cal_families = {canonical_calendar_family(c, y_start) for c in cal_by_input.values()}
    if len(cal_families) != 1:
        raise ValueError(
            f"Daily and 3hr input calendars differ ({cal_by_input}); date labels cannot establish identical days"
        )
    cal_family = next(iter(cal_families))
    k3t, y3t, _, _, doy3t = _time_keys_3hr(ds_3t)
    k3q, _, _, _, _ = _time_keys_3hr(ds_3q)
    daily_keys = [_time_keys_day(ds)[0] for ds in (ds_dt, ds_dn, ds_dx)]
    for keys in [k3t, k3q] + daily_keys:
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Duplicate timestamp/date keys in input store")
    common3raw = np.intersect1d(k3t[(y3t >= y_start) & (y3t <= y_end)], k3q)
    dk, counts = np.unique(common3raw // 100, return_counts=True)
    complete = []
    starts_raw = np.r_[0, np.cumsum(counts)]
    for j in np.where(counts == 8)[0]:
        day = dk[j]
        hours = common3raw[starts_raw[j]:starts_raw[j+1]] % 100
        if not check_regular_three_hour_day(hours):
            raise ValueError(f"Irregular eight-slot 3hr day {day}: {hours.tolist()}")
        complete.append(day)
    common_day = daily_keys[0]
    for key in daily_keys[1:]:
        common_day = np.intersect1d(common_day, key)
    common_day = common_day[(common_day // 10000 >= y_start) & (common_day // 10000 <= y_end)]
    shared = np.intersect1d(complete, common_day)
    if not len(shared):
        raise RuntimeError("No shared complete UTC days")
    common3 = common3raw[np.isin(common3raw // 100, shared)]
    slots = (common3 % 100).reshape(-1, 8)
    if not np.all(slots == slots[0]):
        raise ValueError("3hr UTC phase changes within period")
    idx3t, idx3q = _map_sorted_keys(k3t, common3), _map_sorted_keys(k3q, common3)
    idxdays = [_map_sorted_keys(key, shared) for key in daily_keys]
    dates = [_date_only(v) for v in ds_3t["time"].values[idx3t[::8]]]
    # Equality of decoded (year, month, day) tuples is checked in addition to integer labels
    # (safe across modern Gregorian cftime subclasses such as DatetimeProlepticGregorian vs DatetimeGregorian).
    for ds, idx in zip((ds_dt, ds_dn, ds_dx), idxdays):
        for a, b in zip(dates, ds["time"].values[idx]):
            bd = _date_only(b)
            if (int(a.year), int(a.month), int(a.day)) != (int(bd.year), int(bd.month), int(bd.day)):
                raise ValueError("Decoded daily/3hr native dates differ")
    expected_dates = expected_dates_like(dates[0], y_start, y_end)
    expected_days = len(expected_dates)
    methods = THERM_RAW_ESTS + THERM_BC_ESTS + HYGRO_ESTS
    sums = {k: np.zeros((12, n_c, n_s), np.float64) for k in methods}
    cnts = {k: np.zeros((12, n_c), np.int32) for k in methods}
    clim_names = ("mean_temp_c", "mean_rh_pct", "mean_dtr_c", "mean_asym_c")
    clim_sum = {k: np.zeros((12, n_c), np.float64) for k in clim_names}
    clim_cnt = {k: np.zeros((12, n_c), np.int32) for k in clim_names}
    season = ExactSeasonAccumulator(season_context, expected_dates, n_s)
    diag = {"calendar_3hr": _calendar_name(ds_3t), "calendar_family": cal_family,
            "calendars_by_input": cal_by_input, "calendar_translation": CALENDAR_TRANSLATION,
            "expected_native_days": expected_days, "first_utc_hour_3hr": int(slots[0, 0]),
            "utc_hours_3hr": slots[0].tolist(), "n_shared_3hr_and_day_dates": len(shared),
            "n_3hr_complete_days": len(complete), "n_day_3way_days": len(common_day),
            "n_3hr_tas_in_period": int(((y3t >= y_start) & (y3t <= y_end)).sum()),
            "n_day_3way_matched": len(shared),
            "n_days_dropped_cross_freq": int(len(np.union1d(complete, common_day))-len(shared)),
            "n_3hr_matched_complete_steps": len(common3), "n_nonfinite_3hr_t_slots": 0,
            "n_nonfinite_3hr_q_slots": 0, "n_nonfinite_day_cells": 0,
            "n_local_solar_gap_days_masked": 0, "n_cell_days_removed_month_gate": 0,
            "gc3m_gcm_clipped_cell_days": 0, "gc3m_gcm_total_cell_days": 0,
            "gc3m_gcm_mean_resid_sum_c": 0.0, "min_cell_coverage_required": MIN_CELL_COVERAGE,
            "thermal_support": "finite eight-slot tas and daily tas/tasmin/tasmax, then >=20 days per cell/year/month",
            "local_support": "paired eight-slot local windows; longitude/15 rounded to nearest hour; own 3hr_loc reference",
            "pressure_approximation": "native Amon monthly climatology, not contemporaneous 3hr pressure",
            "pl_quadrature": "48 half-hour midpoint samples; no universal convergence error bound",
            "solar_doy_convention": "canonical365 within-month interval midpoint"}
    diag.update(pl_audit_sampled_cell_days=0,
                pl_audit_sampling="first and last valid cell-day in each128-cell block in Jan/Apr/Jul/Oct of first/middle/last years; raw native daily extrema; sampled differences are not error bounds")
    for a,b in ((48,96),(96,192)):
        diag[f"pl_audit_abs_{a}_vs_{b}_sum"] = 0.0
        diag[f"pl_audit_abs_{a}_vs_{b}_max"] = 0.0
    audit_years = {y_start, (y_start+y_end)//2, y_end}
    six_slots = np.where(np.isin(slots[0], [0, 6, 12, 18]))[0]
    has_six = len(six_slots) == 4
    diag["six_hour_utc_subset_available"] = has_six
    offsets = np.rint((((u_lon + 180) % 360) - 180) / 15).astype(int)
    starts = np.array([np.argmin((slots[0] + off) % 24) for off in offsets])
    local_day_shift = (slots[0][starts] + offsets) // 24

    def accumulate(mi, c0, responses, masks, these_dates, unique_indices=None):
        cols = np.arange(c0, c0 + next(iter(masks.values())).shape[1]) if unique_indices is None else unique_indices
        for key, response in responses.items():
            mask = masks[key]
            sums[key][mi, cols] += np.where(mask[..., None], response, 0.0).sum(axis=0, dtype=np.float64)
            cnts[key][mi, cols] += mask.sum(axis=0, dtype=np.int32)
        season.add(these_dates, c0, responses, masks, unique_indices)

    for year in range(y_start, y_end + 1):
        selected = np.where(shared // 10000 == year)[0]
        if not len(selected):
            continue
        # One next-day halo supports local windows across year boundaries without double counting.
        load_days = np.r_[selected, selected[-1]+1] if selected[-1]+1 < len(shared) else selected
        steps = (load_days[:, None]*8 + np.arange(8)).ravel()
        t3 = (read_isel_retry(ds_3t["tas"], idx3t[steps], u_ilat, u_ilon, f"3hr_tas_{year}") - np.float32(273.15)).reshape(-1, 8, n_c)
        q3 = read_isel_retry(ds_3q["huss"], idx3q[steps], u_ilat, u_ilon, f"3hr_huss_{year}").reshape(-1, 8, n_c)
        day_values = [(read_isel_retry(ds[var], idx[selected], u_ilat, u_ilon, f"day_{var}_{year}") - np.float32(273.15))
                      for ds, var, idx in zip((ds_dt, ds_dn, ds_dx), ("tas", "tasmin", "tasmax"), idxdays)]
        mean, low, high = day_values
        main_t = t3[:len(selected)]
        finite3 = np.all(np.isfinite(main_t), axis=1)
        finited = np.isfinite(mean) & np.isfinite(low) & np.isfinite(high) & (high >= low) & (mean >= low-0.05) & (mean <= high+0.05)
        valid = finite3 & finited
        diag["n_nonfinite_3hr_t_slots"] += int((~np.isfinite(main_t)).sum())
        diag["n_nonfinite_3hr_q_slots"] += int((~np.isfinite(q3[:len(selected)])).sum())
        diag["n_nonfinite_day_cells"] += int((~finited).sum())
        year_dates = [dates[j] for j in selected]
        months = (shared[selected] // 100) % 100 - 1
        for mi in range(12):
            ii = np.where(months == mi)[0]
            if not len(ii):
                continue
            v0 = valid[ii]
            enough = v0.sum(axis=0) >= MIN_VALID_DAYS_PER_MONTH
            vm = v0 & enough[None, :]
            diag["n_cell_days_removed_month_gate"] += int((v0 & ~vm).sum())
            mean_month = np.where(vm, mean[ii], 0).sum(axis=0) / np.maximum(vm.sum(axis=0), 1)
            these_dates = [year_dates[j] for j in ii]
            doys = _solar_doy(these_dates)
            for c0 in range(0, n_c, CELL_BLOCK):
                c1 = min(c0+CELL_BLOCK, n_c)
                v = vm[:, c0:c1]
                ts = main_t[ii, :, c0:c1]
                sh = bc_shift_mon[mi, c0:c1]
                vb = v & np.isfinite(sh)[None, :]
                rh = rh_from_tas_huss_masked(ts, q3[ii, :, c0:c1], ps_mon_pa[mi, c0:c1][None, None, :])
                vh = v & np.all(np.isfinite(rh), axis=1)
                raw = _daily_models(lut, i_lo, mean[ii, c0:c1], low[ii, c0:c1], high[ii, c0:c1], v, u_lat[c0:c1], doys, diag, audit=(year in audit_years and mi in (0,3,6,9)))
                bc = _daily_models(lut, i_lo, mean[ii, c0:c1]+sh, low[ii, c0:c1]+sh, high[ii, c0:c1]+sh, vb, u_lat[c0:c1], doys)
                hourly = np.stack([_rates(lut, i_lo, ts[:, h], v) for h in range(8)], axis=1)
                ref = hourly.mean(axis=1)
                refbc = sum(_rates(lut, i_lo, ts[:, h]+sh, vb) for h in range(8)) / 8
                responses = {"3hr": ref, "3hr_bc": refbc,
                             "month": _rates(lut, i_lo, np.broadcast_to(mean_month[c0:c1], v.shape), v),
                             "month_bc": _rates(lut, i_lo, np.broadcast_to(mean_month[c0:c1]+sh, v.shape), vb)}
                responses.update({f"{k}_gcm": val for k, val in raw.items()})
                responses.update({f"{k}_bc": val for k, val in bc.items() if k != "dmid"})
                masks = {key: (vb if key.endswith("_bc") else v) for key in responses}
                for prefix, ss in [("3hr", np.arange(8)), ("6hr", six_slots)]:
                    if not len(ss):
                        continue
                    rr, rhh, tt = hourly[:, ss], rh[:, ss], ts[:, ss]
                    rbar = rr.mean(axis=1)
                    rmean = _rates(lut, i_lo, tt.mean(axis=1), vh)
                    for suffix, gate in [("85", lambda x: (x >= 85).astype(np.float32)), ("ramp", lambda x: np.clip((x-75)/20, 0, 1))]:
                        w = np.where(np.isfinite(rhh), gate(rhh), 0)
                        naive = ("daily_naive_" if prefix == "3hr" else "6hr_daily_naive_") + suffix
                        values = {f"{prefix}_coupled_{suffix}": (rr*w[..., None]).mean(axis=1),
                                  f"{prefix}_decoupled_{suffix}": rbar*w.mean(axis=1)[..., None],
                                  naive: rmean * gate(rhh.mean(axis=1))[..., None]}
                        for key, value in values.items():
                            responses[key], masks[key] = np.nan_to_num(value), vh if prefix == "3hr" or has_six else np.zeros_like(vh)
                accumulate(mi, c0, responses, masks, these_dates)
                climate = {"mean_temp_c": (ts.mean(axis=1), v), "mean_rh_pct": (rh.mean(axis=1), vh),
                           "mean_dtr_c": (high[ii, c0:c1]-low[ii, c0:c1], v),
                           "mean_asym_c": ((high[ii, c0:c1]+low[ii, c0:c1])*0.5-mean[ii, c0:c1], v)}
                for key, (value, mask) in climate.items():
                    clim_sum[key][mi, c0:c1] += np.where(mask, value, 0).sum(axis=0, dtype=np.float64)
                    clim_cnt[key][mi, c0:c1] += mask.sum(axis=0, dtype=np.int32)
        # Local-solar groups are labelled by their actual local calendar day.
        load_dates = [dates[j] for j in load_days]
        consecutive = consecutive_day_mask(load_dates)
        diag["n_local_solar_gap_days_masked"] += int((~consecutive).sum())
        for c0 in range(0, n_c, CELL_BLOCK):
            c1 = min(c0+CELL_BLOCK, n_c)
            for st, shift in sorted(set(zip(starts[c0:c1], local_day_shift[c0:c1]))):
                cols = np.where((starts[c0:c1] == st) & (local_day_shift[c0:c1] == shift))[0] + c0
                nd = len(selected) if st == 0 else min(len(selected), len(load_days)-1)
                if not nd:
                    continue
                seg = t3[:, :, cols].reshape(-1, len(cols))[int(st):int(st)+8*nd].reshape(nd, 8, len(cols))
                vl = np.all(np.isfinite(seg), axis=1)
                if st:
                    vl &= consecutive[:nd, None]
                local_dates = [d + datetime.timedelta(days=int(shift)) for d in year_dates[:nd]]
                for mi in range(12):
                    ii = np.array([j for j,d in enumerate(local_dates) if d.month == mi+1 and y_start <= d.year <= y_end], dtype=int)
                    if not len(ii):
                        continue
                    vd, s = vl[ii], seg[ii]
                    safe = np.where(vd[:, None, :], s, 0)
                    local_days = [local_dates[j] for j in ii]
                    doys = _solar_doy(local_days)
                    local = _daily_models(lut, i_lo, safe.mean(axis=1), safe.min(axis=1), safe.max(axis=1), vd, u_lat[cols], doys)
                    responses = {f"{k}_loc": value for k, value in local.items() if k != "dmid"}
                    responses["3hr_loc"] = sum(_rates(lut, i_lo, safe[:,h], vd) for h in range(8))/8
                    accumulate(mi, c0, responses, {k: vd for k in responses}, local_days, cols)
        del t3, q3, day_values
        gc.collect()
    for ds in datasets:
        ds.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        means = {k: np.where(cnts[k][..., None] > 0, sums[k]/np.maximum(cnts[k][..., None], 1), np.nan).astype(np.float32) for k in methods}
        clim = {k: np.where(clim_cnt[k]>0, clim_sum[k]/np.maximum(clim_cnt[k],1), np.nan).astype(np.float32) for k in clim_names}
    sink = exact_sink if exact_sink is not None else {}
    sink["annual_expected_days"] = np.asarray(expected_days, dtype=np.int32)
    diag["cells_below_coverage"] = {}
    for key in methods:
        count = cnts[key].sum(axis=0)
        eligible = count >= MIN_CELL_COVERAGE*expected_days
        kind = "hygro" if key in HYGRO_ESTS else "therm"
        sink[f"annual_{kind}_{key}"] = np.where(eligible[:, None], sums[key].sum(axis=0)/np.maximum(count[:,None],1), np.nan).astype(np.float32)
        sink[f"annual_count_{key}"] = count.astype(np.int32)
        diag["cells_below_coverage"][key] = int((~eligible).sum())
        means[key][:, ~eligible] = np.nan
    sink["annual_count_thermal"] = sink["annual_count_3hr"]
    sink["annual_count_hygro"] = sink["annual_count_3hr_coupled_85"]
    diag["season_cells_below_coverage"] = season.export(sink)
    diag["min_cell_valid_3hr_days"] = int(cnts["3hr"].sum(axis=0).min())
    diag["min_cell_valid_gcm_days"] = int(cnts["d24_gcm"].sum(axis=0).min())
    diag["min_cell_valid_hygro_days"] = int(cnts["3hr_coupled_85"].sum(axis=0).min())
    for a,b in ((48,96),(96,192)):
        key = f"pl_audit_abs_{a}_vs_{b}"
        diag[key+"_mean"] = diag.pop(key+"_sum")/max(1,diag["pl_audit_sampled_cell_days"]*n_s)
    total = max(1, diag["gc3m_gcm_total_cell_days"])
    diag["gc3m_gcm_clip_pct"] = 100*diag["gc3m_gcm_clipped_cell_days"]/total
    diag["gc3m_gcm_mean_preserv_mae_c"] = diag.pop("gc3m_gcm_mean_resid_sum_c")/total
    counts_out = {f"valid_days_{k}": val for k,val in cnts.items()}
    counts_out.update(valid_days_gcm=cnts["d24_gcm"], valid_days_hygro=cnts["3hr_coupled_85"])
    return ({k:means[k] for k in THERM_RAW_ESTS+THERM_BC_ESTS}, {k:means[k] for k in HYGRO_ESTS}, clim, counts_out, diag)

def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--task-index", type=int, required=True)
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    tidx = int(args.task_index)
    status_path = run_dir / "gcm_outputs" / f"task_{tidx:02d}_status.json"
    out_npz = run_dir / "gcm_outputs" / f"task_{tidx:02d}_global_1deg_12mo.npz"

    gcm_manifest = json.loads((run_dir / "inputs" / "gcm_manifest.json").read_text(encoding="utf-8"))["gcms"]
    gcm_cfg = gcm_manifest[tidx]
    src = gcm_cfg["source_id"]
    mem = gcm_cfg["member_id"]
    center = gcm_cfg["modeling_center"]
    print(f"[Task {tidx}] Starting {src} ({mem}, {center}) at {now_utc()}", flush=True)
    save_json(status_path, {"task_index": tidx, "source_id": src, "member_id": mem, "modeling_center": center, "status": "RUNNING", "started_utc": now_utc()})

    sp_df = pd.read_csv(run_dir / "inputs" / "curated_51_pathogens_v2.csv")
    sites_df = pd.read_csv(run_dir / "inputs" / "heldout_36_sites.csv")
    prepared = json.loads((run_dir / "prepare_status.json").read_text())
    if prepared.get("status") != "READY":
        raise RuntimeError("Prepared inputs are not READY")
    crop_npz = dict(np.load(prepared["cropgrids_npz"], allow_pickle=False))
    era5_npz = dict(np.load(prepared["era5_npz"], allow_pickle=False))
    calendars = dict(np.load(prepared["ggcmi_daily_npz"], allow_pickle=False))
    calendar_meta = json.loads(Path(prepared["ggcmi_daily_meta"]).read_text())
    scenario_specs = calendar_meta["scenario_specs"]

    lut, i_lo = build_exact_lut(sp_df)
    fs = s3fs.S3FileSystem(anon=True)

    # Read native grid + native fx/sftlf land-sea mask
    ds_ref = open_zarr_s3(fs, gcm_cfg["stores"]["3hr_historical_tas"])
    gcm_lat = np.asarray(ds_ref["lat"].values, dtype=np.float64)
    gcm_lon = np.asarray(ds_ref["lon"].values, dtype=np.float64)
    ds_ref.close()

    ds_sft = open_zarr_s3(fs, gcm_cfg["sftlf_zstore"])
    sftlf = np.asarray(ds_sft["sftlf"].values, dtype=np.float64)
    ds_sft.close()

    u_ilat, u_ilon, act_r, act_c, crop_to_uniq, site_to_uniq, land_diag = map_gcm_land_cells(gcm_lat, gcm_lon, sftlf, crop_npz, sites_df)
    u_lat = gcm_lat[u_ilat]
    u_lon = gcm_lon[u_ilon]
    if not (np.array_equal(calendars["act_r"], act_r) and np.array_equal(calendars["act_c"], act_c)):
        raise ValueError("Prepared calendar and cropland cell ordering differ")
    if "act_r" in era5_npz and not (np.array_equal(era5_npz["act_r"], act_r) and np.array_equal(era5_npz["act_c"], act_c)):
        raise ValueError("ERA5 and cropland cell ordering differ")
    season_context = []
    for spec in scenario_specs:
        weights = calendars[spec["weight_key"]]
        host = np.array([spec["crop"] in str(x).split(";") for x in sp_df["crops_matched"]])
        cells = np.where((crop_npz["ha_"+spec["crop"]][act_r, act_c] > 10.0)
                         & np.all(np.isfinite(weights), axis=0) & (np.nansum(weights, axis=0) > 0))[0]
        season_context.append(dict(name=spec["name"], cells=cells, species=np.where(host)[0],
                                   unique=crop_to_uniq[cells], weights=weights[:, cells]))
    print(f"  [{src}] Native grid ({len(gcm_lat)}x{len(gcm_lon)}) -> {len(u_ilat)} LAND cells (mean snap {land_diag['mean_crop_snap_km']} km, min sftlf={land_diag['min_matched_sftlf']})", flush=True)

    # Compute ERA5 1985-2014 monthly T on unique GCM land cells (average of mapped cropland cells per unique GCM cell)
    era5_t_crop = era5_npz["era5_clim_t_mon"]  # (12, n_crop)
    era5_t_uniq = np.full((12, len(u_ilat)), np.nan, dtype=np.float32)
    for mi in range(12):
        # Fast bincount mean across cropland cells mapped to each unique GCM cell
        fin_e = np.isfinite(era5_t_crop[mi])
        num_e = np.bincount(crop_to_uniq[fin_e], weights=era5_t_crop[mi, fin_e], minlength=len(u_ilat))
        den_e = np.bincount(crop_to_uniq[fin_e], minlength=len(u_ilat))
        with np.errstate(divide="ignore", invalid="ignore"):
            era5_t_uniq[mi] = np.where(den_e > 0, num_e / den_e, np.nan).astype(np.float32)

    # Precompute GCM historical 1985-2014 monthly T -> exact monthly ERA5 bias shift!
    gcm_hist_t_mon = compute_gcm_hist_monthly_t(fs, gcm_cfg["stores"]["day_historical_tas"], 1985, 2014, u_ilat, u_ilon)
    bc_shift_mon = (era5_t_uniq - gcm_hist_t_mon).astype(np.float32)
    n_bc_valid = int(np.all(np.isfinite(bc_shift_mon), axis=0).sum())
    if n_bc_valid == 0:
        raise RuntimeError(
            f"[{src}] ERA5 monthly temperature bias shift has 0 valid unique land cells; "
            f"era5_finite={int(np.isfinite(era5_t_uniq).sum())}/{era5_t_uniq.size}, "
            f"gcm_finite={int(np.isfinite(gcm_hist_t_mon).sum())}/{gcm_hist_t_mon.size}. "
            "Refusing to run with empty _bc sensitivity."
        )
    bc_diag = {
        "mean_gcm_minus_era5_c": round(float(np.nanmean(-bc_shift_mon)), 3),
        "mae_gcm_vs_era5_c": round(float(np.nanmean(np.abs(bc_shift_mon))), 3),
        "n_uniq_cells_with_bc": n_bc_valid,
    }
    print(f"  [{src}] GCM-ERA5 monthly T bias: mean={bc_diag['mean_gcm_minus_era5_c']:+.2f} C, MAE={bc_diag['mae_gcm_vs_era5_c']:.2f} C ({n_bc_valid}/{len(u_ilat)} cells)", flush=True)

    # Optional native 3hr/ps vs Amon/ps historical benchmark (on CNRM-CM6-1, CNRM-ESM2-1, CanESM5)
    ps_amon_hist = load_native_amon_ps(fs, gcm_cfg["ps_amon_stores"]["historical"], 1985, 2014, u_ilat, u_ilon)
    ps_bench = None
    if gcm_cfg.get("ps_3hr_hist_zstore"):
        try:
            ps_bench = benchmark_3hr_ps_vs_amon_ps(fs, gcm_cfg["stores"], gcm_cfg["ps_3hr_hist_zstore"], ps_amon_hist, u_ilat, u_ilon, lut, i_lo)
            print(f"  [{src}] 3hr/ps vs Amon/ps benchmark: RH MAE={ps_bench['rh_mae_pct_3hrps_vs_amonps']}% | RH85 agree={ps_bench['rh85_gate_agreement_pct']}% | hygro diff={ps_bench['hygro_coupled_85_mean_abs_diff']}", flush=True)
        except Exception as exc:
            ps_bench = {"error": str(exc)}

    save_dict = {
        "act_r": act_r.astype(np.int16),
        "act_c": act_c.astype(np.int16),
        "site_ids": np.array(sites_df["site_id"].astype(str).tolist(), dtype=str),
        "species_clean": np.array(sp_df["species_clean"].astype(str).tolist(), dtype=str),
    }
    save_dict["scenario_specs"] = np.asarray(json.dumps(scenario_specs))
    save_dict["schema_version"] = np.asarray("2.0.2_exact_daily")
    save_dict["calendar_translation"] = np.asarray(CALENDAR_TRANSLATION)
    save_dict["min_cell_coverage"] = np.asarray(MIN_CELL_COVERAGE)
    for ctx in season_context:
        save_dict[f"season_cells_{ctx['name']}"] = ctx["cells"].astype(np.int32)
        save_dict[f"season_species_{ctx['name']}"] = ctx["species"].astype(np.int16)
    period_diags = {}

    for tag, exp_name, y0, y1 in PERIODS:
        tp0 = time.time()
        print(f"  [{src}] Processing {tag} ({exp_name} {y0}-{y1}) ...", flush=True)
        ps_mon = ps_amon_hist if exp_name == "historical" else load_native_amon_ps(fs, gcm_cfg["ps_amon_stores"][exp_name], y0, y1, u_ilat, u_ilon)
        exact = {}
        tm, hm, cl, cnts, pdiag = process_period(
            fs, gcm_cfg["stores"], exp_name, y0, y1, u_ilat, u_ilon, u_lat, u_lon, ps_mon, bc_shift_mon, lut, i_lo, season_context=season_context, exact_sink=exact
        )
        period_diags[tag] = pdiag
        for key, arr in exact.items():
            if key.startswith("annual_"):
                suffix = key[len("annual_"):]
                save_dict[f"annual_{tag}_{suffix}"] = arr[crop_to_uniq] if arr.ndim else arr
                if arr.ndim:
                    save_dict[f"site_annual_{tag}_{suffix}"] = arr[site_to_uniq]
            else:
                save_dict[f"season_{tag}_" + key[len("season_"):]] = arr
        # Report area removed by the same cell-coverage rule used in numerical outputs.
        total_area = crop_npz["total_10crops_ha"][act_r, act_c]
        pdiag["thermal_cropland_area_excluded_pct"] = float(100*np.sum(total_area[exact["annual_count_3hr"][crop_to_uniq] < MIN_CELL_COVERAGE*int(exact["annual_expected_days"])])/np.sum(total_area))
        for k, arr in tm.items():
            save_dict[f"crop_{tag}_therm_{k}"] = arr[:, crop_to_uniq, :]  # (12, n_crop, 51)
            save_dict[f"site_{tag}_therm_{k}"] = arr[:, site_to_uniq, :]  # (12, 36, 51)
        for k, arr in hm.items():
            save_dict[f"crop_{tag}_hygro_{k}"] = arr[:, crop_to_uniq, :]
            save_dict[f"site_{tag}_hygro_{k}"] = arr[:, site_to_uniq, :]
        for k, arr in cl.items():
            save_dict[f"crop_{tag}_clim_{k}"] = arr[:, crop_to_uniq]      # (12, n_crop)
            save_dict[f"site_{tag}_clim_{k}"] = arr[:, site_to_uniq]
        for k, arr in cnts.items():
            save_dict[f"crop_{tag}_{k}"] = arr[:, crop_to_uniq]
        print(f"  [{src}] Finished {tag} in {time.time() - tp0:.1f}s | clip={pdiag['gc3m_gcm_clip_pct']}% | nonfin_3hr_t={pdiag['n_nonfinite_3hr_t_slots']} q={pdiag['n_nonfinite_3hr_q_slots']} day={pdiag['n_nonfinite_day_cells']}", flush=True)

    np.savez_compressed(out_npz, **save_dict)
    elapsed = round(time.time() - t0, 1)
    size_mb = round(out_npz.stat().st_size / (1 << 20), 2)
    save_json(
        status_path,
        {
            "task_index": tidx,
            "source_id": src,
            "member_id": mem,
            "modeling_center": center,
            "status": "DONE",
            "pressure_source": "native_Amon_ps_monthly_climatology_per_experiment",
            "calendar_translation": CALENDAR_TRANSLATION,
            "schema_version": "2.0.2_exact_daily",
            "land_mask_source": "native_fx_sftlf",
            "land_mask_diagnostics": land_diag,
            "era5_bias_correction_diagnostics": bc_diag,
            "ps_3hr_vs_amon_benchmark": ps_bench,
            "period_diagnostics": period_diags,
            "output_npz": str(out_npz),
            "output_mb": size_mb,
            "elapsed_seconds": elapsed,
            "finished_utc": now_utc(),
        },
    )
    print(f"[Task {tidx}] DONE {src} in {elapsed}s -> {out_npz.name} ({size_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
