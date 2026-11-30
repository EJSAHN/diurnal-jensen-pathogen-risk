"""Stage 11 (v2, post-external-review): Independent Real Weather Station Benchmark (NOAA GHCNh)
across all 12 held-out agroclimatic clusters (6 continents, 2019-2023) + Real Hourly Hygro-Thermal
Covariance (T x RH) Kill-Test.

Addresses two major external-review critiques simultaneously:
  1. Validates diurnal asymmetry, hourly temperature waveform RMSE (C), and thermal-suitability
     error reduction (Daily mid, Daily 24h, GC3, GC3-M, PL_default, PL_temp, PL_cal) on REAL
     thermometer hourly observations (NOAA GHCNh) rather than ERA5 reanalysis alone.
  2. Tests the diurnal hygro-thermal covariance kill-test on real hourly (T, RH/dewpoint) pairs:
     decomposes E[r(T)*w(RH)] = E[r(T)]*E[w(RH)] + Cov_day(r(T), w(RH)) vs daily-mean r(T24)*w(RH24).
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
import requests
from scipy import stats

dj = import_module("02_diurnal_jensen_lib")
val = import_module("04_locked_external_validation")

HEADERS = {"User-Agent": "USDA-ARS-Research/1.0 (mailto:ezekiel.ahn@usda.gov)"}
YEARS = (2019, 2020, 2021, 2022, 2023)
BAD_QC = {"3", "6", "7"}


def rh_from_t_td(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens relative humidity (%) from temperature and dew point (C)."""
    a, b = 17.625, 243.04
    with np.errstate(over="ignore", invalid="ignore"):
        rh = 100.0 * np.exp((a * td_c) / (b + td_c) - (a * t_c) / (b + t_c))
    return np.clip(rh, 0.0, 100.0)


def fetch_station_hourly(station_id: str, years: tuple[int, ...]) -> pd.DataFrame:
    """Stream-download 5 years of NOAA GHCNh PSV files and extract clean UTC hourly (T, RH)."""
    dfs = []
    for yr in years:
        url = f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/{yr}/psv/GHCNh_{station_id}_{yr}.psv"
        r = requests.get(url, headers=HEADERS, timeout=(10, 60))
        if r.status_code != 200:
            continue
        # Inspect header to pick only needed columns (saves RAM & parse time)
        first_nl = r.text.find("\n")
        cols = r.text[:first_nl].strip().split("|")
        want = [c for c in ("DATE", "temperature", "temperature_Quality_Code", "dew_point_temperature",
                            "dew_point_temperature_Quality_Code", "relative_humidity",
                            "relative_humidity_Quality_Code") if c in cols]
        df_y = pd.read_csv(io.StringIO(r.text), sep="|", usecols=want, dtype=str, low_memory=False)
        dfs.append(df_y)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    dt = pd.to_datetime(df["DATE"], errors="coerce", utc=True)
    t_val = pd.to_numeric(df["temperature"], errors="coerce")
    if "temperature_Quality_Code" in df.columns:
        qc_bad = df["temperature_Quality_Code"].fillna("").str.strip().isin(BAD_QC)
        t_val = t_val.mask(qc_bad)
    t_val = t_val.mask((t_val < -60.0) | (t_val > 60.0))

    rh_val = pd.to_numeric(df["relative_humidity"], errors="coerce") if "relative_humidity" in df.columns else pd.Series(np.nan, index=df.index)
    if "relative_humidity_Quality_Code" in df.columns:
        rh_val = rh_val.mask(df["relative_humidity_Quality_Code"].fillna("").str.strip().isin(BAD_QC))
    if "dew_point_temperature" in df.columns:
        td_val = pd.to_numeric(df["dew_point_temperature"], errors="coerce")
        if "dew_point_temperature_Quality_Code" in df.columns:
            td_val = td_val.mask(df["dew_point_temperature_Quality_Code"].fillna("").str.strip().isin(BAD_QC))
        td_val = td_val.mask((td_val < -70.0) | (td_val > 45.0))
        rh_calc = pd.Series(rh_from_t_td(t_val.to_numpy(), td_val.to_numpy()), index=df.index)
        rh_val = rh_val.fillna(rh_calc)
    rh_val = rh_val.mask((rh_val < 0.0) | (rh_val > 100.0))

    clean = pd.DataFrame({"dt_utc": dt, "temp_c": t_val, "rh_pct": rh_val}).dropna(subset=["dt_utc"])
    # Round to nearest whole UTC hour and average multiple sub-hourly obs within the same hour
    clean["hour_utc"] = clean["dt_utc"].dt.round("h")
    hourly = clean.groupby("hour_utc", as_index=True)[["temp_c", "rh_pct"]].mean()
    idx_full = pd.date_range(f"{years[0]}-01-01 00:00", f"{years[-1]}-12-31 23:00", freq="h", tz="UTC")
    return hourly.reindex(idx_full)


def main():
    t0 = time.time()
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_p = proto["pilot_calibrated_parton_logan_params"]
    pl_cal = (float(pl_p["a_lag_hours_after_noon"]), float(pl_p["b_lag_hours_after_sunrise"]), float(pl_p["c_nighttime_decay"]))
    pl_tp = pl_p["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))
    pl_def = (1.86, -0.17, 2.20)

    stations = json.loads((PROJECT_ROOT / "scratch" / "ghcnh_matched_stations.json").read_text(encoding="utf-8"))
    df_sp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pathogens_species_primary.csv")
    held_sp = df_sp[df_sp["pathogen_split"] == "held_out"].copy().reset_index(drop=True)
    inf_mask = (held_sp["process"] != "GC").to_numpy()

    lut, i_lo = val.build_exact_lut(-55.0, 58.0, held_sp, a=1.0)
    n_grid = lut.shape[0]
    to_idx = lambda arr: np.clip(np.round(arr * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)

    utc_dates = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31", freq="D")
    out_dir = PROJECT_ROOT / "results" / "station_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    hygro_rows = []
    for st in stations:
        sid = st["station_id"]
        lat = float(st["station_lat"])
        lon = float(st["station_lon"])
        print(f"Fetching GHCNh {st['cluster_id']} ({sid} {st['station_name']}, {st['dist_km']} km) ...", flush=True)
        h_df = fetch_station_hourly(sid, YEARS)
        if h_df.empty:
            print(f"  SKIP {sid}: empty", flush=True)
            continue

        # Slice into local mean-solar days (same rule as v2 ERA5!)
        off = dj.solar_offset_hours(lon)
        t_arr = h_df["temp_c"].to_numpy(dtype=np.float64)
        rh_arr = h_df["rh_pct"].to_numpy(dtype=np.float64)
        if off == 0:
            t_seg, rh_seg, ddates = t_arr, rh_arr, utc_dates
        else:
            start = (-off) % 24
            n_out = len(utc_dates) - 1
            t_seg = t_arr[start : start + 24 * n_out]
            rh_seg = rh_arr[start : start + 24 * n_out]
            first_loc = utc_dates[0] if off < 0 else utc_dates[0] + pd.Timedelta(days=1)
            ddates = pd.date_range(first_loc, periods=n_out, freq="D")

        t_mat = t_seg.reshape(-1, 24)
        rh_mat = rh_seg.reshape(-1, 24)
        valid_hrs_t = np.sum(np.isfinite(t_mat), axis=1)
        # Keep strictly near-complete local days (>= 22 of 24 observed hours), linearly fill 1-2 gaps
        keep_t = valid_hrs_t >= 22
        n_valid_days = int(keep_t.sum())
        if n_valid_days < 300:
            print(f"  WARN {sid}: only {n_valid_days} days with >=22/24 obs hours (min_obs={valid_hrs_t.mean():.1f}/24)", flush=True)
            # Fall back to >= 18/24 ONLY if station reports 3-hourly/intermittent, and flag explicitly
            keep_t = valid_hrs_t >= 18
            n_valid_days = int(keep_t.sum())
            min_hr_req = 18
        else:
            min_hr_req = 22
        if n_valid_days < 180:
            print(f"  SKIP {sid}: insufficient complete days ({n_valid_days})", flush=True)
            continue

        t_clean = pd.DataFrame(t_mat[keep_t]).interpolate(axis=1, limit_direction="both").to_numpy(dtype=np.float64)
        doy_v = ddates[keep_t].dayofyear.to_numpy(dtype=np.float64)

        d_tmin = t_clean.min(axis=1)
        d_tmax = t_clean.max(axis=1)
        d_tmid = 0.5 * (d_tmin + d_tmax)
        d_t24 = t_clean.mean(axis=1)
        d_dtr = d_tmax - d_tmin
        d_asym = d_tmid - d_t24

        # Hourly temperature waveform RMSE (C) on real thermometer obs
        hrs_vec = np.arange(24, dtype=np.float64) + 0.5
        t_cos = d_tmin[:, None] + d_dtr[:, None] * (0.5 * (1.0 + np.cos(2.0 * np.pi * (hrs_vec - 14.5) / 24.0)))[None, :]
        t_pl_def = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat, doy_v, *pl_def)
        t_pl_temp = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat, doy_v, *pl_temp)
        t_pl_cal = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat, doy_v, *pl_cal)

        # Thermal suitability across 377 held-out species on REAL thermometer obs
        r_h = val.lut_mean_k(lut, to_idx(t_clean))
        r_dmid = lut[to_idx(d_tmid)]
        r_d24 = lut[to_idx(d_t24)]
        nodes3 = dj.gauss_chebyshev_nodes(3)
        rn = [lut[to_idx(d_tmid + 0.5 * d_dtr * nd)] for nd in nodes3]
        r_gc3 = (rn[0] + rn[1] + rn[2]) * np.float32(1.0 / 3.0)
        w1, w2, w3 = dj.gc3_mean_anchored_weights(d_tmin, d_tmax, d_t24)
        r_gc3m = w1.astype(np.float32)[:, None] * rn[0] + w2.astype(np.float32)[:, None] * rn[1] + w3.astype(np.float32)[:, None] * rn[2]
        r_pl_def = val.lut_mean_k(lut, to_idx(t_pl_def))
        r_pl_temp = val.lut_mean_k(lut, to_idx(t_pl_temp))
        r_pl_cal = val.lut_mean_k(lut, to_idx(t_pl_cal))

        mh = r_h.mean(axis=0, dtype=np.float64)
        ests = {"dmid": r_dmid, "d24": r_d24, "gc3": r_gc3, "gc3m": r_gc3m, "pl_def": r_pl_def, "pl_temp": r_pl_temp, "pl_cal": r_pl_cal}
        rec = {
            "cluster_id": st["cluster_id"], "ref_site_id": st["ref_site_id"],
            "station_id": sid, "station_name": st["station_name"], "dist_km": st["dist_km"],
            "station_elev_m": st["station_elev_m"], "solar_offset_h": off,
            "min_obs_hrs_per_day": min_hr_req, "n_valid_days": n_valid_days,
            "mean_obs_hrs_all_days": round(float(valid_hrs_t.mean()), 2),
            "mean_temp_c": round(float(d_t24.mean()), 3),
            "mean_dtr_c": round(float(d_dtr.mean()), 3),
            "mean_diurnal_asym_c": round(float(d_asym.mean()), 3),
            "temp_rmse_cosine_c": round(float(np.sqrt(np.mean((t_cos - t_clean) ** 2))), 4),
            "temp_rmse_pl_def_c": round(float(np.sqrt(np.mean((t_pl_def - t_clean) ** 2))), 4),
            "temp_rmse_pl_temp_c": round(float(np.sqrt(np.mean((t_pl_temp - t_clean) ** 2))), 4),
            "temp_rmse_pl_cal_c": round(float(np.sqrt(np.mean((t_pl_cal - t_clean) ** 2))), 4),
        }
        for k, mat in ests.items():
            rec[f"mae_5yr_{k}"] = round(float(np.mean(np.abs(mat.mean(axis=0, dtype=np.float64) - mh))), 6)
            rec[f"rmse_day_{k}"] = round(float(np.sqrt(np.mean((mat - r_h) ** 2, dtype=np.float64))), 6)
        rec["gc3_red_5yr_vs_dmid_pct"] = round(100.0 * (1.0 - rec["mae_5yr_gc3"] / rec["mae_5yr_dmid"]), 2)
        rec["gc3m_red_5yr_vs_d24_pct"] = round(100.0 * (1.0 - rec["mae_5yr_gc3m"] / rec["mae_5yr_d24"]), 2)
        rec["pl_temp_red_5yr_vs_dmid_pct"] = round(100.0 * (1.0 - rec["mae_5yr_pl_temp"] / rec["mae_5yr_dmid"]), 2)
        rec["pl_cal_red_5yr_vs_dmid_pct"] = round(100.0 * (1.0 - rec["mae_5yr_pl_cal"] / rec["mae_5yr_dmid"]), 2)
        rows.append(rec)

        # Bonus Kill-Test: Real Hourly Hygro-Thermal Covariance (T x RH >= 85% and >= 90%) on infection-cycle species
        valid_both = keep_t & (np.sum(np.isfinite(rh_mat), axis=1) >= min_hr_req)
        n_hygro = int(valid_both.sum())
        if n_hygro >= 180:
            t_b = pd.DataFrame(t_mat[valid_both]).interpolate(axis=1, limit_direction="both").to_numpy(dtype=np.float64)
            rh_b = pd.DataFrame(rh_mat[valid_both]).interpolate(axis=1, limit_direction="both").to_numpy(dtype=np.float64)
            lut_inf = lut[:, inf_mask]
            idx_tb = to_idx(t_b)
            # Chunked exact hourly E[r(T)*w(RH)] vs E[r(T)]*E[w(RH)] vs r(T24)*w(RH24)
            w85 = (rh_b >= 85.0).astype(np.float32)
            w_ramp = np.clip((rh_b - 75.0) / 20.0, 0.0, 1.0).astype(np.float32)
            rh24 = rh_b.mean(axis=1)
            t24_b = t_b.mean(axis=1)
            r_t24_inf = lut_inf[to_idx(t24_b)]

            # Accumulate daily means across 169 infection-cycle species
            n_inf = lut_inf.shape[1]
            joint85 = np.zeros(n_inf, dtype=np.float64)
            indep85 = np.zeros(n_inf, dtype=np.float64)
            daily85 = np.zeros(n_inf, dtype=np.float64)
            joint_r = np.zeros(n_inf, dtype=np.float64)
            indep_r = np.zeros(n_inf, dtype=np.float64)
            daily_r = np.zeros(n_inf, dtype=np.float64)
            for d0 in range(0, n_hygro, 128):
                d1 = min(d0 + 128, n_hygro)
                # (chunk, 24, n_inf) -> sum over hours without massive alloc
                er_acc = np.zeros((d1 - d0, n_inf), dtype=np.float32)
                j85_acc = np.zeros((d1 - d0, n_inf), dtype=np.float32)
                jr_acc = np.zeros((d1 - d0, n_inf), dtype=np.float32)
                for h in range(24):
                    rh_mat_h = lut_inf[idx_tb[d0:d1, h]]
                    er_acc += rh_mat_h
                    j85_acc += rh_mat_h * w85[d0:d1, h : h + 1]
                    jr_acc += rh_mat_h * w_ramp[d0:d1, h : h + 1]
                er_day = er_acc / 24.0
                joint85 += (j85_acc / 24.0).sum(axis=0, dtype=np.float64)
                indep85 += (er_day * w85[d0:d1].mean(axis=1, keepdims=True)).sum(axis=0, dtype=np.float64)
                daily85 += (r_t24_inf[d0:d1] * (rh24[d0:d1, None] >= 85.0)).sum(axis=0, dtype=np.float64)
                joint_r += (jr_acc / 24.0).sum(axis=0, dtype=np.float64)
                indep_r += (er_day * w_ramp[d0:d1].mean(axis=1, keepdims=True)).sum(axis=0, dtype=np.float64)
                daily_r += (r_t24_inf[d0:d1] * np.clip((rh24[d0:d1, None] - 75.0) / 20.0, 0.0, 1.0)).sum(axis=0, dtype=np.float64)
            joint85 /= n_hygro; indep85 /= n_hygro; daily85 /= n_hygro
            joint_r /= n_hygro; indep_r /= n_hygro; daily_r /= n_hygro
            corr_trh = float(np.corrcoef(t_b.ravel(), rh_b.ravel())[0, 1])
            hygro_rows.append({
                "cluster_id": st["cluster_id"], "station_id": sid, "n_hygro_days": n_hygro,
                "hourly_corr_T_RH": round(corr_trh, 4),
                "mean_joint_rh85": round(float(joint85.mean()), 5),
                "mean_indep_rh85": round(float(indep85.mean()), 5),
                "mean_daily_naive_rh85": round(float(daily85.mean()), 5),
                "cov_term_rh85": round(float((joint85 - indep85).mean()), 5),
                "mae_indep_vs_joint_rh85": round(float(np.mean(np.abs(indep85 - joint85))), 5),
                "mae_daily_naive_vs_joint_rh85": round(float(np.mean(np.abs(daily85 - joint85))), 5),
                "rel_cov_err_pct_rh85": round(100.0 * float(np.mean(np.abs(indep85 - joint85))) / max(float(joint85.mean()), 1e-9), 2),
                "rel_daily_err_pct_rh85": round(100.0 * float(np.mean(np.abs(daily85 - joint85))) / max(float(joint85.mean()), 1e-9), 2),
                "mean_joint_ramp": round(float(joint_r.mean()), 5),
                "cov_term_ramp": round(float((joint_r - indep_r).mean()), 5),
                "rel_cov_err_pct_ramp": round(100.0 * float(np.mean(np.abs(indep_r - joint_r))) / max(float(joint_r.mean()), 1e-9), 2),
                "rel_daily_err_pct_ramp": round(100.0 * float(np.mean(np.abs(daily_r - joint_r))) / max(float(joint_r.mean()), 1e-9), 2),
            })

        print(f"  OK {sid}: days={n_valid_days} | T={rec['mean_temp_c']}C, DTR={rec['mean_dtr_c']}C, asym={rec['mean_diurnal_asym_c']:+.3f}C | "
              f"TempRMSE(cos/PLdef/PLtemp)={rec['temp_rmse_cosine_c']:.2f}/{rec['temp_rmse_pl_def_c']:.2f}/{rec['temp_rmse_pl_temp_c']:.2f} | "
              f"MAE5(dmid/gc3/gc3m/plT/plR)={rec['mae_5yr_dmid']:.4f}/{rec['mae_5yr_gc3']:.4f}/{rec['mae_5yr_gc3m']:.4f}/{rec['mae_5yr_pl_temp']:.4f}/{rec['mae_5yr_pl_cal']:.4f}", flush=True)

    df_out = pd.DataFrame(rows)
    df_hygro = pd.DataFrame(hygro_rows)
    df_out.to_csv(out_dir / "ghcnh_station_benchmark.csv", index=False, lineterminator="\n")
    df_hygro.to_csv(out_dir / "ghcnh_hygro_thermal_covariance.csv", index=False, lineterminator="\n")

    # Summary + paired sign-flip tests across stations
    summary = {
        "n_stations": len(df_out),
        "years": list(YEARS),
        "mean_across_stations": {
            "mean_dtr_c": round(float(df_out["mean_dtr_c"].mean()), 3),
            "mean_diurnal_asym_c": round(float(df_out["mean_diurnal_asym_c"].mean()), 3),
            "temp_rmse_cosine_c": round(float(df_out["temp_rmse_cosine_c"].mean()), 4),
            "temp_rmse_pl_def_c": round(float(df_out["temp_rmse_pl_def_c"].mean()), 4),
            "temp_rmse_pl_temp_c": round(float(df_out["temp_rmse_pl_temp_c"].mean()), 4),
            "temp_rmse_pl_cal_c": round(float(df_out["temp_rmse_pl_cal_c"].mean()), 4),
            "mae_5yr": {k: round(float(df_out[f"mae_5yr_{k}"].mean()), 6) for k in ("dmid", "d24", "gc3", "gc3m", "pl_def", "pl_temp", "pl_cal")},
            "rmse_day": {k: round(float(df_out[f"rmse_day_{k}"].mean()), 6) for k in ("dmid", "d24", "gc3", "gc3m", "pl_def", "pl_temp", "pl_cal")},
        },
        "hygro_thermal_covariance_summary": {
            "n_stations": len(df_hygro),
            "mean_hourly_corr_T_RH": round(float(df_hygro["hourly_corr_T_RH"].mean()), 4) if len(df_hygro) else None,
            "mean_rel_cov_err_pct_rh85": round(float(df_hygro["rel_cov_err_pct_rh85"].mean()), 2) if len(df_hygro) else None,
            "mean_rel_daily_err_pct_rh85": round(float(df_hygro["rel_daily_err_pct_rh85"].mean()), 2) if len(df_hygro) else None,
            "mean_rel_cov_err_pct_ramp": round(float(df_hygro["rel_cov_err_pct_ramp"].mean()), 2) if len(df_hygro) else None,
            "mean_rel_daily_err_pct_ramp": round(float(df_hygro["rel_daily_err_pct_ramp"].mean()), 2) if len(df_hygro) else None,
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "ghcnh_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\n=== REAL NOAA GHCNh STATION BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
