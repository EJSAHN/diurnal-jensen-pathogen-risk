"""Stage 11b (NOAA GHCN-Hourly strict-9 & GHCN-Daily thermometer audit):
  1. Recompute NOAA GHCNh station benchmark summary with BOTH all 10 stations AND strict 9 stations
     excluding Bethlehem_ZA (SFI0000FABM, which used 18h fallback with 214 valid days / 9.96h mean obs).
  2. Co-located NOAA GHCN-Daily TRUE max/min thermometer (TMAX/TMIN) vs GHCNh hourly-sampled min/max
     audit across all co-located stations (2019-2023): directly tests the methodological question
     of whether GC3/PL performance holds when fed true daily extreme-thermometer TMAX/TMIN (broader DTR,
     analogous to CMIP6 tasmax/tasmin) rather than discrete 24-hour samples!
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

dj = import_module("02_diurnal_jensen_lib")
val = import_module("04_locked_external_validation")
st11 = import_module("11_independent_station_benchmark")

HEADERS = {"User-Agent": "USDA-ARS-Research/2.1 (mailto:ezekiel.ahn@usda.gov)"}
YEARS = (2019, 2020, 2021, 2022, 2023)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def find_colocated_ghcnd_ids(stations_meta: list[dict], cache_dir: Path) -> list[dict]:
    """Match each GHCNh station to its exact or nearest (<15 km) GHCN-Daily station."""
    inv_file = cache_dir / "ghcnd-stations.txt"
    if not inv_file.exists():
        r = requests.get("https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt", headers=HEADERS, timeout=(15, 90))
        r.raise_for_status()
        inv_file.write_bytes(r.content)

    # Parse fixed-width ghcnd-stations.txt: ID(0:11), LAT(12:20), LON(21:30), ELEV(31:37), NAME(41:71)
    g_ids, g_lats, g_lons, g_names = [], [], [], []
    for line in inv_file.read_text(encoding="latin-1").splitlines():
        if len(line) < 38:
            continue
        try:
            la = float(line[12:20])
            lo = float(line[21:30])
        except ValueError:
            continue
        g_ids.append(line[0:11].strip())
        g_lats.append(la)
        g_lons.append(lo)
        g_names.append(line[41:71].strip())
    g_lats_arr = np.asarray(g_lats)
    g_lons_arr = np.asarray(g_lons)

    matches = []
    for st in stations_meta:
        sid = st["station_id"]
        if sid == "SFI0000FABM":
            continue  # Excluded under strict completeness audit
        lat, lon = float(st["station_lat"]), float(st["station_lon"])
        # Quick bounding box then exact haversine
        near = np.where((np.abs(g_lats_arr - lat) < 0.25) & (np.abs(g_lons_arr - lon) < 0.35))[0]
        cands = []
        for idx in near:
            dkm = haversine_km(lat, lon, float(g_lats_arr[idx]), float(g_lons_arr[idx]))
            if dkm <= 15.0:
                cands.append((dkm, g_ids[idx], g_names[idx]))
        # Exact ID always first if present
        cands.sort(key=lambda x: (0 if x[1] == sid else 1, x[0]))
        matches.append({**st, "ghcnd_candidates": cands[:6]})
    return matches


def fetch_ghcnd_csv(gid: str, cache_dir: Path) -> pd.DataFrame | None:
    cfile = cache_dir / f"ghcnd_{gid}.csv"
    if not cfile.exists():
        url = f"https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{gid}.csv"
        r = requests.get(url, headers=HEADERS, timeout=(10, 45))
        if r.status_code != 200:
            return None
        cfile.write_bytes(r.content)
    df = pd.read_csv(cfile, usecols=lambda c: c in ("DATE", "TMAX", "TMIN", "TMAX_ATTRIBUTES", "TMIN_ATTRIBUTES"), dtype=str, low_memory=False)
    if "TMAX" not in df.columns or "TMIN" not in df.columns:
        return None
    df = df[df["DATE"].str[:4].isin({str(y) for y in YEARS})].copy()
    if len(df) < 300:
        return None
    # GHCN-Daily access CSV stores TMAX/TMIN in tenths of deg C (e.g. 253 = 25.3 C)
    tmax = pd.to_numeric(df["TMAX"], errors="coerce") / 10.0
    tmin = pd.to_numeric(df["TMIN"], errors="coerce") / 10.0
    # Drop QC-flagged values (second comma-delimited token in *_ATTRIBUTES is QFLAG; non-empty = failed QC)
    for col, attr in (("tmax", "TMAX_ATTRIBUTES"), ("tmin", "TMIN_ATTRIBUTES")):
        if attr in df.columns:
            qflag = df[attr].fillna("").str.split(",").str[1].fillna("").str.strip()
            bad = qflag != ""
            if col == "tmax":
                tmax = tmax.mask(bad)
            else:
                tmin = tmin.mask(bad)
    out = pd.DataFrame({"date": pd.to_datetime(df["DATE"]), "gd_tmax": tmax, "gd_tmin": tmin}).dropna()
    out = out[(out["gd_tmax"] > out["gd_tmin"]) & (out["gd_tmin"] > -60.0) & (out["gd_tmax"] < 60.0)]
    return out if len(out) >= 300 else None


def summarize_ghcnh_subset(df_st: pd.DataFrame, df_hyg: pd.DataFrame) -> dict:
    return {
        "n_stations": int(len(df_st)),
        "station_ids": df_st["station_id"].tolist(),
        "mean_dtr_c": round(float(df_st["mean_dtr_c"].mean()), 3),
        "mean_diurnal_asym_c": round(float(df_st["mean_diurnal_asym_c"].mean()), 3),
        "temp_rmse_cosine_c": round(float(df_st["temp_rmse_cosine_c"].mean()), 4),
        "temp_rmse_pl_def_c": round(float(df_st["temp_rmse_pl_def_c"].mean()), 4),
        "temp_rmse_pl_temp_c": round(float(df_st["temp_rmse_pl_temp_c"].mean()), 4),
        "temp_rmse_pl_cal_c": round(float(df_st["temp_rmse_pl_cal_c"].mean()), 4),
        "mae_5yr": {k: round(float(df_st[f"mae_5yr_{k}"].mean()), 6) for k in ("dmid", "d24", "gc3", "gc3m", "pl_def", "pl_temp", "pl_cal")},
        "rmse_day": {k: round(float(df_st[f"rmse_day_{k}"].mean()), 6) for k in ("dmid", "d24", "gc3", "gc3m", "pl_def", "pl_temp", "pl_cal")},
        "hygro_thermal_covariance": {
            "n_stations": int(len(df_hyg)),
            "mean_hourly_corr_T_RH": round(float(df_hyg["hourly_corr_T_RH"].mean()), 4),
            "mean_rel_cov_err_pct_rh85": round(float(df_hyg["rel_cov_err_pct_rh85"].mean()), 2),
            "mean_rel_daily_err_pct_rh85": round(float(df_hyg["rel_daily_err_pct_rh85"].mean()), 2),
            "mean_rel_cov_err_pct_ramp": round(float(df_hyg["rel_cov_err_pct_ramp"].mean()), 2),
            "mean_rel_daily_err_pct_ramp": round(float(df_hyg["rel_daily_err_pct_ramp"].mean()), 2),
        },
    }


def main() -> None:
    t0 = time.time()
    out_dir = PROJECT_ROOT / "results" / "station_benchmark"
    df_st = pd.read_csv(out_dir / "ghcnh_station_benchmark.csv")
    df_hyg = pd.read_csv(out_dir / "ghcnh_hygro_thermal_covariance.csv")

    # 1. Exact Bethlehem exclusion sensitivity (n=9 strict >=22h/day, >=1,224 days vs n=10 all)
    df_st_strict = df_st[df_st["min_obs_hrs_per_day"] >= 22].copy()
    strict_ids = set(df_st_strict["station_id"].tolist())
    df_hyg_strict = df_hyg[df_hyg["station_id"].isin(strict_ids)].copy()

    # 2. Co-located GHCN-Daily TRUE max/min thermometer (TMAX/TMIN) vs hourly-sampled min/max GC3 audit
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_tp = proto["pilot_calibrated_parton_logan_params"]["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))
    df_sp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pathogens_species_primary.csv")
    held_sp = df_sp[df_sp["pathogen_split"] == "held_out"].copy().reset_index(drop=True)
    lut, i_lo = val.build_exact_lut(-55.0, 58.0, held_sp, a=1.0)
    n_grid = lut.shape[0]
    to_idx = lambda arr: np.clip(np.round(arr * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
    nodes3 = dj.gauss_chebyshev_nodes(3)

    cache_dir = PROJECT_ROOT / "scratch" / "ghcnd_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stations_meta = json.loads((PROJECT_ROOT / "scratch" / "ghcnh_matched_stations.json").read_text(encoding="utf-8"))
    # Keep only the 9 strict stations present in df_st_strict
    stations_meta = [s for s in stations_meta if s["station_id"] in strict_ids]
    matched_cands = find_colocated_ghcnd_ids(stations_meta, cache_dir)
    utc_dates = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31", freq="D")

    gd_rows = []
    for st in matched_cands:
        sid = st["station_id"]
        chosen_gd = None
        gd_df = None
        for dkm, gid, gname in st["ghcnd_candidates"]:
            cand_df = fetch_ghcnd_csv(gid, cache_dir)
            if cand_df is not None:
                chosen_gd = (dkm, gid, gname)
                gd_df = cand_df
                break
        if chosen_gd is None or gd_df is None:
            print(f"  [NO GHCN-D] {sid} ({st['station_name']}): no co-located TMAX/TMIN within 15 km", flush=True)
            continue

        dkm, gid, gname = chosen_gd
        h_df = st11.fetch_station_hourly(sid, YEARS)
        if h_df.empty:
            continue
        lon = float(st["station_lon"])
        lat = float(st["station_lat"])
        off = dj.solar_offset_hours(lon)
        t_arr = h_df["temp_c"].to_numpy(dtype=np.float64)
        if off == 0:
            t_seg, ddates = t_arr, utc_dates
        else:
            start = (-off) % 24
            n_out = len(utc_dates) - 1
            t_seg = t_arr[start : start + 24 * n_out]
            first_loc = utc_dates[0] if off < 0 else utc_dates[0] + pd.Timedelta(days=1)
            ddates = pd.date_range(first_loc, periods=n_out, freq="D")
        t_mat = t_seg.reshape(-1, 24)
        keep_h = np.sum(np.isfinite(t_mat), axis=1) >= 22

        # Join GHCNh complete days with GHCN-Daily true TMAX/TMIN by exact local calendar date
        df_h_days = pd.DataFrame({"date": ddates[keep_h], "row_i": np.where(keep_h)[0]})
        joined = df_h_days.merge(gd_df, on="date", how="inner")
        if len(joined) < 300:
            print(f"  [LOW OVERLAP] {sid} <-> {gid}: only {len(joined)} overlapping days", flush=True)
            continue

        idx_rows = joined["row_i"].to_numpy(dtype=int)
        t_clean = pd.DataFrame(t_mat[idx_rows]).interpolate(axis=1, limit_direction="both").to_numpy(dtype=np.float64)
        doy_v = joined["date"].dt.dayofyear.to_numpy(dtype=np.float64)

        # Hourly-sampled Tmin/Tmax/T24
        h_tmin = t_clean.min(axis=1)
        h_tmax = t_clean.max(axis=1)
        h_t24 = t_clean.mean(axis=1)
        h_tmid = 0.5 * (h_tmin + h_tmax)
        h_dtr = h_tmax - h_tmin

        # True GHCN-Daily thermometer TMIN/TMAX
        g_tmin = joined["gd_tmin"].to_numpy(dtype=np.float64)
        g_tmax = joined["gd_tmax"].to_numpy(dtype=np.float64)
        g_tmid = 0.5 * (g_tmin + g_tmax)
        g_dtr = g_tmax - g_tmin

        # Exact hourly ground truth across 377 held-out species
        r_h = val.lut_mean_k(lut, to_idx(t_clean))
        mh = r_h.mean(axis=0, dtype=np.float64)

        def _eval_from_minmax(tn, tx, t24_opt=None):
            tm = 0.5 * (tn + tx)
            dr = tx - tn
            r_dmid = lut[to_idx(tm)]
            rn = [lut[to_idx(tm + 0.5 * dr * nd)] for nd in nodes3]
            r_gc3 = (rn[0] + rn[1] + rn[2]) * np.float32(1.0 / 3.0)
            r_pl = val.lut_mean_k(lut, to_idx(dj.parton_logan_hourly_profile(tn, tx, lat, doy_v, *pl_temp)))
            out_m = {
                "dmid": float(np.mean(np.abs(r_dmid.mean(axis=0, dtype=np.float64) - mh))),
                "gc3": float(np.mean(np.abs(r_gc3.mean(axis=0, dtype=np.float64) - mh))),
                "pl_temp": float(np.mean(np.abs(r_pl.mean(axis=0, dtype=np.float64) - mh))),
            }
            if t24_opt is not None:
                w1, w2, w3 = dj.gc3_mean_anchored_weights(tn, tx, t24_opt)
                r_gc3m = w1.astype(np.float32)[:, None] * rn[0] + w2.astype(np.float32)[:, None] * rn[1] + w3.astype(np.float32)[:, None] * rn[2]
                out_m["gc3m"] = float(np.mean(np.abs(r_gc3m.mean(axis=0, dtype=np.float64) - mh)))
            return out_m

        m_hr = _eval_from_minmax(h_tmin, h_tmax, h_t24)
        # Pure 2-input evaluation ONLY for GHCN-Daily (do NOT feed hourly-truth h_t24 into GC3-M — that would be circular!)
        m_gd = _eval_from_minmax(g_tmin, g_tmax, t24_opt=None)

        rec = {
            "cluster_id": st["cluster_id"], "ghcnh_id": sid, "ghcnd_id": gid, "ghcnd_name": gname,
            "sep_km": round(dkm, 2), "n_overlap_days": int(len(joined)),
            "dtr_hourly_c": round(float(h_dtr.mean()), 3),
            "dtr_ghcnd_thermometer_c": round(float(g_dtr.mean()), 3),
            "dtr_excess_ghcnd_minus_hr_c": round(float((g_dtr - h_dtr).mean()), 3),
            "tmid_diff_ghcnd_minus_hr_c": round(float((g_tmid - h_tmid).mean()), 3),
            "mae_dmid_from_hourly": round(m_hr["dmid"], 6),
            "mae_gc3_from_hourly": round(m_hr["gc3"], 6),
            "mae_pl_from_hourly": round(m_hr["pl_temp"], 6),
            "mae_gc3m_from_hourly": round(m_hr["gc3m"], 6),
            "mae_dmid_from_ghcnd": round(m_gd["dmid"], 6),
            "mae_gc3_from_ghcnd": round(m_gd["gc3"], 6),
            "mae_pl_from_ghcnd": round(m_gd["pl_temp"], 6),
            "gc3_red_vs_dmid_ghcnd_pct": round(100.0 * (1.0 - m_gd["gc3"] / m_gd["dmid"]), 2),
        }
        gd_rows.append(rec)
        print(f"  [GHCN-D OK] {sid} <-> {gid} ({dkm:.1f}km, n={len(joined)}d) | DTR hr={rec['dtr_hourly_c']:.2f} vs GD={rec['dtr_ghcnd_thermometer_c']:.2f} (+{rec['dtr_excess_ghcnd_minus_hr_c']:.2f}C) | "
              f"MAE(GD dmid/gc3/pl)={rec['mae_dmid_from_ghcnd']:.4f}/{rec['mae_gc3_from_ghcnd']:.4f}/{rec['mae_pl_from_ghcnd']:.4f}", flush=True)

    df_gd = pd.DataFrame(gd_rows)
    df_gd.to_csv(out_dir / "ghcnd_true_minmax_gc3_audit.csv", index=False, lineterminator="\n")

    # Save upgraded ghcnh_benchmark_summary.json containing BOTH n=10 and strict n=9 (excl. Bethlehem) + GHCN-Daily summary!
    summary = {
        "years": list(YEARS),
        "completeness_gate_code": "Primary >=22/24 observed hours/day & >=300 valid days across 2019-2023; fallback >=18/24 hours & >=180 days (triggered ONLY by SFI0000FABM Bethlehem_ZA with 214 days / 9.96h mean obs).",
        "strict_9_stations_excl_bethlehem": summarize_ghcnh_subset(df_st_strict, df_hyg_strict),
        "all_10_stations_incl_bethlehem": summarize_ghcnh_subset(df_st, df_hyg),
        "ghcnd_true_minmax_thermometer_audit": {
            "n_colocated_stations": int(len(df_gd)),
            "mean_dtr_hourly_c": round(float(df_gd["dtr_hourly_c"].mean()), 3) if len(df_gd) else None,
            "mean_dtr_ghcnd_thermometer_c": round(float(df_gd["dtr_ghcnd_thermometer_c"].mean()), 3) if len(df_gd) else None,
            "mean_dtr_excess_c": round(float(df_gd["dtr_excess_ghcnd_minus_hr_c"].mean()), 3) if len(df_gd) else None,
            "mean_mae_dmid_from_hourly": round(float(df_gd["mae_dmid_from_hourly"].mean()), 6) if len(df_gd) else None,
            "mean_mae_gc3_from_hourly": round(float(df_gd["mae_gc3_from_hourly"].mean()), 6) if len(df_gd) else None,
            "mean_mae_dmid_from_ghcnd": round(float(df_gd["mae_dmid_from_ghcnd"].mean()), 6) if len(df_gd) else None,
            "mean_mae_gc3_from_ghcnd": round(float(df_gd["mae_gc3_from_ghcnd"].mean()), 6) if len(df_gd) else None,
            "mean_mae_pl_from_ghcnd": round(float(df_gd["mae_pl_from_ghcnd"].mean()), 6) if len(df_gd) else None,
            "mean_mae_gc3m_from_ghcnd_with_t24": round(float(df_gd["mae_gc3m_from_ghcnd_with_t24"].mean()), 6) if len(df_gd) else None,
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "ghcnh_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\n=== UPDATED GHCNh (n=9 STRICT vs n=10) + GHCN-DAILY TRUE MIN/MAX SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
