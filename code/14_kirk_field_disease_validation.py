"""Stage 14: Empirical Field Disease Validation on Kirk et al. (Ecology Letters; Borealis doi:10.5683/SP3/OS56WJ).

Matches 657 real published field disease incidence surveys (1998-2017; 10 independent studies,
11 fungal/oomycete pathogens matched directly to pre-existing Chaloner/Togashi Beta TPC curves
with ZERO parameter tuning) to exact hourly ERA5 temperature_2m and relative_humidity_2m
at each survey's coordinates and exact [start_date, end_date] (plus 30-day pre-survey incubation
window sensitivity).

Evaluates:
  1. Magnitude & sign of diurnal thermal Jensen bias and hygro-thermal covariance bias on REAL
     field disease survey climates (74 unique 0.25-deg grid cells across 4 continents).
  2. Honest within-study and study-fixed-effects predictive skill (Spearman rho, within-study R^2,
     and delta-AIC) of Monthly, Daily-24h, GC3-M, Hourly-thermal, Daily-naive T*RH, Decoupled T*RH,
     and Hourly-coupled T*RH against real observed field disease Incidence (0..1).
"""
from __future__ import annotations

import json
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
HEADERS = {"User-Agent": "USDA-ARS-Research/1.0 (mailto:ezekiel.ahn@usda.gov)"}


def beta_tpc_vec(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    b = (topt - tmin) / (tmax - topt)
    inside = (t > tmin) & (t < tmax)
    u = np.where(inside, t - tmin, 1.0)
    v = np.where(inside, tmax - t, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (tmax - topt)) + b * np.log(u / (topt - tmin))), 0.0)
    return np.clip(r, 0.0, 1.0)


def to_local_solar_24(arr: np.ndarray, lon_deg: float) -> tuple[np.ndarray, int]:
    off = int(round(lon_deg / 15.0))
    n_days_raw = len(arr) // 24
    if off < 0:
        start = -off
        n_d = (len(arr) - start) // 24
        return arr[start : start + 24 * n_d].reshape(n_d, 24), 0
    if off > 0:
        start = 24 - off
        n_d = (len(arr) - start) // 24
        return arr[start : start + 24 * n_d].reshape(n_d, 24), 1
    return arr[: 24 * n_days_raw].reshape(n_days_raw, 24), 0


def fetch_cell_hourly(lat_q: float, lon_q: float, sdate: str, edate: str, cache_dir: Path) -> dict:
    key = f"cell_{lat_q:+.2f}_{lon_q:+.2f}_{sdate}_{edate}".replace("+", "p").replace("-", "m")
    cfile = cache_dir / f"{key}.npz"
    if cfile.exists():
        return dict(np.load(cfile, allow_pickle=False))
    params = {
        "latitude": float(lat_q),
        "longitude": float(lon_q),
        "start_date": sdate,
        "end_date": edate,
        "hourly": "temperature_2m,relative_humidity_2m",
        "models": "era5",
        "timezone": "UTC",
    }
    d = None
    for attempt in range(6):
        try:
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, headers=HEADERS, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                wait = 10 * (attempt + 1)
                print(f"    [WARN] {key} HTTP {r.status_code}, waiting {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            d = r.json()["hourly"]
            break
        except Exception as exc:
            wait = 8 * (attempt + 1)
            print(f"    [WARN] {key} err={exc}, retry in {wait}s ...", flush=True)
            time.sleep(wait)
    assert d is not None, f"Failed ERA5 fetch for {key}"
    out = {
        "temp": np.asarray(d["temperature_2m"], dtype=np.float32),
        "rh": np.asarray(d["relative_humidity_2m"], dtype=np.float32),
    }
    np.savez_compressed(cfile, **out)
    time.sleep(0.4)
    return out


def eval_window(t24: np.ndarray, rh24: np.ndarray, dates: pd.DatetimeIndex,
                w_start: pd.Timestamp, w_end: pd.Timestamp,
                tmin: float, topt: float, tmax: float, nodes3: np.ndarray) -> dict | None:
    m = (dates >= w_start) & (dates <= w_end)
    if m.sum() < 5:
        return None
    tw = t24[m]
    rw = rh24[m]
    d_min = tw.min(axis=1)
    d_max = tw.max(axis=1)
    d_mean = tw.mean(axis=1)
    d_mid = 0.5 * (d_min + d_max)
    d_dtr = d_max - d_min
    d_rh = rw.mean(axis=1)

    # Monthly-mean T & RH over window
    t_win_mean = float(d_mean.mean())
    rh_win_mean = float(d_rh.mean())
    r_win_mean = float(beta_tpc_vec(np.array([t_win_mean]), tmin, topt, tmax)[0])

    r_h = beta_tpc_vec(tw, tmin, topt, tmax)
    r_hr_day = r_h.mean(axis=1)
    r_d24_day = beta_tpc_vec(d_mean, tmin, topt, tmax)
    r_dmid_day = beta_tpc_vec(d_mid, tmin, topt, tmax)
    rn = [beta_tpc_vec(d_mid + 0.5 * d_dtr * nd, tmin, topt, tmax) for nd in nodes3]
    r_gc3_day = (rn[0] + rn[1] + rn[2]) / 3.0
    w1, w2, w3 = dj.gc3_mean_anchored_weights(d_min, d_max, d_mean)
    r_gc3m_day = w1 * rn[0] + w2 * rn[1] + w3 * rn[2]

    w85_h = (rw >= 85.0).astype(np.float64)
    wr_h = np.clip((rw - 75.0) / 20.0, 0.0, 1.0)
    d_w85_bar = w85_h.mean(axis=1)
    d_wr_bar = wr_h.mean(axis=1)
    d_w85_naive = (d_rh >= 85.0).astype(np.float64)
    d_wr_naive = np.clip((d_rh - 75.0) / 20.0, 0.0, 1.0)
    m_wr_naive = float(np.clip((rh_win_mean - 75.0) / 20.0, 0.0, 1.0))

    # Hourly T-RH correlation over window
    tf = tw.ravel()
    rf = rw.ravel()
    r_trh = float(np.corrcoef(tf, rf)[0, 1]) if tf.std() > 1e-6 and rf.std() > 1e-6 else np.nan

    return {
        "n_days": int(m.sum()),
        "win_mean_T": t_win_mean,
        "win_mean_DTR": float(d_dtr.mean()),
        "win_mean_RH": rh_win_mean,
        "win_corr_T_RH": r_trh,
        "therm_window_mean": r_win_mean,
        "therm_dmid": float(r_dmid_day.mean()),
        "therm_d24": float(r_d24_day.mean()),
        "therm_gc3": float(r_gc3_day.mean()),
        "therm_gc3m": float(r_gc3m_day.mean()),
        "therm_hourly": float(r_hr_day.mean()),
        "hyg_coupled_85": float((r_h * w85_h).mean()),
        "hyg_decoupled_85": float((r_hr_day * d_w85_bar).mean()),
        "hyg_daily_naive_85": float((r_d24_day * d_w85_naive).mean()),
        "hyg_coupled_ramp": float((r_h * wr_h).mean()),
        "hyg_decoupled_ramp": float((r_hr_day * d_wr_bar).mean()),
        "hyg_daily_naive_ramp": float((r_d24_day * d_wr_naive).mean()),
        "hyg_month_naive_ramp": float(r_win_mean * m_wr_naive),
    }


def main():
    t0 = time.time()
    base = PROJECT_ROOT / "scratch" / "kirk_disease" / "ELE - climate and plant disease code and data" / "data"
    dk = pd.read_csv(base / "complete_plant_disease_database.csv", low_memory=False)
    dc = pd.read_csv(base / "complete_plant_study_climate_data.csv", low_memory=False)
    df_tog = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pathogens_species_primary.csv")
    tog_map = {r["species_clean"].lower().strip(): (float(r["t_min"]), float(r["t_opt"]), float(r["t_max"]), r["process"]) for _, r in df_tog.iterrows()}

    # Verify native Obs column matches 1..N (matching Kirk et al.'s official R script)
    # and strictly assert coordinate + year alignment against complete_plant_study_climate_data.csv (.geo)
    assert len(dk) == len(dc), f"Row count mismatch: dk={len(dk)} vs dc={len(dc)}"
    if "Obs" in dk.columns:
        assert np.array_equal(dk["Obs"].to_numpy(), np.arange(1, len(dk) + 1)), "dk['Obs'] is not sequential 1..N!"
    dk["obs"] = np.arange(1, len(dk) + 1)
    assert np.array_equal(np.sort(dc["obs"].to_numpy()), np.arange(1, len(dc) + 1)), "dc['obs'] is not permutation of 1..N!"
    m = dk.merge(dc[["obs", "Location", "start_date", "end_date", ".geo"]], on="obs", how="left", suffixes=("", "_dc"))
    # Strict GeoJSON coordinate & study-year alignment assertions across merged rows
    geo_lats = np.full(len(m), np.nan, dtype=np.float64)
    geo_lons = np.full(len(m), np.nan, dtype=np.float64)
    for i_g, gstr in enumerate(m[".geo"].tolist()):
        if isinstance(gstr, str) and gstr.startswith("{"):
            gj = json.loads(gstr)
            gtype = gj.get("type")
            coords = gj.get("coordinates")
            if gtype == "Point" and isinstance(coords, list) and len(coords) >= 2:
                geo_lons[i_g] = float(coords[0])
                geo_lats[i_g] = float(coords[1])
            elif gtype == "Polygon" and isinstance(coords, list) and coords and len(coords[0]) >= 3:
                ring = np.asarray(coords[0][:-1], dtype=np.float64)
                geo_lons[i_g] = float(ring[:, 0].mean())
                geo_lats[i_g] = float(ring[:, 1].mean())
    both_ll = m["Latitude"].notna() & m["Longitude"].notna() & np.isfinite(geo_lats) & np.isfinite(geo_lons)
    assert both_ll.sum() > 0, "No rows with both dk coordinates and dc .geo coordinates!"
    dlat_all = np.abs(m.loc[both_ll, "Latitude"].to_numpy(dtype=np.float64) - geo_lats[both_ll])
    dlon_all = np.abs(m.loc[both_ll, "Longitude"].to_numpy(dtype=np.float64) - geo_lons[both_ll])
    max_dlat = float(np.max(dlat_all))
    max_dlon = float(np.max(dlon_all))
    med_dlat = float(np.median(dlat_all))
    med_dlon = float(np.median(dlon_all))
    # GEE polygons are circular buffers (500 m to ~10 km depending on study spatial scale); centroid must stay within 0.1 deg!
    assert max_dlat < 0.1 and max_dlon < 0.1, f"Kirk obs merge coordinate mismatch: max_dlat={max_dlat}, max_dlon={max_dlon}"
    loc_same = (m["Location"].fillna("") == m["Location_dc"].fillna("")).all()
    assert loc_same, "Kirk obs merge Location string mismatch between dk and dc!"
    m["_binom"] = m["Antagonist_species"].fillna("").astype(str).str.lower().str.strip().map(lambda s: " ".join(s.replace("_", " ").split()[:2]))
    m["_yr"] = pd.to_numeric(m["Year"], errors="coerce")
    sub = m[m["_binom"].isin(tog_map) & m["Latitude"].notna() & m["Incidence"].notna() & m["_yr"].between(1980, 2024) & m["start_date"].notna() & m["end_date"].notna()].copy()
    sub["s_dt"] = pd.to_datetime(sub["start_date"].astype(str).str[:10])
    sub["e_dt"] = pd.to_datetime(sub["end_date"].astype(str).str[:10])
    assert int(((sub["e_dt"].dt.year - sub["_yr"]).abs() <= 1).all()), "Kirk end_date year deviates >1 yr from Year!"
    assert int((sub["e_dt"] >= sub["s_dt"]).all()), "Kirk end_date precedes start_date!"
    sub_idx = sub.index.to_numpy()
    sub_max_dlat = float(np.max(np.abs(sub["Latitude"].to_numpy(dtype=np.float64) - geo_lats[sub_idx])))
    sub_max_dlon = float(np.max(np.abs(sub["Longitude"].to_numpy(dtype=np.float64) - geo_lons[sub_idx])))
    print(f"Verified Kirk obs merge alignment: Location 100% exact match | all5906 med|dlat,dlon|=({med_dlat:.2e},{med_dlon:.2e}) max=({max_dlat:.4f},{max_dlon:.4f}) | matched657 max=({sub_max_dlat:.5f},{sub_max_dlon:.5f}) | 100% |end_year-Year|<=1", flush=True)
    sub["lat_q"] = (np.round(sub["Latitude"] * 4.0) / 4.0)
    sub["lon_q"] = (np.round(sub["Longitude"] * 4.0) / 4.0)
    sub["study_sp"] = sub["Short reference"].astype(str) + " | " + sub["_binom"]

    print(f"Kirk matched surveys with exact dates: {len(sub)} across {sub['study_sp'].nunique()} study-species pairs, {sub.groupby(['lat_q', 'lon_q']).ngroups} unique 0.25-deg cells", flush=True)

    cache_dir = PROJECT_ROOT / "scratch" / "kirk_era5_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    nodes3 = dj.gauss_chebyshev_nodes(3)

    # Fetch weather per unique (lat_q, lon_q) spanning [min(s_dt)-35d, max(e_dt)+2d]
    cell_weather = {}
    cell_groups = list(sub.groupby(["lat_q", "lon_q"]))
    for idx_c, ((la, lo), g) in enumerate(cell_groups):
        s_pad = (g["s_dt"].min() - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
        e_pad = (g["e_dt"].max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        raw = fetch_cell_hourly(la, lo, s_pad, e_pad, cache_dir)
        t24, off_d = to_local_solar_24(raw["temp"], lo)
        rh24, _ = to_local_solar_24(raw["rh"], lo)
        dates = pd.date_range(s_pad, periods=t24.shape[0] + off_d, freq="D")[off_d : off_d + t24.shape[0]]
        cell_weather[(la, lo)] = (t24, rh24, dates)
        if (idx_c + 1) % 15 == 0 or (idx_c + 1) == len(cell_groups):
            print(f"  Fetched/loaded {idx_c + 1}/{len(cell_groups)} ERA5 cells ({time.time() - t0:.1f}s)", flush=True)

    # Evaluate every survey row under BOTH exact survey window AND 30-day pre-survey incubation window!
    out_rows = []
    for _, row in sub.iterrows():
        la, lo = float(row["lat_q"]), float(row["lon_q"])
        t24, rh24, dates = cell_weather[(la, lo)]
        tmin, topt, tmax, proc = tog_map[row["_binom"]]
        for wtype, ws, we in [
            ("survey_window", row["s_dt"], row["e_dt"]),
            ("pre30d_plus_survey", row["s_dt"] - pd.Timedelta(days=30), row["e_dt"]),
        ]:
            ev = eval_window(t24, rh24, dates, ws, we, tmin, topt, tmax, nodes3)
            if ev is None:
                continue
            out_rows.append({
                "obs": int(row["obs"]),
                "window_type": wtype,
                "NUM_ID": str(row["NUM_ID"]),
                "short_ref": str(row["Short reference"]),
                "study_sp": str(row["study_sp"]),
                "natural_or_ag": str(row["Natural_or_ag"]),
                "species": str(row["_binom"]),
                "togashi_process": proc,
                "host": str(row["Host.species"]),
                "lat": float(row["Latitude"]),
                "lon": float(row["Longitude"]),
                "year": int(row["_yr"]),
                "start_date": row["s_dt"].strftime("%Y-%m-%d"),
                "end_date": row["e_dt"].strftime("%Y-%m-%d"),
                "incidence": float(row["Incidence"]),
                **ev,
            })

    df_out = pd.DataFrame(out_rows)
    out_dir = PROJECT_ROOT / "results" / "empirical_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_dir / "kirk_field_surveys_era5_joined.csv", index=False, lineterminator="\n")

    # Statistical evaluation: (1) Aggregation bias on real survey climates, (2) Within-study & FE predictive performance
    preds = [
        "therm_window_mean", "therm_dmid", "therm_d24", "therm_gc3", "therm_gc3m", "therm_hourly",
        "hyg_month_naive_ramp", "hyg_daily_naive_ramp", "hyg_decoupled_ramp", "hyg_coupled_ramp",
        "hyg_daily_naive_85", "hyg_decoupled_85", "hyg_coupled_85",
    ]
    study_rows = []
    fe_rows = []
    for wtype in ("survey_window", "pre30d_plus_survey"):
        dw = df_out[df_out["window_type"] == wtype].copy()
        # Filter studies with n >= 20 and nonzero variance in incidence
        valid_ss = [ss for ss, g in dw.groupby("study_sp") if len(g) >= 20 and g["incidence"].std() > 1e-6]
        dsub = dw[dw["study_sp"].isin(valid_ss)].copy()

        for ss, g in dsub.groupby("study_sp"):
            for p in preds:
                if g[p].std() < 1e-8:
                    rho, pval = np.nan, np.nan
                else:
                    rho, pval = stats.spearmanr(g[p], g["incidence"])
                study_rows.append({
                    "window_type": wtype, "study_sp": ss, "n": len(g),
                    "mean_T": round(float(g["win_mean_T"].mean()), 2),
                    "mean_DTR": round(float(g["win_mean_DTR"].mean()), 2),
                    "mean_corr_T_RH": round(float(g["win_corr_T_RH"].mean()), 3),
                    "predictor": p,
                    "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
                    "spearman_p": round(float(pval), 5) if np.isfinite(pval) else None,
                })

        # Study-species fixed-effects regression: demean y and x within each study-species (exact FE OLS!)
        # Also test z-standardized within-study incidence so every study contributes fairly, AND unweighted pooled FE!
        dsub["y_dm"] = dsub["incidence"] - dsub.groupby("study_sp")["incidence"].transform("mean")
        dsub["y_z"] = dsub.groupby("study_sp")["incidence"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-9))
        n_obs = len(dsub)
        n_fe = dsub["study_sp"].nunique()
        ss_tot_dm = float((dsub["y_dm"] ** 2).sum())
        ss_tot_z = float((dsub["y_z"] ** 2).sum())

        for p in preds:
            x_dm = dsub[p] - dsub.groupby("study_sp")[p].transform("mean")
            # Raw FE OLS slope & within-R^2 & AIC
            denom = float((x_dm ** 2).sum())
            if denom > 1e-12:
                b_dm = float((x_dm * dsub["y_dm"]).sum() / denom)
                rss_dm = float(((dsub["y_dm"] - b_dm * x_dm) ** 2).sum())
                r2_within = 1.0 - rss_dm / ss_tot_dm
                r_within = float(np.corrcoef(x_dm, dsub["y_dm"])[0, 1])
                t_stat = r_within * np.sqrt((n_obs - n_fe - 1) / max(1.0 - r_within ** 2, 1e-12))
                p_fe = float(2.0 * stats.t.sf(abs(t_stat), df=n_obs - n_fe - 1))
                aic_dm = float(n_obs * np.log(rss_dm / n_obs) + 2 * (n_fe + 2))

                b_z = float((x_dm * dsub["y_z"]).sum() / denom)
                rss_z = float(((dsub["y_z"] - b_z * x_dm) ** 2).sum())
                r2_z = 1.0 - rss_z / ss_tot_z
                r_z = float(np.corrcoef(x_dm, dsub["y_z"])[0, 1])
                aic_z = float(n_obs * np.log(rss_z / n_obs) + 2 * (n_fe + 2))
            else:
                b_dm = r2_within = r_within = p_fe = aic_dm = b_z = r2_z = r_z = aic_z = np.nan

            # Equal-study-weighted mean Spearman rho across the 8 major study-species pairs
            sr_p = [r["spearman_rho"] for r in study_rows if r["window_type"] == wtype and r["predictor"] == p and r["spearman_rho"] is not None]
            fe_rows.append({
                "window_type": wtype, "n_obs": n_obs, "n_study_species": n_fe, "predictor": p,
                "mean_study_spearman_rho": round(float(np.mean(sr_p)), 4) if sr_p else None,
                "n_studies_positive_rho": int(sum(1 for v in sr_p if v > 0)),
                "fe_within_r": round(r_within, 4) if np.isfinite(r_within) else None,
                "fe_within_r2_pct": round(100.0 * r2_within, 3) if np.isfinite(r2_within) else None,
                "fe_slope_raw": round(b_dm, 4) if np.isfinite(b_dm) else None,
                "fe_p": round(p_fe, 6) if np.isfinite(p_fe) else None,
                "fe_aic_raw": round(aic_dm, 2) if np.isfinite(aic_dm) else None,
                "fe_z_r": round(r_z, 4) if np.isfinite(r_z) else None,
                "fe_z_aic": round(aic_z, 2) if np.isfinite(aic_z) else None,
            })

    df_study = pd.DataFrame(study_rows)
    df_fe = pd.DataFrame(fe_rows)
    df_study.to_csv(out_dir / "kirk_per_study_correlations.csv", index=False, lineterminator="\n")
    df_fe.to_csv(out_dir / "kirk_fixed_effects_summary.csv", index=False, lineterminator="\n")

    # Also summarize diurnal thermal & hygro-thermal aggregation errors directly on the 657 real survey climates!
    sw = df_out[df_out["window_type"] == "survey_window"]
    bias_summary = {
        "n_surveys": int(len(sw)),
        "n_studies": int(sw["NUM_ID"].nunique()),
        "n_species": int(sw["species"].nunique()),
        "mean_survey_DTR_c": round(float(sw["win_mean_DTR"].mean()), 2),
        "mean_survey_corr_T_RH": round(float(sw["win_corr_T_RH"].mean()), 3),
        "thermal_mae_vs_hourly": {
            "window_mean": round(float(np.mean(np.abs(sw["therm_window_mean"] - sw["therm_hourly"]))), 5),
            "dmid": round(float(np.mean(np.abs(sw["therm_dmid"] - sw["therm_hourly"]))), 5),
            "d24": round(float(np.mean(np.abs(sw["therm_d24"] - sw["therm_hourly"]))), 5),
            "gc3": round(float(np.mean(np.abs(sw["therm_gc3"] - sw["therm_hourly"]))), 5),
            "gc3m": round(float(np.mean(np.abs(sw["therm_gc3m"] - sw["therm_hourly"]))), 5),
        },
        "hygro_ramp_rel_err_vs_coupled_pct": {
            "decoupled_pure_cov": round(100.0 * float(np.mean(np.abs(sw["hyg_decoupled_ramp"] - sw["hyg_coupled_ramp"])) / max(sw["hyg_coupled_ramp"].mean(), 1e-6)), 2),
            "daily_naive": round(100.0 * float(np.mean(np.abs(sw["hyg_daily_naive_ramp"] - sw["hyg_coupled_ramp"])) / max(sw["hyg_coupled_ramp"].mean(), 1e-6)), 2),
            "month_naive": round(100.0 * float(np.mean(np.abs(sw["hyg_month_naive_ramp"] - sw["hyg_coupled_ramp"])) / max(sw["hyg_coupled_ramp"].mean(), 1e-6)), 2),
        },
        "hygro_rh85_rel_err_vs_coupled_pct": {
            "decoupled_pure_cov": round(100.0 * float(np.mean(np.abs(sw["hyg_decoupled_85"] - sw["hyg_coupled_85"])) / max(sw["hyg_coupled_85"].mean(), 1e-6)), 2),
            "daily_naive": round(100.0 * float(np.mean(np.abs(sw["hyg_daily_naive_85"] - sw["hyg_coupled_85"])) / max(sw["hyg_coupled_85"].mean(), 1e-6)), 2),
        },
    }
    (out_dir / "kirk_validation_summary.json").write_text(json.dumps(bias_summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== KIRK REAL FIELD SURVEY CLIMATE BIAS SUMMARY ===")
    print(json.dumps(bias_summary, indent=2))
    print("\n=== KIRK FIXED-EFFECTS PREDICTIVE SKILL (n=640 across 8 major study-species pairs) ===")
    print(df_fe[df_fe["window_type"] == "pre30d_plus_survey"][["predictor", "mean_study_spearman_rho", "n_studies_positive_rho", "fe_within_r", "fe_p", "fe_aic_raw", "fe_z_r", "fe_z_aic"]].to_string(index=False))
    print("\n=== PER-STUDY SPEARMAN RHO (pre30d_plus_survey, key predictors) ===")
    piv = df_study[(df_study["window_type"] == "pre30d_plus_survey") & (df_study["predictor"].isin(["therm_window_mean", "therm_d24", "therm_gc3m", "therm_hourly", "hyg_daily_naive_ramp", "hyg_coupled_ramp", "hyg_coupled_85"]))].pivot(index="study_sp", columns="predictor", values="spearman_rho")
    print(piv.to_string())
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
