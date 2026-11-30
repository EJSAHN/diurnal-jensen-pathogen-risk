"""Stage 13: Empirical Epidemic Hindcast — 2008-2011 Colombian Coffee Leaf Rust
(Hemileia vastatrix) Epidemic across Eje Cafetero / Colombian Andes (1995-2024).

Fetches 30-year (1995-2024) hourly ERA5 temperature_2m, relative_humidity_2m, and precipitation
at our 3 held-out Colombian Arabica coffee sites (H04_Manizales_CO 2116m, H04_Armenia_CO 1482m,
H04_Pitalito_CO 1271m) and tests whether sub-daily thermal + coupled hygro-thermal models detect
the documented 2008-2011 epidemic surge (Cristancho et al. 2012; Avelino et al. 2015;
Bebber et al. 2016) better than Monthly-mean, Daily-mean, and Daily-naive models.

Also runs an exploratory sensitivity grid across four rounded Beta TPC parameter triplets
(Tmin in {10, 12, 15}, Topt in {21, 22, 23}, Tmax in {30, 32.5, 34}); these exploratory triplets
are not the published Bebber et al. (2016) parameters. Final R4 coffee analyses use the verified
SG/AP curves in code/16b_coffee_rust_bebber2016_sg_ap.py.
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

# Historical epidemic comparison window for Colombia (2008-2011; Bebber et al. 2016; Avelino et al. 2015).
EPIDEMIC_YEARS = {2008, 2009, 2010, 2011}

# Historical exploratory sensitivity grid retained for reproducibility.
# These triplets are not the published Bebber et al. (2016) parameters.
# Final R4 coffee analyses use the verified SG/AP curves in
# code/16b_coffee_rust_bebber2016_sg_ap.py.
HV_CURVES = [
    ("HV_primary_10_22_32p5", 10.0, 22.0, 32.5),
    ("HV_narrow_12_22_30", 12.0, 22.0, 30.0),
    ("HV_warm_15_23_34", 15.0, 23.0, 34.0),
    ("HV_cool_10_21_30", 10.0, 21.0, 30.0),
]


def beta_tpc_vec(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    b = (topt - tmin) / (tmax - topt)
    inside = (t > tmin) & (t < tmax)
    u = np.where(inside, t - tmin, 1.0)
    v = np.where(inside, tmax - t, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (tmax - topt)) + b * np.log(u / (topt - tmin))), 0.0)
    return np.clip(r, 0.0, 1.0)


def fetch_colombia_era5_hourly(site_row: pd.Series, cache_dir: Path) -> dict:
    cfile = cache_dir / f"{site_row['site_id']}_1995_2024_trhp.npz"
    if cfile.exists():
        return dict(np.load(cfile, allow_pickle=False))
    params = {
        "latitude": float(site_row["req_lat"]),
        "longitude": float(site_row["req_lon"]),
        "start_date": "1995-01-01",
        "end_date": "2024-12-31",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation",
        "models": "era5",
        "timezone": "UTC",
    }
    d = None
    for attempt in range(6):
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, headers=HEADERS, timeout=90)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(15 * (attempt + 1))
            continue
        r.raise_for_status()
        d = r.json()["hourly"]
        break
    assert d is not None, f"Failed ERA5 fetch for {site_row['site_id']}"
    out = {
        "temp": np.asarray(d["temperature_2m"], dtype=np.float32),
        "rh": np.asarray(d["relative_humidity_2m"], dtype=np.float32),
        "precip": np.asarray(d["precipitation"], dtype=np.float32),
    }
    np.savez_compressed(cfile, **out)
    time.sleep(2.5)
    return out


def to_local_solar_24(arr: np.ndarray, lon_deg: float) -> tuple[np.ndarray, int]:
    """Shift hourly UTC vector to local mean-solar days (UTC + round(lon/15) h), drop 1 edge day -> (n_days, 24)."""
    off = int(round(lon_deg / 15.0))
    n_days_raw = len(arr) // 24
    # local hour 0 of day d corresponds to UTC hour (24*d - off)
    if off < 0:
        # e.g. Colombia lon=-75.5 -> off=-5 -> local day starts at UTC 05:00
        start = -off
        n_d = (len(arr) - start) // 24
        mat = arr[start : start + 24 * n_d].reshape(n_d, 24)
        day_offset = 0
    elif off > 0:
        start = 24 - off
        n_d = (len(arr) - start) // 24
        mat = arr[start : start + 24 * n_d].reshape(n_d, 24)
        day_offset = 1
    else:
        mat = arr[: 24 * n_days_raw].reshape(n_days_raw, 24)
        day_offset = 0
    return mat, day_offset


def auc_mw(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """Mann-Whitney U AUROC (P(pos > neg) + 0.5*P(pos == neg)) and one-sided/two-sided p-value."""
    res = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auroc = float(res.statistic) / float(len(pos) * len(neg))
    return auroc, float(res.pvalue)


def main():
    t0 = time.time()
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_tp = proto["pilot_calibrated_parton_logan_params"]["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))
    nodes3 = dj.gauss_chebyshev_nodes(3)

    df_sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    co_sites = df_sites[df_sites["cluster_id"] == "H04_Colombia_Andes_Coffee"].copy().reset_index(drop=True)

    out_dir = PROJECT_ROOT / "results" / "empirical_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = PROJECT_ROOT / "scratch" / "colombia_era5_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_dates = pd.date_range("1995-01-01", "2024-12-31", freq="D")

    annual_rows = []
    for _, srow in co_sites.iterrows():
        sid = srow["site_id"]
        lat = float(srow["req_lat"])
        lon = float(srow["req_lon"])
        print(f"Fetching/loading ERA5 hourly T+RH+precip for {sid} ({srow['elevation_m']:.0f} m) ...", flush=True)
        raw = fetch_colombia_era5_hourly(srow, cache_dir)
        t24, off_d = to_local_solar_24(raw["temp"], lon)
        rh24, _ = to_local_solar_24(raw["rh"], lon)
        pr24, _ = to_local_solar_24(raw["precip"], lon)
        n_d = t24.shape[0]
        dates = all_dates[off_d : off_d + n_d]
        yrs = dates.year.to_numpy()
        mos = dates.month.to_numpy()
        doy = dates.dayofyear.to_numpy(dtype=np.float64)

        d_min = t24.min(axis=1)
        d_max = t24.max(axis=1)
        d_mean = t24.mean(axis=1)
        d_mid = 0.5 * (d_min + d_max)
        d_dtr = d_max - d_min
        d_rh_mean = rh24.mean(axis=1)
        d_rain = pr24.sum(axis=1)

        # Monthly mean T and RH
        ym = (yrs - 1995) * 12 + (mos - 1)
        t_mon = np.empty_like(d_mean)
        rh_mon = np.empty_like(d_rh_mean)
        for code in np.unique(ym):
            m = ym == code
            t_mon[m] = d_mean[m].mean()
            rh_mon[m] = d_rh_mean[m].mean()

        # Moisture wetness proxies: RH >= 85% (dew/high humidity), RH ramp 75-95%, and wet-night (20h-07h) RH>=85%
        w85_h = (rh24 >= 85.0).astype(np.float64)
        wramp_h = np.clip((rh24 - 75.0) / 20.0, 0.0, 1.0)
        # Bebber et al. (2016): H. vastatrix germination requires darkness + leaf wetness (night hours 18:00-06:00 local!)
        night_mask = np.zeros(24, dtype=np.float64)
        night_mask[[18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]] = 1.0
        w_night85 = w85_h * night_mask[None, :]
        d_w85_bar = w85_h.mean(axis=1)
        d_wr_bar = wramp_h.mean(axis=1)
        d_w85_naive = (d_rh_mean >= 85.0).astype(np.float64)
        d_wr_naive = np.clip((d_rh_mean - 75.0) / 20.0, 0.0, 1.0)
        m_w85_naive = (rh_mon >= 85.0).astype(np.float64)
        m_wr_naive = np.clip((rh_mon - 75.0) / 20.0, 0.0, 1.0)

        # Parton-Logan 24h profile
        t_pl = dj.parton_logan_hourly_profile(d_min, d_max, lat, doy, *pl_temp)
        w1, w2, w3 = dj.gc3_mean_anchored_weights(d_min, d_max, d_mean)

        for cname, tmin_c, topt_c, tmax_c in HV_CURVES:
            r_h = beta_tpc_vec(t24, tmin_c, topt_c, tmax_c)  # (D, 24)
            r_hr_day = r_h.mean(axis=1)
            r_mon_day = beta_tpc_vec(t_mon, tmin_c, topt_c, tmax_c)
            r_d24_day = beta_tpc_vec(d_mean, tmin_c, topt_c, tmax_c)
            r_dmid_day = beta_tpc_vec(d_mid, tmin_c, topt_c, tmax_c)
            rn = [beta_tpc_vec(d_mid + 0.5 * d_dtr * nd, tmin_c, topt_c, tmax_c) for nd in nodes3]
            r_gc3_day = (rn[0] + rn[1] + rn[2]) / 3.0
            r_gc3m_day = w1 * rn[0] + w2 * rn[1] + w3 * rn[2]
            r_pl_day = beta_tpc_vec(t_pl, tmin_c, topt_c, tmax_c).mean(axis=1)

            # Hygro-thermal models
            hyg_coupled_85 = (r_h * w85_h).mean(axis=1)
            hyg_decoupled_85 = r_hr_day * d_w85_bar
            hyg_daily_naive_85 = r_d24_day * d_w85_naive
            hyg_month_naive_85 = r_mon_day * m_w85_naive

            hyg_coupled_ramp = (r_h * wramp_h).mean(axis=1)
            hyg_decoupled_ramp = r_hr_day * d_wr_bar
            hyg_daily_naive_ramp = r_d24_day * d_wr_naive
            hyg_month_naive_ramp = r_mon_day * m_wr_naive

            hyg_night_coupled_85 = (r_h * w_night85).mean(axis=1) * 2.0  # mean over 12 night hours

            for yr in range(1995, 2025):
                ym_mask = yrs == yr
                if ym_mask.sum() < 350:
                    continue
                annual_rows.append({
                    "site_id": sid, "elevation_m": float(srow["elevation_m"]), "curve": cname, "year": yr,
                    "is_epidemic_2008_2011": int(yr in EPIDEMIC_YEARS),
                    "mean_T": float(d_mean[ym_mask].mean()),
                    "mean_Tmin": float(d_min[ym_mask].mean()),
                    "mean_Tmax": float(d_max[ym_mask].mean()),
                    "mean_DTR": float(d_dtr[ym_mask].mean()),
                    "mean_RH": float(d_rh_mean[ym_mask].mean()),
                    "annual_rain_mm": float(d_rain[ym_mask].sum()),
                    "therm_hourly": float(r_hr_day[ym_mask].mean()),
                    "therm_month": float(r_mon_day[ym_mask].mean()),
                    "therm_d24": float(r_d24_day[ym_mask].mean()),
                    "therm_dmid": float(r_dmid_day[ym_mask].mean()),
                    "therm_gc3": float(r_gc3_day[ym_mask].mean()),
                    "therm_gc3m": float(r_gc3m_day[ym_mask].mean()),
                    "therm_pl_temp": float(r_pl_day[ym_mask].mean()),
                    "hyg_coupled_85": float(hyg_coupled_85[ym_mask].mean()),
                    "hyg_decoupled_85": float(hyg_decoupled_85[ym_mask].mean()),
                    "hyg_daily_naive_85": float(hyg_daily_naive_85[ym_mask].mean()),
                    "hyg_month_naive_85": float(hyg_month_naive_85[ym_mask].mean()),
                    "hyg_coupled_ramp": float(hyg_coupled_ramp[ym_mask].mean()),
                    "hyg_decoupled_ramp": float(hyg_decoupled_ramp[ym_mask].mean()),
                    "hyg_daily_naive_ramp": float(hyg_daily_naive_ramp[ym_mask].mean()),
                    "hyg_month_naive_ramp": float(hyg_month_naive_ramp[ym_mask].mean()),
                    "hyg_night_coupled_85": float(hyg_night_coupled_85[ym_mask].mean()),
                })

    df_ann = pd.DataFrame(annual_rows)
    df_ann.to_csv(out_dir / "colombia_clr_annual_1995_2024.csv", index=False, lineterminator="\n")

    # Compute cluster-mean (across 3 Eje Cafetero coffee sites) & per-site epidemic detection stats!
    metrics = [
        "mean_T", "mean_Tmin", "mean_Tmax", "mean_DTR", "mean_RH", "annual_rain_mm",
        "therm_hourly", "therm_gc3m", "therm_pl_temp", "therm_gc3", "therm_d24", "therm_dmid", "therm_month",
        "hyg_coupled_85", "hyg_decoupled_85", "hyg_daily_naive_85", "hyg_month_naive_85",
        "hyg_coupled_ramp", "hyg_decoupled_ramp", "hyg_daily_naive_ramp", "hyg_month_naive_ramp",
        "hyg_night_coupled_85",
    ]
    diag_rows = []
    for cname in [c[0] for c in HV_CURVES]:
        sub_c = df_ann[df_ann["curve"] == cname]
        # Cluster average by year (n=30 years: 4 epidemic 2008-2011 vs 26 non-epidemic)
        cl_yr = sub_c.groupby("year", as_index=False)[metrics + ["is_epidemic_2008_2011"]].mean()
        ep = cl_yr["is_epidemic_2008_2011"] == 1
        ne = ~ep
        for m in metrics:
            v_ep = cl_yr.loc[ep, m].to_numpy()
            v_ne = cl_yr.loc[ne, m].to_numpy()
            diff = float(v_ep.mean() - v_ne.mean())
            sd_ne = float(v_ne.std(ddof=1))
            z_anom = diff / sd_ne if sd_ne > 1e-12 else 0.0
            auroc, pval = auc_mw(v_ep, v_ne)
            # Also track correlation with exact hourly thermal / coupled time series across 30 years
            r_vs_hr = float(np.corrcoef(cl_yr[m], cl_yr["therm_hourly"])[0, 1]) if m.startswith("therm_") else (
                float(np.corrcoef(cl_yr[m], cl_yr["hyg_coupled_85"])[0, 1]) if "85" in m else (
                    float(np.corrcoef(cl_yr[m], cl_yr["hyg_coupled_ramp"])[0, 1]) if "ramp" in m else np.nan
                )
            )
            diag_rows.append({
                "scope": "Colombia_3Site_Mean", "curve": cname, "metric": m,
                "mean_2008_2011": round(float(v_ep.mean()), 5),
                "mean_other_26yr": round(float(v_ne.mean()), 5),
                "diff_ep_minus_other": round(diff, 5),
                "z_anomaly_sd": round(z_anom, 3),
                "auroc_2008_2011": round(auroc, 4),
                "mw_p_two_sided": round(pval, 5),
                "r_30yr_vs_hourly_ref": round(r_vs_hr, 4) if np.isfinite(r_vs_hr) else None,
            })

        # Also per-site for primary curve
        if cname == "HV_primary_10_22_32p5":
            for sid, grp in sub_c.groupby("site_id"):
                ep_s = grp["is_epidemic_2008_2011"] == 1
                ne_s = ~ep_s
                for m in ("mean_T", "mean_DTR", "mean_RH", "therm_hourly", "therm_gc3m", "therm_d24", "therm_month",
                          "hyg_coupled_85", "hyg_decoupled_85", "hyg_daily_naive_85", "hyg_coupled_ramp", "hyg_daily_naive_ramp"):
                    v_ep = grp.loc[ep_s, m].to_numpy()
                    v_ne = grp.loc[ne_s, m].to_numpy()
                    diff = float(v_ep.mean() - v_ne.mean())
                    sd_ne = float(v_ne.std(ddof=1))
                    auroc, pval = auc_mw(v_ep, v_ne)
                    diag_rows.append({
                        "scope": sid, "curve": cname, "metric": m,
                        "mean_2008_2011": round(float(v_ep.mean()), 5),
                        "mean_other_26yr": round(float(v_ne.mean()), 5),
                        "diff_ep_minus_other": round(diff, 5),
                        "z_anomaly_sd": round(diff / sd_ne if sd_ne > 1e-12 else 0.0, 3),
                        "auroc_2008_2011": round(auroc, 4),
                        "mw_p_two_sided": round(pval, 5),
                        "r_30yr_vs_hourly_ref": None,
                    })

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(out_dir / "colombia_clr_epidemic_diagnostics.csv", index=False, lineterminator="\n")

    print("\n=== COLOMBIA 2008-2011 COFFEE LEAF RUST HINDCAST (PRIMARY CURVE 10/22/32.5 C, 3-SITE MEAN) ===")
    p_view = df_diag[(df_diag["scope"] == "Colombia_3Site_Mean") & (df_diag["curve"] == "HV_primary_10_22_32p5")]
    print(p_view[["metric", "mean_2008_2011", "mean_other_26yr", "z_anomaly_sd", "auroc_2008_2011", "mw_p_two_sided", "r_30yr_vs_hourly_ref"]].to_string(index=False))

    print("\n=== PER-SITE BREAKDOWN (Manizales 2116m vs Armenia 1482m vs Pitalito 1271m) ===")
    s_view = df_diag[(df_diag["scope"] != "Colombia_3Site_Mean") & (df_diag["metric"].isin(["mean_T", "mean_DTR", "therm_hourly", "therm_gc3m", "therm_d24", "therm_month", "hyg_coupled_85", "hyg_daily_naive_85"]))]
    print(s_view[["scope", "metric", "mean_2008_2011", "mean_other_26yr", "z_anomaly_sd", "auroc_2008_2011"]].to_string(index=False))

    print("\n=== PARAMETER SENSITIVITY ACROSS 4 PUBLISHED H. VASTATRIX CURVES (3-SITE MEAN) ===")
    c_view = df_diag[(df_diag["scope"] == "Colombia_3Site_Mean") & (df_diag["metric"].isin(["therm_hourly", "therm_gc3m", "therm_d24", "therm_month", "hyg_coupled_85", "hyg_daily_naive_85", "hyg_coupled_ramp", "hyg_daily_naive_ramp"]))]
    print(c_view[["curve", "metric", "z_anomaly_sd", "auroc_2008_2011", "r_30yr_vs_hourly_ref"]].to_string(index=False))
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
