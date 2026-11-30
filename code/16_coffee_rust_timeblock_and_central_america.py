"""Stage 16 (v1.1): Autocorrelation-Safe Contiguous-Block Inference for
Colombia 2008-2011 Coffee Leaf Rust (Retrospective Reproduction Extending Bebber et al. 2016)
+ Literature-Selected Out-of-Sample Evaluation on Central America 2012-2013 "La Roya" (Avelino et al. 2015).

Scope & Reproducibility Disclosures:
  1. NOT externally pre-registered: preanalysis_protocol.json covers the K=12 / 377-species benchmark
     only and contains no coffee rust specification. Central America sites are literature-selected
     (Avelino et al. 2015, Food Security 7:303-321) without tuning; the nocturnal index
     (hyg_night_coupled_85) is explicitly labeled EXPLORATORY.
  2. Matched meteorological configuration: BOTH Colombia (3 sites) AND Central America (4 sites) are
     evaluated on RAW ERA5 grid (`elevation=nan`, `cell_selection=nearest`) to eliminate DEM vs raw-grid
     confounding! The legacy 90m DEM Colombia cache is ALSO evaluated alongside as an explicit sensitivity.
  3. Contiguous-block inference treating 2008-2011 (Colombia, L=4 yr) and 2012-2013 (Central America,
     L=2 yr) as SINGLE CONTIGUOUS BLOCKS:
       - Exact non-wrapping contiguous-window permutation (N=27 for L=4; N=29 for L=2; min p = 1/27 = 0.0370)
       - Exact circular block-shift permutation (N=30)
       - Parametric AR(1) stationary surrogate simulation matching sample lag-1 phi1 (B=10,000; auxiliary)
  4. Paired estimator comparison on identical 30-year series (standardized elevation difference
     delta_z = mean_ep(z_ref - z_alt) - mean_other(z_ref - z_alt), exact non-wrapping / circular shift
     & AR(1) surrogate p-values). Explicitly discloses multiple-testing counts and negative/null findings.
  5. Strict finite NaN masking everywhere (ZERO silent NaN->0 coercion).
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
HEADERS = {"User-Agent": "USDA-ARS-Research/2.1 (mailto:ezekiel.ahn@usda.gov)"}

# Locked Hemileia vastatrix cardinal temperature grid from Stage 13 (de Jong 1987; Bebber 2016)
HV_CURVES = [
    ("HV_primary_10_22_32p5", 10.0, 22.0, 32.5),
    ("HV_narrow_12_22_30", 12.0, 22.0, 30.0),
    ("HV_warm_15_23_34", 15.0, 23.0, 34.0),
    ("HV_cool_10_21_30", 10.0, 21.0, 30.0),
]

# Literature-selected 4 Central America Arabica coffee regions (Avelino et al. 2015, Food Security 7:303-321)
CENTRAL_AMERICA_SITES = [
    {"site_id": "CA01_Antigua_GT", "country": "Guatemala", "req_lat": 14.56, "req_lon": -90.73, "lit_elev_m": 1530.0},
    {"site_id": "CA02_SantaBarbara_HN", "country": "Honduras", "req_lat": 14.92, "req_lon": -88.24, "lit_elev_m": 1250.0},
    {"site_id": "CA03_Jinotega_NI", "country": "Nicaragua", "req_lat": 13.09, "req_lon": -86.00, "lit_elev_m": 1100.0},
    {"site_id": "CA04_Turrialba_CR", "country": "Costa Rica", "req_lat": 9.90, "req_lon": -83.68, "lit_elev_m": 1000.0},
]

COLOMBIA_EP_YEARS = (2008, 2009, 2010, 2011)
CA_EP_YEARS = (2012, 2013)


def beta_tpc_vec(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    fin = np.isfinite(t)
    t_safe = np.where(fin, t, 0.0)
    b = (topt - tmin) / (tmax - topt)
    inside = fin & (t_safe > tmin) & (t_safe < tmax)
    u = np.where(inside, t_safe - tmin, 1.0)
    v = np.where(inside, tmax - t_safe, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (tmax - topt)) + b * np.log(u / (topt - tmin))), 0.0)
    return np.where(fin, np.clip(r, 0.0, 1.0), np.nan)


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


def fetch_era5_rawgrid_hourly(site: dict, cache_dir: Path) -> dict:
    """Fetch 1995-2024 hourly ERA5 using explicit raw grid (elevation=nan, cell_selection=nearest)."""
    cfile = cache_dir / f"{site['site_id']}_1995_2024_rawgrid_trhp.npz"
    if cfile.exists():
        return dict(np.load(cfile, allow_pickle=False))
    params = {
        "latitude": float(site["req_lat"]),
        "longitude": float(site["req_lon"]),
        "start_date": "1995-01-01",
        "end_date": "2024-12-31",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation",
        "models": "era5",
        "elevation": "nan",
        "cell_selection": "nearest",
        "timezone": "UTC",
    }
    payload = None
    for attempt in range(6):
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, headers=HEADERS, timeout=90)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(15 * (attempt + 1))
            continue
        r.raise_for_status()
        payload = r.json()
        break
    assert payload is not None and "hourly" in payload, f"Failed ERA5 fetch for {site['site_id']}"
    d = payload["hourly"]
    out = {
        "temp": np.asarray(d["temperature_2m"], dtype=np.float32),
        "rh": np.asarray(d["relative_humidity_2m"], dtype=np.float32),
        "precip": np.asarray(d["precipitation"], dtype=np.float32),
        "grid_lat": np.asarray(float(payload.get("latitude", site["req_lat"])), dtype=np.float64),
        "grid_lon": np.asarray(float(payload.get("longitude", site["req_lon"])), dtype=np.float64),
        "grid_elev_m": np.asarray(float(payload.get("elevation", np.nan)), dtype=np.float64),
    }
    np.savez_compressed(cfile, **out)
    time.sleep(2.0)
    return out


def compute_site_annual_table(sites: list[dict], cache_dir: Path, raw_loader, ep_years: tuple[int, ...], pl_temp: tuple[float, float, float]) -> pd.DataFrame:
    nodes3 = dj.gauss_chebyshev_nodes(3)
    all_dates = pd.date_range("1995-01-01", "2024-12-31", freq="D")
    ep_set = set(ep_years)
    rows = []

    for site in sites:
        sid = site["site_id"]
        lat = float(site["req_lat"])
        lon = float(site["req_lon"])
        raw = raw_loader(site, cache_dir)
        t24, off_d = to_local_solar_24(raw["temp"].astype(np.float64), lon)
        rh24, _ = to_local_solar_24(raw["rh"].astype(np.float64), lon)
        pr24, _ = to_local_solar_24(raw["precip"].astype(np.float64), lon)
        n_d = t24.shape[0]
        dates = all_dates[off_d : off_d + n_d]
        yrs = dates.year.to_numpy()
        mos = dates.month.to_numpy()
        doy = dates.dayofyear.to_numpy(dtype=np.float64)

        fin_t = np.all(np.isfinite(t24), axis=1)
        fin_tq = fin_t & np.all(np.isfinite(rh24), axis=1)
        fin_p = np.all(np.isfinite(pr24), axis=1)
        t_safe = np.where(fin_t[:, None], t24, 0.0)
        rh_safe = np.where(fin_tq[:, None], rh24, 0.0)

        d_min = np.where(fin_t, t_safe.min(axis=1), np.nan)
        d_max = np.where(fin_t, t_safe.max(axis=1), np.nan)
        d_mean = np.where(fin_t, t_safe.mean(axis=1), np.nan)
        d_mid = 0.5 * (d_min + d_max)
        d_dtr = d_max - d_min
        d_rh_mean = np.where(fin_tq, rh_safe.mean(axis=1), np.nan)
        d_rain = np.where(fin_p, np.where(fin_p[:, None], pr24, 0.0).sum(axis=1), np.nan)

        ym = (yrs - 1995) * 12 + (mos - 1)
        t_mon = np.full_like(d_mean, np.nan)
        rh_mon = np.full_like(d_rh_mean, np.nan)
        for code in np.unique(ym):
            m = ym == code
            mt = m & fin_t
            mq = m & fin_tq
            if mt.sum() >= 20:
                t_mon[mt] = d_mean[mt].mean()
            if mq.sum() >= 20:
                rh_mon[mq] = d_rh_mean[mq].mean()

        w85_h = np.where(fin_tq[:, None], (rh24 >= 85.0).astype(np.float64), np.nan)
        wramp_h = np.where(fin_tq[:, None], np.clip((rh24 - 75.0) / 20.0, 0.0, 1.0), np.nan)
        night_mask = np.zeros(24, dtype=np.float64)
        night_mask[[18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]] = 1.0
        w_night85 = w85_h * night_mask[None, :]
        d_w85_bar = np.where(fin_tq, np.nanmean(w85_h, axis=1), np.nan)
        d_wr_bar = np.where(fin_tq, np.nanmean(wramp_h, axis=1), np.nan)
        d_w85_naive = np.where(fin_tq, (d_rh_mean >= 85.0).astype(np.float64), np.nan)
        d_wr_naive = np.where(fin_tq, np.clip((d_rh_mean - 75.0) / 20.0, 0.0, 1.0), np.nan)

        t_pl = dj.parton_logan_hourly_profile(np.where(fin_t, d_min, 0.0), np.where(fin_t, d_max, 0.0), lat, doy, *pl_temp)
        t_pl = np.where(fin_t[:, None], t_pl, np.nan)
        w1, w2, w3 = dj.gc3_mean_anchored_weights(np.where(fin_t, d_min, 0.0), np.where(fin_t, d_max, 0.0), np.where(fin_t, d_mean, 0.0))

        for cname, tmin_c, topt_c, tmax_c in HV_CURVES:
            r_h = beta_tpc_vec(t24, tmin_c, topt_c, tmax_c)
            r_hr_day = np.where(fin_t, np.nanmean(r_h, axis=1), np.nan)
            r_mon_day = beta_tpc_vec(t_mon, tmin_c, topt_c, tmax_c)
            r_d24_day = beta_tpc_vec(d_mean, tmin_c, topt_c, tmax_c)
            r_dmid_day = beta_tpc_vec(d_mid, tmin_c, topt_c, tmax_c)
            rn = [beta_tpc_vec(d_mid + 0.5 * d_dtr * nd, tmin_c, topt_c, tmax_c) for nd in nodes3]
            r_gc3_day = (rn[0] + rn[1] + rn[2]) / 3.0
            r_gc3m_day = np.where(fin_t, w1 * rn[0] + w2 * rn[1] + w3 * rn[2], np.nan)
            r_pl_day = np.where(fin_t, np.nanmean(beta_tpc_vec(t_pl, tmin_c, topt_c, tmax_c), axis=1), np.nan)

            hyg_coupled_85 = np.where(fin_tq, np.nanmean(r_h * w85_h, axis=1), np.nan)
            hyg_decoupled_85 = np.where(fin_tq, r_hr_day * d_w85_bar, np.nan)
            hyg_daily_naive_85 = np.where(fin_tq, r_d24_day * d_w85_naive, np.nan)
            hyg_coupled_ramp = np.where(fin_tq, np.nanmean(r_h * wramp_h, axis=1), np.nan)
            hyg_decoupled_ramp = np.where(fin_tq, r_hr_day * d_wr_bar, np.nan)
            hyg_daily_naive_ramp = np.where(fin_tq, r_d24_day * d_wr_naive, np.nan)
            hyg_night_coupled_85 = np.where(fin_tq, np.nanmean(r_h * w_night85, axis=1) * 2.0, np.nan)

            for yr in range(1995, 2025):
                ym_t = (yrs == yr) & fin_t
                ym_q = (yrs == yr) & fin_tq
                if ym_t.sum() < 330 or ym_q.sum() < 330:
                    continue
                rows.append({
                    "site_id": sid, "country": site.get("country", "Colombia"), "curve": cname, "year": yr,
                    "n_valid_days_t": int(ym_t.sum()), "n_valid_days_tq": int(ym_q.sum()),
                    "is_epidemic": int(yr in ep_set),
                    "mean_T": float(np.nanmean(d_mean[ym_t])),
                    "mean_DTR": float(np.nanmean(d_dtr[ym_t])),
                    "mean_RH": float(np.nanmean(d_rh_mean[ym_q])),
                    "annual_rain_mm": float(np.nansum(d_rain[(yrs == yr) & fin_p])),
                    "therm_hourly": float(np.nanmean(r_hr_day[ym_t])),
                    "therm_month": float(np.nanmean(r_mon_day[ym_t])),
                    "therm_d24": float(np.nanmean(r_d24_day[ym_t])),
                    "therm_dmid": float(np.nanmean(r_dmid_day[ym_t])),
                    "therm_gc3": float(np.nanmean(r_gc3_day[ym_t])),
                    "therm_gc3m": float(np.nanmean(r_gc3m_day[ym_t])),
                    "therm_pl_temp": float(np.nanmean(r_pl_day[ym_t])),
                    "hyg_coupled_85": float(np.nanmean(hyg_coupled_85[ym_q])),
                    "hyg_decoupled_85": float(np.nanmean(hyg_decoupled_85[ym_q])),
                    "hyg_daily_naive_85": float(np.nanmean(hyg_daily_naive_85[ym_q])),
                    "hyg_coupled_ramp": float(np.nanmean(hyg_coupled_ramp[ym_q])),
                    "hyg_decoupled_ramp": float(np.nanmean(hyg_decoupled_ramp[ym_q])),
                    "hyg_daily_naive_ramp": float(np.nanmean(hyg_daily_naive_ramp[ym_q])),
                    "hyg_night_coupled_85": float(np.nanmean(hyg_night_coupled_85[ym_q])),
                })
    return pd.DataFrame(rows)


def contiguous_block_tests(years: np.ndarray, x: np.ndarray, ep_years: tuple[int, ...], rng: np.random.Generator, n_ar1: int = 10000) -> dict:
    """Autocorrelation-safe contiguous-block tests treating ep_years as ONE contiguous block of length L."""
    n = len(x)
    L = len(ep_years)
    ep_mask = np.isin(years, ep_years)
    assert ep_mask.sum() == L, f"Expected {L} epidemic years, got {ep_mask.sum()}"

    obs_diff = float(x[ep_mask].mean() - x[~ep_mask].mean())
    sd_rest = float(x[~ep_mask].std(ddof=1))
    obs_z = obs_diff / sd_rest if sd_rest > 1e-12 else float("nan")
    sd_all = float(x.std(ddof=1))
    xz = (x - x.mean()) / sd_all if sd_all > 1e-12 else np.zeros_like(x)
    obs_z_all = float(xz[ep_mask].mean())

    nw_diffs = []
    for s in range(n - L + 1):
        m = np.zeros(n, dtype=bool)
        m[s : s + L] = True
        nw_diffs.append(float(x[m].mean() - x[~m].mean()))
    nw_diffs = np.asarray(nw_diffs)
    rank_nw = int(np.sum(nw_diffs >= obs_diff - 1e-12))
    p_nw_one = rank_nw / float(len(nw_diffs))
    p_nw_two = int(np.sum(np.abs(nw_diffs) >= abs(obs_diff) - 1e-12)) / float(len(nw_diffs))

    circ_diffs = []
    for sh in range(n):
        m = np.roll(ep_mask, sh)
        circ_diffs.append(float(x[m].mean() - x[~m].mean()))
    circ_diffs = np.asarray(circ_diffs)
    rank_circ = int(np.sum(circ_diffs >= obs_diff - 1e-12))
    p_circ_one = rank_circ / float(n)
    p_circ_two = int(np.sum(np.abs(circ_diffs) >= abs(obs_diff) - 1e-12)) / float(n)

    xc = x - x.mean()
    phi1 = float(np.dot(xc[:-1], xc[1:]) / max(np.dot(xc[:-1], xc[:-1]), 1e-12))
    phi_clamped = float(np.clip(phi1, -0.95, 0.95))
    sig_eps = np.sqrt(max(1.0 - phi_clamped ** 2, 1e-6))
    sim = np.empty((n_ar1, n), dtype=np.float64)
    sim[:, 0] = rng.standard_normal(n_ar1)
    eps = rng.standard_normal((n_ar1, n - 1)) * sig_eps
    for t in range(1, n):
        sim[:, t] = phi_clamped * sim[:, t - 1] + eps[:, t - 1]
    sim_diff = sim[:, ep_mask].mean(axis=1) - sim[:, ~ep_mask].mean(axis=1)
    sim_sd = sim[:, ~ep_mask].std(axis=1, ddof=1)
    sim_z = sim_diff / np.maximum(sim_sd, 1e-12)
    p_ar1_one = float((np.sum(sim_z >= obs_z) + 1) / (n_ar1 + 1))
    p_ar1_two = float((np.sum(np.abs(sim_z) >= abs(obs_z)) + 1) / (n_ar1 + 1))

    slp, _, _, p_tr, _ = stats.linregress(years.astype(float), x)
    ts_res = stats.theilslopes(x, years.astype(float))
    mw = stats.mannwhitneyu(x[ep_mask], x[~ep_mask], alternative="two-sided")
    auroc_naive = float(mw.statistic) / float(L * (n - L))

    return {
        "n_years": int(n), "block_len": int(L),
        "mean_ep": round(float(x[ep_mask].mean()), 5),
        "mean_other": round(float(x[~ep_mask].mean()), 5),
        "diff_ep_minus_other": round(obs_diff, 5),
        "z_ep_vs_other_sd": round(obs_z, 3) if np.isfinite(obs_z) else None,
        "z_ep_all30": round(obs_z_all, 3),
        "lag1_autocorr_phi1": round(phi1, 3),
        "nonwrap_rank": rank_nw, "nonwrap_n_windows": int(len(nw_diffs)),
        "p_block_nonwrap_one_sided": round(p_nw_one, 4),
        "p_block_nonwrap_two_sided": round(p_nw_two, 4),
        "circ_rank": rank_circ,
        "p_block_circ_one_sided": round(p_circ_one, 4),
        "p_block_circ_two_sided": round(p_circ_two, 4),
        "p_ar1_surrogate_one_sided": round(p_ar1_one, 4),
        "p_ar1_surrogate_two_sided": round(p_ar1_two, 4),
        "naive_auroc_uncorrected": round(auroc_naive, 4),
        "ols_slope_per_decade": round(float(slp * 10.0), 5),
        "ols_trend_p": round(float(p_tr), 5),
        "theilsen_slope_per_decade": round(float(ts_res.slope * 10.0), 5),
    }


def paired_block_comparison(years: np.ndarray, x_ref: np.ndarray, x_alt: np.ndarray, ep_years: tuple[int, ...], rng: np.random.Generator, n_ar1: int = 10000) -> dict:
    """Paired comparison on identical 30-year series: standardized elevation difference d = z_ref - z_alt,
    tested via exact non-wrapping/circular contiguous block shifts and auxiliary AR(1) surrogates."""
    n = len(years)
    ep_mask = np.isin(years, ep_years)
    zr = (x_ref - x_ref.mean()) / max(x_ref.std(ddof=1), 1e-12)
    za = (x_alt - x_alt.mean()) / max(x_alt.std(ddof=1), 1e-12)
    d = zr - za
    obs = float(d[ep_mask].mean() - d[~ep_mask].mean())

    circ = np.array([float(d[np.roll(ep_mask, sh)].mean() - d[~np.roll(ep_mask, sh)].mean()) for sh in range(n)])
    p_circ_one = float(np.sum(circ >= obs - 1e-12) / n)
    p_circ_two = float(np.sum(np.abs(circ) >= abs(obs) - 1e-12) / n)

    L = len(ep_years)
    nw = []
    for s in range(n - L + 1):
        m = np.zeros(n, dtype=bool)
        m[s : s + L] = True
        nw.append(float(d[m].mean() - d[~m].mean()))
    nw = np.asarray(nw)
    p_nw_one = float(np.sum(nw >= obs - 1e-12) / len(nw))

    dc = d - d.mean()
    phi_d = float(np.clip(np.dot(dc[:-1], dc[1:]) / max(np.dot(dc[:-1], dc[:-1]), 1e-12), -0.95, 0.95))
    sig_e = np.sqrt(max(1.0 - phi_d ** 2, 1e-6))
    sim = np.empty((n_ar1, n), dtype=np.float64)
    sim[:, 0] = rng.standard_normal(n_ar1)
    eps = rng.standard_normal((n_ar1, n - 1)) * sig_e
    for t in range(1, n):
        sim[:, t] = phi_d * sim[:, t - 1] + eps[:, t - 1]
    obs_std = obs / max(d.std(ddof=1), 1e-12)
    sim_stat = (sim[:, ep_mask].mean(axis=1) - sim[:, ~ep_mask].mean(axis=1)) / np.maximum(sim.std(axis=1, ddof=1), 1e-12)
    p_ar1_one = float((np.sum(sim_stat >= obs_std) + 1) / (n_ar1 + 1))
    p_ar1_two = float((np.sum(np.abs(sim_stat) >= abs(obs_std)) + 1) / (n_ar1 + 1))

    return {
        "paired_delta_z_elevation": round(obs, 3),
        "r_30yr_ref_vs_alt": round(float(np.corrcoef(x_ref, x_alt)[0, 1]), 4),
        "paired_diff_phi1": round(phi_d, 3),
        "p_paired_nonwrap_one_sided": round(p_nw_one, 4),
        "p_paired_circ_one_sided": round(p_circ_one, 4),
        "p_paired_circ_two_sided": round(p_circ_two, 4),
        "p_paired_ar1_one_sided": round(p_ar1_one, 4),
        "p_paired_ar1_two_sided": round(p_ar1_two, 4),
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261128)
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_tp = proto["pilot_calibrated_parton_logan_params"]["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))

    out_dir = PROJECT_ROOT / "results" / "empirical_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_cache = PROJECT_ROOT / "scratch" / "central_america_era5_cache"
    co_raw_cache = PROJECT_ROOT / "scratch" / "colombia_era5_rawgrid_cache"
    co_dem_cache = PROJECT_ROOT / "scratch" / "colombia_era5_cache"
    ca_cache.mkdir(parents=True, exist_ok=True)
    co_raw_cache.mkdir(parents=True, exist_ok=True)

    df_sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    co_sites = [
        {"site_id": r["site_id"], "country": "Colombia", "req_lat": float(r["req_lat"]), "req_lon": float(r["req_lon"]), "dem_elev_m": float(r["elevation_m"])}
        for _, r in df_sites[df_sites["cluster_id"] == "H04_Colombia_Andes_Coffee"].iterrows()
    ]
    def _load_co_dem(site, cdir):
        return dict(np.load(cdir / f"{site['site_id']}_1995_2024_trhp.npz", allow_pickle=False))

    # 1. Fetch/evaluate Colombia 3 sites on RAW ERA5 grid (matched to Central America!)
    print("=== 1. Fetching/evaluating Colombia 3 sites (1995-2024, RAW ERA5 grid: elevation=nan, nearest) ===", flush=True)
    for s in co_sites:
        raw = fetch_era5_rawgrid_hourly(s, co_raw_cache)
        print(f"  {s['site_id']:22s} (DEM={s['dem_elev_m']:.0f}m vs raw={float(raw['grid_elev_m']):.0f}m) | grid ({float(raw['grid_lat']):.2f}, {float(raw['grid_lon']):.2f}) | finite T={np.isfinite(raw['temp']).mean():.4f} RH={np.isfinite(raw['rh']).mean():.4f}", flush=True)
    df_co_raw = compute_site_annual_table(co_sites, co_raw_cache, fetch_era5_rawgrid_hourly, COLOMBIA_EP_YEARS, pl_temp)
    df_co_raw.to_csv(out_dir / "colombia_clr_annual_1995_2024_rawgrid.csv", index=False, lineterminator="\n")

    # 2. Legacy DEM90m Colombia sensitivity (strict finite masked)
    print("=== 2. Re-evaluating Colombia 3 sites (legacy 90m DEM sensitivity, strict finite masked) ===", flush=True)
    df_co_dem = compute_site_annual_table(co_sites, co_dem_cache, _load_co_dem, COLOMBIA_EP_YEARS, pl_temp)
    df_co_dem.to_csv(out_dir / "colombia_clr_annual_1995_2024_v2_masked.csv", index=False, lineterminator="\n")

    # 3. Literature-selected Central America 4 sites (RAW ERA5 grid)
    print("=== 3. Evaluating Central America 4 sites (1995-2024, RAW ERA5 grid, literature-selected) ===", flush=True)
    for s in CENTRAL_AMERICA_SITES:
        raw = fetch_era5_rawgrid_hourly(s, ca_cache)
        print(f"  {s['site_id']:22s} ({s['country']:10s}) | grid ({float(raw['grid_lat']):.2f}, {float(raw['grid_lon']):.2f}) elev={float(raw['grid_elev_m']):.0f} m | finite T={np.isfinite(raw['temp']).mean():.4f} RH={np.isfinite(raw['rh']).mean():.4f}", flush=True)
    df_ca = compute_site_annual_table(CENTRAL_AMERICA_SITES, ca_cache, fetch_era5_rawgrid_hourly, CA_EP_YEARS, pl_temp)
    df_ca.to_csv(out_dir / "central_america_clr_annual_1995_2024.csv", index=False, lineterminator="\n")

    metrics = [
        "mean_T", "mean_DTR", "mean_RH", "annual_rain_mm",
        "therm_hourly", "therm_gc3m", "therm_pl_temp", "therm_gc3", "therm_d24", "therm_dmid", "therm_month",
        "hyg_coupled_85", "hyg_decoupled_85", "hyg_daily_naive_85",
        "hyg_coupled_ramp", "hyg_decoupled_ramp", "hyg_daily_naive_ramp",
        "hyg_night_coupled_85",
    ]

    block_rows = []
    paired_rows = []
    for region_name, df_reg, ep_yrs in [
        ("Colombia_2008_2011_RawGrid_Retrospective", df_co_raw, COLOMBIA_EP_YEARS),
        ("Colombia_2008_2011_DEM90m_Sensitivity", df_co_dem, COLOMBIA_EP_YEARS),
        ("CentralAmerica_2012_2013_RawGrid_LitSelected", df_ca, CA_EP_YEARS),
    ]:
        for cname in [c[0] for c in HV_CURVES]:
            sub = df_reg[df_reg["curve"] == cname]
            reg_yr = sub.groupby("year", as_index=False)[metrics].mean().sort_values("year")
            yrs_arr = reg_yr["year"].to_numpy()
            for m in metrics:
                res = contiguous_block_tests(yrs_arr, reg_yr[m].to_numpy(), ep_yrs, rng)
                block_rows.append({"region": region_name, "scope": "Regional_Mean", "curve": cname, "metric": m, **res})
            for ref_m, alts in [
                ("hyg_coupled_85", ("hyg_decoupled_85", "hyg_daily_naive_85", "therm_month", "therm_d24", "therm_hourly")),
                ("hyg_coupled_ramp", ("hyg_decoupled_ramp", "hyg_daily_naive_ramp", "therm_month", "therm_d24")),
                ("hyg_night_coupled_85", ("hyg_daily_naive_85", "therm_month", "therm_hourly")),
            ]:
                for alt_m in alts:
                    pr = paired_block_comparison(yrs_arr, reg_yr[ref_m].to_numpy(), reg_yr[alt_m].to_numpy(), ep_yrs, rng)
                    paired_rows.append({"region": region_name, "scope": "Regional_Mean", "curve": cname, "ref_metric": ref_m, "alt_metric": alt_m, **pr})

            if cname == "HV_primary_10_22_32p5":
                for sid, grp in sub.groupby("site_id"):
                    g = grp.sort_values("year")
                    for m in ("mean_T", "mean_DTR", "mean_RH", "therm_month", "therm_hourly", "hyg_daily_naive_85", "hyg_decoupled_85", "hyg_coupled_85", "hyg_coupled_ramp", "hyg_night_coupled_85"):
                        res = contiguous_block_tests(g["year"].to_numpy(), g[m].to_numpy(), ep_yrs, rng)
                        block_rows.append({"region": region_name, "scope": sid, "curve": cname, "metric": m, **res})

    df_block = pd.DataFrame(block_rows)
    df_paired = pd.DataFrame(paired_rows)
    df_block.to_csv(out_dir / "coffee_rust_contiguous_block_tests.csv", index=False, lineterminator="\n")
    df_paired.to_csv(out_dir / "coffee_rust_paired_estimator_tests.csv", index=False, lineterminator="\n")

    # Summary JSON with BOTH aggregation errors AND honest primary/paired block outcomes
    summary = {
        "registration_disclosure": "Not externally pre-registered; preanalysis_protocol.json covers K=12/377-species benchmark only. Central America sites are literature-selected (Avelino et al. 2015); hyg_night_coupled_85 is exploratory.",
        "multiple_testing_counts": {
            "total_block_tests": int(len(df_block)),
            "total_paired_tests": int(len(df_paired)),
            "min_possible_nonwrap_p_colombia_L4": round(1.0 / 27.0, 4),
            "min_possible_nonwrap_p_ca_L2": round(1.0 / 29.0, 4),
        },
        "regions": {},
    }
    for label, reg_key, df_x in [
        ("Colombia_RawGrid_3sites", "Colombia_2008_2011_RawGrid_Retrospective", df_co_raw),
        ("Colombia_DEM90m_3sites", "Colombia_2008_2011_DEM90m_Sensitivity", df_co_dem),
        ("CentralAmerica_RawGrid_4sites", "CentralAmerica_2012_2013_RawGrid_LitSelected", df_ca),
    ]:
        dx = df_x[df_x["curve"] == "HV_primary_10_22_32p5"]
        b_hc = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == "HV_primary_10_22_32p5") & (df_block["metric"] == "hyg_coupled_85")].iloc[0]
        b_hn = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == "HV_primary_10_22_32p5") & (df_block["metric"] == "hyg_night_coupled_85")].iloc[0]
        p_85 = df_paired[(df_paired["region"] == reg_key) & (df_paired["curve"] == "HV_primary_10_22_32p5") & (df_paired["ref_metric"] == "hyg_coupled_85") & (df_paired["alt_metric"] == "hyg_daily_naive_85")].iloc[0]
        p_rp = df_paired[(df_paired["region"] == reg_key) & (df_paired["curve"] == "HV_primary_10_22_32p5") & (df_paired["ref_metric"] == "hyg_coupled_ramp") & (df_paired["alt_metric"] == "hyg_daily_naive_ramp")].iloc[0]
        summary["regions"][label] = {
            "mean_T_c": round(float(dx["mean_T"].mean()), 2),
            "mean_DTR_c": round(float(dx["mean_DTR"].mean()), 2),
            "mean_RH_pct": round(float(dx["mean_RH"].mean()), 2),
            "thermal_annual_mae_vs_hourly": {
                k: round(float(np.mean(np.abs(dx[k] - dx["therm_hourly"]))), 5)
                for k in ("therm_month", "therm_d24", "therm_dmid", "therm_gc3", "therm_pl_temp", "therm_gc3m")
            },
            "hygro_85_rel_err_vs_coupled_pct": {
                "decoupled": round(100.0 * float(np.mean(np.abs(dx["hyg_decoupled_85"] - dx["hyg_coupled_85"])) / max(dx["hyg_coupled_85"].mean(), 1e-6)), 2),
                "daily_naive": round(100.0 * float(np.mean(np.abs(dx["hyg_daily_naive_85"] - dx["hyg_coupled_85"])) / max(dx["hyg_coupled_85"].mean(), 1e-6)), 2),
            },
            "primary_hyg_coupled_85_block": {
                "z_ep_vs_other_sd": float(b_hc["z_ep_vs_other_sd"]),
                "rank": f"{int(b_hc['nonwrap_rank'])}/{int(b_hc['nonwrap_n_windows'])}",
                "p_block_nonwrap_one_sided": float(b_hc["p_block_nonwrap_one_sided"]),
                "p_ar1_one_sided": float(b_hc["p_ar1_surrogate_one_sided"]),
            },
            "exploratory_hyg_night_coupled_85_block": {
                "z_ep_vs_other_sd": float(b_hn["z_ep_vs_other_sd"]),
                "rank": f"{int(b_hn['nonwrap_rank'])}/{int(b_hn['nonwrap_n_windows'])}",
                "p_block_nonwrap_one_sided": float(b_hn["p_block_nonwrap_one_sided"]),
                "p_ar1_one_sided": float(b_hn["p_ar1_surrogate_one_sided"]),
            },
            "paired_coupled_vs_daily_naive": {
                "rh85_delta_z": float(p_85["paired_delta_z_elevation"]),
                "rh85_p_nonwrap_one_sided": float(p_85["p_paired_nonwrap_one_sided"]),
                "ramp_delta_z": float(p_rp["paired_delta_z_elevation"]),
                "ramp_p_nonwrap_one_sided": float(p_rp["p_paired_nonwrap_one_sided"]),
            },
        }
    (out_dir / "coffee_rust_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    cols_show = ["metric", "z_ep_vs_other_sd", "lag1_autocorr_phi1", "nonwrap_rank", "p_block_nonwrap_one_sided", "p_block_circ_one_sided", "p_ar1_surrogate_one_sided"]
    for reg in ("Colombia_2008_2011_RawGrid_Retrospective", "Colombia_2008_2011_DEM90m_Sensitivity", "CentralAmerica_2012_2013_RawGrid_LitSelected"):
        print(f"\n=== {reg} (PRIMARY 10/22/32.5 C, REGIONAL MEAN) ===")
        v = df_block[(df_block["region"] == reg) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == "HV_primary_10_22_32p5")]
        print(v[v["metric"].isin(["mean_T", "mean_RH", "therm_month", "therm_hourly", "hyg_coupled_85", "hyg_decoupled_85", "hyg_daily_naive_85", "hyg_coupled_ramp", "hyg_daily_naive_ramp", "hyg_night_coupled_85"])][cols_show].to_string(index=False))
        print(f"--- PAIRED ({reg}) ---")
        vp = df_paired[(df_paired["region"] == reg) & (df_paired["curve"] == "HV_primary_10_22_32p5") & (df_paired["ref_metric"].isin(["hyg_coupled_85", "hyg_coupled_ramp"])) & (df_paired["alt_metric"].isin(["hyg_daily_naive_85", "hyg_daily_naive_ramp", "therm_month"]))]
        print(vp[["ref_metric", "alt_metric", "paired_delta_z_elevation", "p_paired_nonwrap_one_sided", "p_paired_circ_one_sided", "p_paired_ar1_one_sided"]].to_string(index=False))

    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
