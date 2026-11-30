"""Stage 16b (v1.3 provenance-corrected): Bebber et al. (2016) Exact Published
Hemileia vastatrix Cardinal Temperatures Evaluated Separately by Life-Cycle Process
(SG = Urediniospore Germination; AP = Appressorium Formation) on Colombia 2008-2011
and Central America 2012-2013 Coffee Leaf Rust Windows.

Source provenance (verified verbatim from Bebber, Castillo & Gurr 2016,
Phil. Trans. R. Soc. B 371(1709): 20150458, DOI: 10.1098/rstb.2015.0458, PMC5095537,
Results section, derived from de Jong et al. 1987):
  - Urediniospore germination (SG): Tmin = 12.9 C, Topt = 21.4 C, Tmax = 30.9 C
  - Appressorium formation (AP): fitted 11.6 / 11.6 / 32.1 C, adjusted by Bebber et al.
    (2016) to Tmin = 11.0 C, Topt = 11.5 C, Tmax = 32.1 C for Beta-curve modeling.

Scope & provenance disclosures:
  1. Process separation: SG (germination) and AP (appressorium formation) are distinct
     biological stages and are NEVER merged or relabeled as an infection ("IN") curve.
  2. Model boundary: This script evaluates Yan-Hunt Beta thermal performance curves
     parameterized with Bebber et al. (2016)'s exact SG and AP cardinal temperatures
     combined with RH>=85% and 75-95% RH-ramp proxies on 1995-2024 hourly ERA5. It does
     NOT claim to reconstruct Bebber et al. (2016)'s full mechanistic Weibull survival /
     cumulative leaf-wetness-duration / canopy-energy-balance infection model.
  3. Audit bridge only: Legacy_Rounded_10_22_32p5 (from Stage 13/16 v1.1/v1.2, NOT matching
     Bebber 2016) is included ONLY for transparent before/after comparison against frozen
     v1.2 outputs and is explicitly labeled LEGACY_AUDIT_BRIDGE_NOT_BEBBER2016.
  4. Non-destructive: Writes ONLY to results/empirical_validation_bebber2016/ and never
     modifies frozen results/empirical_validation/ or LOCAL_EMPIRICAL_AUDIT_v1.2.zip.
  5. Registration & multiplicity: Post-hoc provenance correction; not externally
     pre-registered; hyg_night_coupled_85 is explicitly exploratory.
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
from scipy import stats

dj = import_module("02_diurnal_jensen_lib")

# Exact Bebber et al. (2016) PMC5095537 Results curves (SG and AP strictly separated)
# plus explicit legacy v1.2 audit bridge (NOT Bebber 2016).
HV_CURVES = [
    (
        "Bebber2016_SG_12p9_21p4_30p9",
        "SG",
        "BEBBER_2016_VERIFIED_SG",
        12.9,
        21.4,
        30.9,
        "Bebber et al. 2016 Phil Trans B (PMC5095537 Results; from de Jong et al. 1987): urediniospore germination",
    ),
    (
        "Bebber2016_AP_11p0_11p5_32p1",
        "AP",
        "BEBBER_2016_VERIFIED_AP",
        11.0,
        11.5,
        32.1,
        "Bebber et al. 2016 Phil Trans B (PMC5095537 Results; from de Jong et al. 1987): appressorium formation (fitted 11.6/11.6/32.1, adjusted 11.0/11.5/32.1)",
    ),
    (
        "Legacy_Rounded_10_22_32p5",
        "LEGACY_UNATTRIBUTED",
        "LEGACY_AUDIT_BRIDGE_NOT_BEBBER2016",
        10.0,
        22.0,
        32.5,
        "Legacy Stage 13/16 rounded sensitivity curve retained ONLY for transparent comparison with frozen v1.2; NOT Bebber 2016",
    ),
]

CENTRAL_AMERICA_SITES = [
    {"site_id": "CA01_Antigua_GT", "country": "Guatemala", "req_lat": 14.56, "req_lon": -90.73, "lit_elev_m": 1530.0},
    {"site_id": "CA02_SantaBarbara_HN", "country": "Honduras", "req_lat": 14.92, "req_lon": -88.24, "lit_elev_m": 1250.0},
    {"site_id": "CA03_Jinotega_NI", "country": "Nicaragua", "req_lat": 13.09, "req_lon": -86.00, "lit_elev_m": 1100.0},
    {"site_id": "CA04_Turrialba_CR", "country": "Costa Rica", "req_lat": 9.90, "req_lon": -83.68, "lit_elev_m": 1000.0},
]

COLOMBIA_EP_YEARS = (2008, 2009, 2010, 2011)
CA_EP_YEARS = (2012, 2013)


def _pearson_r_1d(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    sx = float(np.sqrt(np.sum(xm * xm)))
    sy = float(np.sqrt(np.sum(ym * ym)))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.clip(np.sum(xm * ym) / (sx * sy), -1.0, 1.0))


def beta_tpc_vec(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    t_arr = np.asarray(t, dtype=np.float64)
    fin = np.isfinite(t_arr)
    t_safe = np.where(fin, t_arr, 0.0)
    b = (topt - tmin) / (tmax - topt)
    inside = fin & (t_safe > tmin) & (t_safe < tmax)
    u = np.where(inside, t_safe - tmin, 1.0)
    v = np.where(inside, tmax - t_safe, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (tmax - topt)) + b * np.log(u / (topt - tmin))), 0.0)
    return np.where(fin, np.clip(r, 0.0, 1.0), np.nan)


def verify_curves_sanity() -> None:
    """Assert exact Yan-Hunt Beta endpoint & peak properties for all configured curves."""
    for cname, _, _, tmin, topt, tmax, _ in HV_CURVES:
        assert tmin < topt < tmax, f"Invalid cardinal ordering for {cname}: {tmin}, {topt}, {tmax}"
        probe = np.array([tmin - 1.0, tmin, topt, tmax, tmax + 1.0, np.nan], dtype=np.float64)
        vals = beta_tpc_vec(probe, tmin, topt, tmax)
        assert vals[0] == 0.0 and vals[1] == 0.0, f"Lower boundary failed for {cname}: {vals}"
        assert abs(vals[2] - 1.0) < 1e-12, f"Optimum peak != 1.0 for {cname}: {vals[2]}"
        assert vals[3] == 0.0 and vals[4] == 0.0, f"Upper boundary failed for {cname}: {vals}"
        assert np.isnan(vals[5]), f"NaN preservation failed for {cname}"
        grid = np.linspace(tmin + 0.01, tmax - 0.01, 500)
        gvals = beta_tpc_vec(grid, tmin, topt, tmax)
        assert np.all(np.isfinite(gvals)) and np.all((gvals >= 0.0) & (gvals <= 1.0)), f"Interior sanity failed for {cname}"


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


def load_cached_npz(cfile: Path) -> dict:
    if not cfile.is_file():
        raise FileNotFoundError(f"Expected local ERA5 cache file not found (offline mode): {cfile}")
    return dict(np.load(cfile, allow_pickle=False))


def compute_site_annual_table(
    sites: list[dict], cache_dir: Path, filename_fn, ep_years: tuple[int, ...], pl_temp: tuple[float, float, float]
) -> pd.DataFrame:
    nodes3 = dj.gauss_chebyshev_nodes(3)
    all_dates = pd.date_range("1995-01-01", "2024-12-31", freq="D")
    ep_set = set(ep_years)
    rows = []

    for site in sites:
        sid = site["site_id"]
        lat = float(site["req_lat"])
        lon = float(site["req_lon"])
        raw = load_cached_npz(cache_dir / filename_fn(site))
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
        for code in np.unique(ym):
            mt = (ym == code) & fin_t
            if mt.sum() >= 20:
                t_mon[mt] = d_mean[mt].mean()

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
        w1, w2, w3 = dj.gc3_mean_anchored_weights(
            np.where(fin_t, d_min, 0.0), np.where(fin_t, d_max, 0.0), np.where(fin_t, d_mean, 0.0)
        )

        for cname, proc_stage, prov_tag, tmin_c, topt_c, tmax_c, _ in HV_CURVES:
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
                rows.append(
                    {
                        "site_id": sid,
                        "country": site.get("country", "Colombia"),
                        "curve": cname,
                        "process_stage": proc_stage,
                        "provenance_tag": prov_tag,
                        "year": yr,
                        "n_valid_days_t": int(ym_t.sum()),
                        "n_valid_days_tq": int(ym_q.sum()),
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
                    }
                )
    return pd.DataFrame(rows)


def contiguous_block_tests(
    years: np.ndarray, x: np.ndarray, ep_years: tuple[int, ...], rng: np.random.Generator, n_ar1: int = 10000
) -> dict:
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

    circ_diffs = np.array([float(x[np.roll(ep_mask, sh)].mean() - x[~np.roll(ep_mask, sh)].mean()) for sh in range(n)])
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
        "n_years": int(n),
        "block_len": int(L),
        "mean_ep": round(float(x[ep_mask].mean()), 5),
        "mean_other": round(float(x[~ep_mask].mean()), 5),
        "diff_ep_minus_other": round(obs_diff, 5),
        "z_ep_vs_other_sd": round(obs_z, 3) if np.isfinite(obs_z) else None,
        "z_ep_all30": round(obs_z_all, 3),
        "lag1_autocorr_phi1": round(phi1, 3),
        "nonwrap_rank": rank_nw,
        "nonwrap_n_windows": int(len(nw_diffs)),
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


def paired_block_comparison(
    years: np.ndarray, x_ref: np.ndarray, x_alt: np.ndarray, ep_years: tuple[int, ...], rng: np.random.Generator, n_ar1: int = 10000
) -> dict:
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
    nw = np.array([float(d[s : s + L].mean() - np.delete(d, slice(s, s + L)).mean()) for s in range(n - L + 1)])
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
        "r_30yr_ref_vs_alt": round(_pearson_r_1d(x_ref, x_alt), 4),
        "paired_diff_phi1": round(phi_d, 3),
        "p_paired_nonwrap_one_sided": round(p_nw_one, 4),
        "p_paired_circ_one_sided": round(p_circ_one, 4),
        "p_paired_circ_two_sided": round(p_circ_two, 4),
        "p_paired_ar1_one_sided": round(p_ar1_one, 4),
        "p_paired_ar1_two_sided": round(p_ar1_two, 4),
    }


def main() -> None:
    t0 = time.time()
    verify_curves_sanity()
    rng = np.random.default_rng(20261128)

    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_tp = proto["pilot_calibrated_parton_logan_params"]["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))

    out_dir = PROJECT_ROOT / "results" / "empirical_validation_bebber2016"
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_cache = PROJECT_ROOT / "scratch" / "central_america_era5_cache"
    co_raw_cache = PROJECT_ROOT / "scratch" / "colombia_era5_rawgrid_cache"
    co_dem_cache = PROJECT_ROOT / "scratch" / "colombia_era5_cache"

    df_sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    co_sites = [
        {
            "site_id": r["site_id"],
            "country": "Colombia",
            "req_lat": float(r["req_lat"]),
            "req_lon": float(r["req_lon"]),
            "dem_elev_m": float(r["elevation_m"]),
        }
        for _, r in df_sites[df_sites["cluster_id"] == "H04_Colombia_Andes_Coffee"].iterrows()
    ]

    fn_raw = lambda s: f"{s['site_id']}_1995_2024_rawgrid_trhp.npz"
    fn_dem = lambda s: f"{s['site_id']}_1995_2024_trhp.npz"

    print("=== 1. Evaluating Bebber 2016 SG & AP (+ Legacy Audit Bridge) on Colombia RawGrid (3 sites) ===", flush=True)
    df_co_raw = compute_site_annual_table(co_sites, co_raw_cache, fn_raw, COLOMBIA_EP_YEARS, pl_temp)
    df_co_raw.to_csv(out_dir / "colombia_clr_bebber2016_rawgrid.csv", index=False, lineterminator="\n")

    print("=== 2. Evaluating Bebber 2016 SG & AP (+ Legacy Audit Bridge) on Colombia DEM90m (3 sites) ===", flush=True)
    df_co_dem = compute_site_annual_table(co_sites, co_dem_cache, fn_dem, COLOMBIA_EP_YEARS, pl_temp)
    df_co_dem.to_csv(out_dir / "colombia_clr_bebber2016_dem90m.csv", index=False, lineterminator="\n")

    print("=== 3. Evaluating Bebber 2016 SG & AP (+ Legacy Audit Bridge) on Central America RawGrid (4 sites) ===", flush=True)
    df_ca = compute_site_annual_table(CENTRAL_AMERICA_SITES, ca_cache, fn_raw, CA_EP_YEARS, pl_temp)
    df_ca.to_csv(out_dir / "central_america_clr_bebber2016_rawgrid.csv", index=False, lineterminator="\n")

    metrics = [
        "mean_T",
        "mean_DTR",
        "mean_RH",
        "annual_rain_mm",
        "therm_hourly",
        "therm_gc3m",
        "therm_pl_temp",
        "therm_gc3",
        "therm_d24",
        "therm_dmid",
        "therm_month",
        "hyg_coupled_85",
        "hyg_decoupled_85",
        "hyg_daily_naive_85",
        "hyg_coupled_ramp",
        "hyg_decoupled_ramp",
        "hyg_daily_naive_ramp",
        "hyg_night_coupled_85",
    ]

    block_rows = []
    paired_rows = []
    for region_name, df_reg, ep_yrs in [
        ("Colombia_2008_2011_RawGrid_Retrospective", df_co_raw, COLOMBIA_EP_YEARS),
        ("Colombia_2008_2011_DEM90m_Sensitivity", df_co_dem, COLOMBIA_EP_YEARS),
        ("CentralAmerica_2012_2013_RawGrid_LitSelected", df_ca, CA_EP_YEARS),
    ]:
        for cname, proc_stage, prov_tag, *_ in HV_CURVES:
            sub = df_reg[df_reg["curve"] == cname]
            reg_yr = sub.groupby("year", as_index=False)[metrics].mean().sort_values("year")
            yrs_arr = reg_yr["year"].to_numpy()
            for m in metrics:
                res = contiguous_block_tests(yrs_arr, reg_yr[m].to_numpy(), ep_yrs, rng)
                block_rows.append(
                    {
                        "region": region_name,
                        "scope": "Regional_Mean",
                        "curve": cname,
                        "process_stage": proc_stage,
                        "provenance_tag": prov_tag,
                        "metric": m,
                        **res,
                    }
                )
            for ref_m, alts in [
                ("hyg_coupled_85", ("hyg_decoupled_85", "hyg_daily_naive_85", "therm_month", "therm_d24", "therm_hourly")),
                ("hyg_coupled_ramp", ("hyg_decoupled_ramp", "hyg_daily_naive_ramp", "therm_month", "therm_d24")),
                ("hyg_night_coupled_85", ("hyg_daily_naive_85", "therm_month", "therm_hourly")),
            ]:
                for alt_m in alts:
                    pr = paired_block_comparison(yrs_arr, reg_yr[ref_m].to_numpy(), reg_yr[alt_m].to_numpy(), ep_yrs, rng)
                    paired_rows.append(
                        {
                            "region": region_name,
                            "scope": "Regional_Mean",
                            "curve": cname,
                            "process_stage": proc_stage,
                            "provenance_tag": prov_tag,
                            "ref_metric": ref_m,
                            "alt_metric": alt_m,
                            **pr,
                        }
                    )

            for sid, grp in sub.groupby("site_id"):
                g = grp.sort_values("year")
                for m in (
                    "mean_T",
                    "mean_DTR",
                    "mean_RH",
                    "therm_month",
                    "therm_hourly",
                    "hyg_daily_naive_85",
                    "hyg_decoupled_85",
                    "hyg_coupled_85",
                    "hyg_coupled_ramp",
                    "hyg_night_coupled_85",
                ):
                    res = contiguous_block_tests(g["year"].to_numpy(), g[m].to_numpy(), ep_yrs, rng)
                    block_rows.append(
                        {
                            "region": region_name,
                            "scope": sid,
                            "curve": cname,
                            "process_stage": proc_stage,
                            "provenance_tag": prov_tag,
                            "metric": m,
                            **res,
                        }
                    )

    df_block = pd.DataFrame(block_rows)
    df_paired = pd.DataFrame(paired_rows)
    df_block.to_csv(out_dir / "coffee_rust_bebber2016_contiguous_block_tests.csv", index=False, lineterminator="\n")
    df_paired.to_csv(out_dir / "coffee_rust_bebber2016_paired_estimator_tests.csv", index=False, lineterminator="\n")

    # Side-by-side comparison table across all 3 curves x 3 regions
    comp_rows = []
    summary = {
        "provenance_source": "Bebber, Castillo & Gurr (2016) Phil. Trans. R. Soc. B 371(1709): 20150458, DOI 10.1098/rstb.2015.0458, PMC5095537 Results (from de Jong et al. 1987).",
        "model_scope_disclosure": (
            "Yan-Hunt Beta thermal performance curves parameterized with Bebber et al. (2016)'s exact SG (12.9/21.4/30.9 C) "
            "and AP (11.0/11.5/32.1 C; fitted 11.6/11.6/32.1 C) cardinal temperatures paired with hourly ERA5 RH>=85% and 75-95% RH-ramp proxies. "
            "This does NOT claim to reproduce Bebber et al. (2016)'s full mechanistic Weibull survival / cumulative leaf-wetness-duration / canopy-energy-balance infection model."
        ),
        "process_separation_disclosure": "SG (urediniospore germination) and AP (appressorium formation) are evaluated strictly separately and NEVER relabeled as IN (infection).",
        "registration_disclosure": "Post-hoc provenance audit update; not externally pre-registered; hyg_night_coupled_85 is exploratory.",
        "curves": [
            {
                "curve": c[0],
                "process_stage": c[1],
                "provenance_tag": c[2],
                "t_min": c[3],
                "t_opt": c[4],
                "t_max": c[5],
                "citation": c[6],
            }
            for c in HV_CURVES
        ],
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
        summary["regions"][label] = {}
        for cname, proc_stage, prov_tag, tmin_c, topt_c, tmax_c, _ in HV_CURVES:
            dx = df_x[df_x["curve"] == cname]
            b_hc = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == cname) & (df_block["metric"] == "hyg_coupled_85")].iloc[0]
            b_hr = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == cname) & (df_block["metric"] == "hyg_coupled_ramp")].iloc[0]
            b_hn = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == cname) & (df_block["metric"] == "hyg_night_coupled_85")].iloc[0]
            b_th = df_block[(df_block["region"] == reg_key) & (df_block["scope"] == "Regional_Mean") & (df_block["curve"] == cname) & (df_block["metric"] == "therm_hourly")].iloc[0]
            p_85 = df_paired[(df_paired["region"] == reg_key) & (df_paired["curve"] == cname) & (df_paired["ref_metric"] == "hyg_coupled_85") & (df_paired["alt_metric"] == "hyg_daily_naive_85")].iloc[0]
            p_rp = df_paired[(df_paired["region"] == reg_key) & (df_paired["curve"] == cname) & (df_paired["ref_metric"] == "hyg_coupled_ramp") & (df_paired["alt_metric"] == "hyg_daily_naive_ramp")].iloc[0]

            th_mae = {
                k: round(float(np.mean(np.abs(dx[k] - dx["therm_hourly"]))), 5)
                for k in ("therm_month", "therm_d24", "therm_dmid", "therm_gc3", "therm_pl_temp", "therm_gc3m")
            }
            hyg_rel_dec = round(
                100.0 * float(np.mean(np.abs(dx["hyg_decoupled_85"] - dx["hyg_coupled_85"])) / max(dx["hyg_coupled_85"].mean(), 1e-6)),
                2,
            )
            hyg_rel_nai = round(
                100.0 * float(np.mean(np.abs(dx["hyg_daily_naive_85"] - dx["hyg_coupled_85"])) / max(dx["hyg_coupled_85"].mean(), 1e-6)),
                2,
            )

            entry = {
                "process_stage": proc_stage,
                "provenance_tag": prov_tag,
                "cardinals_c": [tmin_c, topt_c, tmax_c],
                "mean_T_c": round(float(dx["mean_T"].mean()), 2),
                "mean_DTR_c": round(float(dx["mean_DTR"].mean()), 2),
                "mean_RH_pct": round(float(dx["mean_RH"].mean()), 2),
                "mean_therm_hourly": round(float(dx["therm_hourly"].mean()), 4),
                "mean_hyg_coupled_85": round(float(dx["hyg_coupled_85"].mean()), 4),
                "thermal_annual_mae_vs_hourly": th_mae,
                "hygro_85_rel_err_vs_coupled_pct": {"decoupled": hyg_rel_dec, "daily_naive": hyg_rel_nai},
                "therm_hourly_block": {
                    "z_ep_vs_other_sd": float(b_th["z_ep_vs_other_sd"]),
                    "rank": f"{int(b_th['nonwrap_rank'])}/{int(b_th['nonwrap_n_windows'])}",
                    "p_block_nonwrap_one_sided": float(b_th["p_block_nonwrap_one_sided"]),
                },
                "primary_hyg_coupled_85_block": {
                    "z_ep_vs_other_sd": float(b_hc["z_ep_vs_other_sd"]),
                    "rank": f"{int(b_hc['nonwrap_rank'])}/{int(b_hc['nonwrap_n_windows'])}",
                    "p_block_nonwrap_one_sided": float(b_hc["p_block_nonwrap_one_sided"]),
                    "p_ar1_one_sided": float(b_hc["p_ar1_surrogate_one_sided"]),
                },
                "hyg_coupled_ramp_block": {
                    "z_ep_vs_other_sd": float(b_hr["z_ep_vs_other_sd"]),
                    "rank": f"{int(b_hr['nonwrap_rank'])}/{int(b_hr['nonwrap_n_windows'])}",
                    "p_block_nonwrap_one_sided": float(b_hr["p_block_nonwrap_one_sided"]),
                    "p_ar1_one_sided": float(b_hr["p_ar1_surrogate_one_sided"]),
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
                    "rh85_p_ar1_one_sided": float(p_85["p_paired_ar1_one_sided"]),
                    "ramp_delta_z": float(p_rp["paired_delta_z_elevation"]),
                    "ramp_p_nonwrap_one_sided": float(p_rp["p_paired_nonwrap_one_sided"]),
                    "ramp_p_ar1_one_sided": float(p_rp["p_paired_ar1_one_sided"]),
                },
            }
            summary["regions"][label][cname] = entry
            comp_rows.append(
                {
                    "region": label,
                    "curve": cname,
                    "process_stage": proc_stage,
                    "provenance_tag": prov_tag,
                    "t_min": tmin_c,
                    "t_opt": topt_c,
                    "t_max": tmax_c,
                    "mean_therm_hourly": entry["mean_therm_hourly"],
                    "mae_month": th_mae["therm_month"],
                    "mae_d24": th_mae["therm_d24"],
                    "mae_dmid": th_mae["therm_dmid"],
                    "mae_gc3": th_mae["therm_gc3"],
                    "mae_pl_temp": th_mae["therm_pl_temp"],
                    "mae_gc3m": th_mae["therm_gc3m"],
                    "hyg85_decoupled_rel_err_pct": hyg_rel_dec,
                    "hyg85_daily_naive_rel_err_pct": hyg_rel_nai,
                    "hyg85_block_z": float(b_hc["z_ep_vs_other_sd"]),
                    "hyg85_block_rank": f"{int(b_hc['nonwrap_rank'])}/{int(b_hc['nonwrap_n_windows'])}",
                    "hyg85_p_nonwrap": float(b_hc["p_block_nonwrap_one_sided"]),
                    "hyg85_p_ar1": float(b_hc["p_ar1_surrogate_one_sided"]),
                    "hygnight85_block_z": float(b_hn["z_ep_vs_other_sd"]),
                    "hygnight85_p_nonwrap": float(b_hn["p_block_nonwrap_one_sided"]),
                    "paired_85_delta_z": float(p_85["paired_delta_z_elevation"]),
                    "paired_85_p_nonwrap": float(p_85["p_paired_nonwrap_one_sided"]),
                    "paired_ramp_delta_z": float(p_rp["paired_delta_z_elevation"]),
                    "paired_ramp_p_nonwrap": float(p_rp["p_paired_nonwrap_one_sided"]),
                }
            )

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "coffee_rust_bebber2016_vs_legacy_comparison.csv", index=False, lineterminator="\n")
    (out_dir / "coffee_rust_bebber2016_validation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("\n=== BEBBER 2016 (SG & AP) vs LEGACY AUDIT BRIDGE COMPARISON ===")
    print(
        df_comp[
            [
                "region",
                "curve",
                "mae_month",
                "mae_d24",
                "mae_gc3m",
                "hyg85_decoupled_rel_err_pct",
                "hyg85_daily_naive_rel_err_pct",
                "hyg85_block_z",
                "hyg85_block_rank",
                "hyg85_p_nonwrap",
                "paired_85_delta_z",
                "paired_85_p_nonwrap",
            ]
        ].to_string(index=False)
    )
    print(f"\nElapsed: {time.time() - t0:.1f}s | out_dir={out_dir}")


if __name__ == "__main__":
    main()
