"""Stage 5 (v2, post-external-review): Locked External Validation across K=12 independent
agroclimatic clusters (36 sites, 6 continents) and 377 phylogenetically disjoint held-out
pathogen species (30 years: 1995-2024).

Major v2 scientific upgrades responding to independent external reviews:
  1. Local mean-solar day windows (UTC + round(lon/15) h) as primary, plus UTC day-boundary sensitivity.
  2. Explicit separation of 30-year long-term mean MAE (mae_30yr), year-by-year annual MAE (mae_yrbyyr),
     daily MAE (mae_day), and daily RMSE (rmse_day).
  3. Direct daily quadrature (GC3 - Qref, 96-pt sinusoidal reference) vs waveform (Qref - hourly)
     decomposition including daily P95 tail and quadrature-waveform covariance (GC24 explicitly renamed).
  4. Zero-parameter 3-input mean-anchored GC3-M alongside 2-input GC3, continuous v2 PL_default,
     pilot temperature-calibrated PL_temp, and pilot risk-calibrated PL_risk; plus site hourly
     temperature waveform RMSE (C) for Cosine and Parton-Logan variants.
  5. Exact 4-regime H1 daily support partition (strict convex, strict concave, inflection-crossing,
     cardinal-crossing) + real hourly variance (Var(T)) and 3rd-moment (mu3(T)) diagnostics.
  6. Direct empirical evaluation of leading-order Eq. 6 trend-bias diagnostic + Newey-West HAC
     (L=3) autocorrelation-robust trend tests + practical slope thresholds (|slope| >= 0.005/dec) +
     both cluster-mean % and pooled numerator/denominator counts.
  7. Tie-aware Top-1, Top-1 selection regret, normalized rank error, Spearman rho, plus full export
     of site_species_means_long.csv (for Stage 10 host-restricted ranking) and compact 30-year
     site x year x species array (site_species_annual_30yr.npz) for independent auditability.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
from scipy import stats

dj = import_module("02_diurnal_jensen_lib")

EST_NAMES = ("month", "dmid", "d24", "gc2", "gc3", "gc4", "gc24", "qref", "gc3m", "pl_def", "pl_temp", "pl_cal")
TREND_ESTS = ("hourly", "month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")
RANK_ESTS = ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")


def verify_protocol_lock(proto_dir: Path) -> dict:
    proto_path = proto_dir / "preanalysis_protocol.json"
    sha_path = proto_dir / "preanalysis_protocol.sha256"
    raw_bytes = proto_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "Protocol JSON must use LF line endings!"
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"Protocol SHA-256 mismatch: {actual_sha} != {expected_sha}"
    proto = json.loads(raw_bytes.decode("utf-8"))
    proto["_verified_sha256"] = actual_sha
    return proto


def build_exact_lut(t_lo: float, t_hi: float, sp_df: pd.DataFrame, a: float = 1.0) -> Tuple[np.ndarray, int]:
    i_lo = int(round(t_lo * 100.0))
    i_hi = int(round(t_hi * 100.0))
    temps = np.arange(i_lo, i_hi + 1, dtype=np.float64) / 100.0
    tmins = sp_df["t_min"].to_numpy(dtype=np.float64)[None, :]
    topts = sp_df["t_opt"].to_numpy(dtype=np.float64)[None, :]
    tmaxs = sp_df["t_max"].to_numpy(dtype=np.float64)[None, :]
    lut = dj.beta_tpc(temps[:, None], tmins, topts, tmaxs, a=a).astype(np.float32)
    return lut, i_lo


def lut_mean_k(lut: np.ndarray, idx_k: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Compute daily mean across K nodes/hours in L2/L3-cache-friendly chunks."""
    n_days, k_pts = idx_k.shape
    n_sp = lut.shape[1]
    out = np.empty((n_days, n_sp), dtype=np.float32)
    inv_k = np.float32(1.0 / float(k_pts))
    for d0 in range(0, n_days, chunk):
        d1 = min(d0 + chunk, n_days)
        acc = lut[idx_k[d0:d1, 0]].copy()
        for h in range(1, k_pts):
            acc += lut[idx_k[d0:d1, h]]
        acc *= inv_k
        out[d0:d1] = acc
    return out


def ols_and_hac_slopes_per_decade(annual_mat: np.ndarray, hac_lags: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OLS slope (/decade), classical OLS p-value, and Newey-West HAC (Bartlett) p-value."""
    n_y = annual_mat.shape[0]
    x = np.arange(n_y, dtype=np.float64)
    xc = x - x.mean()
    sxx = float(np.sum(xc * xc))
    yc = annual_mat - annual_mat.mean(axis=0, keepdims=True)
    slope_yr = (xc @ yc) / sxx
    resid = yc - np.outer(xc, slope_yr)  # (n_y, n_sp)

    # Classical OLS SE & p-value
    s2 = np.sum(resid * resid, axis=0) / max(n_y - 2, 1)
    se_ols = np.sqrt(np.maximum(s2 / sxx, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ols = np.where(se_ols > 1e-15, slope_yr / se_ols, 0.0)
    p_ols = 2.0 * stats.t.sf(np.abs(t_ols), df=n_y - 2)

    # Newey-West HAC variance of slope_yr with small-sample df adjustment n/(n-2)
    u = xc[:, None] * resid  # score matrix (n_y, n_sp)
    omega = np.sum(u * u, axis=0)
    for lag in range(1, hac_lags + 1):
        w = 1.0 - lag / float(hac_lags + 1)
        gamma_l = np.sum(u[lag:, :] * u[:-lag, :], axis=0)
        omega = omega + 2.0 * w * gamma_l
    df_adj = n_y / float(max(n_y - 2, 1))
    var_hac = np.maximum(df_adj * omega / (sxx * sxx), 0.0)
    se_hac = np.sqrt(var_hac)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hac = np.where(se_hac > 1e-15, slope_yr / se_hac, 0.0)
    p_hac = 2.0 * stats.t.sf(np.abs(t_hac), df=n_y - 2)

    return slope_yr * 10.0, p_ols, p_hac


def theil_sen_slopes_per_decade(annual_mat: np.ndarray) -> np.ndarray:
    n_y = annual_mat.shape[0]
    idx_i, idx_j = np.triu_indices(n_y, k=1)
    dt = (idx_j - idx_i).astype(np.float64)[:, None]
    dy = annual_mat[idx_j, :] - annual_mat[idx_i, :]
    return np.median(dy / dt, axis=0) * 10.0


def precompute_site_summaries(
    est_map: Dict[str, np.ndarray],
    d_tmin: np.ndarray,
    d_tmax: np.ndarray,
    d_t24: np.ndarray,
    d_dtr: np.ndarray,
    d_var: np.ndarray,
    d_mu3: np.ndarray,
    d_asym: np.ndarray,
    d_frontal: np.ndarray,
    years: np.ndarray,
    day_mask: np.ndarray,
    sp_df: pd.DataFrame,
    a_shape: float,
    climate: dict,
    compute_h5: bool = True,
) -> dict:
    """Compute per-species summaries ONCE across all n_sp columns of est_map."""
    n_sp = len(sp_df)
    all_est = ("hourly",) + EST_NAMES

    use_all = bool(np.all(day_mask))
    r_h = est_map["hourly"] if use_all else est_map["hourly"][day_mask]
    yr_m = years if use_all else years[day_mask]
    n_m = r_h.shape[0]

    unique_years = np.arange(1995, 2025)
    yr_weights = np.zeros((30, n_m), dtype=np.float32)
    for yi, yr in enumerate(unique_years):
        m = yr_m == yr
        yr_weights[yi, m] = np.float32(1.0 / max(int(m.sum()), 1))

    mean_30yr = {}
    ann_means = {}
    yrbyyr_mae_sp = {}
    day_mae_sp = {}
    day_mse_sp = {}

    ann_h = (yr_weights @ r_h).astype(np.float64)
    ann_means["hourly"] = ann_h
    mean_30yr["hourly"] = r_h.mean(axis=0, dtype=np.float64)

    for name in EST_NAMES:
        mat = est_map[name] if use_all else est_map[name][day_mask]
        mean_30yr[name] = mat.mean(axis=0, dtype=np.float64)
        ann_e = (yr_weights @ mat).astype(np.float64)
        if name in TREND_ESTS:
            ann_means[name] = ann_e
        yrbyyr_mae_sp[name] = np.mean(np.abs(ann_e - ann_h), axis=0)
        diff = mat - r_h
        day_mae_sp[name] = np.mean(np.abs(diff), axis=0, dtype=np.float64)
        day_mse_sp[name] = np.mean(diff * diff, axis=0, dtype=np.float64)

    # Direct daily quadrature (GC3 - Qref) vs waveform (Qref - hourly) decomposition
    r_gc3 = est_map["gc3"] if use_all else est_map["gc3"][day_mask]
    r_qref = est_map["qref"] if use_all else est_map["qref"][day_mask]
    dq = (r_gc3 - r_qref).astype(np.float32)
    dw = (r_qref - r_h).astype(np.float32)
    quad_mae_day_sp = np.mean(np.abs(dq), axis=0, dtype=np.float64)
    quad_mse_day_sp = np.mean(dq * dq, axis=0, dtype=np.float64)
    quad_p95_day_sp = np.quantile(np.abs(dq), 0.95, axis=0).astype(np.float64)
    wave_mae_day_sp = np.mean(np.abs(dw), axis=0, dtype=np.float64)
    wave_mse_day_sp = np.mean(dw * dw, axis=0, dtype=np.float64)
    quad_wave_cov_sp = np.mean(dq * dw, axis=0, dtype=np.float64)

    # H1: exact 4-regime support partition + legacy mean-only partition + moment expansions
    r_d24 = est_map["d24"] if use_all else est_map["d24"][day_mask]
    bias_d24 = r_h - r_d24
    tmin_m = (d_tmin if use_all else d_tmin[day_mask]).astype(np.float32)[:, None]
    tmax_m = (d_tmax if use_all else d_tmax[day_mask]).astype(np.float32)[:, None]
    t24_m = (d_t24 if use_all else d_t24[day_mask]).astype(np.float32)[:, None]
    dtr_m = (d_dtr if use_all else d_dtr[day_mask]).astype(np.float32)[:, None]
    var_m = (d_var if use_all else d_var[day_mask]).astype(np.float32)[:, None]
    mu3_m = (d_mu3 if use_all else d_mu3[day_mask]).astype(np.float32)[:, None]

    tmins = sp_df["t_min"].to_numpy(dtype=np.float64)
    topts = sp_df["t_opt"].to_numpy(dtype=np.float64)
    tmaxs = sp_df["t_max"].to_numpy(dtype=np.float64)
    if abs(a_shape - 1.0) > 1e-6:
        tinf1, tinf2, _ = dj.beta_inflection_points(tmins, topts, tmaxs, a=a_shape)
    else:
        tinf1 = sp_df["t_inf1_a1"].to_numpy(dtype=np.float64)
        tinf2 = tmaxs

    tmins32 = tmins.astype(np.float32)[None, :]
    tmaxs32 = tmaxs.astype(np.float32)[None, :]
    tinf1_32 = np.nan_to_num(tinf1, nan=-999.0).astype(np.float32)[None, :]
    tinf2_32 = np.nan_to_num(tinf2, nan=999.0).astype(np.float32)[None, :]

    # Legacy mean-only regimes
    conv_m = (t24_m > tmins32) & (t24_m < tinf1_32)
    conc_m = (t24_m > tinf1_32) & (t24_m < tinf2_32)
    conv_sum_sp = np.sum(np.where(conv_m, bias_d24, np.float32(0.0)), axis=0, dtype=np.float64)
    conv_cnt_sp = np.sum(conv_m, axis=0, dtype=np.int64)
    conc_sum_sp = np.sum(np.where(conc_m, bias_d24, np.float32(0.0)), axis=0, dtype=np.float64)
    conc_cnt_sp = np.sum(conc_m, axis=0, dtype=np.int64)

    # Exact 4-regime full-support partition (active days where wave overlaps (T_min, T_max))
    active_day = (tmax_m > tmins32) & (tmin_m < tmaxs32)
    inside_card = (tmin_m > tmins32) & (tmax_m < tmaxs32)
    strict_conv = inside_card & (tmax_m <= tinf1_32)
    strict_conc = inside_card & (tmin_m >= tinf1_32) & (tmax_m <= tinf2_32)
    inf_cross = inside_card & (~strict_conv) & (~strict_conc)
    card_cross = active_day & (~inside_card)

    def _agg_regime(mask_r):
        s_val = np.sum(np.where(mask_r, bias_d24, np.float32(0.0)), axis=0, dtype=np.float64)
        cnt = np.sum(mask_r, axis=0, dtype=np.int64)
        return s_val, cnt

    scv_sum, scv_cnt = _agg_regime(strict_conv)
    scc_sum, scc_cnt = _agg_regime(strict_conc)
    ic_sum, ic_cnt = _agg_regime(inf_cross)
    cc_sum, cc_cnt = _agg_regime(card_cross)
    # Sign agreement with leading-order sign(r''(T_24)) on each regime
    scv_pos = np.sum(strict_conv & (bias_d24 > np.float32(1e-7)), axis=0, dtype=np.int64)
    scc_neg = np.sum(strict_conc & (bias_d24 < np.float32(-1e-7)), axis=0, dtype=np.int64)
    ic_pred_pos = t24_m < tinf1_32
    ic_agree = np.sum(inf_cross & (((bias_d24 > 0) & ic_pred_pos) | ((bias_d24 < 0) & (~ic_pred_pos))), axis=0, dtype=np.int64)
    act_cnt = np.sum(active_day, axis=0, dtype=np.int64)

    # Moment-expansion interior correlation per species: sine (DTR^2/16) vs exact Var(T)/2 vs Var+mu3
    sp_obs_int = np.full(n_sp, np.nan, dtype=np.float64)
    sp_pred_sine = np.full(n_sp, np.nan, dtype=np.float64)
    sp_pred_var = np.full(n_sp, np.nan, dtype=np.float64)
    sp_pred_var3 = np.full(n_sp, np.nan, dtype=np.float64)
    if compute_h5:
        u_int = t24_m - tmins32
        v_int = tmaxs32 - t24_m
        strict_int = (u_int > 1.0) & (v_int > 1.0)
        u_s = np.where(strict_int, u_int, np.float32(1.0))
        v_s = np.where(strict_int, v_int, np.float32(1.0))
        b_all = (a_shape * (topts - tmins) / (tmaxs - topts)).astype(np.float32)[None, :]
        a32 = np.float32(a_shape)
        g1 = (b_all / u_s) - (a32 / v_s)
        h_curv = (b_all * (b_all - 1.0)) / (u_s * u_s) - (2.0 * a32 * b_all) / (u_s * v_s) + (a32 * (a32 - 1.0)) / (v_s * v_s)
        h1 = (
            (-2.0 * b_all * (b_all - 1.0)) / (u_s * u_s * u_s)
            + 2.0 * a32 * b_all * (1.0 / (u_s * u_s * v_s) - 1.0 / (u_s * v_s * v_s))
            + (2.0 * a32 * (a32 - 1.0)) / (v_s * v_s * v_s)
        )
        r2_mat = r_d24 * h_curv
        r3_mat = r_d24 * (g1 * h_curv + h1)
        th1_sine = np.where(strict_int, np.float32(1.0 / 16.0) * r2_mat * (dtr_m * dtr_m), np.float32(0.0))
        th1_var = np.where(strict_int, np.float32(0.5) * r2_mat * var_m, np.float32(0.0))
        th1_var3 = np.where(strict_int, np.float32(0.5) * r2_mat * var_m + np.float32(1.0 / 6.0) * r3_mat * mu3_m, np.float32(0.0))
        cnt_i = strict_int.sum(axis=0)
        ok = cnt_i >= 30
        if np.any(ok):
            sp_obs_int[ok] = np.sum(np.where(strict_int[:, ok], bias_d24[:, ok], np.float32(0.0)), axis=0, dtype=np.float64) / cnt_i[ok]
            sp_pred_sine[ok] = np.sum(th1_sine[:, ok], axis=0, dtype=np.float64) / cnt_i[ok]
            sp_pred_var[ok] = np.sum(th1_var[:, ok], axis=0, dtype=np.float64) / cnt_i[ok]
            sp_pred_var3[ok] = np.sum(th1_var3[:, ok], axis=0, dtype=np.float64) / cnt_i[ok]

    # H2 OLS + Newey-West HAC slopes ONCE for all n_sp
    slopes_ols = {}
    pvals_ols = {}
    pvals_hac = {}
    for name in TREND_ESTS:
        sl, po, ph = ols_and_hac_slopes_per_decade(ann_means[name], hac_lags=3)
        slopes_ols[name] = sl
        pvals_ols[name] = po
        pvals_hac[name] = ph

    # Empirical Eq. 6 leading-order trend-bias diagnostic evaluated at site mean (T_bar, DTR, dT/dec, dDTR/dec)
    t_bar_s = float(climate["mean_temp_c"])
    dtr_s = float(climate["mean_dtr_c"])
    dt_s = float(climate["tmean_trend_c_per_dec"])
    dd_s = float(climate["dtr_trend_c_per_dec"])
    eq6_pred_bias = np.full(n_sp, np.nan, dtype=np.float64)
    for j in range(n_sp):
        if tmins[j] + 1.0 < t_bar_s < tmaxs[j] - 1.0:
            comp = dj.theorem2_trend_bias_components(
                np.array([t_bar_s]), np.array([dtr_s]), np.array([dt_s]), np.array([dd_s]),
                float(tmins[j]), float(topts[j]), float(tmaxs[j]), a=a_shape,
            )
            eq6_pred_bias[j] = float(comp["total_trend_bias"][0])

    # H5 per-species MSE under local-solar asymmetry quartiles and midnight-to-midnight frontal days
    h5_sp = {}
    if compute_h5:
        err_gc3_sq = (r_gc3 - r_h) ** 2
        asym_abs = np.abs(d_asym if use_all else d_asym[day_mask])
        q25_a, q75_a = np.quantile(asym_abs, [0.25, 0.75])
        front_m = d_frontal if use_all else d_frontal[day_mask]
        h5_sp = {
            "mse_low_asym_sp": err_gc3_sq[asym_abs <= q25_a].mean(axis=0, dtype=np.float64),
            "mse_high_asym_sp": err_gc3_sq[asym_abs >= q75_a].mean(axis=0, dtype=np.float64),
            "mse_nonfrontal_sp": err_gc3_sq[~front_m].mean(axis=0, dtype=np.float64) if np.any(~front_m) else np.full(n_sp, np.nan),
            "mse_frontal_sp": err_gc3_sq[front_m].mean(axis=0, dtype=np.float64) if np.any(front_m) else np.full(n_sp, np.nan),
        }

    return {
        "mean_30yr": mean_30yr,
        "ann_means": ann_means,
        "yrbyyr_mae_sp": yrbyyr_mae_sp,
        "day_mae_sp": day_mae_sp,
        "day_mse_sp": day_mse_sp,
        "quad_mae_day_sp": quad_mae_day_sp,
        "quad_mse_day_sp": quad_mse_day_sp,
        "quad_p95_day_sp": quad_p95_day_sp,
        "wave_mae_day_sp": wave_mae_day_sp,
        "wave_mse_day_sp": wave_mse_day_sp,
        "quad_wave_cov_sp": quad_wave_cov_sp,
        "conv_sum_sp": conv_sum_sp,
        "conv_cnt_sp": conv_cnt_sp,
        "conc_sum_sp": conc_sum_sp,
        "conc_cnt_sp": conc_cnt_sp,
        "scv_sum": scv_sum, "scv_cnt": scv_cnt, "scv_pos": scv_pos,
        "scc_sum": scc_sum, "scc_cnt": scc_cnt, "scc_neg": scc_neg,
        "ic_sum": ic_sum, "ic_cnt": ic_cnt, "ic_agree": ic_agree,
        "cc_sum": cc_sum, "cc_cnt": cc_cnt, "act_cnt": act_cnt,
        "sp_obs_int": sp_obs_int,
        "sp_pred_sine": sp_pred_sine,
        "sp_pred_var": sp_pred_var,
        "sp_pred_var3": sp_pred_var3,
        "eq6_pred_bias": eq6_pred_bias,
        "slopes_ols": slopes_ols,
        "pvals_ols": pvals_ols,
        "pvals_hac": pvals_hac,
        "h5_sp": h5_sp,
    }


def extract_subset_row(pre: dict, sp_df: pd.DataFrame, sp_idx: np.ndarray, full_diag: bool = False) -> Tuple[dict, dict | None]:
    sub_sp = sp_df.iloc[sp_idx].reset_index(drop=True)
    n_sp = len(sub_sp)

    mh = pre["mean_30yr"]["hourly"][sp_idx]
    mae_30yr = {}
    mae_yrbyyr = {}
    mae_day = {}
    rmse_day = {}
    m_sub = {"hourly": mh}
    for name in EST_NAMES:
        me = pre["mean_30yr"][name][sp_idx]
        m_sub[name] = me
        mae_30yr[name] = float(np.mean(np.abs(me - mh)))
        mae_yrbyyr[name] = float(np.mean(pre["yrbyyr_mae_sp"][name][sp_idx]))
        mae_day[name] = float(np.mean(pre["day_mae_sp"][name][sp_idx]))
        rmse_day[name] = float(np.sqrt(np.mean(pre["day_mse_sp"][name][sp_idx])))

    # Daily quadrature vs waveform decomposition
    quad_mae_day = float(np.mean(pre["quad_mae_day_sp"][sp_idx]))
    quad_rmse_day = float(np.sqrt(np.mean(pre["quad_mse_day_sp"][sp_idx])))
    quad_p95_day = float(np.mean(pre["quad_p95_day_sp"][sp_idx]))
    wave_mae_day = float(np.mean(pre["wave_mae_day_sp"][sp_idx]))
    wave_rmse_day = float(np.sqrt(np.mean(pre["wave_mse_day_sp"][sp_idx])))
    quad_wave_cov = float(np.mean(pre["quad_wave_cov_sp"][sp_idx]))

    # H1 pooled across left-skewed species
    ls = sub_sp["is_left_skewed"].to_numpy(dtype=bool)
    ls_idx = sp_idx[ls]
    c_cnt = int(pre["conv_cnt_sp"][ls_idx].sum())
    k_cnt = int(pre["conc_cnt_sp"][ls_idx].sum())
    bias_conv = float(pre["conv_sum_sp"][ls_idx].sum() / c_cnt) if c_cnt > 0 else np.nan
    bias_conc = float(pre["conc_sum_sp"][ls_idx].sum() / k_cnt) if k_cnt > 0 else np.nan

    act_tot = max(int(pre["act_cnt"][ls_idx].sum()), 1)
    scv_c = int(pre["scv_cnt"][ls_idx].sum())
    scc_c = int(pre["scc_cnt"][ls_idx].sum())
    ic_c = int(pre["ic_cnt"][ls_idx].sum())
    cc_c = int(pre["cc_cnt"][ls_idx].sum())
    bias_scv = float(pre["scv_sum"][ls_idx].sum() / scv_c) if scv_c > 0 else np.nan
    bias_scc = float(pre["scc_sum"][ls_idx].sum() / scc_c) if scc_c > 0 else np.nan
    bias_ic = float(pre["ic_sum"][ls_idx].sum() / ic_c) if ic_c > 0 else np.nan
    bias_cc = float(pre["cc_sum"][ls_idx].sum() / cc_c) if cc_c > 0 else np.nan

    # Moment expansion correlations
    def _corr(a_arr, b_arr):
        ok = np.isfinite(a_arr) & np.isfinite(b_arr)
        return float(np.corrcoef(a_arr[ok], b_arr[ok])[0, 1]) if ok.sum() >= 5 else np.nan

    obs_i = pre["sp_obs_int"][sp_idx]
    r_th1_sine = _corr(obs_i, pre["sp_pred_sine"][sp_idx])
    r_th1_var = _corr(obs_i, pre["sp_pred_var"][sp_idx])
    r_th1_var3 = _corr(obs_i, pre["sp_pred_var3"][sp_idx])

    # H2 trends + pooled counts + HAC + practical slope threshold + empirical Eq. 6 correlation
    active = mh >= 0.01
    p_h_ols = pre["pvals_ols"]["hourly"][sp_idx]
    p_h_hac = pre["pvals_hac"]["hourly"][sp_idx]
    sl_h = pre["slopes_ols"]["hourly"][sp_idx]
    sig_ols = active & (p_h_ols < 0.05)
    sig_hac = active & (p_h_hac < 0.05)
    prac_005 = active & (np.abs(sl_h) >= 0.005)

    obs_tbias = sl_h - pre["slopes_ols"]["d24"][sp_idx]
    r_eq6_obs = _corr(obs_tbias[active], pre["eq6_pred_bias"][sp_idx][active])

    mean_abs_sl_h = float(np.mean(np.abs(sl_h[active]))) if active.sum() > 0 else np.nan

    def rev_count_and_rate(k, mask):
        n_m = int(mask.sum())
        if n_m == 0:
            return 0, np.nan
        n_r = int(np.sum(np.sign(pre["slopes_ols"][k][sp_idx][mask]) != np.sign(sl_h[mask])))
        return n_r, float(100.0 * n_r / n_m)

    def tr_mae(k, mask):
        if mask.sum() == 0:
            return np.nan
        return float(np.mean(np.abs(pre["slopes_ols"][k][sp_idx][mask] - sl_h[mask])))

    trend_dict = {
        "n_active_species": int(active.sum()),
        "n_sig_ols_species": int(sig_ols.sum()),
        "n_sig_hac_species": int(sig_hac.sum()),
        "n_prac005_species": int(prac_005.sum()),
        "mean_abs_hourly_trend": mean_abs_sl_h,
        "r_eq6_trend_bias_vs_obs": r_eq6_obs,
    }
    for k in ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal"):
        tmae = tr_mae(k, active)
        trend_dict[f"trend_mae_{k}"] = tmae
        trend_dict[f"rel_trend_mae_{k}_pct"] = float(100.0 * tmae / mean_abs_sl_h) if (np.isfinite(tmae) and mean_abs_sl_h > 1e-12) else np.nan
        for mname, mask in (("active", active), ("sig_ols", sig_ols), ("sig_hac", sig_hac), ("prac005", prac_005)):
            nr, pct = rev_count_and_rate(k, mask)
            trend_dict[f"n_rev_{mname}_{k}"] = nr
            trend_dict[f"trend_rev_{mname}_{k}_pct"] = pct

    ts_rev_dmid, ts_rev_gc3 = np.nan, np.nan
    if full_diag and active.sum() > 0:
        act_global = sp_idx[active]
        ts_h = theil_sen_slopes_per_decade(pre["ann_means"]["hourly"][:, act_global])
        ts_dm = theil_sen_slopes_per_decade(pre["ann_means"]["dmid"][:, act_global])
        ts_gc = theil_sen_slopes_per_decade(pre["ann_means"]["gc3"][:, act_global])
        ts_rev_dmid = float(100.0 * np.mean(np.sign(ts_dm) != np.sign(ts_h)))
        ts_rev_gc3 = float(100.0 * np.mean(np.sign(ts_gc) != np.sign(ts_h)))
    trend_dict["trend_rev_theilsen_dmid_pct"] = ts_rev_dmid
    trend_dict["trend_rev_theilsen_gc3_pct"] = ts_rev_gc3

    # H3 host-agnostic thermal-suitability rankings (tie-aware + regret + Spearman + norm rank err)
    true_ranks = stats.rankdata(-mh, method="average")
    max_mh = float(np.max(mh))
    true_top1_set = set(np.where(mh >= max_mh - 1e-9)[0].tolist())
    true_top1 = int(np.argmax(mh))
    k_top = min(10, n_sp)
    true_top10 = set(np.argsort(-mh)[:k_top].tolist())
    rank_out = {"true_top1_species": str(sub_sp["species_clean"].iloc[true_top1]), "n_true_top1_ties": len(true_top1_set)}
    for name in RANK_ESTS:
        er = m_sub[name]
        e_ranks = stats.rankdata(-er, method="average")
        e_top1 = int(np.argmax(er))
        e_top10 = set(np.argsort(-er)[:k_top].tolist())
        rank_out[f"top1_mismatch_{name}"] = int(e_top1 not in true_top1_set)
        rank_out[f"top1_regret_{name}"] = float(max_mh - mh[e_top1])
        rank_out[f"spearman_{name}"] = float(stats.spearmanr(mh, er).statistic)
        rank_out[f"top10_jaccard_{name}"] = len(true_top10 & e_top10) / float(len(true_top10 | e_top10))
        rank_out[f"mean_abs_rank_err_{name}"] = float(np.mean(np.abs(e_ranks - true_ranks)))
        rank_out[f"norm_rank_err_{name}"] = float(np.mean(np.abs(e_ranks - true_ranks)) / max(n_sp, 1))

    # H5 boundaries (true daily quadrature error on steno vs eury!)
    h5_out = {}
    if full_diag and pre["h5_sp"]:
        steno = sub_sp["thermal_breadth"].to_numpy() < 20.0
        gc3_q_day_mae = pre["quad_mae_day_sp"][sp_idx]
        gc3_q_day_rmse = np.sqrt(pre["quad_mse_day_sp"][sp_idx])
        gc3_30yr_err = np.abs(m_sub["gc3"] - mh)
        h5_out = {
            "gc3_rmse_low_asym": float(np.sqrt(np.mean(pre["h5_sp"]["mse_low_asym_sp"][sp_idx]))),
            "gc3_rmse_high_asym": float(np.sqrt(np.mean(pre["h5_sp"]["mse_high_asym_sp"][sp_idx]))),
            "gc3_rmse_nonfrontal": float(np.sqrt(np.mean(pre["h5_sp"]["mse_nonfrontal_sp"][sp_idx]))),
            "gc3_rmse_frontal": float(np.sqrt(np.mean(pre["h5_sp"]["mse_frontal_sp"][sp_idx]))),
            "gc3_mae30_eurythermal": float(gc3_30yr_err[~steno].mean()) if np.any(~steno) else np.nan,
            "gc3_mae30_stenothermal": float(gc3_30yr_err[steno].mean()) if np.any(steno) else np.nan,
            "gc3_quad_day_mae_eury": float(gc3_q_day_mae[~steno].mean()) if np.any(~steno) else np.nan,
            "gc3_quad_day_mae_steno": float(gc3_q_day_mae[steno].mean()) if np.any(steno) else np.nan,
            "gc3_quad_day_rmse_eury": float(gc3_q_day_rmse[~steno].mean()) if np.any(~steno) else np.nan,
            "gc3_quad_day_rmse_steno": float(gc3_q_day_rmse[steno].mean()) if np.any(steno) else np.nan,
        }

    row = {
        "n_left_skewed_species": int(ls.sum()),
        "mean_annual_suitability_hourly": float(mh.mean()),
        "signed_bias_d24": float((mh - m_sub["d24"]).mean()),
        "signed_bias_dmid": float((mh - m_sub["dmid"]).mean()),
        "signed_bias_month": float((mh - m_sub["month"]).mean()),
        "bias_convex_days_d24": bias_conv,
        "bias_concave_days_d24": bias_conc,
        "sign_reversal_contrast_d24": bias_conv - bias_conc,
        "bias_strict_convex_d24": bias_scv,
        "bias_strict_concave_d24": bias_scc,
        "strict_sign_reversal_contrast_d24": bias_scv - bias_scc,
        "bias_inflection_cross_d24": bias_ic,
        "bias_cardinal_cross_d24": bias_cc,
        "frac_strict_convex_pct": float(100.0 * scv_c / act_tot),
        "frac_strict_concave_pct": float(100.0 * scc_c / act_tot),
        "frac_inflection_cross_pct": float(100.0 * ic_c / act_tot),
        "frac_cardinal_cross_pct": float(100.0 * cc_c / act_tot),
        "sign_agree_strict_convex_pct": float(100.0 * pre["scv_pos"][ls_idx].sum() / scv_c) if scv_c > 0 else np.nan,
        "sign_agree_strict_concave_pct": float(100.0 * pre["scc_neg"][ls_idx].sum() / scc_c) if scc_c > 0 else np.nan,
        "sign_agree_inflection_cross_pct": float(100.0 * pre["ic_agree"][ls_idx].sum() / ic_c) if ic_c > 0 else np.nan,
        "r_th1_sine_vs_obs": r_th1_sine,
        "r_th1_var_vs_obs": r_th1_var,
        "r_th1_var3_vs_obs": r_th1_var3,
        "quad_mae_day_gc3": quad_mae_day,
        "quad_rmse_day_gc3": quad_rmse_day,
        "quad_p95_day_gc3": quad_p95_day,
        "wave_mae_day_qref": wave_mae_day,
        "wave_rmse_day_qref": wave_rmse_day,
        "quad_wave_cov_gc3": quad_wave_cov,
        **trend_dict,
        **rank_out,
        **{f"mae_30yr_{k}": v for k, v in mae_30yr.items()},
        **{f"mae_yrbyyr_{k}": v for k, v in mae_yrbyyr.items()},
        **{f"mae_day_{k}": v for k, v in mae_day.items()},
        **{f"rmse_day_{k}": v for k, v in rmse_day.items()},
        **h5_out,
    }
    per_sp = None
    if full_diag:
        per_sp = {
            **{f"mean_{k}": m_sub[k] for k in ("hourly", "dmid", "d24", "month", "gc3", "gc24", "qref", "gc3m", "pl_temp", "pl_cal")},
            "quad_mae_day_gc3": pre["quad_mae_day_sp"][sp_idx],
            "active": active,
            "rev_dmid": active & (np.sign(pre["slopes_ols"]["dmid"][sp_idx]) != np.sign(sl_h)),
            "rev_month": active & (np.sign(pre["slopes_ols"]["month"][sp_idx]) != np.sign(sl_h)),
            "rev_gc3": active & (np.sign(pre["slopes_ols"]["gc3"][sp_idx]) != np.sign(sl_h)),
            "rev_gc3m": active & (np.sign(pre["slopes_ols"]["gc3m"][sp_idx]) != np.sign(sl_h)),
        }
    return row, per_sp


def compute_site_daily_matrices(
    c100_1d: np.ndarray,
    lat_deg: float,
    dates: pd.DatetimeIndex,
    lut: np.ndarray,
    i_lo: int,
    pl_cal: Tuple[float, float, float],
    pl_def: Tuple[float, float, float],
    pl_temp: Tuple[float, float, float] | None = None,
):
    if pl_temp is None:
        pl_temp = pl_cal
    n_days = len(c100_1d) // 24
    n_grid = lut.shape[0]
    arr_c100 = c100_1d.reshape(n_days, 24)
    t_c = arr_c100.astype(np.float64) / 100.0
    d_tmin = t_c.min(axis=1)
    d_tmax = t_c.max(axis=1)
    d_tmid = 0.5 * (d_tmin + d_tmax)
    d_t24 = t_c.mean(axis=1)
    d_dtr = d_tmax - d_tmin
    d_asym = d_tmid - d_t24
    dt_centered = t_c - d_t24[:, None]
    d_var = np.mean(dt_centered * dt_centered, axis=1)
    d_mu3 = np.mean(dt_centered ** 3, axis=1)
    d_frontal = np.abs(t_c[:, 23] - t_c[:, 0]) > (0.5 * np.maximum(d_dtr, 0.5))

    years = dates.year.to_numpy()
    months = dates.month.to_numpy()
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    unique_years = np.arange(1995, 2025)
    x_yr = np.arange(30, dtype=np.float64)

    def to_idx(temp_arr: np.ndarray) -> np.ndarray:
        return np.clip(np.round(temp_arr * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)

    r_hourly = lut_mean_k(lut, arr_c100 - i_lo)
    r_dmid = lut[to_idx(d_tmid)]
    r_d24 = lut[to_idx(d_t24)]

    ym_codes = (years - 1995) * 12 + (months - 1)
    m_t = np.empty(n_days, dtype=np.float64)
    for ym in range(360):
        m = ym_codes == ym
        if np.any(m):
            m_t[m] = d_t24[m].mean()
    r_month = lut[to_idx(m_t)]

    # GC2, GC3, GC4 + zero-parameter 3-input GC3-M (reuses exact GC3 node lookups!)
    gc = {}
    gc3_nodes_r = []
    for q in (2, 3, 4):
        nodes = dj.gauss_chebyshev_nodes(q)
        acc = np.zeros_like(r_dmid, dtype=np.float32)
        for nd in nodes:
            rk = lut[to_idx(d_tmid + 0.5 * d_dtr * nd)]
            acc += rk
            if q == 3:
                gc3_nodes_r.append(rk)
        acc *= np.float32(1.0 / q)
        gc[q] = acc

    w1, w2, w3 = dj.gc3_mean_anchored_weights(d_tmin, d_tmax, d_t24)
    r_gc3m = (
        w1.astype(np.float32)[:, None] * gc3_nodes_r[0]
        + w2.astype(np.float32)[:, None] * gc3_nodes_r[1]
        + w3.astype(np.float32)[:, None] * gc3_nodes_r[2]
    )

    # GC24 (24-pt Gauss-Chebyshev, formerly Sine24) and Qref (96-pt sinusoidal reference)
    theta24 = (np.arange(24, dtype=np.float64) + 0.5) * (np.pi / 24.0)
    r_gc24 = lut_mean_k(lut, to_idx(d_tmid[:, None] + 0.5 * d_dtr[:, None] * np.cos(theta24)[None, :]))
    theta96 = (np.arange(96, dtype=np.float64) + 0.5) * (np.pi / 96.0)
    r_qref = lut_mean_k(lut, to_idx(d_tmid[:, None] + 0.5 * d_dtr[:, None] * np.cos(theta96)[None, :]))

    # Continuous v2 Parton-Logan profiles + hourly temperature waveform RMSE (C)
    hrs_vec = np.arange(24, dtype=np.float64) + 0.5
    t_cos = d_tmin[:, None] + d_dtr[:, None] * (0.5 * (1.0 + np.cos(2.0 * np.pi * (hrs_vec - 14.5) / 24.0)))[None, :]
    t_pl_def = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat_deg, doy, *pl_def)
    t_pl_temp = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat_deg, doy, *pl_temp)
    t_pl_cal = dj.parton_logan_hourly_profile(d_tmin, d_tmax, lat_deg, doy, *pl_cal)

    r_pl_def = lut_mean_k(lut, to_idx(t_pl_def))
    r_pl_temp = lut_mean_k(lut, to_idx(t_pl_temp))
    r_pl_cal = lut_mean_k(lut, to_idx(t_pl_cal))

    est_map = {
        "hourly": r_hourly, "month": r_month, "dmid": r_dmid, "d24": r_d24,
        "gc2": gc[2], "gc3": gc[3], "gc4": gc[4], "gc24": r_gc24, "qref": r_qref,
        "gc3m": r_gc3m, "pl_def": r_pl_def, "pl_temp": r_pl_temp, "pl_cal": r_pl_cal,
    }
    ann_tmean = np.array([d_t24[years == yr].mean() for yr in unique_years])
    ann_tmin = np.array([d_tmin[years == yr].mean() for yr in unique_years])
    ann_tmax = np.array([d_tmax[years == yr].mean() for yr in unique_years])
    ann_dtr = np.array([d_dtr[years == yr].mean() for yr in unique_years])
    climate = {
        "n_days_site": int(n_days),
        "mean_temp_c": float(d_t24.mean()),
        "mean_dtr_c": float(d_dtr.mean()),
        "mean_diurnal_asym_c": float(d_asym.mean()),
        "mean_daily_var_c2": float(d_var.mean()),
        "frontal_day_pct": float(100.0 * d_frontal.mean()),
        "temp_rmse_cosine_c": float(np.sqrt(np.mean((t_cos - t_c) ** 2))),
        "temp_rmse_pl_def_c": float(np.sqrt(np.mean((t_pl_def - t_c) ** 2))),
        "temp_rmse_pl_temp_c": float(np.sqrt(np.mean((t_pl_temp - t_c) ** 2))),
        "temp_rmse_pl_cal_c": float(np.sqrt(np.mean((t_pl_cal - t_c) ** 2))),
        "tmean_trend_c_per_dec": float(np.polyfit(x_yr, ann_tmean, 1)[0] * 10.0),
        "tmin_trend_c_per_dec": float(np.polyfit(x_yr, ann_tmin, 1)[0] * 10.0),
        "tmax_trend_c_per_dec": float(np.polyfit(x_yr, ann_tmax, 1)[0] * 10.0),
        "dtr_trend_c_per_dec": float(np.polyfit(x_yr, ann_dtr, 1)[0] * 10.0),
    }
    return est_map, climate, d_tmin, d_tmax, d_t24, d_dtr, d_var, d_mu3, d_asym, d_frontal


def aggregate_to_k12(df_site: pd.DataFrame) -> pd.DataFrame:
    df_site = df_site.copy()
    for base, col in (("30yr", "mae_30yr"), ("yrbyyr", "mae_yrbyyr")):
        df_site[f"gc3_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3"] / df_site[f"{col}_dmid"])
        df_site[f"gc3_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3"] / df_site[f"{col}_d24"])
        df_site[f"gc3m_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3m"] / df_site[f"{col}_d24"])
        df_site[f"pl_cal_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_pl_cal"] / df_site[f"{col}_dmid"])
        df_site[f"pl_temp_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_pl_temp"] / df_site[f"{col}_dmid"])

    num_cols = [c for c in df_site.columns if pd.api.types.is_numeric_dtype(df_site[c])]
    meta_cols = ["cluster_id", "continent", "regime", "crop"]
    df_cl = df_site.groupby(meta_cols, sort=True)[num_cols].mean().reset_index()
    for base, col in (("30yr", "mae_30yr"), ("yrbyyr", "mae_yrbyyr")):
        df_cl[f"gc3_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_cl[f"{col}_gc3"] / df_cl[f"{col}_dmid"])
        df_cl[f"gc3_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_cl[f"{col}_gc3"] / df_cl[f"{col}_d24"])
        df_cl[f"gc3_red_{base}_vs_month_pct"] = 100.0 * (1.0 - df_cl[f"{col}_gc3"] / df_cl[f"{col}_month"])
        df_cl[f"gc3m_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_cl[f"{col}_gc3m"] / df_cl[f"{col}_d24"])
        df_cl[f"pl_cal_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_cl[f"{col}_pl_cal"] / df_cl[f"{col}_dmid"])
        df_cl[f"pl_temp_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_cl[f"{col}_pl_temp"] / df_cl[f"{col}_dmid"])
    for k in RANK_ESTS:
        df_cl[f"top1_mismatch_{k}_pct"] = 100.0 * df_cl[f"top1_mismatch_{k}"]
    return df_cl


def summarize_k12_test(name: str, vals: np.ndarray, unit: str, direction: str) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    p_sf, n_pos, k = dj.exact_sign_flip_pvalue(v)
    p_wx = dj.wilcoxon_pvalue(v)
    n_neg = int(np.sum(v < 0.0))
    wins = n_pos if direction == "positive" else n_neg
    return {
        "test_id": name,
        "unit": unit,
        "expected_direction": direction,
        "k_clusters": k,
        "mean": round(float(np.mean(v)), 6),
        "sd": round(float(np.std(v, ddof=1)), 6),
        "median": round(float(np.median(v)), 6),
        "min": round(float(np.min(v)), 6),
        "max": round(float(np.max(v)), 6),
        "wins_k12": f"{wins}/{k}",
        "exact_sign_flip_p": round(p_sf, 8),
        "exact_wilcoxon_p": round(p_wx, 8),
    }


def main():
    t_start = time.time()
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    proto_dir = PROJECT_ROOT / "protocol"
    res_dir = PROJECT_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    proto = verify_protocol_lock(proto_dir)
    print(f"Verified locked v2 protocol SHA-256: {proto['_verified_sha256']}", flush=True)

    dscale = cfg.get("open_meteo_elevation_downscaling", "default_90m_dem")
    sfx = "_rawgrid" if dscale == "raw_grid" else ""
    day_mode = cfg.get("day_definition", "local_solar")
    print(f"Day definition: {day_mode} | Open-Meteo downscaling: {dscale}", flush=True)

    df_sites = pd.read_csv(raw_dir / f"site_catalog_48{sfx}.csv")
    df_sp_primary = pd.read_csv(proc_dir / "pathogens_species_primary.csv")
    df_sp_allrec = pd.read_csv(proc_dir / "pathogens_all_valid_records.csv")
    era5 = np.load(raw_dir / f"era5_hourly_48sites_1995_2024{sfx}.npz", allow_pickle=False)
    temp_c100_all = era5["temp_c100"]

    dates = pd.date_range(cfg["weather_start_date"], cfg["weather_end_date"], freq="D")

    def site_window(sidx_: int, lon_: float, mode_: str):
        c100_i, dates_i, off_i = dj.to_daily_windows(temp_c100_all[sidx_], lon_, dates, mode=mode_)
        return c100_i, dates_i, dates_i.year.to_numpy(), dates_i.month.to_numpy(), np.ones(len(dates_i), dtype=bool), off_i

    held_sites = df_sites[df_sites["split"] == "held_out"].copy().reset_index(drop=True)
    held_sp_check = df_sp_primary[df_sp_primary["pathogen_split"] == "held_out"].copy().reset_index(drop=True)
    assert sorted(held_sites["cluster_id"].unique().tolist()) == proto["two_way_disjoint_split"]["held_out_clusters"]
    assert len(held_sp_check) == proto["two_way_disjoint_split"]["held_out_n_species"]
    sp_sha = hashlib.sha256("\n".join(sorted(held_sp_check["species_clean"].tolist())).encode("utf-8")).hexdigest()
    assert sp_sha == proto["two_way_disjoint_split"]["held_out_species_list_sha256"]

    pl_p = proto["pilot_calibrated_parton_logan_params"]
    pl_cal = (float(pl_p["a_lag_hours_after_noon"]), float(pl_p["b_lag_hours_after_sunrise"]), float(pl_p["c_nighttime_decay"]))
    pl_tp = pl_p["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))
    pl_def = (1.86, -0.17, 2.20)

    primary_keys = set(zip(df_sp_primary["species_clean"], df_sp_primary["process"]))
    is_primary_rec = df_sp_allrec.apply(lambda r: (r["species_clean"], r["process"]) in primary_keys, axis=1).to_numpy()
    is_held_rec = (df_sp_allrec["pathogen_split"] == "held_out").to_numpy()
    is_prim_held = is_primary_rec & is_held_rec

    idx_primary_held = np.where(is_prim_held)[0]
    assert len(idx_primary_held) == len(held_sp_check)
    idx_inf_held = np.where(is_prim_held & (df_sp_allrec["process"].to_numpy() != "GC"))[0]
    idx_in_only = np.where(is_prim_held & (df_sp_allrec["process"].to_numpy() == "IN"))[0]
    idx_sg_only = np.where(is_prim_held & (df_sp_allrec["process"].to_numpy() == "SG"))[0]
    idx_gc_held = np.where(is_prim_held & (df_sp_allrec["process"].to_numpy() == "GC"))[0]
    idx_fungi_held = np.where(is_prim_held & (df_sp_allrec["classification"].to_numpy() == "fungi"))[0]
    idx_oomy_held = np.where(is_prim_held & (df_sp_allrec["classification"].to_numpy() == "oomycete"))[0]
    idx_all474 = np.where(is_primary_rec)[0]
    idx_all736 = np.arange(len(df_sp_allrec))
    held_sp = df_sp_allrec.iloc[idx_primary_held].reset_index(drop=True)

    idx_sites = held_sites["site_index"].to_numpy(dtype=int)
    t_lo = float(np.floor(temp_c100_all[idx_sites].min() / 100.0) - 2.0)
    t_hi = float(np.ceil(temp_c100_all[idx_sites].max() / 100.0) + 2.0)
    print(f"Pass 1 (a=1.0, {day_mode}): exact LUT for 736 curves over [{t_lo}, {t_hi}] C ...", flush=True)
    lut_a1, i_lo = build_exact_lut(t_lo, t_hi, df_sp_allrec, a=1.0)

    sens_keys = (
        "Primary_TwoWay_HeldOut_a1", "Infection_Cycle_Processes_Only", "Infection_IN_Only",
        "SporeGermination_SG_Only", "Axenic_Culture_GC_Only", "Fungi_Only_HeldOut",
        "Oomycetes_Only_HeldOut", "Growing_Season_WarmHalfYear", "All_474_Species_FullCommunity",
        "All_736_SpeciesProcess_Records", "Generalized_Smooth_Beta_a2", "UTC_DayBoundary_v1Compat",
    )
    buckets: Dict[str, List[dict]] = {k: [] for k in sens_keys}
    n_sp_h = len(idx_primary_held)
    sp_acc = {
        k: np.zeros(n_sp_h, dtype=np.float64)
        for k in (
            "hourly_sum", "dmid_abs_err", "d24_abs_err", "month_abs_err", "gc3_abs_err",
            "gc24_abs_err", "qref_abs_err", "gc3m_abs_err", "pl_temp_abs_err", "pl_cal_abs_err",
            "quad_mae_day_gc3", "active_sites", "rev_dmid", "rev_month", "rev_gc3", "rev_gc3m",
            "cool_bias_d24", "cool_n", "warm_bias_d24", "warm_n",
        )
    }

    long_rows: List[pd.DataFrame] = []
    # Compact site x year x heldout_species annual arrays for independent reviewer auditability
    ann_export = {k: np.empty((len(held_sites), 30, n_sp_h), dtype=np.float32) for k in TREND_ESTS}

    for i_s, (_, srow) in enumerate(held_sites.iterrows(), start=1):
        sidx = int(srow["site_index"])
        lat = float(srow["req_lat"])
        lon = float(srow["req_lon"])
        base_meta = {
            "site_id": srow["site_id"], "site_name": srow["site_name"], "cluster_id": srow["cluster_id"],
            "continent": srow["continent"], "regime": srow["regime"], "crop": srow["crop"],
            "lat": lat, "abs_lat": abs(lat), "lon": lon, "abs_lon": abs(lon), "elevation_m": float(srow["elevation_m"]),
        }
        c100_i, dates_i, years, months, all_days, off_i = site_window(sidx, lon, day_mode)
        base_meta["utc_offset_applied_h"] = off_i

        est_map, climate, d_tmin, d_tmax, d_t24, d_dtr, d_var, d_mu3, d_asym, d_frontal = compute_site_daily_matrices(
            c100_i, lat, dates_i, lut_a1, i_lo, pl_cal, pl_def, pl_temp
        )
        pre_full = precompute_site_summaries(
            est_map, d_tmin, d_tmax, d_t24, d_dtr, d_var, d_mu3, d_asym, d_frontal,
            years, all_days, df_sp_allrec, 1.0, climate, compute_h5=True,
        )

        row_p, ps = extract_subset_row(pre_full, df_sp_allrec, idx_primary_held, full_diag=True)
        buckets["Primary_TwoWay_HeldOut_a1"].append({**base_meta, **climate, **row_p})

        for k in TREND_ESTS:
            ann_export[k][i_s - 1] = pre_full["ann_means"][k][:, idx_primary_held].astype(np.float32)

        # Export site x all 474 primary species for Stage 10 host-restricted ranking
        _, ps_all = extract_subset_row(pre_full, df_sp_allrec, idx_all474, full_diag=True)
        _sp_meta = df_sp_allrec.iloc[idx_all474]
        long_rows.append(pd.DataFrame({
            "site_id": srow["site_id"], "cluster_id": srow["cluster_id"],
            "species_clean": _sp_meta["species_clean"].to_numpy(),
            "genus": _sp_meta["genus"].to_numpy(),
            "process": _sp_meta["process"].to_numpy(),
            "pathogen_split": _sp_meta["pathogen_split"].to_numpy(),
            **{f"mean_{k}": ps_all[f"mean_{k}"] for k in ("hourly", "dmid", "d24", "month", "gc3", "gc24", "qref", "gc3m", "pl_temp", "pl_cal")},
            "active": ps_all["active"],
        }))

        sp_acc["hourly_sum"] += ps["mean_hourly"]
        for k in ("dmid", "d24", "month", "gc3", "gc24", "qref", "gc3m", "pl_temp", "pl_cal"):
            sp_acc[f"{k}_abs_err"] += np.abs(ps[f"mean_{k}"] - ps["mean_hourly"])
        sp_acc["quad_mae_day_gc3"] += ps["quad_mae_day_gc3"]
        sp_acc["active_sites"] += ps["active"].astype(float)
        sp_acc["rev_dmid"] += ps["rev_dmid"].astype(float)
        sp_acc["rev_month"] += ps["rev_month"].astype(float)
        sp_acc["rev_gc3"] += ps["rev_gc3"].astype(float)
        sp_acc["rev_gc3m"] += ps["rev_gc3m"].astype(float)
        if climate["mean_temp_c"] < 15.0:
            sp_acc["cool_bias_d24"] += (ps["mean_hourly"] - ps["mean_d24"])
            sp_acc["cool_n"] += 1.0
        if climate["mean_temp_c"] > 23.0:
            sp_acc["warm_bias_d24"] += (ps["mean_hourly"] - ps["mean_d24"])
            sp_acc["warm_n"] += 1.0

        for label, s_idx in [
            ("Infection_Cycle_Processes_Only", idx_inf_held),
            ("Infection_IN_Only", idx_in_only),
            ("SporeGermination_SG_Only", idx_sg_only),
            ("Axenic_Culture_GC_Only", idx_gc_held),
            ("Fungi_Only_HeldOut", idx_fungi_held),
            ("Oomycetes_Only_HeldOut", idx_oomy_held),
            ("All_474_Species_FullCommunity", idx_all474),
            ("All_736_SpeciesProcess_Records", idx_all736),
        ]:
            r_sub, _ = extract_subset_row(pre_full, df_sp_allrec, s_idx, full_diag=False)
            buckets[label].append({**base_meta, **climate, **r_sub})

        if lat > 23.5:
            gs_mask = (months >= 5) & (months <= 10)
            pre_gs = precompute_site_summaries(
                est_map, d_tmin, d_tmax, d_t24, d_dtr, d_var, d_mu3, d_asym, d_frontal,
                years, gs_mask, df_sp_allrec, 1.0, climate, compute_h5=False,
            )
            r_gs, _ = extract_subset_row(pre_gs, df_sp_allrec, idx_primary_held, full_diag=False)
        elif lat < -23.5:
            gs_mask = (months >= 11) | (months <= 4)
            pre_gs = precompute_site_summaries(
                est_map, d_tmin, d_tmax, d_t24, d_dtr, d_var, d_mu3, d_asym, d_frontal,
                years, gs_mask, df_sp_allrec, 1.0, climate, compute_h5=False,
            )
            r_gs, _ = extract_subset_row(pre_gs, df_sp_allrec, idx_primary_held, full_diag=False)
        else:
            r_gs = row_p
        buckets["Growing_Season_WarmHalfYear"].append({**base_meta, **climate, **r_gs})

        if i_s % 6 == 0 or i_s == len(held_sites):
            print(f"  Pass 1 progress: {i_s}/{len(held_sites)} sites ({time.time() - t_start:.1f}s)", flush=True)

    # PASS 2: Generalized smooth Beta TPC (a=2.0) + UTC day-boundary v1-compatibility sensitivity
    print("Pass 2 (a=2.0 + UTC day-boundary sensitivity) ...", flush=True)
    lut_a2, i_lo2 = build_exact_lut(t_lo, t_hi, held_sp, a=2.0)
    lut_a1_h = lut_a1[:, idx_primary_held]
    idx_all_h = np.arange(len(held_sp))
    for i_s, (_, srow) in enumerate(held_sites.iterrows(), start=1):
        sidx = int(srow["site_index"])
        lat = float(srow["req_lat"])
        lon = float(srow["req_lon"])
        base_meta = {
            "site_id": srow["site_id"], "site_name": srow["site_name"], "cluster_id": srow["cluster_id"],
            "continent": srow["continent"], "regime": srow["regime"], "crop": srow["crop"],
            "lat": lat, "abs_lat": abs(lat), "lon": lon, "abs_lon": abs(lon), "elevation_m": float(srow["elevation_m"]),
        }
        # a=2.0 local_solar
        c100_i, dates_i, years_i, _, all_d_i, off_i = site_window(sidx, lon, day_mode)
        est_a2, clim_a2, dmn, dmx, d24, ddr, dv, dm3, da, df = compute_site_daily_matrices(
            c100_i, lat, dates_i, lut_a2, i_lo2, pl_cal, pl_def, pl_temp
        )
        pre_a2 = precompute_site_summaries(est_a2, dmn, dmx, d24, ddr, dv, dm3, da, df, years_i, all_d_i, held_sp, 2.0, clim_a2, compute_h5=False)
        r_a2, _ = extract_subset_row(pre_a2, held_sp, idx_all_h, full_diag=False)
        buckets["Generalized_Smooth_Beta_a2"].append({**base_meta, "utc_offset_applied_h": off_i, **clim_a2, **r_a2})

        # a=1.0 UTC day-boundary sensitivity
        c100_u, dates_u, years_u, _, all_d_u, off_u = site_window(sidx, lon, "utc")
        est_u, clim_u, dmn, dmx, d24, ddr, dv, dm3, da, df = compute_site_daily_matrices(
            c100_u, lat, dates_u, lut_a1_h, i_lo, pl_cal, pl_def, pl_temp
        )
        pre_u = precompute_site_summaries(est_u, dmn, dmx, d24, ddr, dv, dm3, da, df, years_u, all_d_u, held_sp, 1.0, clim_u, compute_h5=False)
        r_u, _ = extract_subset_row(pre_u, held_sp, idx_all_h, full_diag=False)
        buckets["UTC_DayBoundary_v1Compat"].append({**base_meta, "utc_offset_applied_h": off_u, **clim_u, **r_u})

        if i_s % 12 == 0 or i_s == len(held_sites):
            print(f"  Pass 2 progress: {i_s}/{len(held_sites)} sites ({time.time() - t_start:.1f}s)", flush=True)

    pd.concat(long_rows, ignore_index=True).to_csv(
        res_dir / "site_species_means_long.csv", index=False, lineterminator="\n", float_format="%.7f"
    )
    np.savez_compressed(
        res_dir / "site_species_annual_30yr.npz",
        site_ids=held_sites["site_id"].to_numpy(),
        species_clean=held_sp["species_clean"].to_numpy(),
        years=np.arange(1995, 2025, dtype=np.int32),
        **ann_export,
    )

    df_site = pd.DataFrame(buckets["Primary_TwoWay_HeldOut_a1"])
    for base, col in (("30yr", "mae_30yr"), ("yrbyyr", "mae_yrbyyr")):
        df_site[f"gc3_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3"] / df_site[f"{col}_dmid"])
        df_site[f"gc3_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3"] / df_site[f"{col}_d24"])
        df_site[f"gc3m_red_{base}_vs_d24_pct"] = 100.0 * (1.0 - df_site[f"{col}_gc3m"] / df_site[f"{col}_d24"])
        df_site[f"pl_cal_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_pl_cal"] / df_site[f"{col}_dmid"])
        df_site[f"pl_temp_red_{base}_vs_dmid_pct"] = 100.0 * (1.0 - df_site[f"{col}_pl_temp"] / df_site[f"{col}_dmid"])
    df_cl = aggregate_to_k12(df_site)

    # Save species summary
    n_sites_f = float(len(held_sites))
    df_sp_out = held_sp.copy()
    df_sp_out["mean_hourly_suitability_36sites"] = sp_acc["hourly_sum"] / n_sites_f
    for k in ("dmid", "d24", "month", "gc3", "gc24", "qref", "gc3m", "pl_temp", "pl_cal"):
        df_sp_out[f"mae_30yr_{k}"] = sp_acc[f"{k}_abs_err"] / n_sites_f
    df_sp_out["quad_mae_day_gc3"] = sp_acc["quad_mae_day_gc3"] / n_sites_f
    df_sp_out["gc3_red_30yr_vs_dmid_pct"] = 100.0 * (1.0 - df_sp_out["mae_30yr_gc3"] / np.maximum(df_sp_out["mae_30yr_dmid"], 1e-12))
    df_sp_out["active_sites_count"] = sp_acc["active_sites"].astype(int)
    for k in ("dmid", "month", "gc3", "gc3m"):
        df_sp_out[f"trend_rev_{k}_pct"] = np.where(sp_acc["active_sites"] > 0, 100.0 * sp_acc[f"rev_{k}"] / sp_acc["active_sites"], np.nan)
    df_sp_out["mean_cool_site_bias_d24"] = np.where(sp_acc["cool_n"] > 0, sp_acc["cool_bias_d24"] / sp_acc["cool_n"], np.nan)
    df_sp_out["mean_warm_site_bias_d24"] = np.where(sp_acc["warm_n"] > 0, sp_acc["warm_bias_d24"] / sp_acc["warm_n"], np.nan)

    tests = [
        summarize_k12_test("H1_strict_convex_minus_concave_bias_d24", df_cl["strict_sign_reversal_contrast_d24"].to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H1_strict_convex_days_underestimation_d24", df_cl["bias_strict_convex_d24"].to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H1_strict_concave_days_overestimation_d24", df_cl["bias_strict_concave_d24"].to_numpy(), "suitability units", "negative"),
        summarize_k12_test("H1_mean_only_convex_minus_concave_d24", df_cl["sign_reversal_contrast_d24"].to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H2_trend_mae_reduction_gc3_vs_dmid", (df_cl["trend_mae_dmid"] - df_cl["trend_mae_gc3"]).to_numpy(), "suitability/decade", "positive"),
        summarize_k12_test("H2_trend_mae_reduction_gc3_vs_month", (df_cl["trend_mae_month"] - df_cl["trend_mae_gc3"]).to_numpy(), "suitability/decade", "positive"),
        summarize_k12_test("H2_trend_mae_reduction_gc3m_vs_d24", (df_cl["trend_mae_d24"] - df_cl["trend_mae_gc3m"]).to_numpy(), "suitability/decade", "positive"),
        summarize_k12_test("H2_trend_rev_active_reduction_gc3_vs_dmid", (df_cl["trend_rev_active_dmid_pct"] - df_cl["trend_rev_active_gc3_pct"]).to_numpy(), "percentage points", "positive"),
        summarize_k12_test("H2_trend_rev_active_reduction_gc3_vs_month", (df_cl["trend_rev_active_month_pct"] - df_cl["trend_rev_active_gc3_pct"]).to_numpy(), "percentage points", "positive"),
        summarize_k12_test("H2_trend_rev_prac005_reduction_gc3_vs_dmid", (df_cl["trend_rev_prac005_dmid_pct"] - df_cl["trend_rev_prac005_gc3_pct"]).to_numpy(), "percentage points", "positive"),
        summarize_k12_test("H3_host_agnostic_rank_err_red_gc3_vs_dmid", (df_cl["mean_abs_rank_err_dmid"] - df_cl["mean_abs_rank_err_gc3"]).to_numpy(), "rank positions", "positive"),
        summarize_k12_test("H4_mae_30yr_reduction_gc3_vs_dmid", (df_cl["mae_30yr_dmid"] - df_cl["mae_30yr_gc3"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_30yr_reduction_gc3_vs_d24", (df_cl["mae_30yr_d24"] - df_cl["mae_30yr_gc3"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_yrbyyr_reduction_gc3_vs_dmid", (df_cl["mae_yrbyyr_dmid"] - df_cl["mae_yrbyyr_gc3"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_yrbyyr_reduction_gc3m_vs_d24", (df_cl["mae_yrbyyr_d24"] - df_cl["mae_yrbyyr_gc3m"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_day_rmse_reduction_gc3_vs_dmid", (df_cl["rmse_day_dmid"] - df_cl["rmse_day_gc3"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_30yr_pl_temp_minus_gc3", (df_cl["mae_30yr_gc3"] - df_cl["mae_30yr_pl_temp"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_30yr_pl_cal_minus_gc3", (df_cl["mae_30yr_gc3"] - df_cl["mae_30yr_pl_cal"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_mae_yrbyyr_pl_cal_minus_gc3", (df_cl["mae_yrbyyr_gc3"] - df_cl["mae_yrbyyr_pl_cal"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_day_rmse_pl_cal_minus_gc3", (df_cl["rmse_day_gc3"] - df_cl["rmse_day_pl_cal"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H4_day_rmse_gc3m_minus_gc3", (df_cl["rmse_day_gc3"] - df_cl["rmse_day_gc3m"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H5_gc3_day_rmse_high_vs_low_asym", (df_cl["gc3_rmse_high_asym"] - df_cl["gc3_rmse_low_asym"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H5_gc3_day_rmse_frontal_vs_nonfrontal", (df_cl["gc3_rmse_frontal"] - df_cl["gc3_rmse_nonfrontal"]).to_numpy(), "suitability units", "positive"),
        summarize_k12_test("H5_gc3_quad_day_mae_steno_vs_eury", (df_cl["gc3_quad_day_mae_steno"] - df_cl["gc3_quad_day_mae_eury"]).to_numpy(), "suitability units", "positive"),
    ]
    df_tests = pd.DataFrame(tests)

    sens_meta = [
        ("Primary_TwoWay_HeldOut_a1", len(idx_primary_held), 1.0, False, day_mode),
        ("UTC_DayBoundary_v1Compat", len(idx_primary_held), 1.0, False, "utc"),
        ("Generalized_Smooth_Beta_a2", len(idx_primary_held), 2.0, False, day_mode),
        ("Infection_Cycle_Processes_Only", len(idx_inf_held), 1.0, False, day_mode),
        ("Infection_IN_Only", len(idx_in_only), 1.0, False, day_mode),
        ("SporeGermination_SG_Only", len(idx_sg_only), 1.0, False, day_mode),
        ("Axenic_Culture_GC_Only", len(idx_gc_held), 1.0, False, day_mode),
        ("Fungi_Only_HeldOut", len(idx_fungi_held), 1.0, False, day_mode),
        ("Oomycetes_Only_HeldOut", len(idx_oomy_held), 1.0, False, day_mode),
        ("Growing_Season_WarmHalfYear", len(idx_primary_held), 1.0, True, day_mode),
        ("All_474_Species_FullCommunity", len(idx_all474), 1.0, False, day_mode),
        ("All_736_SpeciesProcess_Records", len(idx_all736), 1.0, False, day_mode),
    ]
    sens_rows = []
    for label, n_c, a_s, gs, dmod in sens_meta:
        ss = pd.DataFrame(buckets[label])
        sc = aggregate_to_k12(ss)
        p_h1, w_h1, _ = dj.exact_sign_flip_pvalue(sc["strict_sign_reversal_contrast_d24"].to_numpy())
        p_h4, w_h4, _ = dj.exact_sign_flip_pvalue((sc["mae_yrbyyr_dmid"] - sc["mae_yrbyyr_gc3"]).to_numpy())
        p_h2, w_h2, _ = dj.exact_sign_flip_pvalue((sc["trend_mae_dmid"] - sc["trend_mae_gc3"]).to_numpy())
        sens_rows.append({
            "sensitivity_case": label, "n_curves": int(n_c), "beta_a": a_s,
            "growing_season_only": bool(gs), "day_definition": dmod,
            "h1_strict_contrast": round(float(sc["strict_sign_reversal_contrast_d24"].mean()), 6),
            "h1_wins_k12": f"{w_h1}/12", "h1_p": round(p_h1, 8),
            "mae_30yr_month": round(float(sc["mae_30yr_month"].mean()), 6),
            "mae_30yr_dmid": round(float(sc["mae_30yr_dmid"].mean()), 6),
            "mae_30yr_d24": round(float(sc["mae_30yr_d24"].mean()), 6),
            "mae_30yr_gc3": round(float(sc["mae_30yr_gc3"].mean()), 6),
            "mae_30yr_gc3m": round(float(sc["mae_30yr_gc3m"].mean()), 6),
            "mae_30yr_pl_temp": round(float(sc["mae_30yr_pl_temp"].mean()), 6),
            "mae_30yr_pl_cal": round(float(sc["mae_30yr_pl_cal"].mean()), 6),
            "mae_yrbyyr_dmid": round(float(sc["mae_yrbyyr_dmid"].mean()), 6),
            "mae_yrbyyr_gc3": round(float(sc["mae_yrbyyr_gc3"].mean()), 6),
            "mae_yrbyyr_gc3m": round(float(sc["mae_yrbyyr_gc3m"].mean()), 6),
            "mae_yrbyyr_pl_cal": round(float(sc["mae_yrbyyr_pl_cal"].mean()), 6),
            "gc3_red_yrbyyr_vs_dmid_pct": round(float(100.0 * (1.0 - sc["mae_yrbyyr_gc3"].mean() / sc["mae_yrbyyr_dmid"].mean())), 2),
            "pl_cal_red_yrbyyr_vs_dmid_pct": round(float(100.0 * (1.0 - sc["mae_yrbyyr_pl_cal"].mean() / sc["mae_yrbyyr_dmid"].mean())), 2),
            "h4_wins_k12": f"{w_h4}/12", "h4_p": round(p_h4, 8),
            "trend_rev_active_month_pct": round(float(sc["trend_rev_active_month_pct"].mean()), 2),
            "trend_rev_active_dmid_pct": round(float(sc["trend_rev_active_dmid_pct"].mean()), 2),
            "trend_rev_active_gc3_pct": round(float(sc["trend_rev_active_gc3_pct"].mean()), 2),
            "trend_rev_active_gc3m_pct": round(float(sc["trend_rev_active_gc3m_pct"].mean()), 2),
            "h2_wins_k12": f"{w_h2}/12", "h2_p": round(p_h2, 8),
        })
    df_sens = pd.DataFrame(sens_rows)

    # Correlations & UTC-artifact check
    r_temp_bias, p_temp_bias = stats.pearsonr(df_cl["mean_temp_c"], df_cl["signed_bias_d24"])
    r_lat_bias, p_lat_bias = stats.pearsonr(df_cl["abs_lat"], df_cl["signed_bias_d24"])
    r_asym_lon_v2, p_asym_lon_v2 = stats.pearsonr(df_site["abs_lon"], df_site["mean_diurnal_asym_c"])
    df_site_utc = pd.DataFrame(buckets["UTC_DayBoundary_v1Compat"])
    r_asym_lon_utc, p_asym_lon_utc = stats.pearsonr(df_site_utc["abs_lon"], df_site_utc["mean_diurnal_asym_c"])

    # Pooled trend reversal counts & rates across all 36 sites
    pooled_revs = {}
    for mname, ncol in (("active", "n_active_species"), ("sig_ols", "n_sig_ols_species"), ("sig_hac", "n_sig_hac_species"), ("prac005", "n_prac005_species")):
        denom = int(df_site[ncol].sum())
        pooled_revs[mname] = {"denom": denom}
        for k in ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal"):
            num = int(df_site[f"n_rev_{mname}_{k}"].sum())
            pooled_revs[mname][k] = {"count": num, "pooled_pct": round(100.0 * num / max(denom, 1), 3),
                                     "cluster_mean_pct": round(float(df_cl[f"trend_rev_{mname}_{k}_pct"].mean()), 3)}

    pl_wins_36 = int((df_site["mae_30yr_pl_cal"] < df_site["mae_30yr_gc3"]).sum())
    gc3_wins_36 = int((df_site["mae_30yr_gc3"] < df_site["mae_30yr_pl_cal"]).sum())
    gc3_win_sites = df_site.loc[df_site["mae_30yr_gc3"] < df_site["mae_30yr_pl_cal"], ["site_id", "cluster_id", "lon", "mean_diurnal_asym_c", "mae_30yr_gc3", "mae_30yr_pl_cal"]].to_dict("records")

    headline = {
        "protocol_version": proto["protocol_version"],
        "protocol_sha256": proto["_verified_sha256"],
        "day_definition": day_mode,
        "open_meteo_downscaling": dscale,
        "n_clusters_held_out": int(len(df_cl)),
        "n_sites_held_out": int(len(df_site)),
        "n_species_held_out": int(len(held_sp)),
        "pl_calibrated_params": {"a_lag": pl_cal[0], "b_lag": pl_cal[1], "c_decay": pl_cal[2]},
        "pl_temp_calibrated_params": {"a_lag": pl_temp[0], "b_lag": pl_temp[1], "c_decay": pl_temp[2]},
        "utc_artifact_diagnostic": {
            "r_asym_vs_abslon_utc": round(float(r_asym_lon_utc), 4),
            "p_asym_vs_abslon_utc": round(float(p_asym_lon_utc), 5),
            "r_asym_vs_abslon_local_solar": round(float(r_asym_lon_v2), 4),
            "p_asym_vs_abslon_local_solar": round(float(p_asym_lon_v2), 5),
            "mean_dtr_utc_c": round(float(df_site_utc["mean_dtr_c"].mean()), 3),
            "mean_dtr_local_solar_c": round(float(df_site["mean_dtr_c"].mean()), 3),
            "mean_asym_utc_c": round(float(df_site_utc["mean_diurnal_asym_c"].mean()), 3),
            "mean_asym_local_solar_c": round(float(df_site["mean_diurnal_asym_c"].mean()), 3),
        },
        "k12_mean_hourly_temp_rmse_c": {
            "cosine_14h30": round(float(df_cl["temp_rmse_cosine_c"].mean()), 4),
            "pl_def": round(float(df_cl["temp_rmse_pl_def_c"].mean()), 4),
            "pl_temp": round(float(df_cl["temp_rmse_pl_temp_c"].mean()), 4),
            "pl_cal": round(float(df_cl["temp_rmse_pl_cal_c"].mean()), 4),
        },
        "k12_mean_mae_30yr": {k: round(float(df_cl[f"mae_30yr_{k}"].mean()), 6) for k in EST_NAMES},
        "k12_mean_mae_yrbyyr": {k: round(float(df_cl[f"mae_yrbyyr_{k}"].mean()), 6) for k in EST_NAMES},
        "k12_mean_mae_day": {k: round(float(df_cl[f"mae_day_{k}"].mean()), 6) for k in EST_NAMES},
        "k12_mean_rmse_day": {k: round(float(df_cl[f"rmse_day_{k}"].mean()), 6) for k in EST_NAMES},
        "k12_daily_quadrature_vs_waveform": {
            "quad_mae_day_gc3_vs_qref": round(float(df_cl["quad_mae_day_gc3"].mean()), 6),
            "quad_rmse_day_gc3_vs_qref": round(float(df_cl["quad_rmse_day_gc3"].mean()), 6),
            "quad_p95_day_gc3_vs_qref": round(float(df_cl["quad_p95_day_gc3"].mean()), 6),
            "wave_mae_day_qref_vs_hourly": round(float(df_cl["wave_mae_day_qref"].mean()), 6),
            "wave_rmse_day_qref_vs_hourly": round(float(df_cl["wave_rmse_day_qref"].mean()), 6),
            "quad_wave_cov": round(float(df_cl["quad_wave_cov_gc3"].mean()), 6),
        },
        "k12_h1_4regime_summary": {
            "strict_convex_bias": round(float(df_cl["bias_strict_convex_d24"].mean()), 6),
            "strict_concave_bias": round(float(df_cl["bias_strict_concave_d24"].mean()), 6),
            "strict_contrast": round(float(df_cl["strict_sign_reversal_contrast_d24"].mean()), 6),
            "inflection_cross_bias": round(float(df_cl["bias_inflection_cross_d24"].mean()), 6),
            "cardinal_cross_bias": round(float(df_cl["bias_cardinal_cross_d24"].mean()), 6),
            "frac_strict_convex_pct": round(float(df_cl["frac_strict_convex_pct"].mean()), 2),
            "frac_strict_concave_pct": round(float(df_cl["frac_strict_concave_pct"].mean()), 2),
            "frac_inflection_cross_pct": round(float(df_cl["frac_inflection_cross_pct"].mean()), 2),
            "frac_cardinal_cross_pct": round(float(df_cl["frac_cardinal_cross_pct"].mean()), 2),
            "sign_agree_strict_convex_pct": round(float(df_cl["sign_agree_strict_convex_pct"].mean()), 2),
            "sign_agree_strict_concave_pct": round(float(df_cl["sign_agree_strict_concave_pct"].mean()), 2),
            "sign_agree_inflection_cross_pct": round(float(df_cl["sign_agree_inflection_cross_pct"].mean()), 2),
            "r_th1_sine_vs_obs": round(float(df_cl["r_th1_sine_vs_obs"].mean()), 4),
            "r_th1_var_vs_obs": round(float(df_cl["r_th1_var_vs_obs"].mean()), 4),
            "r_th1_var3_vs_obs": round(float(df_cl["r_th1_var3_vs_obs"].mean()), 4),
            "r_temp_vs_bias": round(float(r_temp_bias), 4),
            "p_temp_vs_bias": round(float(p_temp_bias), 5),
            "r_abslat_vs_bias": round(float(r_lat_bias), 4),
            "p_abslat_vs_bias": round(float(p_lat_bias), 5),
        },
        "k12_h2_trend_summary": {
            "mean_abs_hourly_trend_per_dec": round(float(df_cl["mean_abs_hourly_trend"].mean()), 6),
            "r_eq6_trend_bias_vs_obs": round(float(df_cl["r_eq6_trend_bias_vs_obs"].mean()), 4),
            "trend_mae": {k: round(float(df_cl[f"trend_mae_{k}"].mean()), 6) for k in ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")},
            "rel_trend_mae_pct": {k: round(float(df_cl[f"rel_trend_mae_{k}_pct"].mean()), 2) for k in ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")},
            "pooled_and_cluster_reversals": pooled_revs,
        },
        "pl_cal_vs_gc3_site_wins": {"pl_cal_wins": pl_wins_36, "gc3_wins": gc3_wins_36, "gc3_win_sites": gc3_win_sites},
        "runtime_seconds": round(time.time() - t_start, 2),
    }

    df_site.to_csv(res_dir / "site_summary_36.csv", index=False, lineterminator="\n")
    df_cl.to_csv(res_dir / "cluster_summary_k12.csv", index=False, lineterminator="\n")
    df_sp_out.to_csv(res_dir / "species_summary_heldout.csv", index=False, lineterminator="\n")
    df_tests.to_csv(res_dir / "hypothesis_tests_k12.csv", index=False, lineterminator="\n")
    df_sens.to_csv(res_dir / "sensitivity_audits.csv", index=False, lineterminator="\n")
    (res_dir / "headline_summary.json").write_text(json.dumps(headline, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== v2 LOCKED VALIDATION HEADLINE ===", flush=True)
    print(json.dumps(headline, indent=2), flush=True)
    print(f"\nCompleted v2 validation in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
