"""Stage 3-4 (v2, post-external-review): Pilot calibration of continuous Parton-Logan parameters
on local mean-solar days and local LF SHA-256 pre-analysis protocol lock (v2).

Strictly restricted to:
  - 4 Pilot Agroclimatic Clusters (12 sites)
  - Pilot Pathogen Genera (97 species / 49 genera)
Zero access to held-out clusters or held-out pathogen genera during calibration.

v2 upgrades addressing independent external reviews:
  1. Local mean-solar day windows (UTC + round(lon/15) h) replacing v1 UTC calendar days.
  2. Continuous v2 Parton-Logan nocturnal decay duration nl_eff = (24 - t_ss) + t_min_h.
  3. Dual pilot calibration:
       - PL_temp: calibrated directly on hourly temperature waveform RMSE (C) across 12 pilot sites
                  (zero pathogen data used).
       - PL_risk: calibrated on daily thermal-suitability RMSE across 12 pilot sites x 97 pilot species.
  4. Reports pilot hourly temperature RMSE (C) for Cosine, PL_default, PL_temp, and PL_risk.
  5. Records superseded v1 UTC protocol SHA-256 alongside new v2 LF SHA-256 lock.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
from scipy import optimize
from importlib import import_module

dj = import_module("02_diurnal_jensen_lib")

V1_UTC_PROTOCOL_SHA256 = "38e7f49f9cb21791dfc843b6a0624acf98b1a66dde22c7ca74ef129e522be19a"


def build_exact_lut(t_min_grid: float, t_max_grid: float, sp_df: pd.DataFrame, a: float = 1.0) -> Tuple[np.ndarray, float]:
    n_grid = int(round((t_max_grid - t_min_grid) * 100.0)) + 1
    temps = t_min_grid + np.arange(n_grid, dtype=np.float64) * 0.01
    tmins = sp_df["t_min"].to_numpy(dtype=np.float64)[None, :]
    topts = sp_df["t_opt"].to_numpy(dtype=np.float64)[None, :]
    tmaxs = sp_df["t_max"].to_numpy(dtype=np.float64)[None, :]
    lut = dj.beta_tpc(temps[:, None], tmins, topts, tmaxs, a=a)
    return lut, t_min_grid


def main():
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    proto_dir = PROJECT_ROOT / "protocol"
    proto_dir.mkdir(parents=True, exist_ok=True)

    dscale = cfg.get("open_meteo_elevation_downscaling", "default_90m_dem")
    sfx = "_rawgrid" if dscale == "raw_grid" else ""
    day_mode = cfg.get("day_definition", "local_solar")

    df_sites = pd.read_csv(raw_dir / f"site_catalog_48{sfx}.csv")
    df_sp = pd.read_csv(proc_dir / "pathogens_species_primary.csv")
    audit = json.loads((proc_dir / "harmonization_audit.json").read_text(encoding="utf-8"))

    pilot_sites = df_sites[df_sites["split"] == "pilot"].copy().reset_index(drop=True)
    held_sites = df_sites[df_sites["split"] == "held_out"].copy().reset_index(drop=True)
    pilot_sp = df_sp[df_sp["pathogen_split"] == "pilot"].copy().reset_index(drop=True)
    held_sp = df_sp[df_sp["pathogen_split"] == "held_out"].copy().reset_index(drop=True)

    assert len(set(pilot_sites["cluster_id"]) & set(held_sites["cluster_id"])) == 0
    assert len(set(pilot_sp["genus"]) & set(held_sp["genus"])) == 0

    era5 = np.load(raw_dir / f"era5_hourly_48sites_1995_2024{sfx}.npz", allow_pickle=False)
    temp_c100_all = era5["temp_c100"]

    pilot_indices = pilot_sites["site_index"].to_numpy(dtype=int)
    pilot_c100 = temp_c100_all[pilot_indices, :]
    n_sites_p, n_hours_raw = pilot_c100.shape
    n_days_raw = n_hours_raw // 24

    dates = pd.date_range(cfg["weather_start_date"], cfg["weather_end_date"], freq="D")
    assert len(dates) == n_days_raw
    lons_p = pilot_sites["req_lon"].to_numpy(dtype=np.float64)
    lats_p = pilot_sites["req_lat"].to_numpy(dtype=np.float64)
    site_days = [dj.to_daily_windows(pilot_c100[i], lons_p[i], dates, mode=day_mode) for i in range(n_sites_p)]
    print(f"Day definition: {day_mode} | downscaling: {dscale} | pilot solar offsets (h): {[sd[2] for sd in site_days]}")

    t_lo = float(np.floor(pilot_c100.min() / 100.0) - 2.0)
    t_hi = float(np.ceil(pilot_c100.max() / 100.0) + 2.0)
    lut_pilot, t0 = build_exact_lut(t_lo, t_hi, pilot_sp, a=float(cfg["beta_shape_a_primary"]))

    day_sub_list = []
    doy_list = []
    n_hours_list = []
    pilot_hourly_sub = []
    pilot_day_tmin = []
    pilot_day_tmax = []
    pilot_day_t24 = []
    pilot_true_daily_sub = []
    pilot_true_mean_all = []
    pilot_gc3_mean_all = []
    pilot_gc3m_mean_all = []
    pilot_dmid_mean_all = []
    pilot_d24_mean_all = []

    tmins_p = pilot_sp["t_min"].to_numpy(dtype=np.float64)[None, :]
    topts_p = pilot_sp["t_opt"].to_numpy(dtype=np.float64)[None, :]
    tmaxs_p = pilot_sp["t_max"].to_numpy(dtype=np.float64)[None, :]

    for i in range(n_sites_p):
        c100_i, dates_i, _ = site_days[i]
        arr = c100_i.reshape(-1, 24)
        n_days_i = arr.shape[0]
        n_hours_i = arr.size
        day_sub = np.arange(0, n_days_i, 3)
        day_sub_list.append(day_sub)
        doy_list.append(dates_i.dayofyear.to_numpy(dtype=np.float64))
        n_hours_list.append(n_hours_i)

        idx_lut = arr - int(round(t0 * 100.0))
        counts = np.bincount(idx_lut.ravel(), minlength=lut_pilot.shape[0]).astype(np.float64)
        pilot_true_mean_all.append((counts @ lut_pilot) / float(n_hours_i))

        sub_idx = idx_lut[day_sub]
        sub_true = np.empty((len(day_sub), len(pilot_sp)), dtype=np.float64)
        for j0 in range(0, len(day_sub), 400):
            j1 = min(j0 + 400, len(day_sub))
            sub_true[j0:j1] = lut_pilot[sub_idx[j0:j1]].mean(axis=1)
        pilot_true_daily_sub.append(sub_true)

        t_c = arr.astype(np.float64) / 100.0
        pilot_hourly_sub.append(t_c[day_sub])
        dmin = t_c.min(axis=1)
        dmax = t_c.max(axis=1)
        dt24 = t_c.mean(axis=1)
        pilot_day_tmin.append(dmin)
        pilot_day_tmax.append(dmax)
        pilot_day_t24.append(dt24)

        dmid = 0.5 * (dmin + dmax)
        pilot_dmid_mean_all.append(dj.beta_tpc(dmid[:, None], tmins_p, topts_p, tmaxs_p, a=1.0).mean(axis=0))
        pilot_d24_mean_all.append(dj.beta_tpc(dt24[:, None], tmins_p, topts_p, tmaxs_p, a=1.0).mean(axis=0))
        nodes3 = dj.gauss_chebyshev_nodes(3)
        r_nodes = [dj.beta_tpc((dmid + 0.5 * (dmax - dmin) * nd)[:, None], tmins_p, topts_p, tmaxs_p, a=1.0) for nd in nodes3]
        pilot_gc3_mean_all.append((r_nodes[0] + r_nodes[1] + r_nodes[2]).mean(axis=0) / 3.0)
        w1, w2, w3 = dj.gc3_mean_anchored_weights(dmin, dmax, dt24)
        pilot_gc3m_mean_all.append((w1[:, None] * r_nodes[0] + w2[:, None] * r_nodes[1] + w3[:, None] * r_nodes[2]).mean(axis=0))

    # ------------------------------------------------------------------
    # Objective A: Pure hourly temperature waveform RMSE (C) across 12 pilot sites
    # (evaluates physical diurnal wave fidelity independently of any pathogen TPC)
    # ------------------------------------------------------------------
    def pl_temp_objective(params: np.ndarray) -> float:
        a_lag, b_lag, c_decay = float(params[0]), float(params[1]), float(params[2])
        if not (0.2 <= a_lag <= 4.5 and -2.0 <= b_lag <= 2.5 and 0.4 <= c_decay <= 6.0):
            return 1e6
        sq_sum = 0.0
        n_tot = 0
        for i in range(n_sites_p):
            ds = day_sub_list[i]
            t_pl = dj.parton_logan_hourly_profile(
                pilot_day_tmin[i][ds], pilot_day_tmax[i][ds], lats_p[i], doy_list[i][ds],
                a_lag=a_lag, b_lag=b_lag, c_decay=c_decay,
            )
            diff = t_pl - pilot_hourly_sub[i]
            sq_sum += float(np.sum(diff * diff))
            n_tot += diff.size
        return float(np.sqrt(sq_sum / n_tot))

    # Symmetric cosine hourly temperature RMSE (peak at 14:30 solar time, phase-matched)
    cos_sq = 0.0
    cos_n = 0
    hrs_vec = np.arange(24, dtype=np.float64) + 0.5
    cos_wave_unit = 0.5 * (1.0 + np.cos(2.0 * np.pi * (hrs_vec - 14.5) / 24.0))[None, :]
    for i in range(n_sites_p):
        ds = day_sub_list[i]
        t_cos = pilot_day_tmin[i][ds][:, None] + (pilot_day_tmax[i][ds] - pilot_day_tmin[i][ds])[:, None] * cos_wave_unit
        diff = t_cos - pilot_hourly_sub[i]
        cos_sq += float(np.sum(diff * diff))
        cos_n += diff.size
    temp_rmse_cosine = float(np.sqrt(cos_sq / cos_n))

    default_params = np.array([1.86, -0.17, 2.20], dtype=np.float64)
    temp_rmse_default = pl_temp_objective(default_params)

    best_pt = default_params.copy()
    best_vt = temp_rmse_default
    for a_g in (1.2, 2.0, 2.8):
        for b_g in (-0.8, 0.0, 0.8):
            for c_g in (1.5, 2.5, 3.8):
                cand = np.array([a_g, b_g, c_g], dtype=np.float64)
                v = pl_temp_objective(cand)
                if v < best_vt:
                    best_vt, best_pt = v, cand
    opt_t = optimize.minimize(pl_temp_objective, best_pt, method="Nelder-Mead", options={"maxiter": 80, "xatol": 1e-2, "fatol": 1e-4})
    cal_t_a, cal_t_b, cal_t_c = [round(float(x), 4) for x in opt_t.x]
    temp_rmse_cal_t = float(opt_t.fun)
    print(f"Pilot Temp-RMSE (C): Cosine={temp_rmse_cosine:.4f} | PL_default={temp_rmse_default:.4f} | "
          f"PL_temp({cal_t_a}, {cal_t_b}, {cal_t_c})={temp_rmse_cal_t:.4f}")

    # ------------------------------------------------------------------
    # Objective B: Daily thermal-suitability RMSE across 12 pilot sites x 97 pilot species
    # ------------------------------------------------------------------
    def pl_risk_objective(params: np.ndarray) -> float:
        a_lag, b_lag, c_decay = float(params[0]), float(params[1]), float(params[2])
        if not (0.2 <= a_lag <= 4.5 and -2.0 <= b_lag <= 2.5 and 0.4 <= c_decay <= 6.0):
            return 1e6
        sq_err_sum = 0.0
        n_tot = 0
        for i in range(n_sites_p):
            ds = day_sub_list[i]
            t_pl = dj.parton_logan_hourly_profile(
                pilot_day_tmin[i][ds], pilot_day_tmax[i][ds], lats_p[i], doy_list[i][ds],
                a_lag=a_lag, b_lag=b_lag, c_decay=c_decay,
            )
            idx_pl = np.clip(np.round((t_pl - t0) * 100.0).astype(np.int32), 0, lut_pilot.shape[0] - 1)
            est_sub = np.empty_like(pilot_true_daily_sub[i])
            for j0 in range(0, len(ds), 400):
                j1 = min(j0 + 400, len(ds))
                est_sub[j0:j1] = lut_pilot[idx_pl[j0:j1]].mean(axis=1)
            diff = est_sub - pilot_true_daily_sub[i]
            sq_err_sum += float(np.sum(diff * diff))
            n_tot += diff.size
        return float(np.sqrt(sq_err_sum / n_tot))

    rmse_default = pl_risk_objective(default_params)
    rmse_temp_cal_on_risk = pl_risk_objective(np.array([cal_t_a, cal_t_b, cal_t_c]))
    best_p = default_params.copy()
    best_v = rmse_default
    for a_g in (1.2, 2.0, 2.8):
        for b_g in (-0.8, 0.0, 0.8):
            for c_g in (1.5, 2.5, 3.8):
                cand = np.array([a_g, b_g, c_g], dtype=np.float64)
                val = pl_risk_objective(cand)
                if val < best_v:
                    best_v, best_p = val, cand
    opt = optimize.minimize(pl_risk_objective, best_p, method="Nelder-Mead", options={"maxiter": 60, "xatol": 1e-2, "fatol": 1e-5})
    cal_a, cal_b, cal_c = [round(float(x), 4) for x in opt.x]
    rmse_cal = float(opt.fun)
    temp_rmse_cal_r = pl_temp_objective(np.array([cal_a, cal_b, cal_c]))
    print(f"Pilot Risk-RMSE: PL_default={rmse_default:.6f} | PL_temp={rmse_temp_cal_on_risk:.6f} | "
          f"PL_risk({cal_a}, {cal_b}, {cal_c})={rmse_cal:.6f} (temp RMSE={temp_rmse_cal_r:.4f} C)")

    # Full 30-year pilot 30yr-mean MAE check
    def eval_pl_30yr(a_l, b_l, c_d):
        out = []
        for i in range(n_sites_p):
            t_pl_full = dj.parton_logan_hourly_profile(
                pilot_day_tmin[i], pilot_day_tmax[i], lats_p[i], doy_list[i], a_lag=a_l, b_lag=b_l, c_decay=c_d
            )
            idx_pl = np.clip(np.round((t_pl_full - t0) * 100.0).astype(np.int32), 0, lut_pilot.shape[0] - 1)
            counts = np.bincount(idx_pl.ravel(), minlength=lut_pilot.shape[0]).astype(np.float64)
            out.append((counts @ lut_pilot) / float(n_hours_list[i]))
        return np.vstack(out)

    true_mat = np.vstack(pilot_true_mean_all)
    dmid_mat = np.vstack(pilot_dmid_mean_all)
    d24_mat = np.vstack(pilot_d24_mean_all)
    gc3_mat = np.vstack(pilot_gc3_mean_all)
    gc3m_mat = np.vstack(pilot_gc3m_mean_all)
    pl_def_mat = eval_pl_30yr(1.86, -0.17, 2.20)
    pl_temp_mat = eval_pl_30yr(cal_t_a, cal_t_b, cal_t_c)
    pl_risk_mat = eval_pl_30yr(cal_a, cal_b, cal_c)

    pilot_summary = {
        "pilot_mae_30yr_daily_mid": round(float(np.mean(np.abs(dmid_mat - true_mat))), 6),
        "pilot_mae_30yr_daily_true24": round(float(np.mean(np.abs(d24_mat - true_mat))), 6),
        "pilot_mae_30yr_gc3": round(float(np.mean(np.abs(gc3_mat - true_mat))), 6),
        "pilot_mae_30yr_gc3m": round(float(np.mean(np.abs(gc3m_mat - true_mat))), 6),
        "pilot_mae_30yr_pl_default": round(float(np.mean(np.abs(pl_def_mat - true_mat))), 6),
        "pilot_mae_30yr_pl_temp": round(float(np.mean(np.abs(pl_temp_mat - true_mat))), 6),
        "pilot_mae_30yr_pl_risk": round(float(np.mean(np.abs(pl_risk_mat - true_mat))), 6),
        "pilot_gc3_error_reduction_vs_dmid_pct": round(
            100.0 * (1.0 - float(np.mean(np.abs(gc3_mat - true_mat))) / float(np.mean(np.abs(dmid_mat - true_mat)))), 2
        ),
        "pilot_hourly_temp_rmse_c": {
            "cosine_14h30": round(temp_rmse_cosine, 4),
            "pl_default": round(temp_rmse_default, 4),
            "pl_temp_calibrated": round(temp_rmse_cal_t, 4),
            "pl_risk_calibrated": round(temp_rmse_cal_r, 4),
        },
        "pilot_daily_suitability_rmse": {
            "pl_default": round(rmse_default, 6),
            "pl_temp_calibrated": round(rmse_temp_cal_on_risk, 6),
            "pl_risk_calibrated": round(rmse_cal, 6),
        },
    }
    print("Pilot v2 summary:", json.dumps(pilot_summary, indent=2))

    protocol = {
        "protocol_version": "2.0_post_external_review",
        "project_id": cfg["project_id"],
        "registration_status": "locally_frozen_sha256_not_externally_registered_on_OSF",
        "superseded_v1_utc_protocol_sha256": V1_UTC_PROTOCOL_SHA256,
        "v2_revision_disclosure": (
            "Following independent external review of v1, two structural defects were corrected and refrozen as v2: "
            "(1) daily aggregation windows were changed from UTC calendar days to local mean-solar days "
            "(UTC + round(lon/15) h); (2) Parton-Logan nocturnal cooling duration was corrected to exact C^0 continuity "
            "(nl_eff = 24 - t_ss + t_min_h) and calibrated under both pure temperature-waveform RMSE (PL_temp) and "
            "daily thermal-suitability RMSE (PL_risk) strictly on the 12 pilot sites. v1 UTC results are preserved "
            "and reported alongside v2 in Supplementary Data S1."
        ),
        "random_seed": int(cfg["random_seed"]),
        "primary_tpc_model": {
            "family": "Yan-Hunt (1999) / Chaloner et al. (2020, 2021) Beta thermal performance curve",
            "shape_exponent_a": float(cfg["beta_shape_a_primary"]),
            "sensitivity_shape_exponent_a": float(cfg["beta_shape_a_sensitivity"]),
        },
        "data_sources": {
            "pathogen_cardinal_temperatures": {
                "canonical_dataset_doi": cfg["dryad_doi"],
                "source_article_doi": cfg["dryad_article_doi"],
                "source_file": cfg["togashi_filename"],
                "source_sheet": cfg["togashi_sheet_fig1"],
                "process_priority": cfg["process_priority"],
                "primary_unique_species": audit["primary_unique_species"],
                "valid_species_process_records": audit["valid_species_process_records"],
            },
            "meteorology": {
                "source": "ERA5 reanalysis hourly 2m temperature via Open-Meteo Historical Weather API",
                "date_range": [cfg["weather_start_date"], cfg["weather_end_date"]],
                "n_years": 30,
                "day_definition": day_mode,
                "open_meteo_downscaling": dscale,
                "n_clusters_total": 16,
                "n_sites_total": 48,
            },
        },
        "two_way_disjoint_split": {
            "pilot_clusters": sorted(pilot_sites["cluster_id"].unique().tolist()),
            "held_out_clusters": sorted(held_sites["cluster_id"].unique().tolist()),
            "pilot_n_sites": int(len(pilot_sites)),
            "held_out_n_sites": int(len(held_sites)),
            "min_pilot_to_heldout_distance_km": audit["weather_archive"]["min_pilot_to_heldout_separation_km"],
            "pilot_n_species": int(len(pilot_sp)),
            "held_out_n_species": int(len(held_sp)),
            "pilot_n_genera": int(pilot_sp["genus"].nunique()),
            "held_out_n_genera": int(held_sp["genus"].nunique()),
            "genus_overlap": 0,
            "held_out_species_list_sha256": hashlib.sha256(
                "\n".join(sorted(held_sp["species_clean"].tolist())).encode("utf-8")
            ).hexdigest(),
        },
        "pilot_calibrated_parton_logan_params": {
            "a_lag_hours_after_noon": cal_a,
            "b_lag_hours_after_sunrise": cal_b,
            "c_nighttime_decay": cal_c,
            "temp_calibrated_params": {"a_lag": cal_t_a, "b_lag": cal_t_b, "c_decay": cal_t_c},
            "default_literature_params": {"a_lag": 1.86, "b_lag": -0.17, "c_decay": 2.20},
            "pilot_calibration_diagnostics": pilot_summary,
        },
        "hypotheses": {
            "H1_diurnal_jensen_sign_reversal": "Exact support-contained convex vs concave sign reversal and finite-amplitude crossover diagnostics across K=12 held-out clusters.",
            "H2_asymmetric_warming_trend_bias": "30-year (1995-2024) OLS, Newey-West HAC, and Theil-Sen trend errors and sign reversals across K=12 clusters, plus empirical evaluation of the leading-order trend-bias diagnostic.",
            "H3_thermal_suitability_ranking": "Host-restricted (USDA NFC) and host-agnostic thermal-suitability ranking fidelity (Spearman rho, normalized rank error, tie-aware Top-1, Top-k Jaccard, Top-1 selection regret).",
            "H4_quadrature_and_diurnal_asymmetry": "30-year mean MAE, year-by-year annual MAE, daily RMSE/MAE, and direct daily quadrature (GC3-Qref) vs waveform (Qref-hourly) decomposition across 2-input (GC3, PL) and 3-input (GC3-M) estimators.",
            "H5_boundary_conditions": "Local mean-solar diurnal asymmetry, midnight-to-midnight frontal shifts, and stenothermal cardinal truncation boundaries.",
        },
        "inference_unit": {
            "primary_unit": "K=12 held-out agroclimatic clusters across 6 continents",
            "primary_test": "Exact two-sided paired sign-flip permutation test (2^12 = 4096 enumerations; min P = 0.00048828125)",
            "secondary_test": "Exact two-sided Wilcoxon signed-rank test across K=12 clusters",
        },
    }

    proto_bytes = (json.dumps(protocol, indent=2) + "\n").encode("utf-8")
    proto_path = proto_dir / "preanalysis_protocol.json"
    proto_path.write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()
    (proto_dir / "preanalysis_protocol.sha256").write_text(
        f"{proto_sha}  preanalysis_protocol.json\n", encoding="utf-8", newline="\n"
    )
    print(f"\nFrozen v2 protocol written to {proto_path}")
    print(f"LF SHA-256: {proto_sha}")


if __name__ == "__main__":
    main()
