"""Stage 12 (NCC / Nature Food Kill-Test Pilot):
Multi-Model CMIP6 HighResMIP (6 GCMs, 1985-2014 vs 2021-2050 SSP5-8.5) future warming Delta-risk
evaluation on HOST-RESTRICTED crop pathogens across all K=12 held-out agroclimatic clusters.

Directly answers the decisive NCC / Nature Food Go/No-Go question from both external reviews:
  1. On future warming projections Delta_r = r(2021-2050) - r(1985-2014), how often do Monthly-mean
     and Daily-mean projections invert the sign of future pathogen suitability change relative to
     sub-daily quadrature (GC3-M / Parton-Logan)?
  2. Does the aggregation bias (Monthly/Daily vs GC3-M/PL) survive multi-GCM consensus (>=5/6 GCMs),
     and how large is aggregation bias relative to inter-GCM structural uncertainty (SD across 6 GCMs)?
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

dj = import_module("02_diurnal_jensen_lib")
val = import_module("04_locked_external_validation")

URL = "https://climate-api.open-meteo.com/v1/climate"
MODELS = ["CMCC_CM2_VHR4", "FGOALS_f3_H", "HiRAM_SIT_HR", "MRI_AGCM3_2_S", "MPI_ESM1_2_XR", "NICAM16_8S"]
HEADERS = {"User-Agent": "USDA-ARS-Research/1.0 (mailto:ezekiel.ahn@usda.gov)"}


def main():
    t0 = time.time()
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_p = proto["pilot_calibrated_parton_logan_params"]
    pl_cal = (float(pl_p["a_lag_hours_after_noon"]), float(pl_p["b_lag_hours_after_sunrise"]), float(pl_p["c_nighttime_decay"]))
    pl_tp = pl_p["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))

    host_map = json.loads((PROJECT_ROOT / "code" / "host_crop_map.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(PROJECT_ROOT / "results" / "host" / "host_match_audit.csv")
    ok = ev[(ev["crop"].fillna("") != "") & (ev["n_records"] >= 2)]
    sp_crops = ok.groupby("species_clean")["crop"].apply(set).to_dict()

    df_sp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pathogens_species_primary.csv")
    df_sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    held_rep = df_sites[df_sites["split"] == "held_out"].groupby("cluster_id", sort=True).first().reset_index()

    lut, i_lo = val.build_exact_lut(-55.0, 62.0, df_sp, a=1.0)
    n_grid = lut.shape[0]
    to_idx = lambda a: np.clip(np.round(a * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
    nodes3 = dj.gauss_chebyshev_nodes(3)

    out_dir = PROJECT_ROOT / "results" / "cmip6_killtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = PROJECT_ROOT / "scratch" / "cmip6_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = []
    for _, srow in held_rep.iterrows():
        cl_id = srow["cluster_id"]
        crops = set(host_map["cluster_crops"].get(cl_id, []))
        cand_mask = df_sp["species_clean"].map(lambda s: bool(sp_crops.get(s, set()) & crops)).to_numpy()
        cand_idx = np.where(cand_mask)[0]
        if len(cand_idx) == 0:
            continue
        lut_c = lut[:, cand_idx]
        sp_names = df_sp["species_clean"].iloc[cand_idx].to_numpy()
        sp_procs = df_sp["process"].iloc[cand_idx].to_numpy()
        lat = float(srow["req_lat"])

        cfile = cache_dir / f"{cl_id}.json"
        if cfile.exists():
            d = json.loads(cfile.read_text(encoding="utf-8"))
        else:
            d = None
            for attempt in range(8):
                r = requests.get(
                    URL,
                    params={
                        "latitude": lat,
                        "longitude": float(srow["req_lon"]),
                        "start_date": "1985-01-01",
                        "end_date": "2050-12-31",
                        "models": ",".join(MODELS),
                        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
                    },
                    headers=HEADERS,
                    timeout=60,
                )
                if r.status_code == 429 or r.status_code >= 500:
                    wait = 20 * (attempt + 1)
                    print(f"  [{cl_id}] HTTP {r.status_code}, waiting {wait}s ...", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                d = r.json()["daily"]
                cfile.write_text(json.dumps(d), encoding="utf-8")
                time.sleep(6.0)
                break
            assert d is not None, f"Failed CMIP6 fetch for {cl_id}"
        dt = pd.to_datetime(d["time"])
        yrs = dt.year.to_numpy()
        mos = dt.month.to_numpy()
        doy = dt.dayofyear.to_numpy(dtype=np.float64)
        hist_m = (yrs >= 1985) & (yrs <= 2014)
        fut_m = (yrs >= 2021) & (yrs <= 2050)

        # Store Delta_r per (model, estimator, species)
        deltas = {est: [] for est in ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")}
        hist_ref = []
        d_tmean_gcm = []
        d_dtr_gcm = []

        for mname in MODELS:
            tm = np.asarray(d[f"temperature_2m_mean_{mname}"], dtype=np.float64)
            tx = np.asarray(d[f"temperature_2m_max_{mname}"], dtype=np.float64)
            tn = np.asarray(d[f"temperature_2m_min_{mname}"], dtype=np.float64)
            if np.isnan(tm).any() or np.isnan(tx).any() or np.isnan(tn).any():
                continue
            tmid = 0.5 * (tn + tx)
            dtr = np.maximum(tx - tn, 0.0)
            d_tmean_gcm.append(float(tm[fut_m].mean() - tm[hist_m].mean()))
            d_dtr_gcm.append(float(dtr[fut_m].mean() - dtr[hist_m].mean()))

            # Monthly mean temperature for hist & fut
            ym = (yrs - 1985) * 12 + (mos - 1)
            mt = np.empty_like(tm)
            for code in range(int(ym.max()) + 1):
                msk = ym == code
                if np.any(msk):
                    mt[msk] = tm[msk].mean()

            # Evaluate only on hist_m | fut_m
            keep = hist_m | fut_m
            hk = hist_m[keep]
            fk = fut_m[keep]
            tn_k, tx_k, tm_k, tmid_k, dtr_k, mt_k, doy_k = tn[keep], tx[keep], tm[keep], tmid[keep], dtr[keep], mt[keep], doy[keep]

            r_mon = lut_c[to_idx(mt_k)]
            r_dmid = lut_c[to_idx(tmid_k)]
            r_d24 = lut_c[to_idx(tm_k)]
            rn = [lut_c[to_idx(tmid_k + 0.5 * dtr_k * nd)] for nd in nodes3]
            r_gc3 = (rn[0] + rn[1] + rn[2]) * np.float32(1.0 / 3.0)
            w1, w2, w3 = dj.gc3_mean_anchored_weights(tn_k, tx_k, tm_k)
            r_gc3m = w1.astype(np.float32)[:, None] * rn[0] + w2.astype(np.float32)[:, None] * rn[1] + w3.astype(np.float32)[:, None] * rn[2]
            r_pl_t = val.lut_mean_k(lut_c, to_idx(dj.parton_logan_hourly_profile(tn_k, tx_k, lat, doy_k, *pl_temp)))
            r_pl_c = val.lut_mean_k(lut_c, to_idx(dj.parton_logan_hourly_profile(tn_k, tx_k, lat, doy_k, *pl_cal)))

            hist_ref.append(r_gc3m[hk].mean(axis=0, dtype=np.float64))
            for est, mat in [("month", r_mon), ("dmid", r_dmid), ("d24", r_d24), ("gc3", r_gc3), ("gc3m", r_gc3m), ("pl_temp", r_pl_t), ("pl_cal", r_pl_c)]:
                deltas[est].append(mat[fk].mean(axis=0, dtype=np.float64) - mat[hk].mean(axis=0, dtype=np.float64))

        # Ensemble stats across 6 GCMs per host-restricted pathogen at this cluster
        ref_arr = np.vstack(deltas["gc3m"])  # (n_gcm, n_cand)
        pl_arr = np.vstack(deltas["pl_temp"])
        mon_arr = np.vstack(deltas["month"])
        d24_arr = np.vstack(deltas["d24"])
        dmid_arr = np.vstack(deltas["dmid"])
        gc3_arr = np.vstack(deltas["gc3"])
        hist_mean = np.vstack(hist_ref).mean(axis=0)

        for j in range(len(cand_idx)):
            if hist_mean[j] < 0.01:
                continue
            ens_ref = float(ref_arr[:, j].mean())
            sd_gcm = float(ref_arr[:, j].std(ddof=1))
            ens_mon = float(mon_arr[:, j].mean())
            ens_d24 = float(d24_arr[:, j].mean())
            ens_dmid = float(dmid_arr[:, j].mean())
            ens_pl = float(pl_arr[:, j].mean())
            ens_gc3 = float(gc3_arr[:, j].mean())
            # GCM consensus on sign of ref_arr and sign reversal vs monthly / d24
            ref_sign = 1 if ens_ref >= 0 else -1
            n_gcm_agree_ref = int(np.sum(np.sign(ref_arr[:, j]) == ref_sign))
            n_gcm_rev_mon = int(np.sum(np.sign(mon_arr[:, j]) != np.sign(ref_arr[:, j])))
            n_gcm_rev_d24 = int(np.sum(np.sign(d24_arr[:, j]) != np.sign(ref_arr[:, j])))
            n_gcm_rev_pl = int(np.sum(np.sign(pl_arr[:, j]) != np.sign(ref_arr[:, j])))
            pair_rows.append({
                "cluster_id": cl_id, "site_id": srow["site_id"], "crops": ";".join(sorted(crops)),
                "species_clean": sp_names[j], "process": sp_procs[j],
                "hist_suitability_gc3m": round(float(hist_mean[j]), 5),
                "dT_ens_c": round(float(np.mean(d_tmean_gcm)), 3),
                "dDTR_ens_c": round(float(np.mean(d_dtr_gcm)), 3),
                "delta_gc3m_ens": round(ens_ref, 6),
                "delta_pl_temp_ens": round(ens_pl, 6),
                "delta_gc3_ens": round(ens_gc3, 6),
                "delta_d24_ens": round(ens_d24, 6),
                "delta_dmid_ens": round(ens_dmid, 6),
                "delta_month_ens": round(ens_mon, 6),
                "inter_gcm_sd_gc3m": round(sd_gcm, 6),
                "abs_bias_month_vs_gc3m": round(abs(ens_mon - ens_ref), 6),
                "abs_bias_d24_vs_gc3m": round(abs(ens_d24 - ens_ref), 6),
                "abs_bias_pl_vs_gc3m": round(abs(ens_pl - ens_ref), 6),
                "bias_to_gcm_sd_month": round(abs(ens_mon - ens_ref) / max(sd_gcm, 1e-6), 3),
                "bias_to_gcm_sd_d24": round(abs(ens_d24 - ens_ref) / max(sd_gcm, 1e-6), 3),
                "n_gcm_agree_ref_sign": n_gcm_agree_ref,
                "n_gcm_rev_month": n_gcm_rev_mon,
                "n_gcm_rev_d24": n_gcm_rev_d24,
                "n_gcm_rev_pl_vs_gc3m": n_gcm_rev_pl,
                "ens_sign_rev_month": int(np.sign(ens_mon) != np.sign(ens_ref)),
                "ens_sign_rev_d24": int(np.sign(ens_d24) != np.sign(ens_ref)),
                "ens_sign_rev_dmid": int(np.sign(ens_dmid) != np.sign(ens_ref)),
                "ens_sign_rev_pl_vs_gc3m": int(np.sign(ens_pl) != np.sign(ens_ref)),
                "ens_sign_rev_month_vs_pl": int(np.sign(ens_mon) != np.sign(ens_pl)),
            })
        print(f"  CMIP6 {cl_id:30s} ({len(cand_idx)} host cands) | dT={np.mean(d_tmean_gcm):+.2f}C, dDTR={np.mean(d_dtr_gcm):+.2f}C", flush=True)

    df_p = pd.DataFrame(pair_rows)
    df_p.to_csv(out_dir / "cmip6_host_restricted_pairs.csv", index=False, lineterminator="\n")

    # Summary statistics (overall & for meaningful |Delta| >= 0.01 & consensus >= 5/6 GCMs)
    strong = df_p[(df_p["delta_gc3m_ens"].abs() >= 0.01) & (df_p["n_gcm_agree_ref_sign"] >= 5)]
    inf_only = df_p[df_p["process"] != "GC"]
    summary = {
        "n_models": len(MODELS), "models": MODELS,
        "periods": "1985-2014 vs 2021-2050 (CMIP6 HighResMIP SSP5-8.5)",
        "n_host_restricted_active_pairs": len(df_p),
        "n_strong_consensus_pairs_absDelta_ge_0.01_and_5of6GCM": len(strong),
        "all_active_pairs": {
            "mean_abs_delta_gc3m": round(float(df_p["delta_gc3m_ens"].abs().mean()), 5),
            "mean_inter_gcm_sd": round(float(df_p["inter_gcm_sd_gc3m"].mean()), 5),
            "mean_abs_bias_month_vs_gc3m": round(float(df_p["abs_bias_month_vs_gc3m"].mean()), 5),
            "mean_abs_bias_d24_vs_gc3m": round(float(df_p["abs_bias_d24_vs_gc3m"].mean()), 5),
            "mean_abs_bias_pl_vs_gc3m": round(float(df_p["abs_bias_pl_vs_gc3m"].mean()), 5),
            "median_bias_to_gcm_sd_month": round(float(df_p["bias_to_gcm_sd_month"].median()), 3),
            "pct_pairs_month_bias_gt_gcm_sd": round(100.0 * float((df_p["bias_to_gcm_sd_month"] > 1.0).mean()), 2),
            "pct_pairs_d24_bias_gt_gcm_sd": round(100.0 * float((df_p["bias_to_gcm_sd_d24"] > 1.0).mean()), 2),
            "ens_sign_rev_month_vs_gc3m_pct": round(100.0 * float(df_p["ens_sign_rev_month"].mean()), 2),
            "ens_sign_rev_d24_vs_gc3m_pct": round(100.0 * float(df_p["ens_sign_rev_d24"].mean()), 2),
            "ens_sign_rev_dmid_vs_gc3m_pct": round(100.0 * float(df_p["ens_sign_rev_dmid"].mean()), 2),
            "ens_sign_rev_month_vs_pl_pct": round(100.0 * float(df_p["ens_sign_rev_month_vs_pl"].mean()), 2),
            "ens_sign_rev_pl_vs_gc3m_pct": round(100.0 * float(df_p["ens_sign_rev_pl_vs_gc3m"].mean()), 2),
            "consensus_5of6_rev_month_pct": round(100.0 * float((df_p["n_gcm_rev_month"] >= 5).mean()), 2),
            "consensus_5of6_rev_d24_pct": round(100.0 * float((df_p["n_gcm_rev_d24"] >= 5).mean()), 2),
        },
        "strong_consensus_pairs": {
            "n": len(strong),
            "ens_sign_rev_month_pct": round(100.0 * float(strong["ens_sign_rev_month"].mean()), 2) if len(strong) else None,
            "ens_sign_rev_d24_pct": round(100.0 * float(strong["ens_sign_rev_d24"].mean()), 2) if len(strong) else None,
            "pct_month_bias_gt_gcm_sd": round(100.0 * float((strong["bias_to_gcm_sd_month"] > 1.0).mean()), 2) if len(strong) else None,
        },
        "infection_processes_only": {
            "n": len(inf_only),
            "ens_sign_rev_month_pct": round(100.0 * float(inf_only["ens_sign_rev_month"].mean()), 2) if len(inf_only) else None,
            "ens_sign_rev_d24_pct": round(100.0 * float(inf_only["ens_sign_rev_d24"].mean()), 2) if len(inf_only) else None,
            "pct_month_bias_gt_gcm_sd": round(100.0 * float((inf_only["bias_to_gcm_sd_month"] > 1.0).mean()), 2) if len(inf_only) else None,
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "cmip6_killtest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\n=== CMIP6 6-GCM HOST-RESTRICTED KILL-TEST SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
