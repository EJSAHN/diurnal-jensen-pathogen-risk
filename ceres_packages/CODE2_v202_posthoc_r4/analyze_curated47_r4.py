#!/usr/bin/env python3
"""CODE2 v2.0.2 Post-Hoc Curated-47 Re-Aggregation (R4 Final Panel).

Strictly non-destructive post-hoc analysis of existing CODE2 v2.0.2 8-GCM NPZ outputs
under the R4 Source-Audited Panel (PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv):
  - Retains 47 historical thermal response functions (26 IN, 21 SG) in the function-only
    cropland exposure benchmark.
  - Excludes 4 non-defensible rows: Ustilago tritici (idx 29, erroneous cross-taxon pool
    of Tilletia tritici + U. hordei), Erysiphe polygoni (idx 40), Phomopsis phaseoli
    (idx 49), and Hemileia vastatrix 10/22/32.5 (idx 50).
  - Keeps 4 function-only curves (Rhizoctonia solani idx 0, Ceratocystis fimbriata
    idx 23 [sweet potato soil black rot], Fusarium fujikuroi idx 36, Colletotrichum
    gloeosporioides idx 38) ONLY in the function-only 47-curve cropland benchmark
    (NEVER in crop-area-weighted disease rollups).
  - Primary crop-attributed rollup = 9 crops / 43 functions (24 IN, 19 SG) / 68 crop-function
    pairs (NO coffee pairs; coffee is treated separately via verified Bebber 2016 SG/AP case
    study), reported alongside annual_8crops_66pairs (excluding cacao) and GGCMI calendar
    envelope sensitivities.
  - Strictly separates IN original-source organ/stage strata from SG disease-associated
    proxy strata; NEVER merges SG proxies into aerial-organ experimental evidence.
  - Explicitly computes R4 required sensitivities: exclude idx 30 (U. hordei, unresolved
    taxon mapping), exclude idx 48 (P. philippinensis, legacy source conflict), joint
    exclusion ({30, 48}), and upper_margin < 3 C cliff exclusion ({8, 37}).
  - Reports matched Raw vs ERA5-BC common-mask comparison (intersecting saved GCM/cell/
    species/period finite, active, and strong masks), plus per-GCM hygro-thermal covariance
    Cov(r(T), g(RH)) agreement and explicit overlapping crop-harvested-area union wording.
  - Saves 1-degree global thermal AND hygro-thermal covariance maps to NPZ.
  - Refuses to write into frozen v2.0.2 OR frozen post-hoc v3 directories.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from panel_decision_utils_r4 import (
    ANNUAL_CROPS_8,
    CROPS_10,
    CROPS_9_PRIMARY,
    R4_CROP_STRATA_KEYS,
    R4_FUNC47_STRATA_KEYS,
    UNION_AREA_INTERPRETATION_TEXT,
    assert_safe_output_dir,
    build_curated_crop_hosts,
    build_stratum_masks_r4,
    cell_metric,
    load_and_validate_decision_table_r4,
    map_global_to_local_species_cols,
    now_utc,
    per_pathogen_spatial_r,
    rollup_additive,
    safe_wmean,
    save_json,
)

THERM_RAW_ESTS = (
    "month",
    "d24_gcm",
    "dmid_gcm",
    "gc3_gcm",
    "gc3m_gcm",
    "pl_gcm",
    "d24_loc",
    "gc3_loc",
    "gc3m_loc",
    "pl_loc",
)
THERM_BC_ESTS = ("month_bc", "d24_bc", "gc3_bc", "gc3m_bc", "pl_bc")
RAW_BC_PAIRS = (
    ("month", "month_bc", "month"),
    ("d24_gcm", "d24_bc", "d24"),
    ("gc3_gcm", "gc3_bc", "gc3"),
    ("gc3m_gcm", "gc3m_bc", "gc3m"),
    ("pl_gcm", "pl_bc", "pl"),
)

# Strata that receive per-GCM delta-MAE SD tracking across 8 GCMs
GCM_SD_STRATA = frozenset({
    "IN_only",
    "SG_only",
    "IN_aerial_example_3rusts",
    "SG_aerial_floral_disease_proxy",
    "sens_exclude_idx30_taxon_unresolved",
    "sens_exclude_idx48_legacy_conflict",
    "sens_exclude_idx30_and_48",
})

# Strata for 1-degree global thermal map export
MAP_STRATA = frozenset({
    "IN_only",
    "SG_only",
    "IN_aerial_example_3rusts",
    "SG_aerial_floral_disease_proxy",
})


def weighted_ens_stats(arr_gcs: np.ndarray, g_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted ensemble mean, unweighted SD (ddof=1), and valid GCM count across axis 0."""
    w = np.asarray(g_weights, dtype=np.float64)[:, None, None]
    fin = np.isfinite(arr_gcs)
    n_val = fin.sum(axis=0)
    num = np.where(fin, arr_gcs * w, 0.0).sum(axis=0, dtype=np.float64)
    den = np.where(fin, w, 0.0).sum(axis=0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ens_mean = np.where(den > 0.0, num / den, np.nan)
        mean_unw = np.where(n_val > 0, np.where(fin, arr_gcs, 0.0).sum(axis=0) / np.maximum(n_val, 1), np.nan)
        ss = np.where(fin, (arr_gcs - mean_unw[None, :, :]) ** 2, 0.0).sum(axis=0)
        sd_gcm = np.where(n_val >= 2, np.sqrt(ss / np.maximum(n_val - 1, 1)), np.nan)
    return ens_mean, sd_gcm, n_val


def strong_consensus_mask(
    ens_r3_hist: np.ndarray,
    d_r3_gcs: np.ndarray,
    ens_d_r3: np.ndarray,
    g_weights: np.ndarray,
    tau: float = 0.01,
    thresh: float = 0.75,
    min_gcms: int = 2,
    active_threshold: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CODE2 v2.0.2 active and strong-consensus masks."""
    fin_g = np.isfinite(d_r3_gcs)
    n_val = fin_g.sum(axis=0)
    active = np.isfinite(ens_r3_hist) & np.isfinite(ens_d_r3) & (ens_r3_hist >= active_threshold) & (n_val >= min_gcms)

    w = np.asarray(g_weights, dtype=np.float64)[:, None, None]
    ens_sgn = np.sign(ens_d_r3)
    agree_g = fin_g & (np.sign(d_r3_gcs) == ens_sgn[None, :, :]) & (ens_sgn[None, :, :] != 0.0)
    w_agree = np.where(agree_g, w, 0.0).sum(axis=0)
    w_tot = np.where(fin_g, w, 0.0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_agree = np.where(w_tot > 0.0, w_agree / w_tot, 0.0)
    strong = active & (np.abs(ens_d_r3) >= tau) & (frac_agree >= thresh)
    return active, strong


def collapse_by_center(arr_gcs: np.ndarray, centers: list[str], uniq_centers: list[str]) -> np.ndarray:
    """Average sibling GCMs within each modeling center FIRST."""
    out = np.full((len(uniq_centers), arr_gcs.shape[1], arr_gcs.shape[2]), np.nan, dtype=np.float64)
    for ci, ctr in enumerate(uniq_centers):
        idx = [gi for gi, c in enumerate(centers) if c == ctr]
        sub = arr_gcs[idx]
        fin = np.isfinite(sub)
        cnt = fin.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ci] = np.where(cnt > 0, np.where(fin, sub, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
    return out


def paired_arrays(*arrays: np.ndarray) -> list[np.ndarray]:
    """Apply a common finite GCM/cell/species mask BEFORE any ensemble/center averaging."""
    common = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return [np.where(common, a, np.nan) for a in arrays]


def paired_centers(arrays: list[np.ndarray], centers: list[str], unique: list[str]) -> list[np.ndarray]:
    return [collapse_by_center(a, centers, unique) for a in paired_arrays(*arrays)]


def evaluate_crop_matrix(
    r3_h_g: np.ndarray,
    d3_g: np.ndarray,
    re_h_g: np.ndarray,
    de_g: np.ndarray,
    w_cell: np.ndarray,
    g_weights: np.ndarray,
    tau: float = 0.01,
    thresh: float = 0.75,
    min_gcms: int = 2,
    active_threshold: float = 0.01,
    return_fields: bool = False,
) -> dict:
    """Matched-support metrics identical to analyze_global.evaluate_crop_matrix."""
    rh, dr, eh, de = paired_arrays(r3_h_g, d3_g, re_h_g, de_g)
    pair = np.isfinite(rh)
    h3, _, n = weighted_ens_stats(rh, g_weights)
    d3, sd, _ = weighted_ens_stats(dr, g_weights)
    he, _, _ = weighted_ens_stats(eh, g_weights)
    delta_e, _, _ = weighted_ens_stats(de, g_weights)
    observed = (n >= min_gcms) & np.isfinite(h3) & np.isfinite(d3)
    active, strong = strong_consensus_mask(h3, dr, d3, g_weights, tau, thresh, min_gcms, active_threshold)
    abs_h, abs_d = np.abs(he - h3), np.abs(delta_e - d3)
    pg_h, _, _ = weighted_ens_stats(np.abs(eh - rh), g_weights)
    pg_d, _, _ = weighted_ens_stats(np.abs(de - dr), g_weights)
    pg_rev, _, _ = weighted_ens_stats(np.where(pair, (de * dr < 0).astype(float), np.nan), g_weights)
    reversal = delta_e * d3 < 0
    valid_sd = np.isfinite(sd) & (sd > 1e-9)
    gt_sd = abs_d > sd

    out: dict = {}
    metric_specs = {
        "aw_ens_hist_mae": (abs_h, active),
        "aw_ens_delta_mae": (abs_d, active),
        "aw_pergcm_hist_mae": (pg_h, active),
        "aw_pergcm_delta_mae": (pg_d, active),
        "aw_mean_abs_delta_3hr": (np.abs(d3), active),
        "aw_mean_gcm_sd": (sd, active & valid_sd),
        "aw_sign_rev_active_pct": (100.0 * reversal, active),
        "aw_sign_rev_strong_pct": (100.0 * reversal, strong),
        "aw_within_gcm_rev_active_pct": (100.0 * pg_rev, active),
        "aw_within_gcm_rev_strong_pct": (100.0 * pg_rev, strong),
        "aw_bias_gt_gcmsd_active_pct": (100.0 * gt_sd, active & valid_sd),
        "aw_bias_gt_gcmsd_strong_pct": (100.0 * gt_sd, strong & valid_sd),
    }
    for key, (values, mask) in metric_specs.items():
        val, num, den = cell_metric(values, mask, w_cell)
        out[key], out[key + "_numerator"], out[key + "_denominator_ha"] = val, num, den

    obs_cell = np.any(observed, axis=1)
    observed_ha = float(w_cell[obs_cell].sum())
    total_ha = float(w_cell[np.isfinite(w_cell) & (w_cell > 0)].sum())
    for key, selected in [
        ("union_pct_area_any_strong_rev", np.any(strong & reversal, axis=1)),
        ("union_pct_area_any_strong_gtsd", np.any(strong & valid_sd & gt_sd, axis=1)),
        ("pct_area_has_strong_signal", np.any(strong, axis=1)),
    ]:
        num = 100.0 * float(w_cell[selected & obs_cell].sum())
        out[key] = num / observed_ha if observed_ha > 0 else float("nan")
        out[key + "_numerator"], out[key + "_denominator_ha"] = num, observed_ha

    out.update(
        eligible_observed_ha=observed_ha,
        total_host_crop_ha=total_ha,
        pct_crop_area_observed=100.0 * observed_ha / total_ha if total_ha > 0 else float("nan"),
        min_required_gcms=int(min_gcms),
        n_active_cell_sp_pairs=int(active.sum()),
        n_strong_cell_sp_pairs=int(strong.sum()),
        n_observed_cell_sp_pairs=int(observed.sum()),
        n_valid_gcm_min=int(n.min()) if n.size else 0,
        n_valid_gcm_median=float(np.median(n)) if n.size else float("nan"),
    )
    rh_r = per_pathogen_spatial_r(he, h3, active)
    rd_r = per_pathogen_spatial_r(delta_e, d3, active)
    out.update(
        spatial_r_hist_per_sp_median=rh_r[0],
        spatial_r_hist_per_sp_q25=rh_r[1],
        spatial_r_hist_per_sp_q75=rh_r[2],
        spatial_r_hist_pooled=rh_r[3],
        spatial_r_delta_per_sp_median=rd_r[0],
        spatial_r_delta_per_sp_q25=rd_r[1],
        spatial_r_delta_per_sp_q75=rd_r[2],
        spatial_r_delta_pooled=rd_r[3],
    )
    gcm_terms = [cell_metric(np.abs(de[gi] - dr[gi]), active & pair[gi], w_cell) for gi in range(len(rh))]
    gcm_maes = np.array([v[0] for v in gcm_terms])
    finite = np.isfinite(gcm_maes)
    out["sd_across_gcm_delta_mae"] = float(np.std(gcm_maes[finite], ddof=1)) if finite.sum() >= 2 else float("nan")
    if return_fields:
        out["_fields"] = dict(
            h3=h3,
            d3=d3,
            he=he,
            de=delta_e,
            sd=sd,
            active=active,
            strong=strong,
            observed=observed,
            valid_sd=valid_sd,
            n_gcms=n,
            paired_arrays=[rh, dr, eh, de],
            gcm_terms=gcm_terms,
        )
    return out


def evaluate_raw_vs_bc_common_mask(
    h3_raw: np.ndarray,
    f3_raw: np.ndarray,
    he_raw: np.ndarray,
    fe_raw: np.ndarray,
    h3_bc: np.ndarray,
    f3_bc: np.ndarray,
    he_bc: np.ndarray,
    fe_bc: np.ndarray,
    w_cell: np.ndarray,
    g_weights: np.ndarray,
    tau: float = 0.01,
    thresh: float = 0.75,
    min_gcms: int = 2,
    active_threshold: float = 0.01,
) -> dict:
    """Evaluate raw and ERA5-bias-corrected metrics on ONE IDENTICAL finite (G, C, S)
    saved-aggregate support AND the exact intersection of raw & BC active/strong masks."""
    paired = paired_arrays(h3_raw, f3_raw, he_raw, fe_raw, h3_bc, f3_bc, he_bc, fe_bc)
    hr_r, fr_r, her_r, fer_r, hr_b, fr_b, her_b, fer_b = paired
    dr_r, de_r = fr_r - hr_r, fer_r - her_r
    dr_b, de_b = fr_b - hr_b, fer_b - her_b

    h3r, _, _ = weighted_ens_stats(hr_r, g_weights)
    d3r, sdr, _ = weighted_ens_stats(dr_r, g_weights)
    her, _, _ = weighted_ens_stats(her_r, g_weights)
    der, _, _ = weighted_ens_stats(de_r, g_weights)

    h3b, _, _ = weighted_ens_stats(hr_b, g_weights)
    d3b, sdb, _ = weighted_ens_stats(dr_b, g_weights)
    heb, _, _ = weighted_ens_stats(her_b, g_weights)
    deb, _, _ = weighted_ens_stats(de_b, g_weights)

    act_r, str_r = strong_consensus_mask(h3r, dr_r, d3r, g_weights, tau, thresh, min_gcms, active_threshold)
    act_b, str_b = strong_consensus_mask(h3b, dr_b, d3b, g_weights, tau, thresh, min_gcms, active_threshold)
    common_act = act_r & act_b
    common_str = str_r & str_b

    vsd_r = np.isfinite(sdr) & (sdr > 1e-9)
    vsd_b = np.isfinite(sdb) & (sdb > 1e-9)
    common_vsd = vsd_r & vsd_b

    abs_hr, abs_dr = np.abs(her - h3r), np.abs(der - d3r)
    abs_hb, abs_db = np.abs(heb - h3b), np.abs(deb - d3b)
    rev_r, rev_b = (der * d3r < 0), (deb * d3b < 0)
    gtsd_r, gtsd_b = (abs_dr > sdr), (abs_db > sdb)

    out: dict = {
        "n_active_common": int(common_act.sum()),
        "n_active_raw_only": int((act_r & ~act_b).sum()),
        "n_active_bc_only": int((act_b & ~act_r).sum()),
        "n_strong_common": int(common_str.sum()),
        "n_strong_raw_only": int((str_r & ~str_b).sum()),
        "n_strong_bc_only": int((str_b & ~str_r).sum()),
        "total_host_crop_ha": float(w_cell[np.isfinite(w_cell) & (w_cell > 0)].sum()),
    }
    specs = {
        "raw_aw_ens_hist_mae": (abs_hr, common_act),
        "bc_aw_ens_hist_mae": (abs_hb, common_act),
        "raw_aw_ens_delta_mae": (abs_dr, common_act),
        "bc_aw_ens_delta_mae": (abs_db, common_act),
        "raw_aw_mean_abs_delta_3hr": (np.abs(d3r), common_act),
        "bc_aw_mean_abs_delta_3hr": (np.abs(d3b), common_act),
        "raw_aw_mean_gcm_sd": (sdr, common_act & common_vsd),
        "bc_aw_mean_gcm_sd": (sdb, common_act & common_vsd),
        "raw_aw_sign_rev_active_pct": (100.0 * rev_r, common_act),
        "bc_aw_sign_rev_active_pct": (100.0 * rev_b, common_act),
        "raw_aw_sign_rev_strong_pct": (100.0 * rev_r, common_str),
        "bc_aw_sign_rev_strong_pct": (100.0 * rev_b, common_str),
        "raw_aw_bias_gt_gcmsd_active_pct": (100.0 * gtsd_r, common_act & common_vsd),
        "bc_aw_bias_gt_gcmsd_active_pct": (100.0 * gtsd_b, common_act & common_vsd),
        "raw_aw_bias_gt_gcmsd_strong_pct": (100.0 * gtsd_r, common_str & common_vsd),
        "bc_aw_bias_gt_gcmsd_strong_pct": (100.0 * gtsd_b, common_str & common_vsd),
    }
    for key, (vals, mask) in specs.items():
        val, num, den = cell_metric(vals, mask, w_cell)
        out[key], out[key + "_numerator"], out[key + "_denominator_ha"] = val, num, den
    return out


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument(
        "--decision-csv",
        default=str(SCRIPT_DIR / "inputs" / "PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv"),
        help="Path to PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv (or R4-schema IDENTITY51 CSV)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to <run-dir>/analysis_curated47_r4; NEVER v2.0.2 or v3 dirs)",
    )
    ap.add_argument("--min-coverage", type=float, default=0.90)
    ap.add_argument("--min-gcm-fraction", type=float, default=0.75)
    ap.add_argument("--allow-partial", action="store_true", help="Explicit diagnostic only; no complete-run verdict.")
    args = ap.parse_args()

    if not 0.90 <= args.min_coverage <= 1.0 or not 0.0 < args.min_gcm_fraction <= 1.0:
        ap.error("min-coverage must be 0.90..1.0 (worker floor=0.90); min-gcm-fraction must be (0, 1].")

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (run_dir / "analysis_curated47_r4").resolve()
    assert_safe_output_dir(run_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    prep = json.loads((run_dir / "prepare_status.json").read_text(encoding="utf-8"))
    if prep.get("status") != "READY":
        raise RuntimeError("Run-local prepared inputs are not READY.")

    decision_csv = Path(args.decision_csv).resolve()
    worker_sp_csv = run_dir / "inputs" / "curated_51_pathogens_v2.csv"
    dec_df, dec_summary = load_and_validate_decision_table_r4(decision_csv, worker_sp_csv)
    strata_masks = build_stratum_masks_r4(dec_df)
    hosts = build_curated_crop_hosts(dec_df, CROPS_10)

    has_coffee_linked = len(hosts["coffee"]) > 0
    n_pairs_9 = dec_summary["n_retained_pairs_9crops_primary"]
    n_pairs_8 = dec_summary["n_retained_pairs_8crops_annual"]
    n_pairs_10 = dec_summary["n_retained_pairs_10crops"]
    primary_scope_label = f"primary_9crops_{n_pairs_9}pairs"
    annual8_scope_label = f"annual_8crops_{n_pairs_8}pairs"
    all10_scope_label = f"all_10crops_{n_pairs_10}pairs"

    crop_scopes = [
        (primary_scope_label, CROPS_9_PRIMARY),
        (annual8_scope_label, ANNUAL_CROPS_8),
    ]
    if has_coffee_linked:
        crop_scopes.append((all10_scope_label, CROPS_10))

    def processed(field: str) -> Path:
        path = Path(prep[field])
        if not path.is_file():
            raise FileNotFoundError(f"Prepared run input missing ({field}): {path}")
        return path

    crop = dict(np.load(processed("cropgrids_npz"), allow_pickle=False))

    done = []
    for i in range(meta["n_gcms"]):
        st_path = run_dir / "gcm_outputs" / f"task_{i:02d}_status.json"
        output = run_dir / "gcm_outputs" / f"task_{i:02d}_global_1deg_12mo.npz"
        if st_path.exists() and output.exists():
            st = json.loads(st_path.read_text(encoding="utf-8"))
            if st.get("status") == "DONE":
                done.append((i, st["source_id"], st.get("modeling_center", st["source_id"]), output))

    if not done or (len(done) != meta["n_gcms"] and not args.allow_partial):
        detail = f"Completed {len(done)}/{meta['n_gcms']} GCMs; complete set required."
        save_json(out_dir / "analyze_curated47_r4_status.json", dict(status="FAILED", detail=detail, time_utc=now_utc()))
        raise RuntimeError(detail)

    handles = [np.load(t[3], allow_pickle=False) for t in done]
    n_g = len(handles)
    names = [t[1] for t in done]
    centers = [t[2] for t in done]
    unique_centers = sorted(set(centers))
    wg = np.ones(n_g, dtype=np.float64) / n_g
    required = max(2, int(np.ceil(args.min_gcm_fraction * (n_g if args.allow_partial else meta["n_gcms"]))))
    center_required = max(2, int(np.ceil(args.min_gcm_fraction * len(unique_centers))))

    ar = handles[0]["act_r"].astype(int)
    ac = handles[0]["act_c"].astype(int)
    n_c = len(ar)
    expected_sp_list = dec_df["species_clean"].astype(str).tolist()
    for gi, h in enumerate(handles):
        if not np.array_equal(h["act_r"], ar) or not np.array_equal(h["act_c"], ac):
            raise ValueError(f"GCM crop grids differ for {names[gi]}.")
        if "species_clean" in h:
            npz_sp_names = [str(x).strip() for x in h["species_clean"].tolist()]
            if npz_sp_names != expected_sp_list:
                raise ValueError(f"NPZ species_clean mismatch in {names[gi]}!")
        elif h["annual_hist_therm_3hr"].shape[1] != 51:
            raise ValueError(f"Unexpected species axis size in {names[gi]}: {h['annual_hist_therm_3hr'].shape}")

    scenarios = json.loads(str(handles[0]["scenario_specs"].item()))
    if isinstance(scenarios, dict):
        scenarios = scenarios["scenario_specs"]
    for gi, h in enumerate(handles[1:], start=1):
        if json.loads(str(h["scenario_specs"].item())) != json.loads(str(handles[0]["scenario_specs"].item())):
            raise ValueError(f"Scenario specifications differ across workers ({names[gi]}).")

    ha = {cr: crop[f"ha_{cr}"][ar, ac].astype(np.float64) for cr in CROPS_10}
    total_10crops_ha = crop["total_10crops_ha"][ar, ac].astype(np.float64)
    total_9crops_ha = sum(ha[cr] for cr in CROPS_9_PRIMARY)
    unweighted_cells = np.ones(n_c, dtype=np.float64)

    # Index-safe jobs for BOTH annual_exact and calendar_scenario (crops with 0 retained curves are omitted)
    jobs = []
    for cr in CROPS_10:
        sp_idx = hosts[cr]
        cells = np.where(ha[cr] > 10.0)[0]
        if len(cells) and len(sp_idx):
            jobs.append(
                dict(
                    name=cr,
                    crop=cr,
                    kind="annual",
                    mode="annual_exact",
                    cells=cells,
                    species=sp_idx,
                    local_cols=sp_idx.copy(),
                    npz_n_species=51,
                )
            )
    for spec in scenarios:
        name = spec["name"]
        cr = spec["crop"]
        cells = handles[0][f"season_cells_{name}"].astype(int)
        npz_sp = handles[0][f"season_species_{name}"].astype(int)
        for gi, h in enumerate(handles[1:], start=1):
            if not np.array_equal(h[f"season_cells_{name}"], cells) or not np.array_equal(h[f"season_species_{name}"], npz_sp):
                raise ValueError(f"Scenario {name} index mismatch in {names[gi]}.")
        wanted_sp = hosts[cr]
        if not len(cells) or not len(wanted_sp):
            continue
        local_cols = map_global_to_local_species_cols(npz_sp, wanted_sp, context_label=f"calendar_scenario:{name}")
        jobs.append(
            dict(
                spec,
                mode="calendar_scenario",
                cells=cells,
                species=wanted_sp,
                local_cols=local_cols,
                npz_n_species=len(npz_sp),
            )
        )

    @lru_cache(maxsize=32)
    def stack(key: str) -> np.ndarray:
        missing = [names[i] for i, h in enumerate(handles) if key not in h]
        if missing:
            raise KeyError(f"Missing required worker key {key}: {missing}")
        return np.stack([h[key] for h in handles], axis=0)

    def load_annual_allcells(tag: str, kind: str, est: str, sp_indices: np.ndarray) -> np.ndarray:
        """Load annual_{tag}_{kind}_{est} for ALL n_c active cropland cells and selected global species indices."""
        prefix = f"annual_{tag}"
        vals = stack(f"{prefix}_{kind}_{est}").astype(np.float64)
        counts = stack(f"{prefix}_count_{est}").astype(np.float64)
        exp = stack(f"{prefix}_expected_days").astype(np.float64)
        if exp.ndim == 1:
            exp = np.broadcast_to(exp[:, None], counts.shape)
        if vals.shape[1:] != (n_c, 51) or counts.shape != (n_g, n_c):
            raise ValueError(f"Invalid annual shape for {prefix}/{est}: {vals.shape}")
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = np.where(exp > 0, counts / exp, np.nan)
        if np.any(np.isfinite(cov) & (cov > 1.0 + 1e-5)):
            raise ValueError(f"Valid counts exceed expected support: {prefix}/{est}")
        good = np.isfinite(cov) & (cov >= args.min_coverage) & (exp > 0)
        sliced = vals[:, :, sp_indices]
        return np.where(good[:, :, None], sliced, np.nan)

    def load(job: dict, tag: str, kind: str, est: str) -> np.ndarray:
        """Index-safe loader for both annual_exact (global 0..50 axis) and calendar_scenario (local col map)."""
        prefix = f"annual_{tag}" if job["mode"] == "annual_exact" else f"season_{tag}_{job['name']}"
        vals = stack(f"{prefix}_{kind}_{est}").astype(np.float64)
        counts = stack(f"{prefix}_count_{est}").astype(np.float64)
        exp = stack(f"{prefix}_expected_days").astype(np.float64)
        if exp.ndim == 1:
            exp = np.broadcast_to(exp[:, None], counts.shape)
        if job["mode"] == "annual_exact":
            if vals.shape[1:] != (n_c, 51):
                raise ValueError(f"Invalid annual shape for {prefix}/{est}: {vals.shape}")
            vals = vals[:, job["cells"], :][:, :, job["species"]]
            counts = counts[:, job["cells"]]
            exp = exp[:, job["cells"]]
        else:
            if vals.shape[1:] != (len(job["cells"]), job["npz_n_species"]):
                raise ValueError(
                    f"Invalid season shape for {prefix}/{est}: got {vals.shape[1:]}, "
                    f"expected {(len(job['cells']), job['npz_n_species'])}"
                )
            vals = vals[:, :, job["local_cols"]]
        if vals.shape[1:] != (len(job["cells"]), len(job["species"])) or counts.shape != vals.shape[:2]:
            raise ValueError(f"Post-slice shape mismatch for {prefix}/{est}: {vals.shape}")
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = np.where(exp > 0, counts / exp, np.nan)
        if np.any(np.isfinite(cov) & (cov > 1.0 + 1e-5)):
            raise ValueError(f"Valid counts exceed expected support: {prefix}/{est}")
        good = np.isfinite(cov) & (cov >= args.min_coverage) & (exp > 0)
        return np.where(good[:, :, None], vals, np.nan)

    def base_info(job: dict, ssp: str, cal: str, est: str) -> dict:
        return dict(
            scenario=job["name"],
            crop=job["crop"],
            calendar_kind=job["kind"],
            season_mode=job["mode"],
            ssp=ssp,
            cal_mode=cal,
            estimator=est,
            n_species_in_job=int(len(job["species"])),
            parent_crop_total_ha=float(ha[job["crop"]][ha[job["crop"]] > 10.0].sum()),
            calendar_available_ha=float(ha[job["crop"]][job["cells"]].sum()),
            area_interpretation=(
                "harvested crop area (R4 curated retained crop-function pairs; cross-crop rollups sum per-crop harvested areas)"
                if job["mode"] == "annual_exact"
                else "parent-crop area with calendar coverage under an alternative; not observed system area"
            ),
        )

    thermal_rows = []
    stratum_crop_rows = []
    single_rows = []
    sens_rows = []
    gcm_rows = []
    gcm_stratum_rows = []
    decomp_rows = []
    func47_rows = []
    raw_bc_crop_rows = []
    hygro_rows = []
    hygro_stratum_rows = []
    hygro_pergcm_rows = []
    era_rows = []
    era5_sampling_rows = []

    map_pack: dict = dict(
        act_r=ar.astype(np.int16),
        act_c=ac.astype(np.int16),
        gcms=np.array(names, dtype=str),
        centers=np.array(centers, dtype=str),
    )
    therm_map_acc: dict[str, dict[str, np.ndarray]] = {}
    hygro_map_acc: dict[str, dict[str, np.ndarray]] = {}

    def add_therm_map(scope: str, cal: str, ssp: str, est: str, cells: np.ndarray, fields: dict, weights: np.ndarray) -> None:
        key = f"{cal}_{ssp}_{scope}_{est}"
        if key not in therm_map_acc:
            therm_map_acc[key] = {
                k: np.zeros(n_c, dtype=np.float64)
                for k in (
                    "bias_num",
                    "delta_mae_num",
                    "gcm_sd_num",
                    "gcm_sd_ha",
                    "reversal_num",
                    "bias_gt_sd_num",
                    "eligible_ha",
                    "observed_ha",
                    "host_ha",
                )
            }
        a = therm_map_acc[key]
        active = fields["active"]
        count = active.sum(axis=1)
        good = count > 0

        def cmean(v: np.ndarray, mask_m: np.ndarray) -> np.ndarray:
            cnt_m = mask_m.sum(axis=1)
            return np.where(mask_m, v, 0.0).sum(axis=1) / np.maximum(cnt_m, 1)

        abs_d = np.abs(fields["de"] - fields["d3"])
        a["bias_num"][cells[good]] += cmean(fields["h3"] - fields["he"], active)[good] * weights[good]
        a["delta_mae_num"][cells[good]] += cmean(abs_d, active)[good] * weights[good]
        a["reversal_num"][cells[good]] += 100.0 * cmean((fields["de"] * fields["d3"] < 0).astype(float), active)[good] * weights[good]
        a["eligible_ha"][cells[good]] += weights[good]

        act_sd = active & fields["valid_sd"]
        good_sd = act_sd.sum(axis=1) > 0
        a["gcm_sd_num"][cells[good_sd]] += cmean(fields["sd"], act_sd)[good_sd] * weights[good_sd]
        a["bias_gt_sd_num"][cells[good_sd]] += 100.0 * cmean((abs_d > fields["sd"]).astype(float), act_sd)[good_sd] * weights[good_sd]
        a["gcm_sd_ha"][cells[good_sd]] += weights[good_sd]

        obs_any = np.any(fields["observed"], axis=1)
        a["observed_ha"][cells[obs_any]] += weights[obs_any]
        a["host_ha"][cells] += weights

    def add_hygro_map(scope: str, ssp: str, gate: str, cells: np.ndarray, covh: np.ndarray, covf: np.ndarray, elig: np.ndarray, weights: np.ndarray) -> None:
        key = f"hygro_{gate}_{ssp}_{scope}"
        if key not in hygro_map_acc:
            hygro_map_acc[key] = {
                k: np.zeros(n_c, dtype=np.float64)
                for k in ("cov_hist_num", "cov_fut_num", "cov_chg_num", "cov_rev_num", "eligible_ha", "cov_elig_ha", "host_ha")
            }
        a = hygro_map_acc[key]
        cnt = elig.sum(axis=1)
        good = cnt > 0
        if np.any(good):
            ch_m = np.where(elig, covh, 0.0).sum(axis=1) / np.maximum(cnt, 1)
            cf_m = np.where(elig, covf, 0.0).sum(axis=1) / np.maximum(cnt, 1)
            a["cov_hist_num"][cells[good]] += ch_m[good] * weights[good]
            a["cov_fut_num"][cells[good]] += cf_m[good] * weights[good]
            a["cov_chg_num"][cells[good]] += (cf_m[good] - ch_m[good]) * weights[good]
            a["eligible_ha"][cells[good]] += weights[good]
        elig_cov = elig & (np.abs(covh) >= 0.001) & (np.abs(covf) >= 0.001)
        cnt_cov = elig_cov.sum(axis=1)
        good_cov = cnt_cov > 0
        if np.any(good_cov):
            rev_m = 100.0 * np.where(elig_cov, (covh * covf < 0).astype(float), 0.0).sum(axis=1) / np.maximum(cnt_cov, 1)
            a["cov_rev_num"][cells[good_cov]] += rev_m[good_cov] * weights[good_cov]
            a["cov_elig_ha"][cells[good_cov]] += weights[good_cov]
        a["host_ha"][cells] += weights

    # 1. Main thermal evaluation across R4 curated crop jobs + R4 strata + function-only 47 curves
    retained_idx = np.where(strata_masks["func47_all_retained"])[0]
    sens_drop3048_mask = strata_masks["sens_exclude_idx30_and_48"]

    for cal, ests in [("raw_gcm", THERM_RAW_ESTS), ("era5_bias_corrected", THERM_BC_ESTS)]:
        for ssp in ("ssp245", "ssp585"):
            for est in ests:
                print(f"[curated47_r4] {cal} {ssp} {est}", flush=True)
                ref = "3hr_bc" if cal != "raw_gcm" else ("3hr_loc" if est.endswith("_loc") else "3hr")

                for job in jobs:
                    w = ha[job["crop"]][job["cells"]]
                    h3, f3, he, fe = paired_arrays(
                        load(job, "hist", "therm", ref),
                        load(job, ssp, "therm", ref),
                        load(job, "hist", "therm", est),
                        load(job, ssp, "therm", est),
                    )
                    d3, de = f3 - h3, fe - he
                    info = base_info(job, ssp, cal, est)
                    metric = evaluate_crop_matrix(h3, d3, he, de, w, wg, min_gcms=required, return_fields=True)
                    fields = metric.pop("_fields")
                    thermal_rows.append(dict(info, **metric))

                    if job["mode"] == "annual_exact":
                        if job["crop"] in CROPS_9_PRIMARY:
                            add_therm_map(primary_scope_label, cal, ssp, est, job["cells"], fields, w)
                        if job["crop"] in ANNUAL_CROPS_8:
                            add_therm_map(annual8_scope_label, cal, ssp, est, job["cells"], fields, w)

                        # Per-pathogen rows for curated annual crop-function pairs
                        for sj, spidx in enumerate(job["species"]):
                            vals = [a[:, :, sj : sj + 1] for a in (h3, d3, he, de)]
                            m_sp = evaluate_crop_matrix(*vals, w, wg, min_gcms=required)
                            sr = dec_df.iloc[int(spidx)]
                            single_rows.append(
                                dict(
                                    info,
                                    species_index=int(spidx),
                                    species_clean=str(sr["species_clean"]),
                                    display_name=str(sr["display_name"]),
                                    process=str(sr["process"]),
                                    process_group=str(sr["process_group"]),
                                    use_scope=str(sr["use_scope"]),
                                    aerial_in_example=bool(sr["is_aerial_in_example"]),
                                    taxon_mapping_unresolved=bool(sr["is_taxon_mapping_unresolved"]),
                                    legacy_source_conflict=bool(sr["is_legacy_source_conflict"]),
                                    author_decision=str(sr["author_decision"]),
                                    **m_sp,
                                )
                            )

                        # Exact cell-level R4 strata on annual_exact
                        for st_key in R4_CROP_STRATA_KEYS:
                            keep = strata_masks[st_key][job["species"]]
                            if not np.any(keep):
                                continue
                            want_fields = (st_key in GCM_SD_STRATA) or (st_key in MAP_STRATA)
                            ms = evaluate_crop_matrix(
                                h3[:, :, keep],
                                d3[:, :, keep],
                                he[:, :, keep],
                                de[:, :, keep],
                                w,
                                wg,
                                min_gcms=required,
                                return_fields=want_fields,
                            )
                            if want_fields:
                                sf = ms.pop("_fields")
                                if st_key in MAP_STRATA and job["crop"] in CROPS_9_PRIMARY:
                                    add_therm_map(f"stratum_{st_key}", cal, ssp, est, job["cells"], sf, w)
                                if st_key in GCM_SD_STRATA:
                                    for gi, (val_g, num_g, den_g) in enumerate(sf["gcm_terms"]):
                                        gcm_stratum_rows.append(
                                            dict(
                                                info,
                                                stratum=st_key,
                                                gcm=names[gi],
                                                modeling_center=centers[gi],
                                                aw_delta_mae=val_g,
                                                numerator=num_g,
                                                denominator_ha=den_g,
                                            )
                                        )
                            stratum_crop_rows.append(dict(info, stratum=st_key, n_species_in_stratum=int(keep.sum()), **ms))

                    for gi, (val_g, num_g, den_g) in enumerate(fields["gcm_terms"]):
                        gcm_rows.append(
                            dict(
                                info,
                                gcm=names[gi],
                                modeling_center=centers[gi],
                                aw_delta_mae=val_g,
                                numerator=num_g,
                                denominator_ha=den_g,
                            )
                        )

                    # Center equal weighting + thresholds + LOCO + error decomposition on annual_exact
                    if job["mode"] == "annual_exact":
                        ctr = paired_centers([h3, d3, he, de], centers, unique_centers)
                        mc = evaluate_crop_matrix(
                            *ctr, w, np.ones(len(unique_centers)) / len(unique_centers), min_gcms=center_required
                        )
                        sens_rows.append(dict(info, stratum="all_curated", sens_type="equal_center", **mc))

                        # Equal-center on key R4 strata & {30,48} sensitivity
                        keep_d3048 = sens_drop3048_mask[job["species"]]
                        ctr_d3048 = None
                        if np.any(keep_d3048):
                            ctr_d3048 = paired_centers([a[:, :, keep_d3048] for a in (h3, d3, he, de)], centers, unique_centers)
                            mc_d3048 = evaluate_crop_matrix(
                                *ctr_d3048, w, np.ones(len(unique_centers)) / len(unique_centers), min_gcms=center_required
                            )
                            sens_rows.append(dict(info, stratum="sens_exclude_idx30_and_48", sens_type="equal_center", **mc_d3048))

                        for eq_st in ("IN_only", "SG_only", "IN_aerial_example_3rusts", "SG_aerial_floral_disease_proxy"):
                            keep_eq = strata_masks[eq_st][job["species"]]
                            if np.any(keep_eq):
                                ctr_eq = paired_centers([a[:, :, keep_eq] for a in (h3, d3, he, de)], centers, unique_centers)
                                mc_eq = evaluate_crop_matrix(
                                    *ctr_eq, w, np.ones(len(unique_centers)) / len(unique_centers), min_gcms=center_required
                                )
                                sens_rows.append(dict(info, stratum=eq_st, sens_type="equal_center", **mc_eq))

                        if ssp == "ssp585" and cal == "raw_gcm":
                            for tau in (0.005, 0.01, 0.02):
                                for threshold in (0.667, 0.75, 0.875):
                                    mt = evaluate_crop_matrix(h3, d3, he, de, w, wg, tau=tau, thresh=threshold, min_gcms=required)
                                    sens_rows.append(
                                        dict(info, stratum="all_curated", sens_type=f"threshold_tau{tau:g}_agree{threshold:g}", **mt)
                                    )
                                    if np.any(keep_d3048):
                                        mt_d = evaluate_crop_matrix(
                                            *[a[:, :, keep_d3048] for a in (h3, d3, he, de)],
                                            w,
                                            wg,
                                            tau=tau,
                                            thresh=threshold,
                                            min_gcms=required,
                                        )
                                        sens_rows.append(
                                            dict(
                                                info,
                                                stratum="sens_exclude_idx30_and_48",
                                                sens_type=f"threshold_tau{tau:g}_agree{threshold:g}",
                                                **mt_d,
                                            )
                                        )
                            for ci, cname in enumerate(unique_centers):
                                keep_c = [x for x in range(len(unique_centers)) if x != ci]
                                if len(keep_c) >= 2:
                                    min_c = max(2, int(np.ceil(args.min_gcm_fraction * len(keep_c))))
                                    ml = evaluate_crop_matrix(
                                        *[a[keep_c] for a in ctr], w, np.ones(len(keep_c)) / len(keep_c), min_gcms=min_c
                                    )
                                    sens_rows.append(
                                        dict(info, stratum="all_curated", sens_type=f"LOCO_equal_center_drop_{cname}", **ml)
                                    )
                                    if ctr_d3048 is not None:
                                        ml_d = evaluate_crop_matrix(
                                            *[a[keep_c] for a in ctr_d3048], w, np.ones(len(keep_c)) / len(keep_c), min_gcms=min_c
                                        )
                                        sens_rows.append(
                                            dict(
                                                info,
                                                stratum="sens_exclude_idx30_and_48",
                                                sens_type=f"LOCO_equal_center_drop_{cname}",
                                                **ml_d,
                                            )
                                        )

                        # Month-minus-daily and daily-minus-3hr component MAEs (common support; non-additive)
                        if est in ("month", "month_bc"):
                            dk = "d24_gcm" if cal == "raw_gcm" else "d24_bc"
                            arrays = paired_arrays(h3, f3, he, fe, load(job, "hist", "therm", dk), load(job, ssp, "therm", dk))
                            hh, ff, mh, mf, dh, df = arrays
                            decomp_strata = [
                                ("all_curated", np.ones(len(job["species"]), dtype=bool)),
                                ("sens_exclude_idx30_and_48", keep_d3048),
                                ("IN_only", strata_masks["IN_only"][job["species"]]),
                                ("SG_only", strata_masks["SG_only"][job["species"]]),
                                ("IN_aerial_example_3rusts", strata_masks["IN_aerial_example_3rusts"][job["species"]]),
                                ("SG_aerial_floral_disease_proxy", strata_masks["SG_aerial_floral_disease_proxy"][job["species"]]),
                            ]
                            for st_lbl, k_mask in decomp_strata:
                                if not np.any(k_mask):
                                    continue
                                z = evaluate_crop_matrix(
                                    hh[:, :, k_mask],
                                    (ff - hh)[:, :, k_mask],
                                    mh[:, :, k_mask],
                                    (mf - mh)[:, :, k_mask],
                                    w,
                                    wg,
                                    min_gcms=required,
                                    return_fields=True,
                                )
                                active_m = z["_fields"]["active"]
                                dm, _, _ = weighted_ens_stats((mf - mh)[:, :, k_mask], wg)
                                dd, _, _ = weighted_ens_stats((df - dh)[:, :, k_mask], wg)
                                dr, _, _ = weighted_ens_stats((ff - hh)[:, :, k_mask], wg)
                                syn, num_s, den_s = cell_metric(np.abs(dm - dd), active_m, w)
                                diu, num_d, den_d = cell_metric(np.abs(dd - dr), active_m, w)
                                tot, num_t, den_t = cell_metric(np.abs(dm - dr), active_m, w)
                                for comp_name, val_c, num_c, den_c in [
                                    ("month_minus_3hr_total", tot, num_t, den_t),
                                    ("month_minus_daily", syn, num_s, den_s),
                                    ("daily_minus_3hr", diu, num_d, den_d),
                                ]:
                                    decomp_rows.append(
                                        dict(
                                            info,
                                            stratum=st_lbl,
                                            component=comp_name,
                                            metric=val_c,
                                            metric_numerator=num_c,
                                            metric_denominator_ha=den_c,
                                        )
                                    )

                # Function-only 47-curve cropland benchmark (separated strictly from crop-disease attribution)
                h3_47, f3_47, he_47, fe_47 = paired_arrays(
                    load_annual_allcells("hist", "therm", ref, retained_idx),
                    load_annual_allcells(ssp, "therm", ref, retained_idx),
                    load_annual_allcells("hist", "therm", est, retained_idx),
                    load_annual_allcells(ssp, "therm", est, retained_idx),
                )
                d3_47, de_47 = f3_47 - h3_47, fe_47 - he_47
                for w_label, w_vec in [
                    ("total_9crops_excl_coffee_ha", total_9crops_ha),
                    ("total_10crops_ha", total_10crops_ha),
                    ("unweighted_active_cells", unweighted_cells),
                ]:
                    for f_key in R4_FUNC47_STRATA_KEYS:
                        keep47 = strata_masks[f_key][retained_idx]
                        if not np.any(keep47):
                            continue
                        mf = evaluate_crop_matrix(
                            h3_47[:, :, keep47],
                            d3_47[:, :, keep47],
                            he_47[:, :, keep47],
                            de_47[:, :, keep47],
                            w_vec,
                            wg,
                            min_gcms=required,
                        )
                        func47_rows.append(
                            dict(
                                cal_mode=cal,
                                ssp=ssp,
                                estimator=est,
                                area_weighting=w_label,
                                func_stratum=f_key,
                                n_curves=int(keep47.sum()),
                                **mf,
                            )
                        )
                # Individual function-only rows for the 4 FUNCTION_ONLY curves (0, 23, 36, 38)
                for sj, spidx in enumerate(retained_idx):
                    sr = dec_df.iloc[int(spidx)]
                    if bool(sr["is_function_only"]):
                        m_leg = evaluate_crop_matrix(
                            h3_47[:, :, sj : sj + 1],
                            d3_47[:, :, sj : sj + 1],
                            he_47[:, :, sj : sj + 1],
                            de_47[:, :, sj : sj + 1],
                            total_9crops_ha,
                            wg,
                            min_gcms=required,
                        )
                        single_rows.append(
                            dict(
                                scenario="function_only_cropland_9crops_weight",
                                crop="FUNCTION_ONLY_NO_CROP_ATTRIBUTION",
                                calendar_kind="annual",
                                season_mode="function_only_47curves",
                                ssp=ssp,
                                cal_mode=cal,
                                estimator=est,
                                n_species_in_job=1,
                                parent_crop_total_ha=float(total_9crops_ha[total_9crops_ha > 0].sum()),
                                calendar_available_ha=float(total_9crops_ha[total_9crops_ha > 0].sum()),
                                area_interpretation="total 9-crop harvested area across active cropland cells (function-only benchmark, NOT crop-disease attribution)",
                                species_index=int(spidx),
                                species_clean=str(sr["species_clean"]),
                                display_name=str(sr["display_name"]),
                                process=str(sr["process"]),
                                process_group=str(sr["process_group"]),
                                use_scope=str(sr["use_scope"]),
                                aerial_in_example=bool(sr["is_aerial_in_example"]),
                                taxon_mapping_unresolved=bool(sr["is_taxon_mapping_unresolved"]),
                                legacy_source_conflict=bool(sr["is_legacy_source_conflict"]),
                                author_decision=str(sr["author_decision"]),
                                **m_leg,
                            )
                        )

                stack.cache_clear()

    # 2. Matched Raw vs ERA5-Bias-Corrected Common-Mask Comparison
    annual_jobs = [j for j in jobs if j["mode"] == "annual_exact"]
    common_mask_strata = (
        ("all_curated", np.ones(51, dtype=bool)),
        ("IN_only", strata_masks["IN_only"]),
        ("SG_only", strata_masks["SG_only"]),
        ("IN_aerial_example_3rusts", strata_masks["IN_aerial_example_3rusts"]),
        ("SG_aerial_floral_disease_proxy", strata_masks["SG_aerial_floral_disease_proxy"]),
        ("IN_soil_or_seedling", strata_masks["IN_soil_or_seedling"]),
        ("sens_exclude_idx30_and_48", strata_masks["sens_exclude_idx30_and_48"]),
    )
    for ssp in ("ssp245", "ssp585"):
        for raw_est, bc_est, est_family in RAW_BC_PAIRS:
            print(f"[curated47_r4] raw_vs_bc common-mask {ssp} {est_family}", flush=True)
            for job in annual_jobs:
                w = ha[job["crop"]][job["cells"]]
                h3_r = load(job, "hist", "therm", "3hr")
                f3_r = load(job, ssp, "therm", "3hr")
                he_r = load(job, "hist", "therm", raw_est)
                fe_r = load(job, ssp, "therm", raw_est)
                h3_b = load(job, "hist", "therm", "3hr_bc")
                f3_b = load(job, ssp, "therm", "3hr_bc")
                he_b = load(job, "hist", "therm", bc_est)
                fe_b = load(job, ssp, "therm", bc_est)
                for st_lbl, mask51 in common_mask_strata:
                    keep = mask51[job["species"]]
                    if not np.any(keep):
                        continue
                    cm = evaluate_raw_vs_bc_common_mask(
                        h3_r[:, :, keep],
                        f3_r[:, :, keep],
                        he_r[:, :, keep],
                        fe_r[:, :, keep],
                        h3_b[:, :, keep],
                        f3_b[:, :, keep],
                        he_b[:, :, keep],
                        fe_b[:, :, keep],
                        w,
                        wg,
                        min_gcms=required,
                    )
                    raw_bc_crop_rows.append(
                        dict(
                            crop=job["crop"],
                            ssp=ssp,
                            estimator_family=est_family,
                            raw_estimator=raw_est,
                            bc_estimator=bc_est,
                            stratum=st_lbl,
                            n_species_in_stratum=int(keep.sum()),
                            **cm,
                        )
                    )
            stack.cache_clear()

    # 3. Hygro-Thermal Response-Gate Covariance Cov(r(T), g(RH)) + Per-GCM Agreement + Maps
    hygro_strata_keys = (
        "IN_only",
        "SG_only",
        "IN_aerial_example_3rusts",
        "IN_mixed_organ_or_stage",
        "IN_soil_or_seedling",
        "SG_aerial_floral_disease_proxy",
        "sens_exclude_idx30_and_48",
    )
    for ssp in ("ssp245", "ssp585"):
        for gate in ("85", "ramp"):
            print(f"[curated47_r4] hygro {ssp} gate={gate}", flush=True)
            for job in jobs:
                w = ha[job["crop"]][job["cells"]]
                keys = [f"3hr_coupled_{gate}", f"3hr_decoupled_{gate}", f"daily_naive_{gate}"]
                arr = paired_arrays(*[load(job, tag, "hygro", key) for tag in ("hist", ssp) for key in keys])

                def _eval_hygro_subset(sub_arrs, sub_w, want_fields: bool = False):
                    shc, shd, shn, sfc, sfd, sfn = sub_arrs
                    met = evaluate_crop_matrix(
                        shc, sfc - shc, shn, sfn - shn, sub_w, wg, tau=0.005, active_threshold=0.005, min_gcms=required, return_fields=True
                    )
                    fld = met.pop("_fields")
                    elig = fld["observed"]
                    cov_h_g = shc - shd
                    cov_f_g = sfc - sfd
                    covh, _, _ = weighted_ens_stats(cov_h_g, wg)
                    covf, _, _ = weighted_ens_stats(cov_f_g, wg)
                    for k_cov, v_cov in [
                        ("mean_covariance_hist", covh),
                        ("mean_covariance_future", covf),
                        ("mean_abs_covariance_hist", np.abs(covh)),
                        ("mean_covariance_change", covf - covh),
                    ]:
                        val, num, den = cell_metric(v_cov, elig, sub_w)
                        met[k_cov], met[k_cov + "_numerator"], met[k_cov + "_denominator_ha"] = val, num, den
                    elig_cov = elig & (np.abs(covh) >= 0.001) & (np.abs(covf) >= 0.001)
                    rev_cov = covh * covf < 0
                    val, num, den = cell_metric(100.0 * rev_cov, elig_cov, sub_w)
                    met["covariance_sign_reversal_pct"] = val
                    met["covariance_sign_reversal_pct_numerator"] = num
                    met["covariance_sign_reversal_pct_denominator_ha"] = den
                    # Harvested-area fraction within each crop having >=1 reversing eligible curve
                    # (cross-crop rollups sum per-crop harvested areas and include crop overlap; NOT unique physical land area)
                    elig_cell_cov = np.any(elig_cov, axis=1)
                    den_u = float(sub_w[elig_cell_cov].sum())
                    num_u = 100.0 * float(sub_w[np.any(elig_cov & rev_cov, axis=1) & elig_cell_cov].sum())
                    met["union_pct_area_any_cov_reversal"] = num_u / den_u if den_u > 0 else float("nan")
                    met["union_pct_area_any_cov_reversal_numerator"] = num_u
                    met["union_pct_area_any_cov_reversal_denominator_ha"] = den_u
                    met["union_area_interpretation"] = UNION_AREA_INTERPRETATION_TEXT
                    if want_fields:
                        pair_g = np.isfinite(cov_h_g) & np.isfinite(cov_f_g)
                        pergcm = []
                        for gi in range(len(cov_h_g)):
                            mg = elig & pair_g[gi]
                            vh, nh, dh = cell_metric(cov_h_g[gi], mg, sub_w)
                            vf, nf, df = cell_metric(cov_f_g[gi], mg, sub_w)
                            vd, nd, dd = cell_metric(cov_f_g[gi] - cov_h_g[gi], mg, sub_w)
                            pergcm.append((vh, nh, dh, vf, nf, df, vd, nd, dd))
                        met["_hfields"] = dict(covh=covh, covf=covf, elig=elig, pergcm=pergcm)
                    return met

                res_h = _eval_hygro_subset(arr, w, want_fields=(job["mode"] == "annual_exact"))
                if job["mode"] == "annual_exact":
                    hf = res_h.pop("_hfields")
                    if job["crop"] in CROPS_9_PRIMARY:
                        add_hygro_map(primary_scope_label, ssp, gate, job["cells"], hf["covh"], hf["covf"], hf["elig"], w)
                    if job["crop"] in ANNUAL_CROPS_8:
                        add_hygro_map(annual8_scope_label, ssp, gate, job["cells"], hf["covh"], hf["covf"], hf["elig"], w)
                    for gi, (vh, nh, dh, vf, nf, df, vd, nd, dd) in enumerate(hf["pergcm"]):
                        hygro_pergcm_rows.append(
                            dict(
                                crop=job["crop"],
                                ssp=ssp,
                                estimator=f"hygro_{gate}",
                                stratum="all_curated_crop_attributed",
                                gcm=names[gi],
                                modeling_center=centers[gi],
                                mean_covariance_hist=vh,
                                mean_covariance_hist_numerator=nh,
                                mean_covariance_hist_denominator_ha=dh,
                                mean_covariance_future=vf,
                                mean_covariance_future_numerator=nf,
                                mean_covariance_future_denominator_ha=df,
                                mean_covariance_change=vd,
                                mean_covariance_change_numerator=nd,
                                mean_covariance_change_denominator_ha=dd,
                            )
                        )
                hygro_rows.append(dict(base_info(job, ssp, "raw_gcm", f"hygro_{gate}"), **res_h))

                if job["mode"] == "annual_exact":
                    for st_lbl in hygro_strata_keys:
                        keep = strata_masks[st_lbl][job["species"]]
                        if np.any(keep):
                            sub = [a[:, :, keep] for a in arr]
                            want_pg = st_lbl in ("IN_aerial_example_3rusts", "SG_aerial_floral_disease_proxy", "sens_exclude_idx30_and_48")
                            ms_h = _eval_hygro_subset(sub, w, want_fields=want_pg)
                            if want_pg:
                                hfs = ms_h.pop("_hfields")
                                for gi, (vh, nh, dh, vf, nf, df, vd, nd, dd) in enumerate(hfs["pergcm"]):
                                    hygro_pergcm_rows.append(
                                        dict(
                                            crop=job["crop"],
                                            ssp=ssp,
                                            estimator=f"hygro_{gate}",
                                            stratum=st_lbl,
                                            gcm=names[gi],
                                            modeling_center=centers[gi],
                                            mean_covariance_hist=vh,
                                            mean_covariance_hist_numerator=nh,
                                            mean_covariance_hist_denominator_ha=dh,
                                            mean_covariance_future=vf,
                                            mean_covariance_future_numerator=nf,
                                            mean_covariance_future_denominator_ha=df,
                                            mean_covariance_change=vd,
                                            mean_covariance_change_numerator=nd,
                                            mean_covariance_change_denominator_ha=dd,
                                        )
                                    )
                            hygro_stratum_rows.append(
                                dict(
                                    base_info(job, ssp, "raw_gcm", f"hygro_{gate}"),
                                    stratum=st_lbl,
                                    n_species_in_stratum=int(keep.sum()),
                                    **ms_h,
                                )
                            )
            stack.cache_clear()

    # 4. ERA5 vs GCM Covariance Validation + Curated-47 ERA5 24h vs 8h Sampling Audit
    epath = processed("era5_npz")
    era5_cov_strata = (
        ("all_curated", np.ones(51, dtype=bool)),
        ("IN_only", strata_masks["IN_only"]),
        ("SG_only", strata_masks["SG_only"]),
        ("IN_aerial_example_3rusts", strata_masks["IN_aerial_example_3rusts"]),
        ("SG_aerial_floral_disease_proxy", strata_masks["SG_aerial_floral_disease_proxy"]),
        ("sens_exclude_idx30_and_48", strata_masks["sens_exclude_idx30_and_48"]),
    )
    with np.load(epath, allow_pickle=False) as e5:
        ecount = e5["era5_annual_valid_days"]
        eexpected = float(e5["era5_annual_expected_days"])
        evalid = ecount >= args.min_coverage * eexpected
        e5_files = set(e5.files)
        for gate in ("85", "ramp"):
            ec6, ed6 = e5[f"era5_ann_coupled_{gate}"], e5[f"era5_ann_decoupled_{gate}"]
            has_3h = (f"era5_ann_3hr_coupled_{gate}" in e5_files) and (f"era5_ann_3hr_decoupled_{gate}" in e5_files)
            ec3 = e5[f"era5_ann_3hr_coupled_{gate}"] if has_3h else None
            ed3 = e5[f"era5_ann_3hr_decoupled_{gate}"] if has_3h else None
            for job in annual_jobs:
                ci, si = job["cells"], job["species"]
                w = ha[job["crop"]][ci]
                for st_lbl, mask51 in era5_cov_strata:
                    keep = mask51[si]
                    if not np.any(keep):
                        continue
                    si_k = si[keep]
                    gc6, gd6 = paired_arrays(load(job, "hist", "hygro", f"6hr_coupled_{gate}"), load(job, "hist", "hygro", f"6hr_decoupled_{gate}"))
                    cov6, _, nv6 = weighted_ens_stats((gc6 - gd6)[:, :, keep], wg)
                    eref6 = (ec6 - ed6)[ci][:, si_k]
                    val6_mask = np.isfinite(cov6) & np.isfinite(eref6) & (nv6 >= required) & evalid[ci, None]
                    r6 = per_pathogen_spatial_r(cov6, eref6, val6_mask)
                    v6, n6, d6 = cell_metric(np.abs(cov6 - eref6), val6_mask, w)
                    era_rows.append(
                        dict(
                            crop=job["crop"],
                            stratum=st_lbl,
                            gate=gate,
                            comparison="annual_6hr_covariance_diagnostic",
                            aw_covariance_mae=v6,
                            aw_covariance_mae_numerator=n6,
                            aw_covariance_mae_denominator_ha=d6,
                            spatial_r_per_sp_median=r6[0],
                            spatial_r_per_sp_q25=r6[1],
                            spatial_r_per_sp_q75=r6[2],
                            spatial_r_pooled=r6[3],
                            n_valid_cell_sp_pairs=int(val6_mask.sum()),
                            min_required_gcms=required,
                        )
                    )
                    if has_3h:
                        gc3, gd3 = paired_arrays(load(job, "hist", "hygro", f"3hr_coupled_{gate}"), load(job, "hist", "hygro", f"3hr_decoupled_{gate}"))
                        cov3, _, nv3 = weighted_ens_stats((gc3 - gd3)[:, :, keep], wg)
                        eref3 = (ec3 - ed3)[ci][:, si_k]
                        val3_mask = np.isfinite(cov3) & np.isfinite(eref3) & (nv3 >= required) & evalid[ci, None]
                        r3 = per_pathogen_spatial_r(cov3, eref3, val3_mask)
                        v3, n3, d3 = cell_metric(np.abs(cov3 - eref3), val3_mask, w)
                        era_rows.append(
                            dict(
                                crop=job["crop"],
                                stratum=st_lbl,
                                gate=gate,
                                comparison="annual_3hr_covariance_diagnostic",
                                aw_covariance_mae=v3,
                                aw_covariance_mae_numerator=n3,
                                aw_covariance_mae_denominator_ha=d3,
                                spatial_r_per_sp_median=r3[0],
                                spatial_r_per_sp_q25=r3[1],
                                spatial_r_per_sp_q75=r3[2],
                                spatial_r_pooled=r3[3],
                                n_valid_cell_sp_pairs=int(val3_mask.sum()),
                                min_required_gcms=required,
                            )
                        )
        # Curated-47 ERA5 24h vs 8h vs 4h sampling audit (strictly excludes 29, 40, 49, 50)
        if {"era5_ann_therm_24hr", "era5_ann_therm_8hr_p0", "era5_ann_therm_8hr_p1", "era5_ann_therm_8hr_p2", "era5_ann_therm_6hr"}.issubset(e5_files):
            t_cnt = e5["era5_annual_valid_days_t"] if "era5_annual_valid_days_t" in e5_files else ecount
            t_ok = t_cnt >= args.min_coverage * eexpected
            r24 = e5["era5_ann_therm_24hr"].astype(np.float64)
            r8_0 = e5["era5_ann_therm_8hr_p0"].astype(np.float64)
            r8_1 = e5["era5_ann_therm_8hr_p1"].astype(np.float64)
            r8_2 = e5["era5_ann_therm_8hr_p2"].astype(np.float64)
            r6 = e5["era5_ann_therm_6hr"].astype(np.float64)
            has_h24 = {"era5_ann_24hr_coupled_85", "era5_ann_3hr_coupled_85", "era5_ann_coupled_85"}.issubset(e5_files)
            h24 = e5["era5_ann_24hr_coupled_85"].astype(np.float64) if has_h24 else None
            h8 = e5["era5_ann_3hr_coupled_85"].astype(np.float64) if has_h24 else None
            h6 = e5["era5_ann_coupled_85"].astype(np.float64) if has_h24 else None
            for sp_i in retained_idx:
                sr = dec_df.iloc[int(sp_i)]
                m_sp = t_ok & np.isfinite(r24[:, sp_i]) & np.isfinite(r8_0[:, sp_i]) & (r24[:, sp_i] >= 0.01)
                row_s = dict(
                    species_index=int(sp_i),
                    species_clean=str(sr["species_clean"]),
                    display_name=str(sr["display_name"]),
                    process=str(sr["process"]),
                    process_group=str(sr["process_group"]),
                    use_scope=str(sr["use_scope"]),
                    upper_margin_c=float(sr["upper_margin_c"]),
                    is_cliff_lt3c=int(sr["is_cliff_lt3c"]),
                    n_active_cells=int(m_sp.sum()),
                    aw9_mae_8pt_p0_vs_24pt=safe_wmean(np.abs(r8_0[m_sp, sp_i] - r24[m_sp, sp_i]), total_9crops_ha[m_sp]) if np.any(m_sp) else float("nan"),
                    aw9_mae_8pt_p1_vs_24pt=safe_wmean(np.abs(r8_1[m_sp, sp_i] - r24[m_sp, sp_i]), total_9crops_ha[m_sp]) if np.any(m_sp) else float("nan"),
                    aw9_mae_8pt_p2_vs_24pt=safe_wmean(np.abs(r8_2[m_sp, sp_i] - r24[m_sp, sp_i]), total_9crops_ha[m_sp]) if np.any(m_sp) else float("nan"),
                    max_abs_8pt_p0_vs_24pt=float(np.max(np.abs(r8_0[m_sp, sp_i] - r24[m_sp, sp_i]))) if np.any(m_sp) else float("nan"),
                    aw9_mae_4pt_6h_vs_24pt=safe_wmean(np.abs(r6[m_sp, sp_i] - r24[m_sp, sp_i]), total_9crops_ha[m_sp]) if np.any(m_sp) else float("nan"),
                )
                if has_h24:
                    mh = evalid & np.isfinite(h24[:, sp_i]) & np.isfinite(h8[:, sp_i]) & (h24[:, sp_i] >= 0.005)
                    row_s["aw9_hygro85_mae_8pt_vs_24pt"] = safe_wmean(np.abs(h8[mh, sp_i] - h24[mh, sp_i]), total_9crops_ha[mh]) if np.any(mh) else float("nan")
                    row_s["aw9_hygro85_mae_4pt_vs_24pt"] = safe_wmean(np.abs(h6[mh, sp_i] - h24[mh, sp_i]), total_9crops_ha[mh]) if np.any(mh) else float("nan")
                era5_sampling_rows.append(row_s)
        stack.cache_clear()

    # 5. Finalize 1-degree global thermal AND hygro-thermal covariance maps
    for key, a in therm_map_acc.items():
        den = a["eligible_ha"]
        good = den > 0
        for name_out, src_k in [("hist_bias", "bias_num"), ("delta_mae", "delta_mae_num"), ("reversal_pct", "reversal_num")]:
            arr_out = np.full(n_c, np.nan, dtype=np.float32)
            arr_out[good] = (a[src_k][good] / den[good]).astype(np.float32)
            map_pack[f"{key}_{name_out}"] = arr_out
        den_sd = a["gcm_sd_ha"]
        good_sd = den_sd > 0
        for name_out, src_k in [("gcm_sd", "gcm_sd_num"), ("bias_gt_sd_pct", "bias_gt_sd_num")]:
            arr_out = np.full(n_c, np.nan, dtype=np.float32)
            arr_out[good_sd] = (a[src_k][good_sd] / den_sd[good_sd]).astype(np.float32)
            map_pack[f"{key}_{name_out}"] = arr_out
        for name_out in ("eligible_ha", "observed_ha", "host_ha"):
            map_pack[f"{key}_{name_out}"] = a[name_out].astype(np.float32)

    for key, a in hygro_map_acc.items():
        den = a["eligible_ha"]
        good = den > 0
        for name_out, src_k in [("cov_hist", "cov_hist_num"), ("cov_fut", "cov_fut_num"), ("cov_change", "cov_chg_num")]:
            arr_out = np.full(n_c, np.nan, dtype=np.float32)
            arr_out[good] = (a[src_k][good] / den[good]).astype(np.float32)
            map_pack[f"{key}_{name_out}"] = arr_out
        den_c = a["cov_elig_ha"]
        good_c = den_c > 0
        arr_rev = np.full(n_c, np.nan, dtype=np.float32)
        arr_rev[good_c] = (a["cov_rev_num"][good_c] / den_c[good_c]).astype(np.float32)
        map_pack[f"{key}_cov_reversal_pct"] = arr_rev
        for name_out in ("eligible_ha", "cov_elig_ha", "host_ha"):
            map_pack[f"{key}_{name_out}"] = a[name_out].astype(np.float32)

    # 6. Assemble exact additive global rollups
    df_th = pd.DataFrame(thermal_rows)
    df_st = pd.DataFrame(stratum_crop_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_gcm = pd.DataFrame(gcm_rows)
    df_gcm_st = pd.DataFrame(gcm_stratum_rows)
    df_decomp = pd.DataFrame(decomp_rows)
    df_func47 = pd.DataFrame(func47_rows)
    df_rawbc = pd.DataFrame(raw_bc_crop_rows)
    df_hyg = pd.DataFrame(hygro_rows)
    df_hyg_st = pd.DataFrame(hygro_stratum_rows)
    df_hyg_pg = pd.DataFrame(hygro_pergcm_rows)
    df_era = pd.DataFrame(era_rows)
    df_singles = pd.DataFrame(single_rows)
    df_e5samp = pd.DataFrame(era5_sampling_rows)

    grp = ["cal_mode", "ssp", "estimator"]

    def _merge_gcm_sd(glob_df: pd.DataFrame, per_df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        if glob_df.empty or per_df.empty:
            return glob_df
        sdrows = []
        for k_val, g in per_df.groupby(keys, sort=True):
            k_tuple = k_val if isinstance(k_val, tuple) else (k_val,)
            vals = []
            for _, gm in g.groupby("gcm"):
                den = float(gm["denominator_ha"].sum())
                vals.append(float(gm["numerator"].sum()) / den if den > 0 else np.nan)
            arr_v = np.array(vals, dtype=float)
            arr_v = arr_v[np.isfinite(arr_v)]
            sdrows.append(dict(zip(keys, k_tuple), sd_across_gcm_delta_mae=float(np.std(arr_v, ddof=1)) if len(arr_v) >= 2 else np.nan))
        return glob_df.merge(pd.DataFrame(sdrows), on=keys, how="left") if sdrows else glob_df

    global_parts = []
    # Main annual_exact scopes
    for scope_name, crops_sel in crop_scopes:
        keep = (df_th["season_mode"] == "annual_exact") & df_th["crop"].isin(crops_sel)
        if not keep.any():
            continue
        glob = rollup_additive(df_th[keep], grp)
        glob = _merge_gcm_sd(glob, df_gcm[(df_gcm["season_mode"] == "annual_exact") & df_gcm["crop"].isin(crops_sel)], grp)
        glob["crop_scope"] = scope_name
        glob["panel_stratum"] = "all_curated_crop_attributed"
        glob["season_mode"] = "annual_exact"
        global_parts.append(glob)

    # GGCMI calendar-envelope sensitivity rollups
    env_kinds = ("calendar_envelope", "perennial_annual")
    cal_scopes = [
        ("sensitivity_calendar_envelope_9crops", CROPS_9_PRIMARY),
        ("sensitivity_calendar_envelope_8crops_annual", ANNUAL_CROPS_8),
    ]
    if has_coffee_linked:
        cal_scopes.append(("sensitivity_calendar_envelope_10crops", CROPS_10))
    for scope_name, crops_sel in cal_scopes:
        keep = (df_th["season_mode"] == "calendar_scenario") & df_th["calendar_kind"].isin(env_kinds) & df_th["crop"].isin(crops_sel)
        if keep.any():
            glob = rollup_additive(df_th[keep], grp)
            glob["crop_scope"] = scope_name
            glob["panel_stratum"] = "all_curated_crop_attributed"
            glob["season_mode"] = "calendar_envelope_sensitivity"
            global_parts.append(glob)

    # Exact cell-level R4 strata rollups
    if not df_st.empty:
        stratum_scopes = [("primary_9crops", CROPS_9_PRIMARY), ("annual_8crops", ANNUAL_CROPS_8)]
        if has_coffee_linked:
            stratum_scopes.append(("all_10crops", CROPS_10))
        for scope_name, crops_sel in stratum_scopes:
            sub_st = df_st[df_st["crop"].isin(crops_sel)]
            if sub_st.empty:
                continue
            r_st = rollup_additive(sub_st, grp + ["stratum"])
            if not df_gcm_st.empty:
                r_st = _merge_gcm_sd(r_st, df_gcm_st[df_gcm_st["crop"].isin(crops_sel)], grp + ["stratum"])
            r_st["crop_scope"] = scope_name
            r_st["panel_stratum"] = r_st.pop("stratum")
            r_st["season_mode"] = "annual_exact"
            global_parts.append(r_st)

    global_df = pd.concat(global_parts, ignore_index=True)

    # Rollup sensitivities
    sens_parts = []
    for scope_name, crops_sel in crop_scopes:
        sub_s = df_sens[df_sens["crop"].isin(crops_sel)]
        if sub_s.empty:
            continue
        sx = rollup_additive(sub_s, grp + ["stratum", "sens_type"])
        sx["crop_scope"] = scope_name
        sens_parts.append(sx)
    annual_sens_df = pd.concat(sens_parts, ignore_index=True) if sens_parts else pd.DataFrame()

    # Rollup raw vs BC common-mask comparison
    rawbc_parts = []
    for scope_name, crops_sel in crop_scopes:
        sub_rb = df_rawbc[df_rawbc["crop"].isin(crops_sel)]
        if sub_rb.empty:
            continue
        rb = rollup_additive(sub_rb, ["ssp", "estimator_family", "raw_estimator", "bc_estimator", "stratum"])
        rb["crop_scope"] = scope_name
        if not rb.empty:
            rb["raw_delta_mae_over_gcm_sd"] = rb["raw_aw_ens_delta_mae"] / rb["raw_aw_mean_gcm_sd"]
            rb["bc_delta_mae_over_gcm_sd"] = rb["bc_aw_ens_delta_mae"] / rb["bc_aw_mean_gcm_sd"]
        rawbc_parts.append(rb)
    rawbc_rollup_df = pd.concat(rawbc_parts, ignore_index=True) if rawbc_parts else pd.DataFrame()

    # Rollup error decomposition
    decomp_parts = []
    for scope_name, crops_sel in crop_scopes:
        sub_d = df_decomp[df_decomp["crop"].isin(crops_sel)]
        if sub_d.empty:
            continue
        dx = rollup_additive(sub_d, grp + ["stratum", "component"])
        dx["crop_scope"] = scope_name
        decomp_parts.append(dx)
    decomp_rollup_df = pd.concat(decomp_parts, ignore_index=True) if decomp_parts else pd.DataFrame()

    # Rollup hygro-thermal covariance + per-GCM agreement summary
    hyg_parts = []
    hyg_pg_rollup_parts = []
    hyg_agree_rows = []
    for scope_name, crops_sel in crop_scopes:
        sub_h = df_hyg[(df_hyg["season_mode"] == "annual_exact") & df_hyg["crop"].isin(crops_sel)]
        if not sub_h.empty:
            hx = rollup_additive(sub_h, grp)
            hx["crop_scope"] = scope_name
            hx["panel_stratum"] = "all_curated_crop_attributed"
            hx["union_area_interpretation"] = UNION_AREA_INTERPRETATION_TEXT
            hyg_parts.append(hx)
        if not df_hyg_st.empty:
            sub_hs = df_hyg_st[df_hyg_st["crop"].isin(crops_sel)]
            if not sub_hs.empty:
                hxs = rollup_additive(sub_hs, grp + ["stratum"])
                hxs["crop_scope"] = scope_name
                hxs["panel_stratum"] = hxs.pop("stratum")
                hxs["union_area_interpretation"] = UNION_AREA_INTERPRETATION_TEXT
                hyg_parts.append(hxs)
        if not df_hyg_pg.empty:
            sub_pg = df_hyg_pg[df_hyg_pg["crop"].isin(crops_sel)]
            if not sub_pg.empty:
                hpg = rollup_additive(sub_pg, ["ssp", "estimator", "stratum", "gcm", "modeling_center"])
                hpg["crop_scope"] = scope_name
                hyg_pg_rollup_parts.append(hpg)
                for (ssp_k, est_k, st_k), g in hpg.groupby(["ssp", "estimator", "stratum"], sort=True):
                    ch = g["mean_covariance_hist"].to_numpy(float)
                    cf = g["mean_covariance_future"].to_numpy(float)
                    cd = g["mean_covariance_change"].to_numpy(float)
                    fin = np.isfinite(ch) & np.isfinite(cf) & np.isfinite(cd)
                    hyg_agree_rows.append(
                        dict(
                            crop_scope=scope_name,
                            ssp=ssp_k,
                            estimator=est_k,
                            panel_stratum=st_k,
                            n_gcms=int(fin.sum()),
                            n_gcms_positive_shift=int((cd[fin] > 0).sum()),
                            n_gcms_future_positive=int((cf[fin] > 0).sum()),
                            n_gcms_hist_negative=int((ch[fin] < 0).sum()),
                            mean_pergcm_cov_hist=float(np.mean(ch[fin])) if fin.any() else np.nan,
                            sd_pergcm_cov_hist=float(np.std(ch[fin], ddof=1)) if fin.sum() >= 2 else np.nan,
                            mean_pergcm_cov_future=float(np.mean(cf[fin])) if fin.any() else np.nan,
                            sd_pergcm_cov_future=float(np.std(cf[fin], ddof=1)) if fin.sum() >= 2 else np.nan,
                            min_pergcm_cov_future=float(np.min(cf[fin])) if fin.any() else np.nan,
                            max_pergcm_cov_future=float(np.max(cf[fin])) if fin.any() else np.nan,
                            mean_pergcm_cov_change=float(np.mean(cd[fin])) if fin.any() else np.nan,
                            sd_pergcm_cov_change=float(np.std(cd[fin], ddof=1)) if fin.sum() >= 2 else np.nan,
                            min_pergcm_cov_change=float(np.min(cd[fin])) if fin.any() else np.nan,
                            max_pergcm_cov_change=float(np.max(cd[fin])) if fin.any() else np.nan,
                        )
                    )
    annual_hyg_df = pd.concat(hyg_parts, ignore_index=True) if hyg_parts else pd.DataFrame()
    hyg_pergcm_global_df = pd.concat(hyg_pg_rollup_parts, ignore_index=True) if hyg_pg_rollup_parts else pd.DataFrame()
    hyg_agree_df = pd.DataFrame(hyg_agree_rows)

    # Rollup ERA5 covariance validation
    era_rollup_parts = []
    if not df_era.empty:
        for scope_name, crops_sel in crop_scopes:
            sub_e = df_era[df_era["crop"].isin(crops_sel)]
            if sub_e.empty:
                continue
            ex = rollup_additive(sub_e, ["stratum", "gate", "comparison"])
            ex["crop_scope"] = scope_name
            era_rollup_parts.append(ex)
    era_rollup_df = pd.concat(era_rollup_parts, ignore_index=True) if era_rollup_parts else pd.DataFrame()

    # Save CSVs, NPZ maps, Excel workbook, and Verdict JSON
    outputs = {
        "global_estimator_rollup_curated47_r4.csv": global_df,
        "function_only_47curves_benchmark_r4.csv": df_func47,
        "raw_vs_bc_common_mask_comparison_r4.csv": rawbc_rollup_df,
        "raw_vs_bc_common_mask_per_crop_r4.csv": df_rawbc,
        "per_crop_thermal_summary_curated47_r4.csv": df_th,
        "per_crop_strata_thermal_curated47_r4.csv": df_st,
        "single_pathogen_global_exposure_curated47_r4.csv": df_singles,
        "sensitivity_thresholds_and_centers_curated47_r4.csv": df_sens,
        "annual_global_sensitivity_curated47_r4.csv": annual_sens_df,
        "per_gcm_error_curated47_r4.csv": df_gcm,
        "error_decomposition_curated47_r4.csv": decomp_rollup_df,
        "global_hygro_thermal_covariance_curated47_r4.csv": df_hyg,
        "annual_global_hygro_curated47_r4.csv": annual_hyg_df,
        "per_gcm_hygro_covariance_curated47_r4.csv": hyg_pergcm_global_df,
        "annual_global_hygro_pergcm_agreement_r4.csv": hyg_agree_df,
        "era5_vs_gcm_covariance_validation_curated47_r4.csv": df_era,
        "era5_vs_gcm_covariance_rollup_curated47_r4.csv": era_rollup_df,
        "era5_24hr_vs_8hr_sampling_audit_curated47_r4.csv": df_e5samp,
    }
    for fname, frame in outputs.items():
        frame.to_csv(out_dir / fname, index=False, lineterminator="\n")

    np.savez_compressed(out_dir / "global_maps_1deg_curated47_r4.npz", **map_pack)

    with pd.ExcelWriter(out_dir / "GLOBAL_CMIP6_CURATED47_R4_SUMMARY.xlsx", engine="openpyxl") as xw:
        for sheet, frame in [
            ("Global_Rollups_R4", global_df),
            ("FunctionOnly_47Curves", df_func47),
            ("Raw_vs_BC_CommonMask", rawbc_rollup_df),
            ("Annual_Hygro_R4", annual_hyg_df),
            ("Hygro_PerGCM_Agree", hyg_agree_df),
            ("Annual_Sensitivity", annual_sens_df),
            ("Error_Decomposition", decomp_rollup_df),
            ("ERA5_Cov_Rollup", era_rollup_df),
            ("Per_Crop_Thermal", df_th),
            ("ERA5_24h_vs_8h_R4", df_e5samp),
        ]:
            if not frame.empty:
                frame.to_excel(xw, sheet_name=sheet[:31], index=False)

    verdict = {
        "script": "analyze_curated47_r4.py",
        "package_version": "2.0.2_posthoc_r4",
        "status": "DONE" if n_g == meta["n_gcms"] else "PARTIAL_DIAGNOSTIC",
        "source_run_dir": str(run_dir),
        "output_dir": str(out_dir),
        "n_gcms_completed": n_g,
        "gcms": names,
        "modeling_centers": unique_centers,
        "coverage_threshold": args.min_coverage,
        "min_required_gcms": required,
        "min_required_centers": center_required,
        "decision_manifest": dec_summary,
        "primary_crop_rollup_definition": (
            f"{primary_scope_label} (9 crops, {dec_summary['n_crop_attributed_curves']} crop-attributed historical functions "
            f"[{dec_summary['n_crop_attributed_IN']} IN, {dec_summary['n_crop_attributed_SG']} SG], {n_pairs_9} crop-function pairs; "
            f"zero coffee pairs in R4; {annual8_scope_label} reported alongside)."
        ),
        "strata_separation_policy": (
            "IN strata reflect original-source organ/stage categories (AERIAL_IN_EXAMPLE [idx 2,7,9], "
            "MIXED_OR_UNRESOLVED_SOURCE, MIXED_ORGAN_OR_STAGE, SOIL_OR_SEEDLING); SG strata reflect "
            "endpoint/disease-associated proxies and are NEVER merged with IN experimental aerial-organ evidence."
        ),
        "function_only_definition": (
            f"function_only_47curves_benchmark_r4.csv evaluates all {dec_summary['n_retained_curves']} retained historical thermal "
            "functions uniformly across active cropland cells (9-crop, 10-crop, and unweighted alternatives), strictly separated "
            "from crop-disease harvested-area attribution."
        ),
        "raw_vs_bc_common_mask_definition": (
            "raw_vs_bc_common_mask_comparison_r4.csv intersects saved per-GCM/cell/species/period finite, active, and strong masks "
            "(not raw daily series); sign-reversal comparison direction depends on standalone vs joint-strong conditioning."
        ),
        "covariance_definition": (
            "Hygro-thermal covariance is the daily within-day thermal-response x humidity-gate covariance "
            "Cov(r(T_h), g(RH_h)) = mean_h[r(T_h) g(RH_h)] - mean_h[r(T_h)] mean_h[g(RH_h)] (NOT raw Cov(T, RH)). "
            "union_pct_area_any_cov_reversal sums per-crop harvested areas with >=1 reversing eligible curve and includes cross-crop "
            "harvested-area overlap (NOT deduplicated unique physical land area)."
        ),
        "decomposition_definition": (
            "month_minus_daily and daily_minus_3hr are absolute component MAEs on common support; they are NOT additive percentages of total MAE."
        ),
        "elapsed_seconds": round(time.time() - t0, 1),
        "finished_utc": now_utc(),
    }
    save_json(out_dir / "CURATED47_R4_VERDICT.json", verdict)
    save_json(
        out_dir / "analyze_curated47_r4_status.json",
        dict(status=verdict["status"], n_gcms=n_g, finished_utc=verdict["finished_utc"], elapsed_seconds=verdict["elapsed_seconds"]),
    )
    for h in handles:
        h.close()
    print(f"CURATED47_R4_STATUS={verdict['status']} | elapsed={verdict['elapsed_seconds']}s | out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
