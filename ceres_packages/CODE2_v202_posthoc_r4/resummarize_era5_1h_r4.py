#!/usr/bin/env python3
"""CODE2 v2.0.2 Post-Hoc ERA5 1-Hourly Discrete-Reference R4 Re-Summarizer.

Fast (~10 second) non-destructive post-hoc re-aggregation reading ALREADY-COMPUTED
and bit-exact-verified 30-year ERA5 1h annual arrays from:
  <run-dir>/era5_1h_direct_truth_v3/era5_1h_direct_truth_arrays_v3.npz
and run-local CropGRIDS harvested areas from:
  <run-dir>/prepared_data/cropgrids_1deg_10crops_v201.npz

Uses saved arrays without downloading climate data or rerunning GCM processing.

Key post-hoc specifications:
  1. Drops idx 29 (Ustilago tritici, misassigned cross-taxon pool) -> 47
     retained historical thermal functions (26 IN, 21 SG), 43 crop-linked functions
     (24 IN, 19 SG), 9 crops / 68 crop-function pairs (zero coffee pairs), and
     8 annual crops / 66 pairs.
  2. FIXED-24H ACTIVE MASK: Locks BOTH the 24-point 1h reference
     comparison AND the 8-point 3h subset comparison to ONE IDENTICAL active mask
     defined by the 24-point reference (ref_24hr >= 0.01 intersected with joint
     finite support across all estimators within each day convention). Explicitly
     asserts identical n_active_cell_sp_pairs and aw_mae_denominator_ha between
     24-point and 8-point references for every shared row.
  3. Reports all 3 UTC 3-hourly phases (8pt_p0, 8pt_p1, 8pt_p2), 6-hourly (4pt_6h),
     and Local-Solar integer longitude-offset day (8pt_p0_loc + all daily/monthly
     estimators), across all 17 R4 crop strata (incl. {30}, {48}, {30,48} exclusions)
     and all 14 function-only 47-curve strata.
  4. Cross-checks all 47 retained curves against frozen v2.0.2 ERA5 benchmark NPZ
     (5 UTC keys) and asserts max_abs_diff <= 1e-5 (expected 0.0).
  5. Writes ONLY to --out-dir (default: <run-dir>/era5_1h_r4_summary); refuses to
     modify frozen v2.0.2 or v3 directories.
"""
from __future__ import annotations

import argparse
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
    assert_safe_output_dir,
    build_curated_crop_hosts,
    build_stratum_masks_r4,
    cell_metric,
    load_and_validate_decision_table_r4,
    now_utc,
    per_pathogen_spatial_r,
    rollup_additive,
    save_json,
)

UTC_ESTIMATORS = (
    "24hr_utc",
    "8pt_p0_utc",
    "8pt_p1_utc",
    "8pt_p2_utc",
    "4pt_6h_utc",
    "month_utc",
    "d24_utc",
    "dmid_utc",
    "gc3_utc",
    "gc3m_utc",
    "pl48_utc",
)
LOC_ESTIMATORS = (
    "24hr_loc",
    "8pt_p0_loc",
    "month_loc",
    "d24_loc",
    "dmid_loc",
    "gc3_loc",
    "gc3m_loc",
    "pl48_loc",
)
ALL_ESTIMATORS = UTC_ESTIMATORS + LOC_ESTIMATORS


def _eval_pair_matrix_fixed_mask(
    est_cs: np.ndarray,
    ref_cs: np.ndarray,
    fixed_active_cs: np.ndarray,
    fixed_observed_cs: np.ndarray,
    w_cell: np.ndarray,
) -> dict:
    """Evaluate estimator against reference on a caller-locked fixed active mask.
    Asserts that every active entry is finite in BOTH est_cs and ref_cs so
    24-point and 8-point references share bit-identical active masks and denominators."""
    fin_pair = np.isfinite(est_cs) & np.isfinite(ref_cs)
    if np.any(fixed_active_cs & ~fin_pair):
        raise ValueError("Fixed active mask contains non-finite values in estimator or reference!")
    active = fixed_active_cs
    diff = est_cs - ref_cs
    abs_err = np.abs(diff)
    sq_err = diff * diff

    out: dict = {}
    for key, mat in [
        ("aw_mae", abs_err),
        ("aw_signed_bias", diff),
        ("aw_mse", sq_err),
        ("aw_mean_ref", ref_cs),
        ("aw_mean_est", est_cs),
    ]:
        val, num, den = cell_metric(mat, active, w_cell)
        out[key], out[key + "_numerator"], out[key + "_denominator_ha"] = val, num, den

    out["aw_rmse"] = float(np.sqrt(out["aw_mse"])) if np.isfinite(out["aw_mse"]) and out["aw_mse"] >= 0 else float("nan")
    obs_cell = np.any(fixed_observed_cs, axis=1)
    out["eligible_observed_ha"] = float(w_cell[obs_cell].sum())
    out["total_host_crop_ha"] = float(w_cell[np.isfinite(w_cell) & (w_cell > 0)].sum())
    out["n_active_cell_sp_pairs"] = int(active.sum())
    out["n_observed_cell_sp_pairs"] = int(fixed_observed_cs.sum())
    r_med, r_q25, r_q75, r_pool = per_pathogen_spatial_r(est_cs, ref_cs, active)
    out["spatial_r_per_sp_median"] = r_med
    out["spatial_r_per_sp_q25"] = r_q25
    out["spatial_r_per_sp_q75"] = r_q75
    out["spatial_r_pooled"] = r_pool
    return out


def verify_fixed_mask_cross_ref_equality(df_rollup: pd.DataFrame) -> dict:
    """Hard assertion that for every shared (day_convention, crop_scope, panel_stratum, estimator),
    era5_24hr_1h_reference and era5_8pt_p0_3h_subset have EXACTLY identical active pair counts
    and EXACTLY identical harvested-area denominators."""
    r24 = df_rollup[df_rollup["reference_truth"] == "era5_24hr_1h_reference"]
    r8 = df_rollup[df_rollup["reference_truth"] == "era5_8pt_p0_3h_subset"]
    keys = ["day_convention", "crop_scope", "panel_stratum", "estimator"]
    merged = r8.merge(r24, on=keys, how="inner", suffixes=("_8pt", "_24hr"))
    if len(merged) != len(r8) or len(merged) == 0:
        raise RuntimeError(
            f"Cross-reference merge incomplete: 8pt rows={len(r8)}, matched={len(merged)}"
        )
    pair_diff = np.abs(merged["n_active_cell_sp_pairs_8pt"] - merged["n_active_cell_sp_pairs_24hr"])
    den_diff = np.abs(merged["aw_mae_denominator_ha_8pt"] - merged["aw_mae_denominator_ha_24hr"])
    max_pair_diff = int(pair_diff.max())
    max_den_diff = float(den_diff.max())
    if max_pair_diff != 0 or max_den_diff > 1e-9:
        bad = merged[(pair_diff != 0) | (den_diff > 1e-9)][keys + ["n_active_cell_sp_pairs_24hr", "n_active_cell_sp_pairs_8pt"]]
        raise RuntimeError(
            f"FIXED-24H MASK VIOLATION! max_pair_diff={max_pair_diff}, max_den_diff={max_den_diff}\n{bad.head(10)}"
        )
    return {
        "n_cross_ref_comparisons_checked": int(len(merged)),
        "max_active_pair_count_diff": max_pair_diff,
        "max_denominator_ha_diff": max_den_diff,
        "FIXED_24H_MASK_EQUALITY_PASS": True,
    }


def summarize_era5_1h_r4_fixed_mask(
    ann_means_47: dict[str, np.ndarray],
    dec_df: pd.DataFrame,
    retained_47_idx: np.ndarray,
    ha_by_crop: dict[str, np.ndarray],
    total_10crops_ha: np.ndarray,
    total_9crops_ha: np.ndarray,
    active_threshold: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Summarize ERA5 1h discrete-reference benchmarks on the R4 47-function panel
    using ONE FIXED 24-POINT ACTIVE MASK per day convention across BOTH 24h and 8pt references."""
    n_c = len(total_10crops_ha)
    unweighted_cells = np.ones(n_c, dtype=np.float64)
    global_to_pos47 = {int(g): i for i, g in enumerate(retained_47_idx)}
    strata_masks = build_stratum_masks_r4(dec_df)
    hosts = build_curated_crop_hosts(dec_df, CROPS_10)

    has_coffee_linked = len(hosts["coffee"]) > 0
    n_pairs_9 = sum(len(hosts[c]) for c in CROPS_9_PRIMARY)
    n_pairs_8 = sum(len(hosts[c]) for c in ANNUAL_CROPS_8)
    n_pairs_10 = sum(len(hosts[c]) for c in CROPS_10)
    primary_scope_label = f"primary_9crops_{n_pairs_9}pairs"
    annual8_scope_label = f"annual_8crops_{n_pairs_8}pairs"
    all10_scope_label = f"all_10crops_{n_pairs_10}pairs"

    # Build ONE fixed joint-finite & 24-point-active mask per day convention
    joint_fin_utc = np.logical_and.reduce([np.isfinite(ann_means_47[k]) for k in UTC_ESTIMATORS])
    fixed_active_utc = joint_fin_utc & (ann_means_47["24hr_utc"].astype(np.float64) >= active_threshold)

    joint_fin_loc = np.logical_and.reduce([np.isfinite(ann_means_47[k]) for k in LOC_ESTIMATORS])
    fixed_active_loc = joint_fin_loc & (ann_means_47["24hr_loc"].astype(np.float64) >= active_threshold)

    # Record symmetric difference that would have occurred without locking to 24hr mask (transparent audit)
    alt_8pt_utc = joint_fin_utc & (ann_means_47["8pt_p0_utc"].astype(np.float64) >= active_threshold)
    alt_8pt_loc = joint_fin_loc & (ann_means_47["8pt_p0_loc"].astype(np.float64) >= active_threshold)
    mask_audit = {
        "mask_policy": "fixed_24hr_active_mask_ge_0p01_intersected_with_joint_finite_day_convention",
        "active_threshold": float(active_threshold),
        "utc_fixed_24hr_active_pairs_all47": int(fixed_active_utc.sum()),
        "utc_unfixed_8pt_only_pairs_prevented": int((alt_8pt_utc & ~fixed_active_utc).sum()),
        "utc_unfixed_24hr_only_pairs_retained": int((fixed_active_utc & ~alt_8pt_utc).sum()),
        "loc_fixed_24hr_active_pairs_all47": int(fixed_active_loc.sum()),
        "loc_unfixed_8pt_only_pairs_prevented": int((alt_8pt_loc & ~fixed_active_loc).sum()),
        "loc_unfixed_24hr_only_pairs_retained": int((fixed_active_loc & ~alt_8pt_loc).sum()),
    }

    suites = [
        (
            "utc_day",
            "era5_24hr_1h_reference",
            "24hr_utc",
            fixed_active_utc,
            joint_fin_utc,
            ("8pt_p0_utc", "8pt_p1_utc", "8pt_p2_utc", "4pt_6h_utc", "month_utc", "d24_utc", "dmid_utc", "gc3_utc", "gc3m_utc", "pl48_utc"),
        ),
        (
            "utc_day",
            "era5_8pt_p0_3h_subset",
            "8pt_p0_utc",
            fixed_active_utc,
            joint_fin_utc,
            ("month_utc", "d24_utc", "dmid_utc", "gc3_utc", "gc3m_utc", "pl48_utc"),
        ),
        (
            "local_solar_day",
            "era5_24hr_1h_reference",
            "24hr_loc",
            fixed_active_loc,
            joint_fin_loc,
            ("8pt_p0_loc", "month_loc", "d24_loc", "dmid_loc", "gc3_loc", "gc3m_loc", "pl48_loc"),
        ),
        (
            "local_solar_day",
            "era5_8pt_p0_3h_subset",
            "8pt_p0_loc",
            fixed_active_loc,
            joint_fin_loc,
            ("month_loc", "d24_loc", "dmid_loc", "gc3_loc", "gc3m_loc", "pl48_loc"),
        ),
    ]

    per_crop_rows = []
    stratum_crop_rows = []
    per_species_rows = []
    func47_rows = []

    for day_conv, ref_label, ref_key, act_full, obs_full, est_keys in suites:
        ref_full = ann_means_47[ref_key].astype(np.float64)
        for est_key in est_keys:
            est_full = ann_means_47[est_key].astype(np.float64)

            # 1. Per-crop & exact cell-level R4 strata (zero coffee in R4!)
            for cr in CROPS_10:
                sp_glob = hosts[cr]
                cells = np.where(ha_by_crop[cr] > 10.0)[0]
                if not len(cells) or not len(sp_glob):
                    continue
                pos47 = np.array([global_to_pos47[int(g)] for g in sp_glob], dtype=int)
                w = ha_by_crop[cr][cells]
                est_m = est_full[cells][:, pos47]
                ref_m = ref_full[cells][:, pos47]
                act_m = act_full[cells][:, pos47]
                obs_m = obs_full[cells][:, pos47]

                mc = _eval_pair_matrix_fixed_mask(est_m, ref_m, act_m, obs_m, w)
                per_crop_rows.append(
                    dict(
                        day_convention=day_conv,
                        reference_truth=ref_label,
                        reference_key=ref_key,
                        active_mask_policy="fixed_24hr_ge_0p01",
                        estimator=est_key,
                        crop=cr,
                        n_species=int(len(sp_glob)),
                        **mc,
                    )
                )

                for st_key in R4_CROP_STRATA_KEYS:
                    keep = strata_masks[st_key][sp_glob]
                    if not np.any(keep):
                        continue
                    ms = _eval_pair_matrix_fixed_mask(
                        est_m[:, keep], ref_m[:, keep], act_m[:, keep], obs_m[:, keep], w
                    )
                    stratum_crop_rows.append(
                        dict(
                            day_convention=day_conv,
                            reference_truth=ref_label,
                            reference_key=ref_key,
                            active_mask_policy="fixed_24hr_ge_0p01",
                            estimator=est_key,
                            crop=cr,
                            stratum=st_key,
                            n_species=int(keep.sum()),
                            **ms,
                        )
                    )

            # 2. Function-only 47-curve cropland benchmark
            for w_label, w_vec in [
                ("total_9crops_excl_coffee_ha", total_9crops_ha),
                ("total_10crops_ha", total_10crops_ha),
                ("unweighted_active_cells", unweighted_cells),
            ]:
                for f_key in R4_FUNC47_STRATA_KEYS:
                    keep47 = strata_masks[f_key][retained_47_idx]
                    if not np.any(keep47):
                        continue
                    mf = _eval_pair_matrix_fixed_mask(
                        est_full[:, keep47], ref_full[:, keep47], act_full[:, keep47], obs_full[:, keep47], w_vec
                    )
                    func47_rows.append(
                        dict(
                            day_convention=day_conv,
                            reference_truth=ref_label,
                            reference_key=ref_key,
                            active_mask_policy="fixed_24hr_ge_0p01",
                            estimator=est_key,
                            crop_scope=f"function_only_47curves_{w_label}",
                            panel_stratum=f_key,
                            n_curves=int(keep47.sum()),
                            **mf,
                        )
                    )

            # 3. Per-species breakdown for all 47 retained curves (weighted by total_9crops_excl_coffee_ha)
            for pos_i, sp_g in enumerate(retained_47_idx):
                sr = dec_df.iloc[int(sp_g)]
                msp = _eval_pair_matrix_fixed_mask(
                    est_full[:, pos_i : pos_i + 1],
                    ref_full[:, pos_i : pos_i + 1],
                    act_full[:, pos_i : pos_i + 1],
                    obs_full[:, pos_i : pos_i + 1],
                    total_9crops_ha,
                )
                per_species_rows.append(
                    dict(
                        day_convention=day_conv,
                        reference_truth=ref_label,
                        reference_key=ref_key,
                        active_mask_policy="fixed_24hr_ge_0p01",
                        estimator=est_key,
                        species_index=int(sp_g),
                        species_clean=str(sr["species_clean"]),
                        display_name=str(sr["display_name"]),
                        process=str(sr["process"]),
                        process_group=str(sr["process_group"]),
                        use_scope=str(sr["use_scope"]),
                        retained_crop_pairs=str(sr["retained_crop_pairs"]) if pd.notna(sr["retained_crop_pairs"]) else "",
                        aerial_in_example=bool(sr["is_aerial_in_example"]),
                        taxon_mapping_unresolved=bool(sr["is_taxon_mapping_unresolved"]),
                        legacy_source_conflict=bool(sr["is_legacy_source_conflict"]),
                        upper_margin_c=float(sr["upper_margin_c"]),
                        is_cliff_lt3c=int(sr["is_cliff_lt3c"]),
                        **msp,
                    )
                )

    df_crop = pd.DataFrame(per_crop_rows)
    df_st = pd.DataFrame(stratum_crop_rows)
    df_sp = pd.DataFrame(per_species_rows)
    df_f47 = pd.DataFrame(func47_rows)

    grp = ["day_convention", "reference_truth", "reference_key", "active_mask_policy", "estimator"]
    rollup_parts = []
    crop_scopes = [
        (primary_scope_label, CROPS_9_PRIMARY),
        (annual8_scope_label, ANNUAL_CROPS_8),
    ]
    if has_coffee_linked:
        crop_scopes.append((all10_scope_label, CROPS_10))

    for scope_name, crops_sel in crop_scopes:
        sub = df_crop[df_crop["crop"].isin(crops_sel)]
        if not sub.empty:
            r = rollup_additive(sub, grp)
            r["crop_scope"] = scope_name
            r["panel_stratum"] = "all_curated_crop_attributed"
            rollup_parts.append(r)

    if not df_st.empty:
        st_scopes = [("primary_9crops", CROPS_9_PRIMARY), ("annual_8crops", ANNUAL_CROPS_8)]
        if has_coffee_linked:
            st_scopes.append(("all_10crops", CROPS_10))
        for scope_name, crops_sel in st_scopes:
            sub = df_st[df_st["crop"].isin(crops_sel)]
            if not sub.empty:
                r = rollup_additive(sub, grp + ["stratum"])
                r["crop_scope"] = scope_name
                r["panel_stratum"] = r.pop("stratum")
                rollup_parts.append(r)

    if not df_f47.empty:
        rollup_parts.append(df_f47)

    df_rollup = pd.concat(rollup_parts, ignore_index=True)
    if not df_rollup.empty:
        df_rollup["aw_rmse"] = np.where(
            np.isfinite(df_rollup["aw_mse"]) & (df_rollup["aw_mse"] >= 0),
            np.sqrt(df_rollup["aw_mse"]),
            np.nan,
        )
        base_cols = ["day_convention", "reference_truth", "crop_scope", "panel_stratum"]
        for ref_prefix, col_out in [
            ("month_", "pct_mae_reduction_vs_month"),
            ("d24_", "pct_mae_reduction_vs_d24"),
            ("dmid_", "pct_mae_reduction_vs_dmid"),
        ]:
            base_rows = df_rollup[df_rollup["estimator"].str.startswith(ref_prefix)][base_cols + ["aw_mae"]].rename(
                columns={"aw_mae": f"_base_{ref_prefix}"}
            )
            df_rollup = df_rollup.merge(base_rows, on=base_cols, how="left")
            bcol = f"_base_{ref_prefix}"
            df_rollup[col_out] = np.where(
                np.isfinite(df_rollup[bcol]) & (df_rollup[bcol] > 0),
                100.0 * (1.0 - df_rollup["aw_mae"] / df_rollup[bcol]),
                np.nan,
            )
            df_rollup = df_rollup.drop(columns=[bcol])

    # Hard verification of fixed-24h cross-reference mask equality!
    eq_report = verify_fixed_mask_cross_ref_equality(df_rollup)
    mask_audit.update(eq_report)
    return df_rollup, df_crop, df_sp, mask_audit


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument(
        "--decision-csv",
        default=str(SCRIPT_DIR / "inputs" / "PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv"),
        help="Path to PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv",
    )
    ap.add_argument(
        "--v3-arrays-npz",
        default=None,
        help="Path to saved V3 era5_1h_direct_truth_arrays_v3.npz (defaults to <run-dir>/era5_1h_direct_truth_v3/era5_1h_direct_truth_arrays_v3.npz)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to <run-dir>/era5_1h_r4_summary; NEVER v2.0.2 or v3 dirs)",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (run_dir / "era5_1h_r4_summary").resolve()
    assert_safe_output_dir(run_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = json.loads((run_dir / "prepare_status.json").read_text(encoding="utf-8"))
    if prep.get("status") != "READY":
        raise RuntimeError("Run-local prepared inputs are not READY.")

    decision_csv = Path(args.decision_csv).resolve()
    worker_sp_csv = run_dir / "inputs" / "curated_51_pathogens_v2.csv"
    dec_df, dec_summary = load_and_validate_decision_table_r4(decision_csv, worker_sp_csv)

    retained_47_idx = np.where(dec_df["is_retained_curve"].to_numpy(dtype=bool))[0]
    sp47_df = dec_df.iloc[retained_47_idx].reset_index(drop=True)

    v3_npz_path = (
        Path(args.v3_arrays_npz).resolve()
        if args.v3_arrays_npz
        else (run_dir / "era5_1h_direct_truth_v3" / "era5_1h_direct_truth_arrays_v3.npz").resolve()
    )
    if not v3_npz_path.is_file():
        raise FileNotFoundError(f"Saved V3 ERA5 1h arrays NPZ not found: {v3_npz_path}")

    crop_npz_path = Path(prep["cropgrids_npz"])
    if not crop_npz_path.is_file():
        raise FileNotFoundError(f"Missing cropgrids_npz: {crop_npz_path}")
    crop = dict(np.load(crop_npz_path, allow_pickle=False))
    act_r_crop, act_c_crop = np.where(crop["total_10crops_ha"] > 100.0)

    with np.load(v3_npz_path, allow_pickle=False) as v3:
        v3_r = v3["act_r"].astype(int)
        v3_c = v3["act_c"].astype(int)
        if not np.array_equal(v3_r, act_r_crop) or not np.array_equal(v3_c, act_c_crop):
            raise ValueError("Grid mismatch between saved V3 ERA5 NPZ and cropgrids_1deg_10crops_v201.npz!")

        v3_sp_idx = v3["retained_species_indices"].astype(int)
        v3_sp_names = [str(x).strip() for x in v3["species_clean"].tolist()]
        v3_pos_map = {int(g): i for i, g in enumerate(v3_sp_idx)}

        # Map every R4 retained global species index into its exact column in V3's 48-curve NPZ
        missing_in_v3 = [int(g) for g in retained_47_idx if int(g) not in v3_pos_map]
        if missing_in_v3:
            raise ValueError(f"R4 retained indices {missing_in_v3} missing from saved V3 ERA5 arrays!")
        v3_cols = np.array([v3_pos_map[int(g)] for g in retained_47_idx], dtype=int)

        # Strict species_clean alignment verification
        for pos47, (g_idx, col_v3) in enumerate(zip(retained_47_idx, v3_cols)):
            expected_name = str(dec_df.iloc[int(g_idx)]["species_clean"]).strip()
            actual_name = v3_sp_names[int(col_v3)]
            if expected_name != actual_name:
                raise ValueError(
                    f"Species name mismatch at R4 global idx {g_idx}: expected {expected_name!r}, got {actual_name!r}"
                )

        expected_days = int(v3["expected_days"].item())
        ann_means_47: dict[str, np.ndarray] = {}
        ann_cnts_47: dict[str, np.ndarray] = {}
        for k in ALL_ESTIMATORS:
            arr = v3[f"ann_{k}"][:, v3_cols].astype(np.float32)
            cnt = v3[f"cnt_{k}"].astype(np.int32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values found in saved ERA5 array ann_{k}!")
            ann_means_47[k] = arr
            ann_cnts_47[k] = cnt

    ha_by_crop = {cr: crop[f"ha_{cr}"][act_r_crop, act_c_crop].astype(np.float64) for cr in CROPS_10}
    total_10crops_ha = crop["total_10crops_ha"][act_r_crop, act_c_crop].astype(np.float64)
    total_9crops_ha = sum(ha_by_crop[cr] for cr in CROPS_9_PRIMARY)

    # Cross-check all 47 retained curves against frozen v2.0.2 ERA5 benchmark NPZ (hard gate <= 1e-5)
    v202_crosscheck = {}
    era5_v202_path = Path(prep.get("era5_npz", ""))
    if era5_v202_path.is_file():
        with np.load(era5_v202_path, allow_pickle=False) as e5:
            pairs_check = [
                ("24hr_utc", "era5_ann_therm_24hr"),
                ("8pt_p0_utc", "era5_ann_therm_8hr_p0"),
                ("8pt_p1_utc", "era5_ann_therm_8hr_p1"),
                ("8pt_p2_utc", "era5_ann_therm_8hr_p2"),
                ("4pt_6h_utc", "era5_ann_therm_6hr"),
            ]
            for k_new, k_old in pairs_check:
                if k_old in e5:
                    old_47 = e5[k_old][:, retained_47_idx].astype(np.float64)
                    new_47 = ann_means_47[k_new].astype(np.float64)
                    fin = np.isfinite(old_47) & np.isfinite(new_47)
                    max_d = float(np.max(np.abs(new_47[fin] - old_47[fin]))) if np.any(fin) else float("nan")
                    passed = bool(np.isfinite(max_d) and max_d <= 1e-5 and int(fin.sum()) == old_47.size)
                    v202_crosscheck[k_new] = {
                        "v202_key": k_old,
                        "n_finite_compared": int(fin.sum()),
                        "expected_total": int(old_47.size),
                        "max_abs_diff": round(max_d, 10) if np.isfinite(max_d) else None,
                        "pass": passed,
                    }
                    if not passed:
                        raise RuntimeError(
                            f"ERA5 R4 cross-check FAILED on {k_new} vs {k_old}: max_abs_diff={max_d}, fin={int(fin.sum())}/{old_47.size}"
                        )

    df_rollup, df_crop, df_sp, mask_audit = summarize_era5_1h_r4_fixed_mask(
        ann_means_47=ann_means_47,
        dec_df=dec_df,
        retained_47_idx=retained_47_idx,
        ha_by_crop=ha_by_crop,
        total_10crops_ha=total_10crops_ha,
        total_9crops_ha=total_9crops_ha,
    )

    df_rollup.to_csv(out_dir / "era5_1h_r4_rollup.csv", index=False, lineterminator="\n")
    df_crop.to_csv(out_dir / "era5_1h_r4_per_crop.csv", index=False, lineterminator="\n")
    df_sp.to_csv(out_dir / "era5_1h_r4_per_species.csv", index=False, lineterminator="\n")

    # Save compact 47-curve NPZ (idx 29 removed)
    npz_payload = {
        "act_r": act_r_crop.astype(np.int16),
        "act_c": act_c_crop.astype(np.int16),
        "retained_species_indices": retained_47_idx.astype(np.int16),
        "species_clean": np.array(sp47_df["species_clean"].astype(str).tolist(), dtype=str),
        "expected_days": np.asarray(expected_days, dtype=np.int32),
    }
    for k in ALL_ESTIMATORS:
        npz_payload[f"ann_{k}"] = ann_means_47[k].astype(np.float32)
        npz_payload[f"cnt_{k}"] = ann_cnts_47[k].astype(np.int32)
    np.savez_compressed(out_dir / "era5_1h_r4_arrays_47curves.npz", **npz_payload)

    with pd.ExcelWriter(out_dir / "ERA5_1H_R4_SUMMARY.xlsx", engine="openpyxl") as xw:
        for sheet, frame in [
            ("R4_FixedMask_Rollups", df_rollup),
            ("Per_Crop_ERA5_1h_R4", df_crop),
            ("Per_Species_47Curves", df_sp),
        ]:
            if not frame.empty:
                frame.to_excel(xw, sheet_name=sheet[:31], index=False)

    verdict = {
        "script": "resummarize_era5_1h_r4.py",
        "package_version": "2.0.2_posthoc_r4",
        "status": "DONE",
        "source_run_dir": str(run_dir),
        "source_v3_arrays_npz": str(v3_npz_path),
        "output_dir": str(out_dir),
        "period": "1985-2014",
        "expected_days": expected_days,
        "n_crop_cells": int(len(act_r_crop)),
        "n_retained_curves": int(len(retained_47_idx)),
        "era5_reference_terminology": (
            "Hourly ERA5 discrete reference (24-point 1h values on 1.5-deg conservatively regridded land cells; "
            "longitude-rounded integer-hour local-solar day). MAE measures 30-year climatological period-mean "
            "spatial error (not daily or annual forecast error). Daily Tmin/Tmax/Tmean derive from 24-point "
            "discrete hourly values (narrower than continuous station thermometer extrema, quantified separately "
            "in the local GHCN-Daily/ASOS station audit)."
        ),
        "phase_dependence_notice": (
            "3-hourly sampling discretization error depends on UTC phase (p0, p1, p2) and source stratum; "
            "all three UTC phases and Local-Solar p0 are reported alongside GC3-M."
        ),
        "fixed_24h_mask_audit": mask_audit,
        "v202_era5_benchmark_crosscheck": v202_crosscheck,
        "decision_manifest": dec_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
        "finished_utc": now_utc(),
    }
    save_json(out_dir / "era5_1h_r4_verdict.json", verdict)
    save_json(
        out_dir / "era5_1h_r4_status.json",
        dict(status="DONE", finished_utc=verdict["finished_utc"], elapsed_seconds=verdict["elapsed_seconds"]),
    )
    print(
        f"ERA5_1H_R4_STATUS=DONE | curves={len(retained_47_idx)} | "
        f"fixed_mask_checks={mask_audit['n_cross_ref_comparisons_checked']} | "
        f"elapsed={verdict['elapsed_seconds']}s | out={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
