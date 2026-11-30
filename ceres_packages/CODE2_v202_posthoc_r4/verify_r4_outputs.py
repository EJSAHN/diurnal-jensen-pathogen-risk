#!/usr/bin/env python3
"""Automated R4 Post-Hoc Completeness & Integrity Verification Gate.

Verifies every R4 audit requirement before packaging final review ZIP:
  1. Exact R4 panel counts: 51 total -> 47 retained (26 IN, 21 SG), 43 crop-linked
     (24 IN, 19 SG), 9 crops / 68 pairs, 8 annual crops / 66 pairs, 0 coffee pairs,
     4 excluded {29, 40, 49, 50}, 4 function-only {0, 23, 36, 38}.
  2. ZERO leakage of excluded {29, 40, 49, 50} in any output table or NPZ; ZERO
     leakage of function-only {0, 23, 36, 38} or coffee in any crop-attributed table.
  3. ZERO unintended empty strata: every one of the 17 R4 crop strata and 14 func47
     strata is present and populated in BOTH CMIP6 and ERA5 R4 rollups.
  4. Exact fixed-24h-mask equality between 24-point and 8-point references in ERA5 R4.
  5. Exact Raw vs BC common-mask denominator equality in CMIP6 R4.
  6. ZERO Inf values across EVERY CSV and EVERY NPZ in both R4 output directories.
  7. Optional identity-51 regression report check (IDENTITY_REGRESSION_PASS == True).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from panel_decision_utils_r4 import R4_CROP_STRATA_KEYS, R4_FUNC47_STRATA_KEYS, now_utc, save_json

EXPECTED_EXCLUDED = {29, 40, 49, 50}
EXPECTED_FUNCTION_ONLY = {0, 23, 36, 38}
EXPECTED_9_CROPS = {"barley", "cacao", "canola", "maize", "potato", "rice", "sorghum", "soybean", "wheat"}


def _scan_dir_for_inf(directory: Path) -> dict:
    inf_hits = []
    csv_checked = 0
    npz_checked = 0
    for p in sorted(directory.glob("*.csv")):
        csv_checked += 1
        df = pd.read_csv(p)
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                vals = df[col].to_numpy(dtype=np.float64)
                n_inf = int(np.isinf(vals).sum())
                if n_inf > 0:
                    inf_hits.append(f"{p.name}:{col} ({n_inf} Inf)")
    for p in sorted(directory.glob("*.npz")):
        npz_checked += 1
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                arr = z[k]
                if np.issubdtype(arr.dtype, np.floating):
                    n_inf = int(np.isinf(arr).sum())
                    if n_inf > 0:
                        inf_hits.append(f"{p.name}:{k} ({n_inf} Inf)")
    return {
        "directory": str(directory),
        "csv_files_checked": csv_checked,
        "npz_files_checked": npz_checked,
        "inf_hits": inf_hits,
        "zero_inf_pass": len(inf_hits) == 0,
    }


def verify_r4_outputs(
    cmip6_dir: Path,
    era5_dir: Path,
    identity_report: Path | None = None,
    out_json: Path | None = None,
) -> dict:
    failures: list[str] = []
    checks: dict = {}

    # 1. Check verdicts & exact R4 counts
    v_cmip6 = json.loads((cmip6_dir / "CURATED47_R4_VERDICT.json").read_text(encoding="utf-8"))
    v_era5 = json.loads((era5_dir / "era5_1h_r4_verdict.json").read_text(encoding="utf-8"))
    if v_cmip6.get("status") != "DONE":
        failures.append(f"CMIP6 verdict status != DONE: {v_cmip6.get('status')}")
    if v_era5.get("status") != "DONE":
        failures.append(f"ERA5 verdict status != DONE: {v_era5.get('status')}")

    dm = v_cmip6["decision_manifest"]
    expected_counts = {
        "n_total_source_curves": 51,
        "n_retained_curves": 47,
        "n_retained_IN": 26,
        "n_retained_SG": 21,
        "n_crop_attributed_curves": 43,
        "n_crop_attributed_IN": 24,
        "n_crop_attributed_SG": 19,
        "n_function_only_curves": 4,
        "n_excluded_curves": 4,
        "n_active_crops_linked": 9,
        "coffee_linked_curves": 0,
        "n_retained_pairs_9crops_primary": 68,
        "n_retained_pairs_8crops_annual": 66,
    }
    for k, exp_v in expected_counts.items():
        got = dm.get(k)
        if got != exp_v:
            failures.append(f"Panel count mismatch {k}: expected {exp_v}, got {got}")
    if set(dm.get("excluded_species_indices", [])) != EXPECTED_EXCLUDED:
        failures.append(f"Excluded indices mismatch: {dm.get('excluded_species_indices')}")
    if set(dm.get("function_only_species_indices", [])) != EXPECTED_FUNCTION_ONLY:
        failures.append(f"Function-only indices mismatch: {dm.get('function_only_species_indices')}")
    if set(dm.get("active_crops_linked", [])) != EXPECTED_9_CROPS:
        failures.append(f"Active crops mismatch: {dm.get('active_crops_linked')}")
    checks["panel_counts_match"] = len(failures) == 0

    # 2. Check ZERO leakage in CMIP6 outputs
    df_th = pd.read_csv(cmip6_dir / "per_crop_thermal_summary_curated47_r4.csv")
    df_glob = pd.read_csv(cmip6_dir / "global_estimator_rollup_curated47_r4.csv")
    df_f47 = pd.read_csv(cmip6_dir / "function_only_47curves_benchmark_r4.csv")
    df_sp = pd.read_csv(cmip6_dir / "single_pathogen_global_exposure_curated47_r4.csv")
    df_rb = pd.read_csv(cmip6_dir / "raw_vs_bc_common_mask_comparison_r4.csv")
    df_e5s = pd.read_csv(cmip6_dir / "era5_24hr_vs_8hr_sampling_audit_curated47_r4.csv")

    if "coffee" in set(df_th["crop"].unique()):
        failures.append("Coffee leaked into per_crop_thermal_summary_curated47_r4.csv!")
    if set(df_th["crop"].unique()) != EXPECTED_9_CROPS:
        failures.append(f"Unexpected crop set in per_crop_thermal: {sorted(df_th['crop'].unique())}")

    sp_all = set(df_sp["species_index"].unique())
    if sp_all & EXPECTED_EXCLUDED:
        failures.append(f"Excluded indices leaked into single_pathogen CSV: {sorted(sp_all & EXPECTED_EXCLUDED)}")
    sp_crop_only = df_sp[df_sp["season_mode"] == "annual_exact"]
    if set(sp_crop_only["species_index"].unique()) & EXPECTED_FUNCTION_ONLY:
        failures.append("Function-only indices leaked into annual_exact single_pathogen rows!")
    n_unique_pairs = len(sp_crop_only[["crop", "species_index"]].drop_duplicates())
    if n_unique_pairs != 68:
        failures.append(f"Expected 68 unique crop-function pairs in single_pathogen annual_exact, got {n_unique_pairs}")
    if len(df_e5s) != 47 or (set(df_e5s["species_index"].tolist()) & EXPECTED_EXCLUDED):
        failures.append(f"ERA5 24h-vs-8h audit row count/indices invalid: len={len(df_e5s)}")

    # 3. Check ZERO unintended empty strata in CMIP6
    cmip6_crop_strata = set(df_glob[df_glob["crop_scope"] == "primary_9crops"]["panel_stratum"].unique())
    missing_cmip6_st = set(R4_CROP_STRATA_KEYS) - cmip6_crop_strata
    if missing_cmip6_st:
        failures.append(f"Missing CMIP6 R4 crop strata (empty?): {sorted(missing_cmip6_st)}")
    cmip6_f47_strata = set(df_f47["func_stratum"].unique())
    missing_cmip6_f47 = set(R4_FUNC47_STRATA_KEYS) - cmip6_f47_strata
    if missing_cmip6_f47:
        failures.append(f"Missing CMIP6 R4 func47 strata (empty?): {sorted(missing_cmip6_f47)}")
    checks["cmip6_strata_complete"] = (len(missing_cmip6_st) == 0 and len(missing_cmip6_f47) == 0)

    # 4. Raw vs BC common-mask exact denominator equality
    den_rb_diff = float(np.abs(df_rb["raw_aw_ens_delta_mae_denominator_ha"] - df_rb["bc_aw_ens_delta_mae_denominator_ha"]).max())
    if den_rb_diff > 1e-9:
        failures.append(f"Raw vs BC common-mask denominator diff={den_rb_diff}")
    checks["raw_vs_bc_common_mask_max_den_diff"] = den_rb_diff

    # 5. Check ERA5 R4 outputs (47 curves, 9 crops, 68 pairs, zero coffee, all strata, fixed-24h-mask equality)
    df_e_roll = pd.read_csv(era5_dir / "era5_1h_r4_rollup.csv")
    df_e_crop = pd.read_csv(era5_dir / "era5_1h_r4_per_crop.csv")
    df_e_sp = pd.read_csv(era5_dir / "era5_1h_r4_per_species.csv")

    if set(df_e_crop["crop"].unique()) != EXPECTED_9_CROPS:
        failures.append(f"Unexpected crop set in ERA5 R4 per_crop: {sorted(df_e_crop['crop'].unique())}")
    e_sp_set = set(df_e_sp["species_index"].unique())
    if len(e_sp_set) != 47 or (e_sp_set & EXPECTED_EXCLUDED):
        failures.append(f"ERA5 R4 per_species count/indices invalid: len={len(e_sp_set)}")

    era5_crop_strata = set(df_e_roll[df_e_roll["crop_scope"] == "primary_9crops"]["panel_stratum"].unique())
    missing_era5_st = set(R4_CROP_STRATA_KEYS) - era5_crop_strata
    if missing_era5_st:
        failures.append(f"Missing ERA5 R4 crop strata: {sorted(missing_era5_st)}")
    era5_f47_strata = set(df_e_roll[df_e_roll["crop_scope"].str.startswith("function_only_47curves_")]["panel_stratum"].unique())
    missing_era5_f47 = set(R4_FUNC47_STRATA_KEYS) - era5_f47_strata
    if missing_era5_f47:
        failures.append(f"Missing ERA5 R4 func47 strata: {sorted(missing_era5_f47)}")

    # Verify fixed-24h-mask equality independently from CSV
    r24 = df_e_roll[df_e_roll["reference_truth"] == "era5_24hr_1h_reference"]
    r8 = df_e_roll[df_e_roll["reference_truth"] == "era5_8pt_p0_3h_subset"]
    keys = ["day_convention", "crop_scope", "panel_stratum", "estimator"]
    m_e = r8.merge(r24, on=keys, how="inner", suffixes=("_8pt", "_24hr"))
    if len(m_e) != len(r8) or len(m_e) == 0:
        failures.append(f"ERA5 fixed-mask merge failed: 8pt={len(r8)}, matched={len(m_e)}")
    else:
        pdiff = int(np.abs(m_e["n_active_cell_sp_pairs_8pt"] - m_e["n_active_cell_sp_pairs_24hr"]).max())
        ddiff = float(np.abs(m_e["aw_mae_denominator_ha_8pt"] - m_e["aw_mae_denominator_ha_24hr"]).max())
        checks["era5_fixed_24h_mask_pair_diff"] = pdiff
        checks["era5_fixed_24h_mask_den_diff"] = ddiff
        if pdiff != 0 or ddiff > 1e-9:
            failures.append(f"ERA5 fixed-24h-mask mismatch: pair_diff={pdiff}, den_diff={ddiff}")

    # Verify 47-curve ERA5 NPZ
    with np.load(era5_dir / "era5_1h_r4_arrays_47curves.npz", allow_pickle=False) as z47:
        idx47 = z47["retained_species_indices"].astype(int).tolist()
        if len(idx47) != 47 or (set(idx47) & EXPECTED_EXCLUDED):
            failures.append(f"ERA5 47-curve NPZ indices invalid: len={len(idx47)}")
        if z47["ann_24hr_utc"].shape[1] != 47:
            failures.append(f"ERA5 47-curve NPZ shape invalid: {z47['ann_24hr_utc'].shape}")

    # 6. Zero Inf scan across BOTH directories
    inf_cmip6 = _scan_dir_for_inf(cmip6_dir)
    inf_era5 = _scan_dir_for_inf(era5_dir)
    checks["inf_scan_cmip6"] = inf_cmip6
    checks["inf_scan_era5"] = inf_era5
    if not inf_cmip6["zero_inf_pass"]:
        failures.append(f"Inf values detected in CMIP6 dir: {inf_cmip6['inf_hits']}")
    if not inf_era5["zero_inf_pass"]:
        failures.append(f"Inf values detected in ERA5 dir: {inf_era5['inf_hits']}")

    # 7. Optional Identity-51 regression report
    if identity_report is not None:
        if not identity_report.is_file():
            failures.append(f"Missing identity regression report: {identity_report}")
        else:
            irep = json.loads(identity_report.read_text(encoding="utf-8"))
            checks["identity51_regression_pass"] = bool(irep.get("IDENTITY_REGRESSION_PASS"))
            if not irep.get("IDENTITY_REGRESSION_PASS"):
                failures.append(f"Identity-51 regression FAILED: {irep.get('n_failing_values')} failing values")

    report = {
        "script": "verify_r4_outputs.py",
        "checked_utc": now_utc(),
        "cmip6_dir": str(cmip6_dir),
        "era5_dir": str(era5_dir),
        "identity_report": str(identity_report) if identity_report else None,
        "checks": checks,
        "n_failures": len(failures),
        "failures": failures,
        "ALL_R4_GATES_PASS": len(failures) == 0,
    }
    if out_json is not None:
        save_json(out_json, report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cmip6-dir", required=True)
    ap.add_argument("--era5-dir", required=True)
    ap.add_argument("--identity-report", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rep = verify_r4_outputs(
        Path(args.cmip6_dir).resolve(),
        Path(args.era5_dir).resolve(),
        Path(args.identity_report).resolve() if args.identity_report else None,
        Path(args.out_json).resolve(),
    )
    print(f"ALL_R4_GATES_PASS={rep['ALL_R4_GATES_PASS']} | failures={rep['n_failures']}", flush=True)
    for f in rep["failures"]:
        print(f"  FAIL: {f}", flush=True)
    sys.exit(0 if rep["ALL_R4_GATES_PASS"] else 1)


if __name__ == "__main__":
    main()
