#!/usr/bin/env python3
"""Comprehensive offline unit & adversarial integration tests for CODE2 v2.0.2 Post-Hoc R4:
  - panel_decision_utils_r4.py
  - analyze_curated47_r4.py
  - resummarize_era5_1h_r4.py
  - compare_identity_regression_r4.py
  - verify_r4_outputs.py
  - RUN_ALL_R4_CERES.sh

Tests verify:
  1. Exact R4 counts: 51 -> 47 retained (26 IN, 21 SG), 43 crop-linked (24 IN, 19 SG),
     4 function-only {0, 23, 36, 38}, 4 excluded {29, 40, 49, 50}, 9 crops / 68 pairs,
     8 annual crops / 66 pairs, 0 coffee pairs, ZERO empty R4 strata, strict IN/SG
     separation, exact {30}, {48}, {30, 48} sensitivity counts, and PENDING_AUTHOR_REVIEW preservation.
  2. Strict validation rejection of mutated cardinal temperatures, non-empty retained_crop_pairs
     on excluded/function-only rows, legacy V3 process_group labels, unauthorized hosts,
     and attempts to overwrite frozen v2.0.2 OR frozen v3 directories.
  3. End-to-end synthetic 4-GCM (2-center) R4 run with sentinel poisoning (999.0 in excluded
     {29, 40, 49, 50}; 777.0 in function-only {0, 23, 36, 38} calendar slots, coffee, and
     dropped host-crop pairs) -> ZERO leakage, exact 68 pairs, zero coffee, all 17 crop strata
     + 14 func47 strata populated, per-GCM hygro agreement, thermal+hygro 1-deg maps, exact
     Raw vs BC common-mask denominator equality, and untouched frozen directories.
  4. End-to-end IDENTITY51 regression run + hardened compare_identity_regression_r4.py
     proving BOTH exact pass AND explicit rejection of injected Inf values.
  5. resummarize_era5_1h_r4.py on BOTH synthetic threshold-crossing arrays AND the REAL local
     V3 era5_1h_direct_truth_arrays_v3.npz (if present), verifying exact dropping of idx 29,
     exact fixed-24h-mask equality between 24hr and 8pt references (0 pair diff, 0.0 den diff),
     plus end-to-end verify_r4_outputs.py PASS.
  6. Byte-0 shebang (#!/usr/bin/env bash\n) and pure LF line endings on RUN_ALL_R4_CERES.sh.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
PKG_DIR = TEST_DIR.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from panel_decision_utils_r4 import (
    ANNUAL_CROPS_8,
    CROPS_10,
    CROPS_9_PRIMARY,
    R4_CROP_STRATA_KEYS,
    R4_FUNC47_STRATA_KEYS,
    assert_safe_output_dir,
    build_curated_crop_hosts,
    build_stratum_masks_r4,
    load_and_validate_decision_table_r4,
    map_global_to_local_species_cols,
)
from compare_identity_regression_r4 import compare_identity_csvs
from resummarize_era5_1h_r4 import ALL_ESTIMATORS, summarize_era5_1h_r4_fixed_mask
from verify_r4_outputs import verify_r4_outputs

REAL_R4_CSV = PKG_DIR / "inputs" / "PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv"
REAL_ID51_CSV = PKG_DIR / "inputs" / "IDENTITY51_REGRESSION_DECISION_R4.csv"
REPO_ROOT = PKG_DIR.parent.parent
REPO_WORKER_CSV = REPO_ROOT / "hpc" / "code2_v202" / "data" / "curated_51_pathogens_v2.csv"
REPO_V3_ERA5_NPZ = REPO_ROOT / "results" / "ceres_code2_v202_posthoc_v3" / "era5_1h_direct_truth_v3" / "era5_1h_direct_truth_arrays_v3.npz"


def _make_worker_csv(out_csv: Path) -> Path:
    if REPO_WORKER_CSV.is_file():
        shutil.copy2(REPO_WORKER_CSV, out_csv)
        return out_csv
    dec = pd.read_csv(REAL_R4_CSV)
    upper = dec["t_max"].astype(float) - dec["t_opt"].astype(float)
    worker = pd.DataFrame(
        {
            "species_clean": dec["species_clean"],
            "modern_accepted_name": dec["display_name"],
            "process": dec["process"],
            "t_min": dec["t_min"],
            "t_opt": dec["t_opt"],
            "t_max": dec["t_max"],
            "upper_margin_c": upper.round(4),
            "is_cliff_lt3c": (upper < 3.0).astype(int),
            "crops_matched": dec["original_hosts"],
            "iconic_disease_label": "",
            "author_reviewed_by": "TEST",
            "author_decision": "TEST",
            "audit_flag": "TEST",
        }
    )
    worker.to_csv(out_csv, index=False, lineterminator="\n")
    return out_csv


def _build_synthetic_v202_and_v3_run(tmp_dir: Path, poison_for_r4: bool = True) -> tuple[Path, Path, pd.DataFrame]:
    """Build a realistic 4-GCM (2-center) synthetic run directory with saved V3 ERA5 arrays
    and optional sentinel poisoning in R4-excluded/function-only/dropped-host slots."""
    run_dir = tmp_dir / "runs" / "CODE2_SYNTH_R4"
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (run_dir / "prepared_data").mkdir(parents=True, exist_ok=True)
    (run_dir / "gcm_outputs").mkdir(parents=True, exist_ok=True)
    (run_dir / "era5_1h_direct_truth_v3").mkdir(parents=True, exist_ok=True)

    worker_csv = _make_worker_csv(run_dir / "inputs" / "curated_51_pathogens_v2.csv")
    dec_df, _ = load_and_validate_decision_table_r4(REAL_R4_CSV, worker_csv)
    worker_df = pd.read_csv(worker_csv)
    worker_hosts = {
        cr: np.where(worker_df["crops_matched"].fillna("").apply(lambda x: cr in x.split(";")).to_numpy())[0]
        for cr in CROPS_10
    }
    curated_hosts = build_curated_crop_hosts(dec_df, CROPS_10)

    n_c = 30
    act_r = np.arange(70, 70 + n_c, dtype=np.int16)
    act_c = np.arange(100, 100 + n_c, dtype=np.int16)
    lat_1deg = np.arange(-89.5, 90.0, 1.0, dtype=np.float32)
    lon_1deg = np.arange(-179.5, 180.0, 1.0, dtype=np.float32)
    crop_dict = {"lat_1deg": lat_1deg, "lon_1deg": lon_1deg}
    total_ha = np.zeros((180, 360), dtype=np.float32)
    for ci_idx, cr in enumerate(CROPS_10):
        grid = np.zeros((180, 360), dtype=np.float32)
        grid[act_r, act_c] = 1000.0 + 100.0 * ci_idx
        crop_dict[f"ha_{cr}"] = grid
        total_ha += grid
    crop_dict["total_10crops_ha"] = total_ha
    crop_npz = run_dir / "prepared_data" / "cropgrids_1deg_10crops_v201.npz"
    np.savez_compressed(crop_npz, **crop_dict)

    # Synthetic V2.0.2 ERA5 benchmark NPZ + V3 saved (n_c, 48) ERA5 1h arrays NPZ
    rng = np.random.default_rng(123)
    e5_dict = {
        "act_r": act_r,
        "act_c": act_c,
        "era5_annual_valid_days": np.full(n_c, 10957, dtype=np.int64),
        "era5_annual_valid_days_t": np.full(n_c, 10957, dtype=np.int64),
        "era5_annual_expected_days": np.asarray(10957, dtype=np.int64),
    }
    base_e5 = rng.uniform(0.10, 0.40, size=(n_c, 51)).astype(np.float32)
    # Create deliberate 24hr vs 8pt active-threshold boundary crossings on cells 0..2!
    r24_base = base_e5.copy()
    r8_p0_base = (base_e5 + rng.uniform(-0.004, 0.004, size=(n_c, 51))).astype(np.float32)
    r24_base[0, :] = np.float32(0.008)   # < 0.01 in 24hr
    r8_p0_base[0, :] = np.float32(0.015) # >= 0.01 in 8pt (would leak into unfixed 8pt mask!)
    r24_base[1, :] = np.float32(0.015)   # >= 0.01 in 24hr
    r8_p0_base[1, :] = np.float32(0.008) # < 0.01 in 8pt (would drop in unfixed 8pt mask!)

    r8_p1_base = (base_e5 + rng.uniform(-0.004, 0.004, size=(n_c, 51))).astype(np.float32)
    r8_p2_base = (base_e5 + rng.uniform(-0.002, 0.002, size=(n_c, 51))).astype(np.float32)
    r6_base = (base_e5 + rng.uniform(-0.008, 0.008, size=(n_c, 51))).astype(np.float32)

    if poison_for_r4:
        for arr in (r24_base, r8_p0_base, r8_p1_base, r8_p2_base, r6_base):
            arr[:, [29, 40, 49, 50]] = 999.0

    e5_dict["era5_ann_therm_24hr"] = r24_base
    e5_dict["era5_ann_therm_8hr_p0"] = r8_p0_base
    e5_dict["era5_ann_therm_8hr_p1"] = r8_p1_base
    e5_dict["era5_ann_therm_8hr_p2"] = r8_p2_base
    e5_dict["era5_ann_therm_6hr"] = r6_base
    for gate in ("85", "ramp"):
        for pref in ("", "3hr_", "24hr_"):
            c_arr = rng.uniform(0.05, 0.25, size=(n_c, 51)).astype(np.float32)
            d_arr = (c_arr + rng.uniform(0.005, 0.02, size=(n_c, 51))).astype(np.float32)
            if poison_for_r4:
                c_arr[:, [29, 40, 49, 50]] = 999.0
                d_arr[:, [29, 40, 49, 50]] = -999.0
            e5_dict[f"era5_ann_{pref}coupled_{gate}"] = c_arr
            e5_dict[f"era5_ann_{pref}decoupled_{gate}"] = d_arr
    era5_npz = run_dir / "prepared_data" / "era5_1deg_1985_2014_benchmark_v202.npz"
    np.savez_compressed(era5_npz, **e5_dict)

    # Save V3 48-curve ERA5 1h NPZ (0..50 excluding 40, 49, 50; INCLUDES idx 29 which R4 must drop!)
    v3_idx = np.array([i for i in range(51) if i not in (40, 49, 50)], dtype=np.int16)
    v3_payload = {
        "act_r": act_r,
        "act_c": act_c,
        "retained_species_indices": v3_idx,
        "species_clean": np.array([str(dec_df.iloc[i]["species_clean"]) for i in v3_idx], dtype=str),
        "expected_days": np.asarray(10957, dtype=np.int32),
    }
    est_bias_map = {
        "24hr_utc": r24_base,
        "8pt_p0_utc": r8_p0_base,
        "8pt_p1_utc": r8_p1_base,
        "8pt_p2_utc": r8_p2_base,
        "4pt_6h_utc": r6_base,
        "24hr_loc": r24_base,
        "8pt_p0_loc": r8_p0_base,
    }
    for k in ALL_ESTIMATORS:
        if k in est_bias_map:
            arr51 = est_bias_map[k].copy()
        else:
            b = 0.045 if k.startswith("month") else (0.030 if k.startswith("d24") else (0.035 if k.startswith("dmid") else (0.008 if k.startswith("gc3_") else (0.006 if k.startswith("pl48") else 0.0025))))
            arr51 = np.clip(r24_base + b + rng.uniform(-0.001, 0.001, size=(n_c, 51)), 0.0, 1.0).astype(np.float32)
            if poison_for_r4:
                arr51[:, [29, 40, 49, 50]] = 999.0
        v3_payload[f"ann_{k}"] = arr51[:, v3_idx].astype(np.float32)
        v3_payload[f"cnt_{k}"] = np.full(n_c, 10957, dtype=np.int32)
    np.savez_compressed(run_dir / "era5_1h_direct_truth_v3" / "era5_1h_direct_truth_arrays_v3.npz", **v3_payload)

    (run_dir / "prepare_status.json").write_text(
        json.dumps({"status": "READY", "cropgrids_npz": str(crop_npz), "era5_npz": str(era5_npz)}, indent=2),
        encoding="utf-8",
    )

    scenario_specs = [dict(name=f"{cr}_union", crop=cr, kind="calendar_envelope") for cr in ANNUAL_CROPS_8]
    scenario_specs.append(dict(name="wheat_wwh_ir", crop="wheat", kind="calendar_alternative"))
    scenario_specs.append(dict(name="cacao_annual", crop="cacao", kind="perennial_annual"))
    scenario_specs.append(dict(name="coffee_annual", crop="coffee", kind="perennial_annual"))

    gcms = [("GCM_A1", "CENTER_A"), ("GCM_A2", "CENTER_A"), ("GCM_B1", "CENTER_B"), ("GCM_B2", "CENTER_B")]
    (run_dir / "run_metadata.json").write_text(json.dumps({"n_gcms": len(gcms)}, indent=2), encoding="utf-8")

    therm_ests = (
        "3hr", "month", "d24_gcm", "dmid_gcm", "gc3_gcm", "gc3m_gcm", "pl_gcm",
        "3hr_loc", "d24_loc", "gc3_loc", "gc3m_loc", "pl_loc",
        "3hr_bc", "month_bc", "d24_bc", "gc3_bc", "gc3m_bc", "pl_bc",
    )
    hygro_ests = (
        "3hr_coupled_85", "3hr_decoupled_85", "daily_naive_85",
        "3hr_coupled_ramp", "3hr_decoupled_ramp", "daily_naive_ramp",
        "6hr_coupled_85", "6hr_decoupled_85", "6hr_daily_naive_85",
        "6hr_coupled_ramp", "6hr_decoupled_ramp", "6hr_daily_naive_ramp",
    )

    base_h = rng.uniform(0.15, 0.35, size=(n_c, 51)).astype(np.float32)
    base_d = rng.uniform(0.03, 0.06, size=(n_c, 51)).astype(np.float32)

    for gi, (src, ctr) in enumerate(gcms):
        sd = {
            "act_r": act_r,
            "act_c": act_c,
            "species_clean": np.array(dec_df["species_clean"].astype(str).tolist(), dtype=str),
            "scenario_specs": np.asarray(json.dumps(scenario_specs)),
        }
        for spec in scenario_specs:
            nm, cr = spec["name"], spec["crop"]
            sd[f"season_cells_{nm}"] = np.arange(n_c, dtype=np.int32)
            sd[f"season_species_{nm}"] = worker_hosts[cr].astype(np.int16)

        for tag in ("hist", "ssp245", "ssp585"):
            shift_p = 0.0 if tag == "hist" else (0.6 if tag == "ssp245" else 1.0)
            sd[f"annual_{tag}_expected_days"] = np.asarray(10957, dtype=np.int32)

            for est in therm_ests:
                noise = rng.uniform(-0.005, 0.005, size=(n_c, 51)).astype(np.float32)
                est_bias = 0.04 if est.startswith("month") else (0.02 if est.startswith("d24") else 0.003)
                if est in ("3hr", "3hr_loc", "3hr_bc"):
                    est_bias = 0.0
                val = np.clip(base_h + shift_p * base_d + est_bias + noise, 0.0, 1.0).astype(np.float32)
                if tag == "hist":
                    if est.endswith("_bc"):
                        val[0, :] = 0.002
                        val[1, :] = 0.25
                    else:
                        val[0, :] = 0.25
                        val[1, :] = 0.002
                if poison_for_r4:
                    val[:, [29, 40, 49, 50]] = 999.0
                    val[:, [0, 23, 36, 38]] = np.float32(0.30 + 0.05 * shift_p + 0.002 * gi)
                sd[f"annual_{tag}_therm_{est}"] = val
                sd[f"annual_{tag}_count_{est}"] = np.full(n_c, 10957, dtype=np.int32)

            for est in hygro_ests:
                is_dec = "decoupled" in est
                is_nai = "naive" in est
                # Historical negative cov (-0.015), shifting toward positive in future (+0.005)
                cov_offset = (0.015 if is_dec else 0.0) if tag == "hist" else (-0.005 if is_dec else 0.0)
                val = np.clip(0.12 + 0.02 * shift_p + cov_offset + (0.03 if is_nai else 0.0) + rng.uniform(-0.002, 0.002, size=(n_c, 51)), 0.0, 1.0).astype(np.float32)
                if poison_for_r4:
                    val[:, [29, 40, 49, 50]] = 999.0
                sd[f"annual_{tag}_hygro_{est}"] = val
                sd[f"annual_{tag}_count_{est}"] = np.full(n_c, 10957, dtype=np.int32)

            for spec in scenario_specs:
                nm, cr = spec["name"], spec["crop"]
                w_sp = worker_hosts[cr]
                cur_set = set(curated_hosts[cr].tolist())
                sd[f"season_{tag}_{nm}_expected_days"] = np.full(n_c, 4500.0, dtype=np.float32)
                for est in therm_ests:
                    arr = sd[f"annual_{tag}_therm_{est}"][:, w_sp].copy()
                    if poison_for_r4:
                        for loc_i, g_sp in enumerate(w_sp):
                            if int(g_sp) not in cur_set:
                                arr[:, loc_i] = 999.0 if int(g_sp) in (29, 40, 49, 50) else 777.0
                    sd[f"season_{tag}_{nm}_therm_{est}"] = arr
                    sd[f"season_{tag}_{nm}_count_{est}"] = np.full(n_c, 4500.0, dtype=np.float32)
                for est in hygro_ests:
                    arr = sd[f"annual_{tag}_hygro_{est}"][:, w_sp].copy()
                    if poison_for_r4:
                        for loc_i, g_sp in enumerate(w_sp):
                            if int(g_sp) not in cur_set:
                                arr[:, loc_i] = 999.0 if int(g_sp) in (29, 40, 49, 50) else 777.0
                    sd[f"season_{tag}_{nm}_hygro_{est}"] = arr
                    sd[f"season_{tag}_{nm}_count_{est}"] = np.full(n_c, 4500.0, dtype=np.float32)

        npz_path = run_dir / "gcm_outputs" / f"task_{gi:02d}_global_1deg_12mo.npz"
        np.savez_compressed(npz_path, **sd)
        (run_dir / "gcm_outputs" / f"task_{gi:02d}_status.json").write_text(
            json.dumps({"task_index": gi, "source_id": src, "modeling_center": ctr, "status": "DONE", "output_npz": str(npz_path)}, indent=2),
            encoding="utf-8",
        )

    return tmp_dir, run_dir, dec_df


class TestR4PosthocPackage(unittest.TestCase):
    def test_01_r4_manifest_exact_counts_and_strict_strata(self):
        with tempfile.TemporaryDirectory() as td:
            w_csv = _make_worker_csv(Path(td) / "worker.csv")
            dec_df, summary = load_and_validate_decision_table_r4(REAL_R4_CSV, w_csv)

            self.assertEqual(summary["n_total_source_curves"], 51)
            self.assertEqual(summary["n_retained_curves"], 47)
            self.assertEqual(summary["n_retained_IN"], 26)
            self.assertEqual(summary["n_retained_SG"], 21)
            self.assertEqual(summary["n_crop_attributed_curves"], 43)
            self.assertEqual(summary["n_crop_attributed_IN"], 24)
            self.assertEqual(summary["n_crop_attributed_SG"], 19)
            self.assertEqual(summary["n_function_only_curves"], 4)
            self.assertEqual(summary["n_excluded_curves"], 4)
            self.assertEqual(summary["excluded_species_indices"], [29, 40, 49, 50])
            self.assertEqual(summary["function_only_species_indices"], [0, 23, 36, 38])
            self.assertEqual(summary["aerial_in_example_indices"], [2, 7, 9])
            self.assertEqual(summary["taxon_mapping_unresolved_indices"], [30])
            self.assertEqual(summary["legacy_source_conflict_indices"], [48])
            self.assertEqual(summary["coffee_linked_curves"], 0)
            self.assertEqual(summary["n_active_crops_linked"], 9)
            self.assertEqual(summary["n_retained_pairs_9crops_primary"], 68)
            self.assertEqual(summary["n_retained_pairs_8crops_annual"], 66)
            self.assertEqual(summary["n_retained_pairs_10crops"], 68)
            self.assertFalse(summary["author_review_complete"])
            self.assertEqual(summary["pending_author_review_count"], 51)

            hosts = build_curated_crop_hosts(dec_df, CROPS_10)
            self.assertEqual(len(hosts["coffee"]), 0)
            self.assertEqual(hosts["cacao"].tolist(), [33, 39])
            for cr, arr in hosts.items():
                for bad in (0, 23, 29, 36, 38, 40, 49, 50):
                    self.assertNotIn(bad, arr.tolist(), msg=f"Leaked idx {bad} into {cr}")

            masks = build_stratum_masks_r4(dec_df)
            # Zero unintended empty strata!
            for k in R4_CROP_STRATA_KEYS:
                self.assertGreater(int(masks[k].sum()), 0, msg=f"Empty R4 crop stratum: {k}")
            for k in R4_FUNC47_STRATA_KEYS:
                self.assertGreater(int(masks[k].sum()), 0, msg=f"Empty R4 func47 stratum: {k}")

            # Strict IN vs SG separation (zero overlap!)
            self.assertEqual(int((masks["IN_only"] & masks["SG_only"]).sum()), 0)
            self.assertEqual(int((masks["IN_aerial_example_3rusts"] & masks["SG_only"]).sum()), 0)
            self.assertEqual(int((masks["SG_aerial_floral_disease_proxy"] & masks["IN_only"]).sum()), 0)

            # Exact expected curve counts
            self.assertEqual(int(masks["IN_aerial_example_3rusts"].sum()), 3)
            self.assertEqual(int(masks["IN_soil_or_seedling"].sum()), 13)
            self.assertEqual(int(masks["IN_mixed_organ_or_stage"].sum()), 5)
            self.assertEqual(int(masks["IN_mixed_or_unresolved_source"].sum()), 3)
            self.assertEqual(int(masks["SG_aerial_disease_proxy"].sum()), 10)
            self.assertEqual(int(masks["SG_floral_disease_proxy"].sum()), 2)
            self.assertEqual(int(masks["SG_aerial_floral_disease_proxy"].sum()), 13)
            self.assertEqual(int(masks["sens_exclude_idx30_taxon_unresolved"].sum()), 42)
            self.assertEqual(int(masks["sens_exclude_idx48_legacy_conflict"].sum()), 42)
            self.assertEqual(int(masks["sens_exclude_idx30_and_48"].sum()), 41)
            self.assertEqual(int(masks["func47_all_retained"].sum()), 47)
            self.assertEqual(int(masks["func47_crop_linked_43"].sum()), 43)
            self.assertEqual(int(masks["func47_function_only_4"].sum()), 4)

    def test_02_validation_rejects_corruptions_legacy_labels_and_frozen_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            w_csv = _make_worker_csv(tdp / "worker.csv")

            # Legacy V3 process_group must be rejected!
            df_old = pd.read_csv(REAL_R4_CSV)
            df_old.loc[df_old["source_species_index"] == 2, "process_group"] = "ABOVEGROUND_OR_MIXED"
            p_old = tdp / "old_pg.csv"
            df_old.to_csv(p_old, index=False)
            with self.assertRaises(ValueError):
                load_and_validate_decision_table_r4(p_old, w_csv)

            # Mutated cardinal temp
            df_t = pd.read_csv(REAL_R4_CSV)
            df_t.loc[df_t["source_species_index"] == 29, "t_opt"] = 18.0
            p_t = tdp / "bad_temp.csv"
            df_t.to_csv(p_t, index=False)
            with self.assertRaises(ValueError):
                load_and_validate_decision_table_r4(p_t, w_csv)

            # Non-empty retained_crop_pairs on FUNCTION_ONLY (idx 23)
            df_f = pd.read_csv(REAL_R4_CSV)
            df_f.loc[df_f["source_species_index"] == 23, "retained_crop_pairs"] = "coffee"
            p_f = tdp / "bad_fn.csv"
            df_f.to_csv(p_f, index=False)
            with self.assertRaises(ValueError):
                load_and_validate_decision_table_r4(p_f, w_csv)

            # Protected v2.0.2 AND v3 directories must all be rejected!
            run_dir = tdp / "run"
            for bad_out in (
                run_dir,
                run_dir / "analysis",
                run_dir / "analysis" / "sub",
                run_dir / "gcm_outputs",
                run_dir / "analysis_curated48_v3",
                run_dir / "era5_1h_direct_truth_v3",
                run_dir / "analysis_identity51_check",
            ):
                with self.assertRaises(ValueError):
                    assert_safe_output_dir(run_dir, bad_out)
            assert_safe_output_dir(run_dir, run_dir / "analysis_curated47_r4")
            assert_safe_output_dir(run_dir, run_dir / "era5_1h_r4_summary")

    def test_03_end_to_end_r4_cmip6_era5_and_verification_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root, run_dir, _ = _build_synthetic_v202_and_v3_run(Path(td), poison_for_r4=True)
            out_cmip6 = run_dir / "analysis_curated47_r4"
            out_era5 = run_dir / "era5_1h_r4_summary"

            r1 = subprocess.run(
                [
                    sys.executable,
                    str(PKG_DIR / "analyze_curated47_r4.py"),
                    "--project-root", str(root),
                    "--run-dir", str(run_dir),
                    "--decision-csv", str(REAL_R4_CSV),
                    "--out-dir", str(out_cmip6),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, msg=f"CMIP6 STDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}")
            self.assertFalse((run_dir / "analysis").exists())

            r2 = subprocess.run(
                [
                    sys.executable,
                    str(PKG_DIR / "resummarize_era5_1h_r4.py"),
                    "--project-root", str(root),
                    "--run-dir", str(run_dir),
                    "--decision-csv", str(REAL_R4_CSV),
                    "--out-dir", str(out_era5),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, msg=f"ERA5 STDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}")

            # Check ZERO sentinel leakage (< 1.0) everywhere!
            df_glob = pd.read_csv(out_cmip6 / "global_estimator_rollup_curated47_r4.csv")
            self.assertTrue((df_glob["aw_ens_delta_mae"] < 1.0).all())
            self.assertTrue((df_glob["aw_ens_hist_mae"] < 1.0).all())
            self.assertIn("primary_9crops_68pairs", set(df_glob["crop_scope"].unique()))
            self.assertIn("annual_8crops_66pairs", set(df_glob["crop_scope"].unique()))
            self.assertFalse(any("10crops" in s for s in df_glob["crop_scope"].unique()))

            df_hpg = pd.read_csv(out_cmip6 / "annual_global_hygro_pergcm_agreement_r4.csv")
            self.assertGreater(len(df_hpg), 0)
            self.assertTrue((df_hpg["n_gcms_positive_shift"] == 4).all())

            # Thermal + hygro maps saved in NPZ
            with np.load(out_cmip6 / "global_maps_1deg_curated47_r4.npz", allow_pickle=False) as mp:
                self.assertIn("raw_gcm_ssp585_primary_9crops_68pairs_month_delta_mae", mp.files)
                self.assertIn("raw_gcm_ssp585_primary_9crops_68pairs_month_bias_gt_sd_pct", mp.files)
                self.assertIn("hygro_85_ssp585_primary_9crops_68pairs_cov_change", mp.files)
                self.assertIn("hygro_85_ssp585_primary_9crops_68pairs_cov_reversal_pct", mp.files)

            # ERA5 R4 fixed-24h-mask prevented synthetic boundary crossing!
            v_e5 = json.loads((out_era5 / "era5_1h_r4_verdict.json").read_text(encoding="utf-8"))
            self.assertTrue(v_e5["fixed_24h_mask_audit"]["FIXED_24H_MASK_EQUALITY_PASS"])
            self.assertGreater(v_e5["fixed_24h_mask_audit"]["utc_unfixed_8pt_only_pairs_prevented"], 0)
            self.assertGreater(v_e5["fixed_24h_mask_audit"]["utc_unfixed_24hr_only_pairs_retained"], 0)

            # Full R4 verification gate must PASS!
            gate_rep = verify_r4_outputs(out_cmip6, out_era5, out_json=run_dir / "gate_report.json")
            self.assertTrue(gate_rep["ALL_R4_GATES_PASS"], msg=f"Gate failures: {gate_rep['failures']}")

    def test_04_identity51_mode_and_hardened_inf_comparator(self):
        with tempfile.TemporaryDirectory() as td:
            root, run_dir, _ = _build_synthetic_v202_and_v3_run(Path(td), poison_for_r4=False)
            out_id = run_dir / "analysis_identity51_r4_check"
            r = subprocess.run(
                [
                    sys.executable,
                    str(PKG_DIR / "analyze_curated47_r4.py"),
                    "--project-root", str(root),
                    "--run-dir", str(run_dir),
                    "--decision-csv", str(REAL_ID51_CSV),
                    "--out-dir", str(out_id),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, msg=f"ID51 STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
            csv_path = out_id / "per_crop_thermal_summary_curated47_r4.csv"
            df = pd.read_csv(csv_path)
            self.assertEqual(len(set(df["crop"].unique())), 10)  # All 10 crops incl. coffee in IDENTITY51!

            # Self-comparison must PASS
            rep_ok = compare_identity_csvs(csv_path, csv_path, Path(td) / "ok.json")
            self.assertTrue(rep_ok["IDENTITY_REGRESSION_PASS"])

            # Injecting a single Inf into one cell must FAIL (closing V3 comparator hole!)
            df_inf = df.copy()
            df_inf.loc[0, "aw_ens_delta_mae"] = np.inf
            inf_csv = Path(td) / "with_inf.csv"
            df_inf.to_csv(inf_csv, index=False)
            rep_bad = compare_identity_csvs(csv_path, inf_csv, Path(td) / "bad.json")
            self.assertFalse(rep_bad["IDENTITY_REGRESSION_PASS"])
            self.assertGreater(rep_bad["total_inf_values"], 0)

    def test_05_real_v3_era5_npz_slice_and_fixed_mask_check(self):
        """If the real Ceres V3 era5_1h_direct_truth_arrays_v3.npz is present locally,
        verify exact 48->47 slicing (dropping idx 29) and fixed-24h-mask equality on REAL 30-year data."""
        if not REPO_V3_ERA5_NPZ.is_file():
            self.skipTest("Local V3 ERA5 NPZ not present; skipped.")
        with tempfile.TemporaryDirectory() as td:
            w_csv = _make_worker_csv(Path(td) / "worker.csv")
            dec_df, _ = load_and_validate_decision_table_r4(REAL_R4_CSV, w_csv)
            retained_47 = np.where(dec_df["is_retained_curve"].to_numpy(dtype=bool))[0]
            self.assertEqual(len(retained_47), 47)
            self.assertNotIn(29, retained_47.tolist())

            with np.load(REPO_V3_ERA5_NPZ, allow_pickle=False) as v3:
                v3_idx = v3["retained_species_indices"].astype(int)
                pos = {int(g): i for i, g in enumerate(v3_idx)}
                cols = np.array([pos[int(g)] for g in retained_47], dtype=int)
                ann47 = {k: v3[f"ann_{k}"][:, cols] for k in ALL_ESTIMATORS}
                n_c = len(v3["act_r"])

            # Use uniform weights locally to exercise full real 9287x47 ERA5 arrays & fixed-mask check
            ha_uniform = {cr: np.full(n_c, 1000.0, dtype=np.float64) for cr in CROPS_10}
            tot10 = sum(ha_uniform[cr] for cr in CROPS_10)
            tot9 = sum(ha_uniform[cr] for cr in CROPS_9_PRIMARY)
            df_roll, df_crop, df_sp, audit = summarize_era5_1h_r4_fixed_mask(
                ann_means_47=ann47,
                dec_df=dec_df,
                retained_47_idx=retained_47,
                ha_by_crop=ha_uniform,
                total_10crops_ha=tot10,
                total_9crops_ha=tot9,
            )
            self.assertTrue(audit["FIXED_24H_MASK_EQUALITY_PASS"])
            self.assertEqual(audit["max_active_pair_count_diff"], 0)
            self.assertEqual(audit["max_denominator_ha_diff"], 0.0)
            # On real 30-yr ERA5, confirm non-zero unfixed boundary crossings were genuinely prevented!
            self.assertGreater(audit["utc_unfixed_8pt_only_pairs_prevented"], 0)
            self.assertGreater(audit["loc_unfixed_8pt_only_pairs_prevented"], 0)
            self.assertEqual(len(df_sp["species_index"].unique()), 47)
            self.assertNotIn(29, set(df_sp["species_index"].unique()))
            self.assertNotIn("coffee", set(df_crop["crop"].unique()))

    def test_06_shell_shebang_byte0_and_lf_endings(self):
        sh_path = PKG_DIR / "RUN_ALL_R4_CERES.sh"
        raw = sh_path.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), msg="RUN_ALL_R4_CERES.sh must start on byte 0 with LF shebang!")
        self.assertNotIn(b"\r\n", raw, msg="CRLF found in RUN_ALL_R4_CERES.sh!")


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
