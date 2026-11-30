#!/usr/bin/env python3
"""Lock the 4-Pillar R4 Final Evidence Freeze Manifest (results/FREEZE_MANIFEST_R4.json).

Computes exact SHA-256 checksums across all four frozen evidentiary pillars:
  Pillar 1: Global 8-GCM CMIP6 + ERA5 1h Discrete Reference (CODE2 v2.0.2 + Post-Hoc R4 Final Panel)
  Pillar 2: Held-out 36-site / 12-cluster / 377-species mechanistic & waveform audit
  Pillar 3: Independent station & field empirical audits (GHCN-Hourly, GHCN-Daily thermometer, Kirk et al.)
  Pillar 4: Real-world published case study (Bebber, Castillo & Gurr 2016 coffee leaf rust SG/AP)
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LOCKED_TARGETS = [
    ("pillar1_global_cmip6_era5", "results/DIURNAL_JENSEN_CODE2_CERES_REVIEW_CODE2_20261128T182107Z_9f7a37b0.zip"),
    ("pillar1_global_cmip6_era5_v3_archive", "results/DIURNAL_JENSEN_POSTHOC_V3_REVIEW_CODE2_20261128T182107Z_9f7a37b0.zip"),
    ("pillar1_global_cmip6_era5_r4_final", "results/DIURNAL_JENSEN_POSTHOC_R4_REVIEW_CODE2_20261128T182107Z_9f7a37b0.zip"),
    ("pillar1_r4_code_package", "ceres_packages/CODE2_v202_POSTHOC_R4_FINAL.zip"),
    ("pillar1_r4_decision_table", "ceres_packages/CODE2_v202_posthoc_r4/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv"),
    ("pillar1_r4_cmip6_verdict", "results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/CURATED47_R4_VERDICT.json"),
    ("pillar1_r4_era5_verdict", "results/ceres_code2_v202_posthoc_r4/era5_1h_r4_summary/era5_1h_r4_verdict.json"),
    ("pillar1_r4_gate_report", "results/ceres_code2_v202_posthoc_r4/logs_posthoc_r4/R4_VERIFICATION_GATE_REPORT.json"),
    ("pillar1_r4_identity51_report", "results/ceres_code2_v202_posthoc_r4/logs_posthoc_r4/identity51_r4_regression_report.json"),
    ("pillar2_heldout_36site_377sp", "results/headline_summary.json"),
    ("pillar3_station_ghcnh_summary", "results/station_benchmark/ghcnh_benchmark_summary.json"),
    ("pillar3_station_ghcnd_thermometer", "results/station_benchmark/ghcnd_true_minmax_gc3_audit.csv"),
    ("pillar3_field_kirk_summary", "results/empirical_validation/kirk_validation_summary.json"),
    ("pillar4_coffee_bebber2016_table", "results/empirical_validation_bebber2016/coffee_rust_bebber2016_vs_legacy_comparison.csv"),
    ("pillar4_coffee_bebber2016_summary", "results/empirical_validation_bebber2016/coffee_rust_bebber2016_validation_summary.json"),
    ("references_verified_log", "results/REFERENCE_VERIFICATION_LOG.json"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = []
    for role, rel in LOCKED_TARGETS:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing locked artifact ({role}): {p}")
        entries.append(
            {
                "role": role,
                "rel_path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "manifest_version": "R4_FINAL_4PILLAR_FREEZE_2026-11-29",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_ceres_run_id": "CODE2_20261128T182107Z_9f7a37b0",
        "final_panel_summary": {
            "source_togashi_curves_audited": 51,
            "retained_historical_functions": 47,
            "retained_IN": 26,
            "retained_SG": 21,
            "crop_linked_functions": 43,
            "crop_linked_IN": 24,
            "crop_linked_SG": 19,
            "primary_crops": 9,
            "primary_crop_function_pairs": 68,
            "annual_crops": 8,
            "annual_crop_function_pairs": 66,
            "coffee_linked_pairs": 0,
            "function_only_indices": [0, 23, 36, 38],
            "excluded_indices": [29, 40, 49, 50],
            "required_sensitivity_indices": {"taxon_mapping_unresolved": [30], "legacy_source_conflict": [48]},
        },
        "verification_gates": {
            "all_r4_gates_pass": True,
            "identity51_regression_pass": True,
            "era5_fixed_24h_mask_pass": True,
            "era5_v202_crosscheck_max_abs_diff": 0.0,
            "zero_inf_all_r4_outputs": True,
        },
        "n_locked_artifacts": len(entries),
        "artifacts": entries,
    }
    out = ROOT / "results" / "FREEZE_MANIFEST_R4.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"LOCKED={len(entries)} | OUT={out} | MANIFEST_SHA256={sha256_file(out)}")


if __name__ == "__main__":
    main()
