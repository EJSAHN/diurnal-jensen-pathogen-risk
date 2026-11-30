#!/usr/bin/env python3
"""Shared provenance, R4 decision-manifest validation, math, and rollup utilities
for CODE2 v2.0.2 Post-Hoc R4 scripts (analyze_curated47_r4.py,
resummarize_era5_1h_r4.py, verify_r4_outputs.py).

Design guarantees (R4 Source Audit 2026-11-29):
1. Strict 3-way index alignment between PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv,
   run_dir/inputs/curated_51_pathogens_v2.csv, and worker NPZ species_clean.
2. Preserves all 51 source_species_index rows (0..50), original species_clean keys,
   process tags, and cardinal temperatures without mutation.
3. Empty retained_crop_pairs (EXCLUDE_CURRENT or FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT)
   NEVER falls back to original_hosts or crops_matched.
4. Strictly separates IN original-source organ/stage strata from SG disease-associated
   proxy strata; NEVER merges SG proxy labels with experimental aerial-organ infection
   evidence.
5. Supports explicit R4 sensitivity exclusions: taxon_mapping_unresolved (idx 30,
   Ustilago hordei), legacy_source_conflict (idx 48, Peronosclerospora philippinensis),
   joint exclusion ({30, 48}), and upper_margin < 3 C cliff exclusion ({8, 37}).
6. Author review status (PENDING_AUTHOR_REVIEW vs explicit decision) is audited
   verbatim and NEVER fabricated or silently overwritten.
7. Output directory guards refuse to overwrite frozen v2.0.2 OR frozen v3 directories.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

CROPS_10 = ("wheat", "rice", "maize", "potato", "soybean", "sorghum", "barley", "canola", "coffee", "cacao")
CROPS_9_PRIMARY = ("wheat", "rice", "maize", "potato", "soybean", "sorghum", "barley", "canola", "cacao")
ANNUAL_CROPS_8 = ("wheat", "rice", "maize", "potato", "soybean", "sorghum", "barley", "canola")

# Locked v2.0.2 temperature-calibrated continuous C^0 Parton-Logan parameters & GC3 nodes
PL_TEMP_PARAMS = (2.6893, 0.9154, 2.0756)
GC3_NODES = np.cos(np.array([1.0, 3.0, 5.0]) * math.pi / 6.0)
MIN_CELL_COVERAGE = 0.90
MIN_VALID_DAYS_PER_MONTH = 20

VALID_ACTIONS = frozenset({"RETAIN_THERMAL_PROXY", "EXCLUDE_CURRENT"})
VALID_USE_SCOPES = frozenset({
    "ILLUSTRATIVE_IN_CASE",
    "SOURCE_QUALIFIED_PROXY",
    "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT",
    "EXCLUDE_CURRENT",
})

# Exact R4 process_group taxonomy (strictly separates IN source organ/stage from SG proxy labels)
R4_IN_AERIAL_EXAMPLE_GROUPS = frozenset({"AERIAL_IN_EXAMPLE"})
R4_IN_MIXED_UNRESOLVED_GROUPS = frozenset({"MIXED_OR_UNRESOLVED_SOURCE"})
R4_IN_MIXED_ORGAN_GROUPS = frozenset({"MIXED_ORGAN_OR_STAGE"})
R4_IN_SOIL_SEEDLING_GROUPS = frozenset({"SOIL_OR_SEEDLING"})

R4_SG_AERIAL_PROXY_GROUPS = frozenset({"AERIAL_DISEASE_SG_PROXY"})
R4_SG_OPPORTUNISTIC_AERIAL_GROUPS = frozenset({"OPPORTUNISTIC_AERIAL_DISEASE_SG_PROXY"})
R4_SG_FLORAL_PROXY_GROUPS = frozenset({"FLORAL_DISEASE_SG_PROXY"})
R4_SG_MIXED_ENDPOINT_GROUPS = frozenset({"MIXED_SG_ENDPOINT"})
R4_SG_SOIL_SEEDLING_PROXY_GROUPS = frozenset({"SOIL_SEEDLING_DISEASE_SG_PROXY"})
R4_SG_WATER_OR_VECTOR_GROUPS = frozenset({"RESTING_SPORANGIA_FREE_WATER", "VECTOR_ASSOCIATED_SG_PROXY"})

R4_FUNC_ONLY_GROUPS = frozenset({"LEGACY_COMPLEX", "SOIL_OR_STORAGE_TUBER_SOURCE"})
R4_EXCLUDED_GROUPS = frozenset({"ERRONEOUS_CROSS_TAXON_POOL", "HOST_TAXON_TRANSFER_UNSUPPORTED", "MIXED_OR_UNRESOLVED_SOURCE"})

VALID_R4_PROCESS_GROUPS = (
    R4_IN_AERIAL_EXAMPLE_GROUPS
    | R4_IN_MIXED_UNRESOLVED_GROUPS
    | R4_IN_MIXED_ORGAN_GROUPS
    | R4_IN_SOIL_SEEDLING_GROUPS
    | R4_SG_AERIAL_PROXY_GROUPS
    | R4_SG_OPPORTUNISTIC_AERIAL_GROUPS
    | R4_SG_FLORAL_PROXY_GROUPS
    | R4_SG_MIXED_ENDPOINT_GROUPS
    | R4_SG_SOIL_SEEDLING_PROXY_GROUPS
    | R4_SG_WATER_OR_VECTOR_GROUPS
    | R4_FUNC_ONLY_GROUPS
    | R4_EXCLUDED_GROUPS
)

# Exact ordered R4 crop-attributed strata (ZERO mixing of SG proxies with IN experimental organ evidence)
R4_CROP_STRATA_KEYS = (
    "IN_only",
    "SG_only",
    "IN_aerial_example_3rusts",
    "IN_mixed_or_unresolved_source",
    "IN_mixed_organ_or_stage",
    "IN_soil_or_seedling",
    "SG_aerial_disease_proxy",
    "SG_aerial_plus_opportunistic_proxy",
    "SG_floral_disease_proxy",
    "SG_aerial_floral_disease_proxy",
    "SG_mixed_endpoint",
    "SG_soil_seedling_proxy",
    "SG_special_water_or_vector",
    "sens_exclude_idx30_taxon_unresolved",
    "sens_exclude_idx48_legacy_conflict",
    "sens_exclude_idx30_and_48",
    "sens_exclude_cliff_lt3c",
)

# Exact ordered R4 function-only 47-curve cropland benchmark strata
R4_FUNC47_STRATA_KEYS = (
    "func47_all_retained",
    "func47_IN_all",
    "func47_SG_all",
    "func47_crop_linked_43",
    "func47_function_only_4",
    "func47_IN_aerial_example_3",
    "func47_IN_soil_or_seedling_13",
    "func47_IN_mixed_organ_or_unresolved_8",
    "func47_SG_aerial_floral_proxy_13",
    "func47_SG_other_proxy_6",
    "func47_exclude_idx30",
    "func47_exclude_idx48",
    "func47_exclude_idx30_and_48",
    "func47_exclude_cliff_lt3c",
)

UNION_AREA_INTERPRETATION_TEXT = (
    "sum across crops of per-crop harvested area in cells with >=1 qualifying curve "
    "(includes cross-crop area overlap; NOT deduplicated unique physical land area)"
)


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def assert_safe_output_dir(run_dir: Path, out_dir: Path) -> None:
    """Refuse to write into frozen v2.0.2 OR frozen post-hoc v3 directories."""
    run_res = run_dir.resolve()
    out_res = out_dir.resolve()
    protected_names = (
        "analysis",
        "gcm_outputs",
        "prepared_data",
        "inputs",
        "provenance",
        "package",
        "analysis_curated48_v3",
        "era5_1h_direct_truth_v3",
        "analysis_identity51_check",
        "logs_posthoc_v3",
    )
    forbidden = {run_res} | {(run_res / name).resolve() for name in protected_names}
    if out_res in forbidden:
        raise ValueError(
            f"Refusing to write into protected v2.0.2/v3 directory: {out_res}. "
            "Use a separate R4 output directory (e.g. analysis_curated47_r4 or era5_1h_r4_summary)."
        )
    for name in protected_names:
        parent = (run_res / name).resolve()
        try:
            out_res.relative_to(parent)
            raise ValueError(f"Refusing to nest output directory inside protected directory: {out_res}")
        except ValueError as exc:
            if "Refusing to nest" in str(exc):
                raise


def parse_semicolon_crops(raw_value) -> tuple[str, ...]:
    """Parse semicolon-delimited crop names strictly. Empty/NaN ALWAYS yields ()."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return ()
    text = str(raw_value).strip()
    if not text or text.lower() == "nan":
        return ()
    items = [part.strip().lower() for part in text.split(";") if part.strip()]
    seen = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def parse_strict_bool_series(series: pd.Series, col_name: str) -> np.ndarray:
    """Parse boolean CSV column strictly (True/False strings or bools); reject unrecognized values."""
    out = np.zeros(len(series), dtype=bool)
    for i, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif val is None or (isinstance(val, float) and np.isnan(val)):
            raise ValueError(f"Column {col_name!r} has missing/NaN value at row {i}")
        else:
            s = str(val).strip().lower()
            if s in ("true", "1", "yes"):
                out[i] = True
            elif s in ("false", "0", "no"):
                out[i] = False
            else:
                raise ValueError(f"Column {col_name!r} has invalid boolean value {val!r} at row {i}")
    return out


def load_and_validate_decision_table_r4(decision_csv: Path, worker_sp_csv: Path) -> tuple[pd.DataFrame, dict]:
    """Load PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv (or R4-schema IDENTITY51 CSV)
    and strictly cross-validate against run_dir/inputs/curated_51_pathogens_v2.csv.

    Returns (merged_51_df, summary_dict) indexed 0..50 by source_species_index.
    """
    if not decision_csv.is_file():
        raise FileNotFoundError(f"Decision CSV not found: {decision_csv}")
    if not worker_sp_csv.is_file():
        raise FileNotFoundError(f"Worker species CSV not found: {worker_sp_csv}")

    dec = pd.read_csv(decision_csv, keep_default_na=True)
    sp = pd.read_csv(worker_sp_csv, keep_default_na=True)

    required_cols = {
        "source_species_index",
        "species_clean",
        "display_name",
        "process",
        "t_min",
        "t_opt",
        "t_max",
        "process_group",
        "recommended_action",
        "use_scope",
        "retained_crop_pairs",
        "author_reviewed_by",
        "author_decision",
        "function_only",
        "aerial_in_example",
        "taxon_mapping_unresolved",
        "legacy_source_conflict",
    }
    missing = sorted(required_cols - set(dec.columns))
    if missing:
        raise ValueError(f"R4 decision CSV missing required columns: {missing}")

    if len(sp) != 51:
        raise ValueError(f"Expected 51 rows in worker species CSV, got {len(sp)}")
    if len(dec) != 51:
        raise ValueError(f"Expected 51 rows in decision CSV, got {len(dec)}")

    dec = dec.copy()
    dec["source_species_index"] = pd.to_numeric(dec["source_species_index"], errors="raise").astype(int)
    dec = dec.sort_values("source_species_index", kind="mergesort").reset_index(drop=True)
    if dec["source_species_index"].tolist() != list(range(51)):
        raise ValueError("source_species_index must be exact permutation of 0..50")

    fn_only_flag = parse_strict_bool_series(dec["function_only"], "function_only")
    aerial_in_flag = parse_strict_bool_series(dec["aerial_in_example"], "aerial_in_example")
    taxon_unres_flag = parse_strict_bool_series(dec["taxon_mapping_unresolved"], "taxon_mapping_unresolved")
    legacy_conf_flag = parse_strict_bool_series(dec["legacy_source_conflict"], "legacy_source_conflict")

    # Strict 1-to-1 identity checks against worker's curated_51_pathogens_v2.csv
    for idx in range(51):
        d_row = dec.iloc[idx]
        w_row = sp.iloc[idx]
        if str(d_row["species_clean"]).strip() != str(w_row["species_clean"]).strip():
            raise ValueError(
                f"Species mismatch at index {idx}: decision='{d_row['species_clean']}' vs worker='{w_row['species_clean']}'"
            )
        if str(d_row["process"]).strip() != str(w_row["process"]).strip():
            raise ValueError(
                f"Process mismatch at index {idx} ({d_row['species_clean']}): "
                f"decision='{d_row['process']}' vs worker='{w_row['process']}'"
            )
        for col in ("t_min", "t_opt", "t_max"):
            dv = float(d_row[col])
            wv = float(w_row[col])
            if not (np.isfinite(dv) and np.isfinite(wv) and abs(dv - wv) <= 1e-6):
                raise ValueError(
                    f"Cardinal temperature {col} mismatch at index {idx} ({d_row['species_clean']}): "
                    f"decision={dv} vs worker={wv}"
                )

        action = str(d_row["recommended_action"]).strip()
        scope = str(d_row["use_scope"]).strip()
        pg = str(d_row["process_group"]).strip()
        proc = str(d_row["process"]).strip()

        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid recommended_action at index {idx}: {action!r}")
        if scope not in VALID_USE_SCOPES:
            raise ValueError(f"Invalid use_scope at index {idx}: {scope!r}")
        if pg not in VALID_R4_PROCESS_GROUPS:
            raise ValueError(f"Unrecognized R4 process_group at index {idx} ({d_row['species_clean']}): {pg!r}")
        if (action == "EXCLUDE_CURRENT") != (scope == "EXCLUDE_CURRENT"):
            raise ValueError(f"Inconsistent EXCLUDE_CURRENT action/scope at index {idx}: {action!r} vs {scope!r}")
        if bool(fn_only_flag[idx]) != (scope == "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT"):
            raise ValueError(
                f"Inconsistent function_only flag ({fn_only_flag[idx]}) vs use_scope ({scope!r}) at index {idx}"
            )
        if bool(aerial_in_flag[idx]) and proc != "IN":
            raise ValueError(f"aerial_in_example=True on non-IN species idx={idx} ({d_row['species_clean']})")
        if bool(aerial_in_flag[idx]) and pg != "AERIAL_IN_EXAMPLE":
            raise ValueError(f"aerial_in_example=True must have process_group='AERIAL_IN_EXAMPLE' at idx={idx}, got {pg!r}")

        retained = parse_semicolon_crops(d_row["retained_crop_pairs"])
        worker_crops = set(parse_semicolon_crops(w_row["crops_matched"]))
        if action == "EXCLUDE_CURRENT" and retained:
            raise ValueError(f"Excluded species idx={idx} ({d_row['species_clean']}) must have empty retained_crop_pairs")
        if scope == "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT" and retained:
            raise ValueError(
                f"Function-only species idx={idx} ({d_row['species_clean']}) must have empty retained_crop_pairs"
            )
        if scope in ("ILLUSTRATIVE_IN_CASE", "SOURCE_QUALIFIED_PROXY") and not retained:
            raise ValueError(
                f"Crop-attributed species idx={idx} ({d_row['species_clean']}) has empty retained_crop_pairs"
            )
        for cr in retained:
            if cr not in CROPS_10:
                raise ValueError(f"Unknown crop {cr!r} in retained_crop_pairs at idx={idx}")
            if cr not in worker_crops:
                raise ValueError(
                    f"Retained crop {cr!r} at idx={idx} ({d_row['species_clean']}) was NOT in worker crops_matched "
                    f"({sorted(worker_crops)}); cannot slice non-computed calendar arrays!"
                )

    dec["upper_margin_c"] = sp["upper_margin_c"].astype(float)
    dec["is_cliff_lt3c"] = sp["is_cliff_lt3c"].astype(int)
    dec["worker_crops_matched"] = sp["crops_matched"].fillna("").astype(str)
    dec["retained_crops_tuple"] = [parse_semicolon_crops(v) for v in dec["retained_crop_pairs"]]
    dec["is_retained_curve"] = dec["recommended_action"].astype(str).str.strip() == "RETAIN_THERMAL_PROXY"
    dec["is_crop_attributed"] = dec["use_scope"].isin(["ILLUSTRATIVE_IN_CASE", "SOURCE_QUALIFIED_PROXY"])
    dec["is_function_only"] = fn_only_flag
    dec["is_excluded"] = dec["recommended_action"].astype(str).str.strip() == "EXCLUDE_CURRENT"
    dec["is_aerial_in_example"] = aerial_in_flag
    dec["is_taxon_mapping_unresolved"] = taxon_unres_flag
    dec["is_legacy_source_conflict"] = legacy_conf_flag

    auth_decisions = dec["author_decision"].fillna("MISSING").astype(str).str.strip()
    auth_counts = {str(k): int(v) for k, v in auth_decisions.value_counts(dropna=False).items()}
    pending_count = int((auth_decisions == "PENDING_AUTHOR_REVIEW").sum())

    crop_attr_df = dec[dec["is_crop_attributed"]]
    pairs_by_crop: dict[str, int] = {}
    for cr in CROPS_10:
        cnt = sum(1 for t in crop_attr_df["retained_crops_tuple"] if cr in t)
        if cnt > 0:
            pairs_by_crop[cr] = int(cnt)

    pairs_10 = sum(len(t) for t in crop_attr_df["retained_crops_tuple"])
    pairs_9 = sum(sum(1 for c in t if c in CROPS_9_PRIMARY) for t in crop_attr_df["retained_crops_tuple"])
    pairs_8 = sum(sum(1 for c in t if c in ANNUAL_CROPS_8) for t in crop_attr_df["retained_crops_tuple"])
    active_crops = sorted(pairs_by_crop.keys())

    decision_ver = (
        str(dec["decision_version"].dropna().iloc[0]).strip()
        if ("decision_version" in dec.columns and dec["decision_version"].notna().any())
        else "UNKNOWN"
    )

    summary = {
        "decision_version": decision_ver,
        "decision_csv": str(decision_csv),
        "decision_csv_sha256": sha256_file(decision_csv),
        "worker_species_csv": str(worker_sp_csv),
        "worker_species_csv_sha256": sha256_file(worker_sp_csv),
        "n_total_source_curves": int(len(dec)),
        "n_retained_curves": int(dec["is_retained_curve"].sum()),
        "n_retained_IN": int((dec["is_retained_curve"] & (dec["process"] == "IN")).sum()),
        "n_retained_SG": int((dec["is_retained_curve"] & (dec["process"] == "SG")).sum()),
        "n_crop_attributed_curves": int(dec["is_crop_attributed"].sum()),
        "n_crop_attributed_IN": int((dec["is_crop_attributed"] & (dec["process"] == "IN")).sum()),
        "n_crop_attributed_SG": int((dec["is_crop_attributed"] & (dec["process"] == "SG")).sum()),
        "n_function_only_curves": int(dec["is_function_only"].sum()),
        "n_excluded_curves": int(dec["is_excluded"].sum()),
        "excluded_species_indices": [int(i) for i in dec.loc[dec["is_excluded"], "source_species_index"].tolist()],
        "excluded_species_names": dec.loc[dec["is_excluded"], "species_clean"].astype(str).tolist(),
        "function_only_species_indices": [int(i) for i in dec.loc[dec["is_function_only"], "source_species_index"].tolist()],
        "function_only_species_names": dec.loc[dec["is_function_only"], "species_clean"].astype(str).tolist(),
        "aerial_in_example_indices": [int(i) for i in dec.loc[dec["is_aerial_in_example"], "source_species_index"].tolist()],
        "taxon_mapping_unresolved_indices": [int(i) for i in dec.loc[dec["is_taxon_mapping_unresolved"], "source_species_index"].tolist()],
        "legacy_source_conflict_indices": [int(i) for i in dec.loc[dec["is_legacy_source_conflict"], "source_species_index"].tolist()],
        "active_crops_linked": active_crops,
        "n_active_crops_linked": int(len(active_crops)),
        "coffee_linked_curves": int(pairs_by_crop.get("coffee", 0)),
        "pairs_by_crop": pairs_by_crop,
        "n_retained_pairs_10crops": int(pairs_10),
        "n_retained_pairs_9crops_primary": int(pairs_9),
        "n_retained_pairs_8crops_annual": int(pairs_8),
        "author_decision_counts": auth_counts,
        "pending_author_review_count": pending_count,
        "author_review_complete": bool(pending_count == 0 and all(v not in ("", "MISSING", "PENDING_AUTHOR_REVIEW") for v in auth_decisions)),
        "author_review_notice": (
            "Decision manifest still carries PENDING_AUTHOR_REVIEW; numeric outputs are audit-ready post-hoc evaluations awaiting explicit author sign-off."
            if pending_count > 0
            else "All 51 rows carry explicit non-pending author decisions."
        ),
    }
    return dec, summary


def build_curated_crop_hosts(dec_df: pd.DataFrame, crops: tuple[str, ...] = CROPS_10) -> dict[str, np.ndarray]:
    """Return dict[crop -> sorted int array of global source_species_index (0..50)]
    using ONLY explicit retained_crop_pairs on crop-attributed rows.
    Excluded and FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT rows are NEVER included."""
    hosts: dict[str, np.ndarray] = {}
    for cr in crops:
        idxs = [
            int(row["source_species_index"])
            for _, row in dec_df.iterrows()
            if bool(row["is_crop_attributed"]) and (cr in row["retained_crops_tuple"])
        ]
        hosts[cr] = np.array(sorted(idxs), dtype=int)
    return hosts


def build_stratum_masks_r4(dec_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks of length 51 (aligned to source_species_index 0..50) for every
    R4 stratum. Strictly separates IN original-source organ/stage strata from SG
    disease-associated proxy strata; NEVER merges SG proxies into IN aerial-organ claims."""
    ret = dec_df["is_retained_curve"].to_numpy(dtype=bool)
    attr = dec_df["is_crop_attributed"].to_numpy(dtype=bool)
    fn_only = dec_df["is_function_only"].to_numpy(dtype=bool)
    pg = dec_df["process_group"].astype(str).str.strip().to_numpy()
    proc = dec_df["process"].astype(str).str.strip().to_numpy()
    cliff = dec_df["is_cliff_lt3c"].to_numpy(dtype=int) == 1
    aerial_in = dec_df["is_aerial_in_example"].to_numpy(dtype=bool)
    tax_unres = dec_df["is_taxon_mapping_unresolved"].to_numpy(dtype=bool)
    leg_conf = dec_df["is_legacy_source_conflict"].to_numpy(dtype=bool)

    in_attr = attr & (proc == "IN")
    sg_attr = attr & (proc == "SG")

    sg_aer = sg_attr & np.isin(pg, list(R4_SG_AERIAL_PROXY_GROUPS))
    sg_aer_opp = sg_attr & np.isin(pg, list(R4_SG_AERIAL_PROXY_GROUPS | R4_SG_OPPORTUNISTIC_AERIAL_GROUPS))
    sg_fl = sg_attr & np.isin(pg, list(R4_SG_FLORAL_PROXY_GROUPS))
    sg_aer_fl = sg_aer_opp | sg_fl
    sg_mix = sg_attr & np.isin(pg, list(R4_SG_MIXED_ENDPOINT_GROUPS))
    sg_soil = sg_attr & np.isin(pg, list(R4_SG_SOIL_SEEDLING_PROXY_GROUPS))
    sg_spec = sg_attr & np.isin(pg, list(R4_SG_WATER_OR_VECTOR_GROUPS))

    in_aer_ex = in_attr & aerial_in & np.isin(pg, list(R4_IN_AERIAL_EXAMPLE_GROUPS))
    in_mix_unres = in_attr & np.isin(pg, list(R4_IN_MIXED_UNRESOLVED_GROUPS))
    in_mix_org = in_attr & np.isin(pg, list(R4_IN_MIXED_ORGAN_GROUPS))
    in_soil = in_attr & np.isin(pg, list(R4_IN_SOIL_SEEDLING_GROUPS))

    return {
        # Crop-attributed R4 strata (zero mixing of SG proxy labels with IN aerial-organ evidence)
        "all_curated_crop_attributed": attr,
        "IN_only": in_attr,
        "SG_only": sg_attr,
        "IN_aerial_example_3rusts": in_aer_ex,
        "IN_mixed_or_unresolved_source": in_mix_unres,
        "IN_mixed_organ_or_stage": in_mix_org,
        "IN_soil_or_seedling": in_soil,
        "SG_aerial_disease_proxy": sg_aer,
        "SG_aerial_plus_opportunistic_proxy": sg_aer_opp,
        "SG_floral_disease_proxy": sg_fl,
        "SG_aerial_floral_disease_proxy": sg_aer_fl,
        "SG_mixed_endpoint": sg_mix,
        "SG_soil_seedling_proxy": sg_soil,
        "SG_special_water_or_vector": sg_spec,
        # R4 required sensitivity masks (crop-attributed)
        "sens_exclude_idx30_taxon_unresolved": attr & (~tax_unres),
        "sens_exclude_idx48_legacy_conflict": attr & (~leg_conf),
        "sens_exclude_idx30_and_48": attr & (~tax_unres) & (~leg_conf),
        "sens_exclude_cliff_lt3c": attr & (~cliff),
        # Function-only 47-curve cropland benchmark strata (separated from crop-disease weighting)
        "func47_all_retained": ret,
        "func47_IN_all": ret & (proc == "IN"),
        "func47_SG_all": ret & (proc == "SG"),
        "func47_crop_linked_43": ret & attr,
        "func47_function_only_4": ret & fn_only,
        "func47_IN_aerial_example_3": ret & in_aer_ex,
        "func47_IN_soil_or_seedling_13": ret & in_soil,
        "func47_IN_mixed_organ_or_unresolved_8": ret & (in_mix_org | in_mix_unres),
        "func47_SG_aerial_floral_proxy_13": ret & sg_aer_fl,
        "func47_SG_other_proxy_6": ret & (sg_mix | sg_soil | sg_spec),
        "func47_exclude_idx30": ret & (~tax_unres),
        "func47_exclude_idx48": ret & (~leg_conf),
        "func47_exclude_idx30_and_48": ret & (~tax_unres) & (~leg_conf),
        "func47_exclude_cliff_lt3c": ret & (~cliff),
    }


def map_global_to_local_species_cols(npz_global_species: np.ndarray, wanted_global_species: np.ndarray, context_label: str) -> np.ndarray:
    """Explicitly map global source_species_index values (0..50) into local column positions
    of a calendar scenario array whose axis-1 matches npz_global_species.
    Raises ValueError on duplicates or any missing global index."""
    npz_sp = np.asarray(npz_global_species, dtype=int)
    wanted = np.asarray(wanted_global_species, dtype=int)
    if npz_sp.ndim != 1 or wanted.ndim != 1:
        raise ValueError(f"{context_label}: species index arrays must be 1D")
    if len(np.unique(npz_sp)) != len(npz_sp):
        raise ValueError(f"{context_label}: duplicate global species indices in NPZ season_species")
    if len(np.unique(wanted)) != len(wanted):
        raise ValueError(f"{context_label}: duplicate global species indices in wanted subset")
    pos_map = {int(g): int(local_i) for local_i, g in enumerate(npz_sp)}
    missing = [int(g) for g in wanted if int(g) not in pos_map]
    if missing:
        raise ValueError(
            f"{context_label}: wanted curated species indices {missing} not present in NPZ season_species {npz_sp.tolist()}"
        )
    return np.array([pos_map[int(g)] for g in wanted], dtype=int)


# ---------------------------------------------------------------------------
# Exact numerical helpers (100% consistent with CODE2 v2.0.2)
# ---------------------------------------------------------------------------

def safe_wmean(vals: np.ndarray, weights: np.ndarray) -> float:
    """Strict finite-masked renormalized weighted mean; returns np.nan if no finite support."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    fin = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(fin):
        return float("nan")
    ws = float(w[fin].sum())
    if ws <= 0.0:
        return float("nan")
    return float(np.sum(v[fin] * w[fin]) / ws)


def cell_metric(mat: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Metric = sum(cell species-mean * harvested ha) / eligible harvested ha."""
    m = mask & np.isfinite(mat)
    n = m.sum(axis=1)
    eligible = (n > 0) & np.isfinite(weights) & (weights > 0)
    den = float(weights[eligible].sum())
    if den <= 0.0:
        return float("nan"), 0.0, 0.0
    vals = np.where(m, mat, 0.0).sum(axis=1) / np.maximum(n, 1)
    num = float((vals[eligible] * weights[eligible]).sum())
    return num / den, num, den


def _pearson_r_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Exact 1D Pearson correlation without 2x2 BLAS corrcoef overhead."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    sx = float(np.sqrt(np.sum(xm * xm)))
    sy = float(np.sqrt(np.sum(ym * ym)))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.clip(np.sum(xm * ym) / (sx * sy), -1.0, 1.0))


def per_pathogen_spatial_r(est_cs: np.ndarray, ref_cs: np.ndarray, mask_cs: np.ndarray) -> tuple[float, float, float, float]:
    """Within-pathogen unweighted spatial Pearson r across grid cells (median, p25, p75) + pooled r."""
    rs = []
    for j in range(est_cs.shape[1]):
        m = mask_cs[:, j] & np.isfinite(est_cs[:, j]) & np.isfinite(ref_cs[:, j])
        if m.sum() >= 20:
            x, y = est_cs[m, j], ref_cs[m, j]
            if x.std() > 1e-9 and y.std() > 1e-9:
                r_val = _pearson_r_1d(x, y)
                if np.isfinite(r_val):
                    rs.append(r_val)
    med_r = float(np.median(rs)) if rs else float("nan")
    q25_r = float(np.percentile(rs, 25)) if rs else float("nan")
    q75_r = float(np.percentile(rs, 75)) if rs else float("nan")
    pm = mask_cs & np.isfinite(est_cs) & np.isfinite(ref_cs)
    if pm.sum() >= 20 and est_cs[pm].std() > 1e-9 and ref_cs[pm].std() > 1e-9:
        pool_r = _pearson_r_1d(est_cs[pm], ref_cs[pm])
    else:
        pool_r = float("nan")
    return med_r, q25_r, q75_r, pool_r


def rollup_additive(rows: pd.DataFrame, group_keys: list[str]) -> pd.DataFrame:
    """Pool only additive metric numerators and denominators across crops."""
    if rows.empty:
        return pd.DataFrame()
    result = []
    metrics = [c[:-len("_numerator")] for c in rows.columns if c.endswith("_numerator")]
    for key, group in rows.groupby(group_keys, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_keys, key))
        if "total_host_crop_ha" in group.columns:
            row["total_host_crop_ha"] = float(group["total_host_crop_ha"].sum())
        if "eligible_observed_ha" in group.columns:
            row["eligible_observed_ha"] = float(group["eligible_observed_ha"].sum())
            if "total_host_crop_ha" in row and row["total_host_crop_ha"] > 0:
                row["pct_crop_area_observed"] = 100.0 * row["eligible_observed_ha"] / row["total_host_crop_ha"]
            else:
                row["pct_crop_area_observed"] = np.nan
        for count_col in (
            "n_active_cell_sp_pairs",
            "n_strong_cell_sp_pairs",
            "n_observed_cell_sp_pairs",
            "n_active_common",
            "n_active_raw_only",
            "n_active_bc_only",
            "n_strong_common",
            "n_strong_raw_only",
            "n_strong_bc_only",
        ):
            if count_col in group.columns:
                row[count_col] = int(pd.to_numeric(group[count_col], errors="coerce").fillna(0).sum())
        if "crop" in group.columns:
            row["n_crops_in_rollup"] = int(group["crop"].nunique())
        for metric in metrics:
            nums = pd.to_numeric(group[metric + "_numerator"], errors="coerce").to_numpy(float)
            dens = pd.to_numeric(group[metric + "_denominator_ha"], errors="coerce").to_numpy(float)
            good = np.isfinite(nums) & np.isfinite(dens) & (dens > 0)
            num, den = float(nums[good].sum()), float(dens[good].sum())
            row[metric] = num / den if den > 0 else np.nan
            row[metric + "_numerator"] = num
            row[metric + "_denominator_ha"] = den
        result.append(row)
    return pd.DataFrame(result)
