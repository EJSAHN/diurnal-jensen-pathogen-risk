#!/usr/bin/env python3
"""Shared provenance, decision-manifest validation, math, and rollup utilities
for CODE2 v2.0.2 post-hoc v3 scripts (analyze_curated48_v3.py and
era5_1h_direct_truth_benchmark_v3.py).

Design guarantees:
1. Strict 3-way index alignment between PATHOGEN_51_PANEL_DECISION.csv,
   run_dir/inputs/curated_51_pathogens_v2.csv, and worker NPZ species_clean.
2. Empty retained_crop_pairs (e.g., FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT or
   EXCLUDE_CURRENT) NEVER falls back to original_hosts or crops_matched.
3. Every retained crop pair is asserted to be a strict subset of the worker's
   computed crops_matched (and season_species_{name} when slicing calendars).
4. Author review status (PENDING_AUTHOR_REVIEW vs approved) is audited and
   recorded verbatim; never fabricated or silently overwritten.
5. Output directory guards refuse to overwrite frozen v2.0.2 directories.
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
GC3_NODES = np.cos(np.array([1.0, 3.0, 5.0]) * math.pi / 6.0)  # (+sqrt(3)/2, 0, -sqrt(3)/2)
MIN_CELL_COVERAGE = 0.90
MIN_VALID_DAYS_PER_MONTH = 20

VALID_ACTIONS = frozenset({"RETAIN_THERMAL_PROXY", "EXCLUDE_CURRENT"})
VALID_USE_SCOPES = frozenset({
    "ILLUSTRATIVE_IN_CASE",
    "SOURCE_QUALIFIED_PROXY",
    "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT",
    "EXCLUDE_CURRENT",
})
ABOVEGROUND_GROUPS = frozenset({"ABOVEGROUND_OR_MIXED"})
FLORAL_GROUPS = frozenset({"FLORAL_OR_FLOWER_ASSOCIATED"})
ABOVEGROUND_PLUS_FLORAL_GROUPS = ABOVEGROUND_GROUPS | FLORAL_GROUPS
MIXED_ORGAN_GROUPS = frozenset({"MIXED_ORGAN_OR_STAGE"})
SOIL_OR_SEEDLING_GROUPS = frozenset({"SOIL_OR_SEEDLING"})
SPECIAL_NONFOLIAR_GROUPS = frozenset({"VASCULAR_WOUND", "VECTOR_ASSOCIATED", "RESTING_SPORANGIA_FREE_WATER"})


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
    """Refuse to write into frozen v2.0.2 directories."""
    run_res = run_dir.resolve()
    out_res = out_dir.resolve()
    forbidden = {
        run_res,
        (run_res / "analysis").resolve(),
        (run_res / "gcm_outputs").resolve(),
        (run_res / "prepared_data").resolve(),
        (run_res / "inputs").resolve(),
        (run_res / "provenance").resolve(),
        (run_res / "package").resolve(),
    }
    if out_res in forbidden:
        raise ValueError(
            f"Refusing to write into protected v2.0.2 directory: {out_res}. "
            "Use a separate post-hoc output directory (e.g. analysis_curated48_v3 or era5_1h_direct_truth_v3)."
        )
    for parent in (
        (run_res / "analysis").resolve(),
        (run_res / "gcm_outputs").resolve(),
        (run_res / "prepared_data").resolve(),
        (run_res / "inputs").resolve(),
        (run_res / "provenance").resolve(),
        (run_res / "package").resolve(),
    ):
        try:
            out_res.relative_to(parent)
            raise ValueError(f"Refusing to nest output directory inside protected v2.0.2 directory: {out_res}")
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
    # Preserve order while deduplicating
    seen = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def load_and_validate_decision_table(decision_csv: Path, worker_sp_csv: Path) -> tuple[pd.DataFrame, dict]:
    """Load PATHOGEN_51_PANEL_DECISION.csv and strictly cross-validate against
    run_dir/inputs/curated_51_pathogens_v2.csv.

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
    }
    missing = sorted(required_cols - set(dec.columns))
    if missing:
        raise ValueError(f"Decision CSV missing required columns: {missing}")

    if len(sp) != 51:
        raise ValueError(f"Expected 51 rows in worker species CSV, got {len(sp)}")
    if len(dec) != 51:
        raise ValueError(f"Expected 51 rows in decision CSV, got {len(dec)}")

    dec = dec.copy()
    dec["source_species_index"] = pd.to_numeric(dec["source_species_index"], errors="raise").astype(int)
    dec = dec.sort_values("source_species_index", kind="mergesort").reset_index(drop=True)
    if dec["source_species_index"].tolist() != list(range(51)):
        raise ValueError("source_species_index must be exact permutation of 0..50")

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
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid recommended_action at index {idx}: {action!r}")
        if scope not in VALID_USE_SCOPES:
            raise ValueError(f"Invalid use_scope at index {idx}: {scope!r}")
        if (action == "EXCLUDE_CURRENT") != (scope == "EXCLUDE_CURRENT"):
            raise ValueError(f"Inconsistent EXCLUDE_CURRENT action/scope at index {idx}: {action!r} vs {scope!r}")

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

    # Carry over worker numerical flags without modifying decision columns
    dec["upper_margin_c"] = sp["upper_margin_c"].astype(float)
    dec["is_cliff_lt3c"] = sp["is_cliff_lt3c"].astype(int)
    dec["worker_crops_matched"] = sp["crops_matched"].fillna("").astype(str)
    dec["retained_crops_tuple"] = [parse_semicolon_crops(v) for v in dec["retained_crop_pairs"]]
    dec["is_retained_curve"] = dec["recommended_action"].astype(str).str.strip() == "RETAIN_THERMAL_PROXY"
    dec["is_crop_attributed"] = dec["use_scope"].isin(["ILLUSTRATIVE_IN_CASE", "SOURCE_QUALIFIED_PROXY"])
    dec["is_function_only"] = dec["use_scope"] == "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT"
    dec["is_excluded"] = dec["recommended_action"] == "EXCLUDE_CURRENT"

    # Author review status summary (verbatim audit, NEVER fabricated)
    auth_decisions = dec["author_decision"].fillna("MISSING").astype(str).str.strip()
    auth_counts = {str(k): int(v) for k, v in auth_decisions.value_counts(dropna=False).items()}
    pending_count = int((auth_decisions == "PENDING_AUTHOR_REVIEW").sum())

    retained_df = dec[dec["is_retained_curve"]]
    crop_attr_df = dec[dec["is_crop_attributed"]]
    pairs_10 = sum(len(t) for t in crop_attr_df["retained_crops_tuple"])
    pairs_9 = sum(sum(1 for c in t if c in CROPS_9_PRIMARY) for t in crop_attr_df["retained_crops_tuple"])
    pairs_8 = sum(sum(1 for c in t if c in ANNUAL_CROPS_8) for t in crop_attr_df["retained_crops_tuple"])

    summary = {
        "decision_csv": str(decision_csv),
        "decision_csv_sha256": sha256_file(decision_csv),
        "worker_species_csv": str(worker_sp_csv),
        "worker_species_csv_sha256": sha256_file(worker_sp_csv),
        "n_total_source_curves": int(len(dec)),
        "n_retained_curves": int(dec["is_retained_curve"].sum()),
        "n_retained_IN": int((dec["is_retained_curve"] & (dec["process"] == "IN")).sum()),
        "n_retained_SG": int((dec["is_retained_curve"] & (dec["process"] == "SG")).sum()),
        "n_crop_attributed_curves": int(dec["is_crop_attributed"].sum()),
        "n_function_only_curves": int(dec["is_function_only"].sum()),
        "n_excluded_curves": int(dec["is_excluded"].sum()),
        "excluded_species_indices": [int(i) for i in dec.loc[dec["is_excluded"], "source_species_index"].tolist()],
        "excluded_species_names": dec.loc[dec["is_excluded"], "species_clean"].astype(str).tolist(),
        "function_only_species_indices": [int(i) for i in dec.loc[dec["is_function_only"], "source_species_index"].tolist()],
        "function_only_species_names": dec.loc[dec["is_function_only"], "species_clean"].astype(str).tolist(),
        "n_retained_pairs_10crops": int(pairs_10),
        "n_retained_pairs_9crops_primary": int(pairs_9),
        "n_retained_pairs_8crops_annual": int(pairs_8),
        "author_decision_counts": auth_counts,
        "pending_author_review_count": pending_count,
        "author_review_complete": bool(pending_count == 0 and all(v not in ("", "MISSING", "PENDING_AUTHOR_REVIEW") for v in auth_decisions)),
        "author_review_notice": (
            "Decision manifest still carries PENDING_AUTHOR_REVIEW; numeric outputs are audit-ready post-hoc evaluations awaiting final author sign-off."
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


def build_stratum_masks(dec_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks of length 51 (aligned to source_species_index 0..50) for every
    curated panel stratum. Every crop-attributed stratum excludes EXCLUDE_CURRENT
    and FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT."""
    ret = dec_df["is_retained_curve"].to_numpy(dtype=bool)
    attr = dec_df["is_crop_attributed"].to_numpy(dtype=bool)
    pg = dec_df["process_group"].astype(str).to_numpy()
    proc = dec_df["process"].astype(str).to_numpy()
    scope = dec_df["use_scope"].astype(str).to_numpy()
    cliff = dec_df["is_cliff_lt3c"].to_numpy(dtype=int) == 1

    return {
        # Crop-attributed strata (used over 9-crop primary, 10-crop all, 8-crop annual)
        "all_curated_crop_attributed": attr,
        "aboveground_plus_floral": attr & np.isin(pg, list(ABOVEGROUND_PLUS_FLORAL_GROUPS)),
        "aboveground_only": attr & np.isin(pg, list(ABOVEGROUND_GROUPS)),
        "floral_only": attr & np.isin(pg, list(FLORAL_GROUPS)),
        "aboveground_plus_floral_IN": attr & np.isin(pg, list(ABOVEGROUND_PLUS_FLORAL_GROUPS)) & (proc == "IN"),
        "aboveground_plus_floral_SG": attr & np.isin(pg, list(ABOVEGROUND_PLUS_FLORAL_GROUPS)) & (proc == "SG"),
        "mixed_organ": attr & np.isin(pg, list(MIXED_ORGAN_GROUPS)),
        "soil_or_seedling": attr & np.isin(pg, list(SOIL_OR_SEEDLING_GROUPS)),
        "special_vascular_vector_water": attr & np.isin(pg, list(SPECIAL_NONFOLIAR_GROUPS)),
        "illustrative_3_rusts": attr & (scope == "ILLUSTRATIVE_IN_CASE"),
        "IN_only": attr & (proc == "IN"),
        "SG_only": attr & (proc == "SG"),
        "exclude_cliff_lt3c": attr & (~cliff),
        # Function-only strata (includes all 48 retained curves incl. 3 LEGACY_COMPLEX)
        "func48_all_retained": ret,
        "func48_IN_26": ret & (proc == "IN"),
        "func48_SG_22": ret & (proc == "SG"),
        "func48_legacy_complex_3": ret & (scope == "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT"),
        "func48_aboveground_plus_floral_24": ret & np.isin(pg, list(ABOVEGROUND_PLUS_FLORAL_GROUPS)),
        "func48_mixed_organ_5": ret & np.isin(pg, list(MIXED_ORGAN_GROUPS)),
        "func48_soil_or_seedling_13": ret & np.isin(pg, list(SOIL_OR_SEEDLING_GROUPS)),
        "func48_special_3": ret & np.isin(pg, list(SPECIAL_NONFOLIAR_GROUPS)),
        "func48_exclude_cliff_46": ret & (~cliff),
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
# Exact numerical helpers (100% consistent with CODE2 v2.0.2 gcm_worker.py & analyze_global.py)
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
    """Exact 1D Pearson correlation without 2x2 matrix BLAS overhead."""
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
    """Within-pathogen spatial correlation across grid cells (median, p25, p75) + pooled r."""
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


def build_exact_lut(sp_df: pd.DataFrame, t_lo: float = -60.0, t_hi: float = 65.0) -> tuple[np.ndarray, int]:
    """0.01 C lookup table (float32) for Yan-Hunt Beta TPC (a=1.0), exact match to gcm_worker.py."""
    i_lo = int(round(t_lo * 100.0))
    i_hi = int(round(t_hi * 100.0))
    temps = np.arange(i_lo, i_hi + 1, dtype=np.float64)[:, None] / 100.0
    t_min = sp_df["t_min"].to_numpy(dtype=np.float64)[None, :]
    t_opt = sp_df["t_opt"].to_numpy(dtype=np.float64)[None, :]
    t_max = sp_df["t_max"].to_numpy(dtype=np.float64)[None, :]
    b = (t_opt - t_min) / (t_max - t_opt)
    inside = (temps > t_min) & (temps < t_max)
    u = np.where(inside, temps - t_min, 1.0)
    v = np.where(inside, t_max - temps, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (t_max - t_opt)) + b * np.log(u / (t_opt - t_min))), 0.0)
    return np.clip(r, 0.0, 1.0).astype(np.float32), i_lo


def eval_rates_lut(lut: np.ndarray, i_lo: int, temp: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """LUT evaluation identical to gcm_worker._rates: invalid inputs map to 0.0 (masked by caller)."""
    safe = np.clip(np.where(valid, temp, 0.0), i_lo / 100.0, (i_lo + len(lut) - 1) / 100.0)
    idx = np.rint(safe * 100.0).astype(np.int32) - i_lo
    return np.where(valid[..., None], lut[idx], 0.0)


def daylength_hours(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Vectorized Forsythe (1995) daylength for lat (n_cells,) and doy (n_days,)."""
    theta = 0.2163108 + 2.0 * np.arctan(0.9671396 * np.tan(0.00860 * (doy[:, None] - 186.0)))
    phi = np.arcsin(0.39795 * np.cos(theta))
    lat_r = np.radians(np.clip(lat_deg[None, :], -65.0, 65.0))
    arg = (math.sin(math.radians(0.8333)) + np.sin(lat_r) * np.sin(phi)) / (np.cos(lat_r) * np.cos(phi))
    return np.clip(24.0 - (24.0 / math.pi) * np.arccos(np.clip(arg, -1.0, 1.0)), 4.0, 20.0)


def parton_logan_unit(
    lat_deg: np.ndarray, doy: np.ndarray, a_lag: float, b_lag: float, c_decay: float, n_points: int = 48
) -> np.ndarray:
    """Continuous C^0 v2 Parton-Logan dimensionless diurnal waveform at n_points midpoints.
    Exact match to gcm_worker.parton_logan_48pt_unit."""
    if n_points < 1:
        raise ValueError("PL quadrature needs positive n_points")
    dl = daylength_hours(lat_deg, doy)
    t_sr = 12.0 - 0.5 * dl
    t_ss = 12.0 + 0.5 * dl
    t_min_h = np.clip(t_sr + b_lag, 0.25, t_ss - 1.0)
    denom_day = np.maximum(dl + 2.0 * a_lag - 2.0 * b_lag, 2.0)
    nl_eff = np.maximum((24.0 - t_ss) + t_min_h, 2.0)
    s_ss = np.sin(math.pi * np.clip((t_ss - t_min_h) / denom_day, 0.0, 1.0))

    hrs = ((np.arange(n_points, dtype=np.float64) + 0.5) * (24.0 / n_points))[None, None, :]
    tmin3 = t_min_h[:, :, None]
    tss3 = t_ss[:, :, None]
    is_day = (hrs >= tmin3) & (hrs <= tss3)
    s_day = np.sin(math.pi * np.clip((hrs - tmin3) / denom_day[:, :, None], 0.0, 1.0))
    t_after = np.where(hrs > tss3, hrs - tss3, (24.0 - tss3) + hrs)
    z_night = np.clip(t_after / nl_eff[:, :, None], 0.0, 1.0)
    exp_full = math.exp(-c_decay)
    decay = (np.exp(-c_decay * z_night) - exp_full) / (1.0 - exp_full)
    s_night = s_ss[:, :, None] * decay
    return np.where(is_day, s_day, s_night).astype(np.float32)


def eval_daily_estimators(
    lut: np.ndarray,
    i_lo: int,
    mean: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    valid: np.ndarray,
    lat: np.ndarray,
    doy: np.ndarray,
    diag: dict | None = None,
    audit: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate d24, dmid, gc3, gc3m, pl48 identically to gcm_worker._daily_models."""
    mid = (low + high) * 0.5
    span = np.maximum(high - low, 0.0)
    raw_alpha = np.where(valid, (2.0 / math.sqrt(3.0)) * (mid - mean) / np.maximum(span, 1e-4), 0.0)
    alpha = np.clip(raw_alpha, -1.0 / 3.0, 1.0 / 3.0)
    upper = eval_rates_lut(lut, i_lo, mid + span * GC3_NODES[0] * 0.5, valid)
    center = eval_rates_lut(lut, i_lo, mid, valid)
    lower = eval_rates_lut(lut, i_lo, mid + span * GC3_NODES[2] * 0.5, valid)
    out = {
        "d24": eval_rates_lut(lut, i_lo, mean, valid),
        "dmid": center,
        "gc3": (upper + center + lower) / 3.0,
        "gc3m": (1.0 / 3.0 - alpha[..., None]) * upper + center / 3.0 + (1.0 / 3.0 + alpha[..., None]) * lower,
    }
    wave = parton_logan_unit(lat, doy, *PL_TEMP_PARAMS, n_points=48)
    acc = np.zeros_like(center)
    for h in range(48):
        acc += eval_rates_lut(lut, i_lo, low + span * wave[:, :, h], valid)
    out["pl48"] = acc / 48.0

    if audit and diag is not None and np.any(valid):
        positions = np.argwhere(valid)
        sample = positions[np.unique([0, len(positions) - 1])]
        dd, cc = sample[:, 0], sample[:, 1]
        estimates = {48: out["pl48"][dd, cc]}
        for resolution in (96, 192):
            wave_audit = parton_logan_unit(lat[cc], doy[dd], *PL_TEMP_PARAMS, n_points=resolution)
            waveform = wave_audit[np.arange(len(sample)), np.arange(len(sample))]
            response = np.zeros((len(sample), lut.shape[1]), dtype=np.float64)
            for h in range(resolution):
                response += eval_rates_lut(
                    lut, i_lo, low[dd, cc] + span[dd, cc] * waveform[:, h], np.ones(len(sample), dtype=bool)
                )
            estimates[resolution] = response / resolution
        diag["pl_audit_sampled_cell_days"] += len(sample)
        for a, b in ((48, 96), (96, 192)):
            diff = np.abs(estimates[a] - estimates[b])
            key = f"pl_audit_abs_{a}_vs_{b}"
            diag[key + "_sum"] += float(diff.sum())
            diag[key + "_max"] = max(diag[key + "_max"], float(diff.max()))

    if diag is not None:
        diag["gc3m_clipped_cell_days"] += int((valid & (np.abs(raw_alpha) > 1.0 / 3.0)).sum())
        diag["gc3m_total_cell_days"] += int(valid.sum())
        reconstructed = mid - math.sqrt(3.0) * span * alpha / 2.0
        diag["gc3m_mean_resid_sum_c"] += float(np.where(valid, np.abs(reconstructed - mean), 0.0).sum(dtype=np.float64))
    return out
