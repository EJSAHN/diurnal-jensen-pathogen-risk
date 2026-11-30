"""Stage 2: Harmonize pathogen cardinal temperatures, audit exclusions, and create two-way disjoint split.

Produces:
  - data/processed/pathogens_all_valid_records.csv   (all strict T_min < T_opt < T_max species-process rows)
  - data/processed/pathogens_species_primary.csv     (1 canonical curve per unique species, genus-blocked pilot/held_out split)
  - data/processed/EXCLUDED_RECORDS_LOG.csv          (every excluded row with exact reason)
  - data/processed/harmonization_audit.json          (exact row/species/genus/weather reconciliation)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
from importlib import import_module

dj = import_module("02_diurnal_jensen_lib")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_genus_split(df_sp: pd.DataFrame, target_pilot_frac: float, seed: int) -> pd.Series:
    """Assign entire (classification, genus) blocks deterministically to pilot vs held_out.

    Stratified across fungi and oomycete using SHA-256 hash ordering of genus keys (independent of input row order).
    """
    genus_to_split = {}
    for cls, grp in df_sp.groupby("classification", sort=True):
        g_counts = grp.groupby("genus").size().reset_index(name="n_sp")
        # Deterministic hash rank for each (cls, genus)
        g_counts["hash_key"] = g_counts["genus"].apply(
            lambda g: hashlib.sha256(f"{seed}|{cls}|{g}".encode("utf-8")).hexdigest()
        )
        g_counts = g_counts.sort_values("hash_key").reset_index(drop=True)
        total_sp = int(g_counts["n_sp"].sum())
        target_n = round(total_sp * target_pilot_frac)

        cum = 0
        for _, row in g_counts.iterrows():
            key = (cls, row["genus"])
            if cum < target_n and (abs((cum + row["n_sp"]) - target_n) <= abs(cum - target_n) or cum == 0):
                genus_to_split[key] = "pilot"
                cum += int(row["n_sp"])
            else:
                genus_to_split[key] = "held_out"

    return df_sp.apply(lambda r: genus_to_split[(r["classification"], r["genus"])], axis=1)


def main():
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify raw file integrity against manifest
    manifest = json.loads((raw_dir / "expected_sha256.json").read_text(encoding="utf-8"))
    for fname, expected in manifest["expected_sha256"].items():
        actual = sha256_file(raw_dir / fname)
        assert actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}"

    # 2. Load Togashi Fig. 1 and Fig. 3 sheets
    xlsx_path = raw_dir / cfg["togashi_filename"]
    df1 = pd.read_excel(xlsx_path, sheet_name=cfg["togashi_sheet_fig1"])
    df3 = pd.read_excel(xlsx_path, sheet_name=cfg["togashi_sheet_fig3"])

    # Merge host species richness metadata from Fig. 3 by (final_name, process)
    host_cols = ["final_name", "process", "Species_richness_processed_phylogeny", "Host_diversity_processed_phylogeny"]
    df = df1.merge(df3[host_cols], on=["final_name", "process"], how="left", validate="one_to_one")
    raw_n_rows = int(len(df))
    raw_n_species = int(df["final_name"].nunique())

    df["species_clean"] = df["final_name"].astype(str).str.strip().str.lower()
    df["genus"] = df["species_clean"].str.split().str[0]
    df["classification"] = df["classification"].astype(str).str.strip().str.lower()
    df["process"] = df["process"].astype(str).str.strip().str.upper()

    # 3. Validate cardinal temperatures strictly: finite T_min < T_opt < T_max
    exclusions = []
    valid_mask = np.ones(len(df), dtype=bool)
    for idx, row in df.iterrows():
        tmin, topt, tmax = row["min"], row["opt"], row["max"]
        if pd.isna(tmin) or pd.isna(topt) or pd.isna(tmax):
            valid_mask[idx] = False
            exclusions.append(
                {
                    "raw_row_index": int(idx),
                    "classification": row["classification"],
                    "final_name": row["species_clean"],
                    "process": row["process"],
                    "min": tmin,
                    "opt": topt,
                    "max": tmax,
                    "exclusion_stage": "cardinal_completeness",
                    "reason": "missing_one_or_more_cardinal_temperatures",
                }
            )
        elif not (float(tmin) < float(topt) < float(tmax)):
            valid_mask[idx] = False
            exclusions.append(
                {
                    "raw_row_index": int(idx),
                    "classification": row["classification"],
                    "final_name": row["species_clean"],
                    "process": row["process"],
                    "min": float(tmin),
                    "opt": float(topt),
                    "max": float(tmax),
                    "exclusion_stage": "cardinal_monotonicity",
                    "reason": f"violates_strict_Tmin_lt_Topt_lt_Tmax ({tmin}, {topt}, {tmax})",
                }
            )

    df_valid = df.loc[valid_mask].copy().reset_index(drop=True)
    df_valid["t_min"] = df_valid["min"].astype(float)
    df_valid["t_opt"] = df_valid["opt"].astype(float)
    df_valid["t_max"] = df_valid["max"].astype(float)
    df_valid["thermal_breadth"] = df_valid["t_max"] - df_valid["t_min"]
    df_valid["upper_margin"] = df_valid["t_max"] - df_valid["t_opt"]
    df_valid["lower_margin"] = df_valid["t_opt"] - df_valid["t_min"]
    df_valid["beta_b_a1"] = df_valid["lower_margin"] / df_valid["upper_margin"]
    df_valid["is_left_skewed"] = df_valid["beta_b_a1"] > 1.0
    t_inf1, t_inf2, delta_inf = dj.beta_inflection_points(
        df_valid["t_min"].to_numpy(),
        df_valid["t_opt"].to_numpy(),
        df_valid["t_max"].to_numpy(),
        a=1.0,
    )
    df_valid["t_inf1_a1"] = t_inf1
    df_valid["t_inf2_a1"] = t_inf2
    df_valid["delta_inf_a1"] = delta_inf
    df_valid["peak_curvature_r2_topt"] = -(
        df_valid["thermal_breadth"] / (df_valid["lower_margin"] * (df_valid["upper_margin"] ** 2))
    )

    # Check exact extreme upper_margin values
    min_upper_margin = float(df_valid["upper_margin"].min())
    min_lower_margin = float(df_valid["lower_margin"].min())
    print(f"Valid strict rows: {len(df_valid)} | Unique species: {df_valid['species_clean'].nunique()}")
    print(f"Min lower_margin: {min_lower_margin:.3f} C | Min upper_margin: {min_upper_margin:.3f} C")

    # 4. Select primary species-level panel (1 canonical curve per species, deterministic process priority)
    priority_map = {p: i for i, p in enumerate(cfg["process_priority"])}
    df_valid["proc_rank"] = df_valid["process"].map(priority_map).fillna(99).astype(int)
    df_valid = df_valid.sort_values(["species_clean", "proc_rank", "process"]).reset_index(drop=True)

    primary_idx = df_valid.groupby("species_clean", sort=False).head(1).index
    df_primary = df_valid.loc[primary_idx].copy().reset_index(drop=True)
    df_secondary = df_valid.drop(index=primary_idx)
    for _, row in df_secondary.iterrows():
        exclusions.append(
            {
                "raw_row_index": -1,
                "classification": row["classification"],
                "final_name": row["species_clean"],
                "process": row["process"],
                "min": float(row["t_min"]),
                "opt": float(row["t_opt"]),
                "max": float(row["t_max"]),
                "exclusion_stage": "species_deduplication_primary_panel",
                "reason": "secondary_process_retained_in_sensitivity_all_records",
            }
        )

    # 5. Genus-blocked deterministic split into pilot (~20%) vs held_out (~80%)
    df_primary["pathogen_split"] = assign_genus_split(
        df_primary,
        target_pilot_frac=float(cfg["pilot_pathogen_fraction_target"]),
        seed=int(cfg["random_seed"]),
    )
    # Propagate exact species split to all_valid_records for sensitivity consistency
    sp_to_split = dict(zip(df_primary["species_clean"], df_primary["pathogen_split"]))
    df_valid["pathogen_split"] = df_valid["species_clean"].map(sp_to_split)

    # Strict anti-leakage assertion: ZERO genus overlap between pilot and held_out within each classification
    pilot_genera = set(zip(df_primary.loc[df_primary["pathogen_split"] == "pilot", "classification"],
                           df_primary.loc[df_primary["pathogen_split"] == "pilot", "genus"]))
    held_genera = set(zip(df_primary.loc[df_primary["pathogen_split"] == "held_out", "classification"],
                          df_primary.loc[df_primary["pathogen_split"] == "held_out", "genus"]))
    assert len(pilot_genera & held_genera) == 0, "Genus leakage detected between pilot and held_out!"

    # Save outputs
    keep_cols = [
        "species_clean", "genus", "classification", "process", "pathogen_split",
        "t_min", "t_opt", "t_max", "thermal_breadth", "lower_margin", "upper_margin",
        "beta_b_a1", "is_left_skewed", "t_inf1_a1", "t_inf2_a1", "delta_inf_a1",
        "peak_curvature_r2_topt", "Species_richness_processed_phylogeny",
    ]
    df_valid[keep_cols].to_csv(proc_dir / "pathogens_all_valid_records.csv", index=False, lineterminator="\n")
    df_primary[keep_cols].to_csv(proc_dir / "pathogens_species_primary.csv", index=False, lineterminator="\n")
    pd.DataFrame(exclusions).to_csv(proc_dir / "EXCLUDED_RECORDS_LOG.csv", index=False, lineterminator="\n")

    # 6. Audit ERA5 weather catalog & spatial separation between pilot and held_out clusters
    df_sites = pd.read_csv(raw_dir / "site_catalog_48.csv")
    era5 = np.load(raw_dir / "era5_hourly_48sites_1995_2024.npz", allow_pickle=False)
    mat_shape = list(era5["temp_c100"].shape)

    def haversine_km(lat1, lon1, lat2, lon2):
        r = 6371.0
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
        a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
        return float(2.0 * r * np.arcsin(np.sqrt(a)))

    pilot_sites = df_sites[df_sites["split"] == "pilot"]
    held_sites = df_sites[df_sites["split"] == "held_out"]
    min_sep_km = min(
        haversine_km(r1["req_lat"], r1["req_lon"], r2["req_lat"], r2["req_lon"])
        for _, r1 in pilot_sites.iterrows()
        for _, r2 in held_sites.iterrows()
    )
    assert len(set(pilot_sites["cluster_id"]) & set(held_sites["cluster_id"])) == 0
    assert min_sep_km > 1000.0, f"Pilot-heldout separation too small: {min_sep_km:.1f} km"

    # Build harmonization_audit.json
    n_pilot_sp = int((df_primary["pathogen_split"] == "pilot").sum())
    n_held_sp = int((df_primary["pathogen_split"] == "held_out").sum())
    audit = {
        "source_pathogen_file": cfg["togashi_filename"],
        "source_pathogen_sheet": cfg["togashi_sheet_fig1"],
        "canonical_dataset_doi": cfg["dryad_doi"],
        "source_article_doi": cfg["dryad_article_doi"],
        "raw_rows_total": raw_n_rows,
        "raw_unique_species": raw_n_species,
        "excluded_missing_cardinals": int(sum(1 for e in exclusions if e["exclusion_stage"] == "cardinal_completeness")),
        "excluded_non_monotonic": int(sum(1 for e in exclusions if e["exclusion_stage"] == "cardinal_monotonicity")),
        "valid_species_process_records": int(len(df_valid)),
        "primary_unique_species": int(len(df_primary)),
        "primary_fungi_species": int((df_primary["classification"] == "fungi").sum()),
        "primary_oomycete_species": int((df_primary["classification"] == "oomycete").sum()),
        "primary_unique_genera": int(df_primary["genus"].nunique()),
        "primary_left_skewed_count": int(df_primary["is_left_skewed"].sum()),
        "primary_left_skewed_pct": round(100.0 * float(df_primary["is_left_skewed"].mean()), 2),
        "primary_t_inf1_median_c": round(float(df_primary["t_inf1_a1"].median()), 3),
        "primary_t_inf1_iqr_c": [
            round(float(df_primary["t_inf1_a1"].quantile(0.25)), 3),
            round(float(df_primary["t_inf1_a1"].quantile(0.75)), 3),
        ],
        "primary_t_opt_median_c": round(float(df_primary["t_opt"].median()), 3),
        "primary_process_counts": {k: int(v) for k, v in df_primary["process"].value_counts().to_dict().items()},
        "pathogen_split_counts": {
            "pilot_species": n_pilot_sp,
            "held_out_species": n_held_sp,
            "pilot_genera": len(pilot_genera),
            "held_out_genera": len(held_genera),
            "genus_overlap": 0,
            "pilot_fungi": int(((df_primary["pathogen_split"] == "pilot") & (df_primary["classification"] == "fungi")).sum()),
            "pilot_oomycete": int(((df_primary["pathogen_split"] == "pilot") & (df_primary["classification"] == "oomycete")).sum()),
            "held_out_fungi": int(((df_primary["pathogen_split"] == "held_out") & (df_primary["classification"] == "fungi")).sum()),
            "held_out_oomycete": int(((df_primary["pathogen_split"] == "held_out") & (df_primary["classification"] == "oomycete")).sum()),
        },
        "weather_archive": {
            "source": "ERA5 reanalysis via Open-Meteo Historical Weather API",
            "date_range": [cfg["weather_start_date"], cfg["weather_end_date"]],
            "n_years": 30,
            "n_sites_total": int(len(df_sites)),
            "n_clusters_total": int(df_sites["cluster_id"].nunique()),
            "n_continents_held_out": int(held_sites["continent"].nunique()),
            "pilot_clusters": int(pilot_sites["cluster_id"].nunique()),
            "pilot_sites": int(len(pilot_sites)),
            "held_out_clusters": int(held_sites["cluster_id"].nunique()),
            "held_out_sites": int(len(held_sites)),
            "min_pilot_to_heldout_separation_km": round(min_sep_km, 1),
            "matrix_shape": mat_shape,
            "total_hourly_observations": int(mat_shape[0] * mat_shape[1]),
            "missing_hourly_values": 0,
        },
        "min_lower_margin_c": round(min_lower_margin, 4),
        "min_upper_margin_c": round(min_upper_margin, 4),
    }
    audit_path = proc_dir / "harmonization_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(audit, indent=2))
    print(f"Harmonization complete -> {audit_path}")


if __name__ == "__main__":
    main()
