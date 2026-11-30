"""Stage 10 (v2, post-review): Host-restricted thermal suitability ranking using the
U.S. National Fungus Collections (USDA-ARS) Fungus-Host Dataset (DOI 10.15482/USDA.ADC/1524414).

Replaces host-agnostic H3 ranking by restricting each crop cluster to fungal/oomycete species
with documented host records on that cluster's target crop(s) in the USDA NFC dataset.

Features:
  - Evaluates all v2 estimators: month, dmid, d24, gc3, gc3m, pl_temp, pl_cal
  - Tie-aware Top-1 accuracy (handles identical cardinal curves cleanly), Top-1 selection regret
    (suitability loss relative to hourly Top-1), Spearman rho, normalized rank error, Top-3 Jaccard
  - Runs primary specification (all474, species-level host, min_records=2, all processes) plus
    full sensitivity suite: heldout-only, infection-cycle processes only (excluding GC),
    IN+SG only, min_records=3, and genus-level host fallback
  - Writes TOP1_EXPERT_REVIEW_LIST.csv for author pathogenicity verification (flagging saprobes)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
from scipy import stats

dj = import_module("02_diurnal_jensen_lib")

ESTIMATORS = ("month", "dmid", "d24", "gc3", "gc3m", "pl_temp", "pl_cal")
INFECTION_PROCESSES = ("IN", "SG", "DD", "SP", "FR")
IN_SG_PROCESSES = ("IN", "SG")

_RANK_WORDS = {"var.", "var", "f.", "f", "forma", "subsp.", "subsp", "ssp.", "ssp", "f.sp.", "f. sp."}


def norm_name(x: object) -> str:
    if not isinstance(x, str):
        return ""
    s = x.lower().replace("×", " ").strip()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z.\- ]", " ", s)
    toks = [t for t in s.split() if t]
    if len(toks) < 2:
        return " ".join(toks)
    out = toks[:2]
    if len(toks) >= 4 and toks[2] in _RANK_WORDS:
        rank = {"var": "var.", "f": "f.", "forma": "f.", "subsp": "subsp.", "ssp": "subsp.", "ssp.": "subsp."}.get(
            toks[2], toks[2]
        )
        out += [rank, toks[3]]
    return " ".join(out)


def binomial(x: str) -> str:
    return " ".join(x.split()[:2])


def detect_col(cols: list[str], keys: tuple[str, ...], explicit: str | None, what: str) -> str | None:
    if explicit:
        if explicit not in cols:
            raise SystemExit(f"--{what}-col '{explicit}' not in NFC columns: {cols}")
        return explicit
    hits = [c for c in cols if any(k in c.lower() for k in keys)]
    if len(hits) == 1:
        return hits[0]
    for k in keys:
        exact = [c for c in cols if c.lower() == k]
        if len(exact) == 1:
            return exact[0]
    return None


def load_nfc_crop_rows(nfc_path: Path, args, all_patterns: list[str]) -> tuple[pd.DataFrame, dict]:
    head = pd.read_csv(nfc_path, nrows=5, dtype=str, encoding_errors="replace")
    cols = head.columns.tolist()
    f_col = detect_col(cols, ("sciname", "fungus", "fungal", "taxon"), args.fungus_col, "fungus")
    h_col = detect_col(cols, ("host",), args.host_col, "host")
    r_col = detect_col(cols, ("citation", "reference", "litnum", "literature"), args.ref_col, "ref")
    if not f_col or h_col is None:
        raise SystemExit(f"Could not auto-detect fungus/host columns from {cols}")

    usecols = list(dict.fromkeys([f_col, h_col] + ([r_col] if r_col else [])))
    pat = tuple(all_patterns)
    keep = []
    n_total = 0
    for chunk in pd.read_csv(nfc_path, usecols=usecols, dtype=str, chunksize=250_000, encoding_errors="replace"):
        n_total += len(chunk)
        host_norm = chunk[h_col].map(lambda v: " ".join(norm_name(v).split()[:2]) if isinstance(v, str) else "")
        host_norm_full = chunk[h_col].fillna("").str.lower().str.strip()
        m = host_norm.str.startswith(pat) | host_norm_full.str.startswith(pat)
        if m.any():
            sub = chunk.loc[m].copy()
            sub["_host_norm"] = host_norm[m]
            keep.append(sub)
    df = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=usecols + ["_host_norm"])
    df["_fungus_norm"] = df[f_col].fillna("").map(norm_name)
    df["_fungus_binom"] = df["_fungus_norm"].map(binomial)
    df["_ref"] = df[r_col].fillna("") if r_col else ""
    meta = {
        "nfc_file": nfc_path.name,
        "nfc_rows_scanned": int(n_total),
        "nfc_rows_on_study_crops": int(len(df)),
        "fungus_col": f_col,
        "host_col": h_col,
        "ref_col": r_col,
    }
    return df, meta


def crop_of_host(host_norm: str, crop_hosts: dict, genus_fb: dict, level: str) -> list[str]:
    hits = [c for c, pats in crop_hosts.items() if any(host_norm.startswith(p) for p in pats)]
    if level == "genus":
        g = host_norm.split(" ")[0] if host_norm else ""
        hits += [c for c, gg in genus_fb.items() if gg and g == gg and c not in hits]
    return hits


def build_evidence(species: pd.DataFrame, nfc: pd.DataFrame, host_map: dict, synonyms: pd.DataFrame | None, level: str) -> pd.DataFrame:
    crop_hosts = host_map["crop_hosts"]
    genus_fb = host_map.get("crop_genus_fallback", {})
    nfc = nfc.copy()
    nfc["_crops"] = nfc["_host_norm"].map(lambda h: crop_of_host(h, crop_hosts, genus_fb, level))
    nfc = nfc[nfc["_crops"].map(len) > 0].explode("_crops")

    syn = {}
    if synonyms is not None and len(synonyms):
        syn = {norm_name(a): norm_name(b) for a, b in zip(synonyms["togashi_name"], synonyms["nfc_name"])}

    by_full = nfc.groupby("_fungus_norm")
    by_binom = nfc.groupby("_fungus_binom")
    full_keys = set(by_full.groups)
    binom_keys = set(by_binom.groups)

    rows = []
    for sp in species["species_clean"].unique():
        n = norm_name(sp)
        # Never collapse a host-specific forma specialis (f.sp.) to the broad species-complex binomial
        is_fsp = "f.sp." in n or "f. sp." in sp.lower()
        if n in full_keys:
            sub, lvl, matched = by_full.get_group(n), "exact", n
        elif (not is_fsp) and (binomial(n) in binom_keys):
            sub, lvl, matched = by_binom.get_group(binomial(n)), "binomial", binomial(n)
        elif n in syn and (syn[n] in full_keys or ((not is_fsp) and binomial(syn[n]) in binom_keys)):
            s2 = syn[n]
            sub = by_full.get_group(s2) if s2 in full_keys else by_binom.get_group(binomial(s2))
            lvl, matched = "manual_synonym", s2
        else:
            rows.append({"species_clean": sp, "match_level": "unmatched", "nfc_name": "", "crop": "",
                         "n_records": 0, "n_references": 0})
            continue
        for crop, g in sub.groupby("_crops"):
            rows.append({
                "species_clean": sp, "match_level": lvl, "nfc_name": matched, "crop": crop,
                "n_records": int(len(g)),
                "n_references": int(g["_ref"].loc[g["_ref"] != ""].nunique()) if "_ref" in g else 0,
            })
    return pd.DataFrame(rows)


def site_metrics(df_site: pd.DataFrame, min_top1: int) -> dict:
    n = len(df_site)
    out = {"n_candidates": n}
    if n < 3:
        return out
    h = df_site["mean_hourly"].to_numpy()
    rank_h = stats.rankdata(-h, method="average")
    max_h = float(np.max(h))
    top1_set = set(np.where(h >= max_h - 1e-9)[0].tolist())
    top1_h = int(np.argmax(h))
    out["true_top1_species"] = df_site["species_clean"].iloc[top1_h]
    out["true_top1_process"] = df_site["process"].iloc[top1_h]
    out["true_top1_score"] = round(max_h, 6)
    sorted_h = np.sort(h)[::-1]
    out["top1_vs_top2_margin"] = round(float(sorted_h[0] - sorted_h[1]), 6) if n >= 2 else np.nan

    for k in ESTIMATORS:
        e = df_site[f"mean_{k}"].to_numpy()
        rank_e = stats.rankdata(-e, method="average")
        e_top1 = int(np.argmax(e))
        out[f"spearman_{k}"] = float(stats.spearmanr(h, e).statistic)
        out[f"norm_rank_err_{k}"] = float(np.mean(np.abs(rank_e - rank_h)) / n)
        out[f"mean_abs_rank_err_{k}"] = float(np.mean(np.abs(rank_e - rank_h)))
        out[f"top1_{k}_species"] = df_site["species_clean"].iloc[e_top1]
        out[f"top1_regret_{k}"] = float(max_h - h[e_top1])
        if n >= min_top1:
            out[f"top1_mismatch_{k}"] = int(e_top1 not in top1_set)
        if n >= 6:
            t3_h = set(np.argsort(-h)[:3])
            t3_e = set(np.argsort(-e)[:3])
            out[f"top3_jaccard_{k}"] = len(t3_h & t3_e) / len(t3_h | t3_e)
    return out


def run_config(long_all: pd.DataFrame, nfc: pd.DataFrame, host_map: dict, synonyms, species_pool: str,
               processes: str, min_records: int, host_level: str, min_top1: int):
    long = long_all.copy()
    if species_pool == "heldout":
        long = long[long["pathogen_split"] == "held_out"]
    if processes == "infection":
        long = long[long["process"].isin(INFECTION_PROCESSES)]
    elif processes == "in_sg":
        long = long[long["process"].isin(IN_SG_PROCESSES)]
    long = long[long["active"].astype(bool)]

    ev = build_evidence(long[["species_clean"]].drop_duplicates(), nfc, host_map, synonyms, host_level)
    ok = ev[(ev["crop"] != "") & (ev["n_records"] >= min_records)]
    sp_crops = ok.groupby("species_clean")["crop"].apply(set).to_dict()

    site_rows = []
    for (site_id, cluster_id), g in long.groupby(["site_id", "cluster_id"], sort=True):
        crops = set(host_map["cluster_crops"].get(cluster_id, []))
        cand = g[g["species_clean"].map(lambda s: bool(sp_crops.get(s, set()) & crops))]
        m = site_metrics(cand.reset_index(drop=True), min_top1)
        site_rows.append({"site_id": site_id, "cluster_id": cluster_id, "crops": ";".join(sorted(crops)), **m})
    df_site = pd.DataFrame(site_rows)

    num = [c for c in df_site.columns if c.startswith(("spearman_", "norm_rank_err_", "mean_abs_rank_err_", "top1_mismatch_", "top1_regret_", "top3_"))]
    df_cl = df_site.groupby("cluster_id")[num + ["n_candidates"]].mean(numeric_only=True).reset_index()

    tests = []
    for metric, better in (("norm_rank_err", "lower"), ("spearman", "higher")):
        for new, old in (("gc3", "dmid"), ("gc3", "month"), ("gc3m", "d24"), ("pl_cal", "dmid"), ("pl_temp", "dmid")):
            a, b = f"{metric}_{new}", f"{metric}_{old}"
            if a not in df_cl or b not in df_cl:
                continue
            d = (df_cl[b] - df_cl[a]) if better == "lower" else (df_cl[a] - df_cl[b])
            d = d.dropna().to_numpy()
            if len(d) < 2:
                continue
            p, n_pos, k = dj.exact_sign_flip_pvalue(d)
            tests.append({"comparison": f"{metric}: {new} vs {old}", "k_clusters": k, "improved": f"{n_pos}/{k}",
                          "mean_improvement": round(float(np.mean(d)), 6), "exact_sign_flip_p": round(p, 8)})

    return long, ev, sp_crops, df_site, df_cl, tests


def main():
    default_filtered = PROJECT_ROOT / "data" / "raw" / "host" / "nfc_study_crops_filtered.csv"
    default_full = PROJECT_ROOT / "data" / "raw" / "host" / "Fungus-Host-Data_20211105.csv"
    default_nfc = default_filtered if default_filtered.exists() else default_full

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nfc", default=str(default_nfc))
    ap.add_argument("--fungus-col")
    ap.add_argument("--host-col")
    ap.add_argument("--ref-col")
    ap.add_argument("--min-records", type=int, default=2)
    ap.add_argument("--host-level", choices=("species", "genus"), default="species")
    ap.add_argument("--species-pool", choices=("all474", "heldout"), default="heldout")
    ap.add_argument("--processes", choices=("all", "infection", "in_sg"), default="all")
    ap.add_argument("--min-top1", type=int, default=5)
    ap.add_argument("--long", default=str(PROJECT_ROOT / "results" / "site_species_means_long.csv"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "host"))
    args = ap.parse_args()

    host_map = json.loads((Path(__file__).resolve().parent / "host_crop_map.json").read_text(encoding="utf-8"))
    syn_path = Path(args.nfc).parent / "synonyms_manual.csv"
    synonyms = pd.read_csv(syn_path) if syn_path.exists() else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    long_all = pd.read_csv(args.long)
    all_patterns = sorted(
        {p for pats in host_map["crop_hosts"].values() for p in pats}
        | {g for g in host_map.get("crop_genus_fallback", {}).values() if g}
    )
    nfc, nfc_meta = load_nfc_crop_rows(Path(args.nfc), args, all_patterns)

    # Primary host-restricted run
    long, ev, sp_crops, df_site, df_cl, tests = run_config(
        long_all, nfc, host_map, synonyms, args.species_pool, args.processes, args.min_records, args.host_level, args.min_top1
    )
    ev.to_csv(out_dir / "host_match_audit.csv", index=False, lineterminator="\n")
    df_site.to_csv(out_dir / "host_restricted_site_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(tests).to_csv(out_dir / "host_restricted_cluster_tests.csv", index=False, lineterminator="\n")

    # Expert review list for Top-1 candidates
    top_cols = [c for c in df_site.columns if c.endswith("_species")]
    review = (df_site.melt(id_vars=["site_id", "cluster_id", "crops"], value_vars=top_cols,
                           var_name="estimator", value_name="species_clean")
              .dropna(subset=["species_clean"]))
    review["estimator"] = review["estimator"].str.replace("top1_", "").str.replace("_species", "")
    review = (review.groupby("species_clean")
              .agg(sites=("site_id", lambda s: ";".join(sorted(set(s)))),
                   crops=("crops", lambda s: ";".join(sorted(set(s)))),
                   estimators=("estimator", lambda s: ";".join(sorted(set(s)))))
              .reset_index())
    ev_sum = ev[ev["crop"] != ""].groupby("species_clean").apply(
        lambda g: ";".join(f"{c}:{r}rec/{n}ref" for c, r, n in zip(g["crop"], g["n_records"], g["n_references"])),
        include_groups=False,
    ).rename("nfc_evidence")
    proc = long.drop_duplicates("species_clean").set_index("species_clean")["process"]
    review = review.join(ev_sum, on="species_clean").join(proc, on="species_clean")
    review["author_verdict_pathogen_of_crop"] = ""
    review.to_csv(out_dir / "TOP1_EXPERT_REVIEW_LIST.csv", index=False, lineterminator="\n")

    # Sensitivity matrix across pools/processes/thresholds (HeldOut377 is PRIMARY to avoid pilot-97 leakage into PL_cal/PL_temp!)
    sens_rows = []
    for label, sp_p, pr_p, mr_p, hl_p in [
        ("Primary_HeldOut377_AllProc_sp_min2", "heldout", "all", 2, "species"),
        ("All474_AllProc_sp_min2_Sensitivity", "all474", "all", 2, "species"),
        ("HeldOut377_InfectionCycleOnly_sp_min2", "heldout", "infection", 2, "species"),
        ("HeldOut377_IN_SG_Only_sp_min2", "heldout", "in_sg", 2, "species"),
        ("HeldOut377_AllProc_sp_min3", "heldout", "all", 3, "species"),
        ("HeldOut377_AllProc_genus_min2", "heldout", "all", 2, "genus"),
    ]:
        _, _, sc, ds, dc, _ = run_config(long_all, nfc, host_map, synonyms, sp_p, pr_p, mr_p, hl_p, args.min_top1)
        row = {
            "case": label,
            "species_kept_any_crop": len(sc),
            "median_candidates_per_site": round(float(ds["n_candidates"].median()), 1),
            "min_candidates": int(ds["n_candidates"].min()),
            "max_candidates": int(ds["n_candidates"].max()),
            "sites_ge_min_top1": int((ds["n_candidates"] >= args.min_top1).sum()),
        }
        for k in ESTIMATORS:
            row[f"spearman_{k}"] = round(float(dc[f"spearman_{k}"].mean()), 4) if f"spearman_{k}" in dc else np.nan
            row[f"norm_rank_err_{k}"] = round(float(dc[f"norm_rank_err_{k}"].mean()), 4) if f"norm_rank_err_{k}" in dc else np.nan
            row[f"top1_mismatch_{k}_pct"] = round(float(100.0 * ds[f"top1_mismatch_{k}"].mean()), 1) if f"top1_mismatch_{k}" in ds else np.nan
            row[f"top1_regret_{k}"] = round(float(dc[f"top1_regret_{k}"].mean()), 5) if f"top1_regret_{k}" in dc else np.nan
        sens_rows.append(row)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(out_dir / "host_restricted_sensitivities.csv", index=False, lineterminator="\n")

    def _rel_posix(p_str: str) -> str:
        try:
            return Path(p_str).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            return Path(p_str).name

    sanitized_settings = dict(vars(args))
    for pkey in ("nfc", "long", "out_dir"):
        if sanitized_settings.get(pkey):
            sanitized_settings[pkey] = _rel_posix(str(sanitized_settings[pkey]))

    match_counts = ev.drop_duplicates("species_clean")["match_level"].value_counts().to_dict()
    summary = {
        "settings": sanitized_settings,
        "nfc": nfc_meta,
        "species_in_pool": int(long["species_clean"].nunique()),
        "species_match_levels": match_counts,
        "species_kept_on_any_study_crop": int(len(sp_crops)),
        "sites_with_candidates_ge_min_top1": int((df_site["n_candidates"] >= args.min_top1).sum()),
        "median_candidates_per_site": float(df_site["n_candidates"].median()),
        "candidate_set_size_by_site": df_site.set_index("site_id")["n_candidates"].to_dict(),
        "top1_review_species_count": int(len(review)),
        "primary_estimator_means": {
            k: {
                "spearman": round(float(df_cl[f"spearman_{k}"].mean()), 4),
                "norm_rank_err": round(float(df_cl[f"norm_rank_err_{k}"].mean()), 4),
                "top1_mismatch_pct": round(float(100.0 * df_site[f"top1_mismatch_{k}"].mean()), 2) if f"top1_mismatch_{k}" in df_site else None,
                "top1_regret": round(float(df_cl[f"top1_regret_{k}"].mean()), 5),
                "top3_jaccard": round(float(df_cl[f"top3_jaccard_{k}"].mean()), 4) if f"top3_jaccard_{k}" in df_cl else None,
            }
            for k in ESTIMATORS
        },
        "cluster_tests": tests,
    }
    (out_dir / "host_restriction_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary["primary_estimator_means"], indent=2))
    print(f"Top-1 expert review list saved ({len(review)} unique species): {out_dir / 'TOP1_EXPERT_REVIEW_LIST.csv'}")


if __name__ == "__main__":
    main()
