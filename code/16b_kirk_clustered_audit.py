"""Stage 16b: Study-Clustered (CR1 + t(G-1) + Webb-6 Wild Cluster Bootstrap) & Leave-One-Study-Out Audit
of Kirk et al. (2025, Ecology Letters) 657-Survey Empirical Field Validation.

Reads results/empirical_validation/kirk_field_surveys_era5_joined.csv produced by Stage 14 and computes:
  1. Exact Cameron-Miller CR1 FE cluster-robust standard errors, t(G-1) two-sided p-values,
     Webb 6-point Wild Cluster Bootstrap two-sided p-values (B=10,000; null-imposed H0: beta=0,
     recommended by Cameron-Gelbach-Miller 2008 & Webb 2023 when G <= 10), and pairs-cluster
     bootstrap 95% CIs (B=5,000) at BOTH clustering levels:
       - `study_id` (G=7 unique publications, pooling Wu_2006's two Sclerotinia species into one cluster)
       - `study_sp` (G=8 study-species blocks, >=20 obs & non-constant incidence)
  2. Strict Leave-One-Cluster-Out (LOSO) out-of-sample R^2 for predicting WITHIN-STUDY DEMEANED
     disease incidence deviations (explicitly assuming the held-out study's baseline mean is known!).
  3. Radical-honesty framing: given 0.25-deg ERA5 exposure error and small G=7 studies, null findings
     mean "no statistically significant association was detected" (NOT proof of zero biological effect).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()
import numpy as np
import pandas as pd
from scipy import stats

# Webb (2023) 6-point symmetric zero-mean unit-variance wild cluster bootstrap weights for small G
WEBB6_WEIGHTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=np.float64,
)


def eval_cluster_level(dsub: pd.DataFrame, cluster_col: str, preds: list[str], wtype: str, rng: np.random.Generator) -> list[dict]:
    # Demean within study_sp fixed effects; compute cluster SEs, wild cluster bootstrap, and LOSO at `cluster_col`
    dsub = dsub.copy()
    dsub["y_dm"] = dsub["incidence"] - dsub.groupby("study_sp")["incidence"].transform("mean")
    cl_names = sorted(dsub[cluster_col].unique().tolist())
    n_cl = len(cl_names)
    n_obs = len(dsub)
    n_fe = int(dsub["study_sp"].nunique())
    dof_factor = (n_cl / max(n_cl - 1, 1)) * ((n_obs - 1) / max(n_obs - n_fe - 1, 1))
    # Map each row to its cluster index 0..G-1 and study_sp index for exact null-imposed wild residual re-demeaning
    cl_idx_arr = dsub[cluster_col].map({c: i for i, c in enumerate(cl_names)}).to_numpy(dtype=np.int32)
    sp_names = sorted(dsub["study_sp"].unique().tolist())
    sp_idx_arr = dsub["study_sp"].map({s: i for i, s in enumerate(sp_names)}).to_numpy(dtype=np.int32)

    rows = []
    for p in preds:
        x_dm = (dsub[p] - dsub.groupby("study_sp")[p].transform("mean")).to_numpy(dtype=np.float64)
        y_dm = dsub["y_dm"].to_numpy(dtype=np.float64)
        denom = float(np.dot(x_dm, x_dm))
        if denom <= 1e-12:
            continue
        b_fe = float(np.dot(x_dm, y_dm) / denom)
        resid = y_dm - b_fe * x_dm

        # 1. CR1 Cameron-Miller cluster-robust SE & t(G-1) p-value
        scores = np.array([float(np.dot(x_dm[cl_idx_arr == g], resid[cl_idx_arr == g])) for g in range(n_cl)])
        se_cl = float(np.sqrt(dof_factor * float(np.sum(scores ** 2)) / (denom ** 2)))
        t_cl = b_fe / se_cl if se_cl > 1e-12 else float("nan")
        p_t_g1 = float(2.0 * stats.t.sf(abs(t_cl), df=max(n_cl - 1, 1))) if np.isfinite(t_cl) else float("nan")

        # 2. Null-imposed (WCR) Webb 6-point Wild Cluster Bootstrap two-sided p-value (B=10,000)
        # Under H0: beta = 0, restricted residuals are e0 = y_dm (already zero-mean within each study_sp!).
        # Multiplying cluster g's e0 by weight w_g preserves exact zero-mean within every study_sp when
        # cluster_col is equal to or coarser than study_sp (here study_id is coarser than study_sp!).
        # Since x_dm is already demeaned within study_sp, sum_i x_dm_i * y*_i = sum_g w_g * S0_g
        # where S0_g = sum_{i in g} x_dm_i * y_dm_i, and x2_g = sum_{i in g} x_dm_i^2!
        s0_g = np.array([float(np.dot(x_dm[cl_idx_arr == g], y_dm[cl_idx_arr == g])) for g in range(n_cl)])
        x2_g = np.array([float(np.dot(x_dm[cl_idx_arr == g], x_dm[cl_idx_arr == g])) for g in range(n_cl)])
        n_wb = 10000
        w_mat = rng.choice(WEBB6_WEIGHTS, size=(n_wb, n_cl))
        # Bootstrap slope b* = (sum_g w_g * S0_g) / denom
        b_star = (w_mat @ s0_g) / denom  # (n_wb,)
        # Cluster score under b*: score*_g = sum_{i in g} x_dm_i * (w_g * y_dm_i - b* * x_dm_i) = w_g * S0_g - b* * x2_g
        score_star = w_mat * s0_g[None, :] - b_star[:, None] * x2_g[None, :]
        se_star = np.sqrt(dof_factor * np.sum(score_star ** 2, axis=1) / (denom ** 2))
        t_star = np.where(se_star > 1e-12, b_star / se_star, 0.0)
        p_wild_webb6 = float((np.sum(np.abs(t_star) >= abs(t_cl)) + 1) / (n_wb + 1))

        # 3. Pairs-cluster bootstrap 95% CI (B=5,000)
        n_pb = 5000
        picks = rng.integers(0, n_cl, size=(n_pb, n_cl))
        num_pb = np.sum(s0_g[picks], axis=1)
        den_pb = np.sum(x2_g[picks], axis=1)
        ok_pb = den_pb > 1e-12
        b_boot = num_pb[ok_pb] / den_pb[ok_pb]
        ci_lo, ci_hi = np.percentile(b_boot, [2.5, 97.5]) if len(b_boot) else (np.nan, np.nan)

        # 4. Strict Leave-One-Cluster-Out (LOSO) out-of-sample R^2 for WITHIN-STUDY demeaned deviations
        # (Explicitly assumes held-out study's baseline mean is known; evaluates within-study slope transfer!)
        preds_loso = np.full(n_obs, np.nan)
        for g in range(n_cl):
            tr = cl_idx_arr != g
            te = ~tr
            d_tr = float(np.dot(x_dm[tr], x_dm[tr]))
            b_tr = float(np.dot(x_dm[tr], y_dm[tr]) / d_tr) if d_tr > 1e-12 else 0.0
            preds_loso[te] = b_tr * x_dm[te]
        ss_tot = float(np.dot(y_dm, y_dm))
        ss_res_loso = float(np.dot(y_dm - preds_loso, y_dm - preds_loso))
        r2_loso = 1.0 - ss_res_loso / ss_tot if ss_tot > 1e-12 else float("nan")

        rows.append({
            "window_type": wtype,
            "cluster_level": cluster_col,
            "n_obs": n_obs,
            "n_clusters": n_cl,
            "predictor": p,
            "fe_slope": round(b_fe, 4),
            "cr1_cluster_se": round(se_cl, 4),
            "cr1_t_stat": round(t_cl, 3) if np.isfinite(t_cl) else None,
            "t_df_G_minus_1_p": round(p_t_g1, 4) if np.isfinite(p_t_g1) else None,
            "wild_boot_webb6_p": round(p_wild_webb6, 4),
            "pairs_boot_ci95_lo": round(float(ci_lo), 4),
            "pairs_boot_ci95_hi": round(float(ci_hi), 4),
            "loso_within_study_oos_r2_pct": round(100.0 * r2_loso, 3),
        })
    return rows


def main() -> None:
    rng = np.random.default_rng(20261128)
    out_dir = PROJECT_ROOT / "results" / "empirical_validation"
    df = pd.read_csv(out_dir / "kirk_field_surveys_era5_joined.csv")
    df["study_id"] = df["study_sp"].astype(str).str.split(" \\| ").str[0].str.strip()

    preds = [
        "therm_window_mean", "therm_d24", "therm_gc3", "therm_gc3m", "therm_hourly",
        "hyg_month_naive_ramp", "hyg_daily_naive_ramp", "hyg_decoupled_ramp", "hyg_coupled_ramp",
        "hyg_daily_naive_85", "hyg_decoupled_85", "hyg_coupled_85",
    ]
    rows = []
    for wtype in ("survey_window", "pre30d_plus_survey"):
        dw = df[df["window_type"] == wtype].copy()
        valid_ss = sorted(ss for ss, g in dw.groupby("study_sp") if len(g) >= 20 and g["incidence"].std() > 1e-6)
        dsub = dw[dw["study_sp"].isin(valid_ss)].copy().reset_index(drop=True)
        for cl_col in ("study_id", "study_sp"):
            rows.extend(eval_cluster_level(dsub, cl_col, preds, wtype, rng))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "kirk_clustered_and_loso_audit.csv", index=False, lineterminator="\n")
    print("=== KIRK STUDY-ID (G=7 UNIQUE STUDIES) CR1 + t(G-1) + WEBB6 WILD BOOT + LOSO (pre30d_plus_survey) ===")
    print(out_df[(out_df["window_type"] == "pre30d_plus_survey") & (out_df["cluster_level"] == "study_id")].to_string(index=False))
    print("\n=== KIRK STUDY-SPECIES (G=8 BLOCKS) CR1 + t(G-1) + WEBB6 WILD BOOT + LOSO (pre30d_plus_survey) ===")
    print(out_df[(out_df["window_type"] == "pre30d_plus_survey") & (out_df["cluster_level"] == "study_sp")].to_string(index=False))


if __name__ == "__main__":
    main()
