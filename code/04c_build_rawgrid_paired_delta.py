"""Build exact paired DEM-90m vs Raw-Grid ERA5 comparison table across the 12 representative held-out cluster sites
(including explicit Huancayo high-Andean elevation and trend-reversal sensitivity)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()
import pandas as pd


def main() -> None:
    res_dir = PROJECT_ROOT / "results"
    raw_df = pd.read_csv(res_dir / "open_meteo_rawgrid_sensitivity_k12.csv")
    dem_df = pd.read_csv(res_dir / "site_summary_36.csv")

    dem_cols = [
        "site_id", "mean_temp_c", "mean_dtr_c", "mean_diurnal_asym_c",
        "mae_30yr_dmid", "mae_30yr_gc3", "mae_30yr_gc3m", "mae_30yr_pl_cal",
        "signed_bias_d24", "trend_rev_active_dmid_pct", "trend_rev_active_gc3_pct",
    ]
    m = raw_df.merge(dem_df[dem_cols], on="site_id", how="inner", validate="one_to_one")
    assert len(m) == 12, f"Expected 12 matched sites, got {len(m)}"

    out = pd.DataFrame({
        "cluster_id": m["cluster_id"],
        "site_id": m["site_id"],
        "dem90_elev_m": m["dem90_elev_m"],
        "rawgrid_elev_m": m["rawgrid_elev_m"],
        "elev_diff_raw_minus_dem_m": m["elev_diff_m"],
        "dem_mean_temp_c": m["mean_temp_c"].round(3),
        "raw_mean_temp_c": m["raw_mean_temp_c"].round(3),
        "delta_temp_raw_minus_dem_c": (m["raw_mean_temp_c"] - m["mean_temp_c"]).round(3),
        "dem_mae30_dmid": m["mae_30yr_dmid"].round(6),
        "raw_mae30_dmid": m["raw_mae_30yr_dmid"].round(6),
        "delta_mae30_dmid": (m["raw_mae_30yr_dmid"] - m["mae_30yr_dmid"]).round(6),
        "dem_mae30_gc3": m["mae_30yr_gc3"].round(6),
        "raw_mae30_gc3": m["raw_mae_30yr_gc3"].round(6),
        "delta_mae30_gc3": (m["raw_mae_30yr_gc3"] - m["mae_30yr_gc3"]).round(6),
        "dem_mae30_gc3m": m["mae_30yr_gc3m"].round(6),
        "raw_mae30_gc3m": m["raw_mae_30yr_gc3m"].round(6),
        "delta_mae30_gc3m": (m["raw_mae_30yr_gc3m"] - m["mae_30yr_gc3m"]).round(6),
        "dem_mae30_pl_cal": m["mae_30yr_pl_cal"].round(6),
        "raw_mae30_pl_cal": m["raw_mae_30yr_pl_cal"].round(6),
        "delta_mae30_pl_cal": (m["raw_mae_30yr_pl_cal"] - m["mae_30yr_pl_cal"]).round(6),
        "dem_signed_bias_d24": m["signed_bias_d24"].round(6),
        "raw_signed_bias_d24": m["raw_signed_bias_d24"].round(6),
        "dem_trend_rev_dmid_pct": m["trend_rev_active_dmid_pct"].round(2),
        "raw_trend_rev_dmid_pct": m["raw_trend_rev_active_dmid_pct"].round(2),
        "dem_trend_rev_gc3_pct": m["trend_rev_active_gc3_pct"].round(2),
        "raw_trend_rev_gc3_pct": m["raw_trend_rev_active_gc3_pct"].round(2),
        "delta_trend_rev_gc3_pp": (m["raw_trend_rev_active_gc3_pct"] - m["trend_rev_active_gc3_pct"]).round(2),
    })
    out_path = res_dir / "open_meteo_rawgrid_vs_dem_paired_k12.csv"
    out.to_csv(out_path, index=False, lineterminator="\n")
    print("=== PAIRED DEM-90m vs RAW-GRID ERA5 COMPARISON (12 HELD-OUT CLUSTER SITES) ===")
    print(out[["site_id", "elev_diff_raw_minus_dem_m", "delta_temp_raw_minus_dem_c", "dem_mae30_gc3", "raw_mae30_gc3", "dem_mae30_gc3m", "raw_mae30_gc3m", "dem_trend_rev_gc3_pct", "raw_trend_rev_gc3_pct"]].to_string(index=False))
    print("\n12-site means (DEM vs Raw-Grid):")
    for col in ("mae30_dmid", "mae30_gc3", "mae30_gc3m", "mae30_pl_cal", "trend_rev_dmid_pct", "trend_rev_gc3_pct"):
        print(f"  {col:20s}: DEM={out[f'dem_{col}'].mean():.6f} | RAW={out[f'raw_{col}'].mean():.6f} | delta={out[f'raw_{col}'].mean() - out[f'dem_{col}'].mean():+.6f}")


if __name__ == "__main__":
    main()
