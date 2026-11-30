"""Open-Meteo raw_grid (elevation=nan, cell_selection=nearest) sensitivity audit
across 12 representative held-out cluster sites (1 per cluster, 1995-2024)."""
from __future__ import annotations

import json
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()
import numpy as np
import pandas as pd
import requests

dj = import_module("02_diurnal_jensen_lib")
val = import_module("04_locked_external_validation")

HEADERS = {"User-Agent": "USDA-ARS-Research/1.0 (mailto:ezekiel.ahn@usda.gov)"}


def main():
    t0 = time.time()
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    proto = json.loads((PROJECT_ROOT / "protocol" / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    pl_p = proto["pilot_calibrated_parton_logan_params"]
    pl_cal = (float(pl_p["a_lag_hours_after_noon"]), float(pl_p["b_lag_hours_after_sunrise"]), float(pl_p["c_nighttime_decay"]))
    pl_tp = pl_p["temp_calibrated_params"]
    pl_temp = (float(pl_tp["a_lag"]), float(pl_tp["b_lag"]), float(pl_tp["c_decay"]))
    pl_def = (1.86, -0.17, 2.20)

    df_sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    held = df_sites[df_sites["split"] == "held_out"].groupby("cluster_id", sort=True).first().reset_index()
    df_sp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pathogens_species_primary.csv")
    held_sp = df_sp[df_sp["pathogen_split"] == "held_out"].copy().reset_index(drop=True)
    lut, i_lo = val.build_exact_lut(-55.0, 58.0, held_sp, a=1.0)

    dates = pd.date_range(cfg["weather_start_date"], cfg["weather_end_date"], freq="D")
    idx_all = np.arange(len(held_sp))

    cache_dir = PROJECT_ROOT / "scratch" / "rawgrid_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, srow in held.iterrows():
        cfile = cache_dir / f"{srow['site_id']}.npz"
        if cfile.exists():
            z = np.load(cfile, allow_pickle=False)
            arr = z["arr"]
            raw_elev = float(z["raw_elev"])
        else:
            params = {
                "latitude": float(srow["req_lat"]),
                "longitude": float(srow["req_lon"]),
                "start_date": cfg["weather_start_date"],
                "end_date": cfg["weather_end_date"],
                "hourly": "temperature_2m",
                "models": "era5",
                "timezone": "UTC",
                "elevation": "nan",
                "cell_selection": "nearest",
            }
            d = None
            for attempt in range(6):
                r = requests.get(cfg["weather_source_api"], params=params, headers=HEADERS, timeout=90)
                if r.status_code == 429 or r.status_code >= 500:
                    wait = 15 * (attempt + 1)
                    print(f"  [{srow['site_id']}] HTTP {r.status_code}, waiting {wait}s ...", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                d = r.json()
                break
            assert d is not None, f"Failed {srow['site_id']}"
            arr = np.round(np.asarray(d["hourly"]["temperature_2m"], dtype=np.float64) * 100.0).astype(np.int16)
            raw_elev = float(d.get("elevation", np.nan))
            np.savez_compressed(cfile, arr=arr, raw_elev=np.float64(raw_elev))
            time.sleep(3.0)
        c100_i, dates_i, off_i = dj.to_daily_windows(arr, float(srow["req_lon"]), dates, mode="local_solar")
        years_i = dates_i.year.to_numpy()
        all_d = np.ones(len(dates_i), dtype=bool)
        est_map, clim, dmn, dmx, d24, ddr, dv, dm3, da, df = val.compute_site_daily_matrices(
            c100_i, float(srow["req_lat"]), dates_i, lut, i_lo, pl_cal, pl_def, pl_temp
        )
        pre = val.precompute_site_summaries(est_map, dmn, dmx, d24, ddr, dv, dm3, da, df, years_i, all_d, held_sp, 1.0, clim, compute_h5=False)
        row_p, _ = val.extract_subset_row(pre, held_sp, idx_all, full_diag=False)
        rows.append({
            "cluster_id": srow["cluster_id"], "site_id": srow["site_id"],
            "dem90_elev_m": float(srow["elevation_m"]), "rawgrid_elev_m": raw_elev,
            "elev_diff_m": round(raw_elev - float(srow["elevation_m"]), 1),
            "raw_mean_temp_c": round(clim["mean_temp_c"], 3),
            "raw_mean_dtr_c": round(clim["mean_dtr_c"], 3),
            "raw_mean_asym_c": round(clim["mean_diurnal_asym_c"], 3),
            "raw_mae_30yr_dmid": round(row_p["mae_30yr_dmid"], 6),
            "raw_mae_30yr_gc3": round(row_p["mae_30yr_gc3"], 6),
            "raw_mae_30yr_gc3m": round(row_p["mae_30yr_gc3m"], 6),
            "raw_mae_30yr_pl_cal": round(row_p["mae_30yr_pl_cal"], 6),
            "raw_signed_bias_d24": round(row_p["signed_bias_d24"], 6),
            "raw_trend_rev_active_dmid_pct": round(row_p["trend_rev_active_dmid_pct"], 2),
            "raw_trend_rev_active_gc3_pct": round(row_p["trend_rev_active_gc3_pct"], 2),
        })
        print(f"  {srow['site_id']:22s} | DEM={srow['elevation_m']:.0f}m vs raw={raw_elev:.0f}m | T={clim['mean_temp_c']:.2f}C | "
              f"MAE30 dmid/gc3/gc3m/pl={row_p['mae_30yr_dmid']:.4f}/{row_p['mae_30yr_gc3']:.4f}/{row_p['mae_30yr_gc3m']:.4f}/{row_p['mae_30yr_pl_cal']:.4f}", flush=True)
        time.sleep(0.5)

    out_dir = PROJECT_ROOT / "results"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "open_meteo_rawgrid_sensitivity_k12.csv", index=False, lineterminator="\n")
    print(f"\nRaw-grid K=12 summary ({time.time()-t0:.1f}s):", flush=True)
    print(df_out[["raw_mae_30yr_dmid", "raw_mae_30yr_gc3", "raw_mae_30yr_gc3m", "raw_mae_30yr_pl_cal"]].mean().to_dict(), flush=True)


if __name__ == "__main__":
    main()
