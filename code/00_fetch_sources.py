"""Stage 1: Download public pathogen cardinal temperatures (Dryad) and 30-yr ERA5 hourly temperatures (Open-Meteo)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "USDA-ARS-Research-Pipeline/1.0 (mailto:ezekiel.ahn@usda.gov)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_togashi(cfg: dict, raw_dir: Path) -> dict:
    out_xlsx = raw_dir / cfg["togashi_filename"]
    if not out_xlsx.exists():
        print(f"Downloading Togashi Source Data workbook from {cfg['togashi_xlsx_url']} ...")
        r = requests.get(cfg["togashi_xlsx_url"], headers=HEADERS, timeout=(10, 45), allow_redirects=True)
        r.raise_for_status()
        out_xlsx.write_bytes(r.content)
        print(f"  Saved {out_xlsx.name} ({len(r.content):,} bytes)")
    else:
        print(f"Using cached {out_xlsx.name} ({out_xlsx.stat().st_size:,} bytes)")
    digest = sha256_file(out_xlsx)

    # Save Dryad API metadata JSON for canonical dataset provenance
    meta_path = raw_dir / "dryad_metadata.json"
    if not meta_path.exists():
        meta_url = "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.tqjq2bvw6"
        rm = requests.get(meta_url, headers=HEADERS, timeout=(10, 20))
        if rm.status_code == 200:
            meta_path.write_text(json.dumps(rm.json(), indent=2), encoding="utf-8")

    df = pd.read_excel(out_xlsx, sheet_name=cfg["togashi_sheet_fig1"])
    print(f"Togashi Source Data ({cfg['togashi_sheet_fig1']}) shape: {df.shape}")
    return {
        "filename": out_xlsx.name,
        "sheet_name": cfg["togashi_sheet_fig1"],
        "canonical_dataset_doi": cfg["dryad_doi"],
        "article_doi": cfg["dryad_article_doi"],
        "download_url": cfg["togashi_xlsx_url"],
        "license": "CC BY 4.0 (Nature Communications Source Data; underlying Dryad archive CC0-1.0)",
        "bytes": out_xlsx.stat().st_size,
        "sha256": digest,
        "raw_rows": int(len(df)),
        "raw_cols": int(len(df.columns)),
    }


def fetch_open_meteo_site(
    site: dict,
    start_date: str,
    end_date: str,
    model: str,
    api_url: str,
    cache_dir: Path,
    extra_params: dict | None = None,
) -> dict:
    cache_file = cache_dir / f"{site['site_id']}.npz"
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        return {
            "temp_c100": z["temp_c100"],
            "grid_lat": float(z["grid_lat"]),
            "grid_lon": float(z["grid_lon"]),
            "elevation_m": float(z["elevation_m"]),
            "n_hours": int(len(z["temp_c100"])),
            "first_time": str(z["first_time"]),
            "last_time": str(z["last_time"]),
        }

    params = {
        "latitude": site["lat"],
        "longitude": site["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m",
        "models": model,
        # Keep UTC on download (no daylight-saving 23h/25h gaps); local mean-solar days are cut
        # downstream by 02_diurnal_jensen_lib.to_daily_windows().
        "timezone": "UTC",
    }
    if extra_params:
        params.update(extra_params)
    last_err = None
    for attempt in range(6):
        try:
            r = requests.get(api_url, params=params, headers=HEADERS, timeout=90)
            if r.status_code == 429 or r.status_code >= 500:
                wait = 10 * (attempt + 1)
                print(f"  [{site['site_id']}] HTTP {r.status_code}, waiting {wait}s ...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            d = r.json()
            times = d["hourly"]["time"]
            temps = d["hourly"]["temperature_2m"]
            if any(x is None for x in temps):
                n_miss = sum(1 for x in temps if x is None)
                raise ValueError(f"Missing {n_miss} hourly values for {site['site_id']}")
            arr = np.round(np.asarray(temps, dtype=np.float64) * 100.0).astype(np.int16)
            grid_lat = float(d["latitude"])
            grid_lon = float(d["longitude"])
            elev = float(d.get("elevation", np.nan))
            np.savez_compressed(
                cache_file,
                temp_c100=arr,
                grid_lat=np.float64(grid_lat),
                grid_lon=np.float64(grid_lon),
                elevation_m=np.float64(elev),
                first_time=np.array(times[0]),
                last_time=np.array(times[-1]),
            )
            return {
                "temp_c100": arr,
                "grid_lat": grid_lat,
                "grid_lon": grid_lon,
                "elevation_m": elev,
                "n_hours": int(len(arr)),
                "first_time": times[0],
                "last_time": times[-1],
            }
        except Exception as exc:
            last_err = exc
            wait = 5 * (attempt + 1)
            print(f"  [{site['site_id']}] attempt {attempt+1} error: {exc}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {site['site_id']}: {last_err}")


def fetch_all_weather(cfg: dict, raw_dir: Path) -> dict:
    # v2: Open-Meteo applies 90 m DEM statistical elevation downscaling and land/similar-elevation
    # grid-cell selection by default; "raw_grid" disables both (elevation=nan, cell_selection=nearest).
    dscale = cfg.get("open_meteo_elevation_downscaling", "default_90m_dem")
    if dscale == "raw_grid":
        extra_params = {"elevation": "nan", "cell_selection": "nearest"}
        suffix = "_rawgrid"
    elif dscale == "default_90m_dem":
        extra_params = None
        suffix = ""
    else:
        raise ValueError(f"unknown open_meteo_elevation_downscaling: {dscale}")
    cache_dir = PROJECT_ROOT / "scratch" / f"era5_cache{suffix}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = raw_dir / f"era5_hourly_48sites_1995_2024{suffix}.npz"
    out_catalog = raw_dir / f"site_catalog_48{suffix}.csv"

    if out_npz.exists() and out_catalog.exists():
        z = np.load(out_npz, allow_pickle=False)
        mat = z["temp_c100"]
        print(f"Using cached {out_npz.name}: shape={mat.shape}, dtype={mat.dtype}")
        return {
            "npz_filename": out_npz.name,
            "npz_bytes": out_npz.stat().st_size,
            "npz_sha256": sha256_file(out_npz),
            "catalog_filename": out_catalog.name,
            "catalog_sha256": sha256_file(out_catalog),
            "n_sites": int(mat.shape[0]),
            "n_hours_per_site": int(mat.shape[1]),
            "n_days_per_site": int(mat.shape[1] // 24),
            "start_time": str(z["start_time"]),
            "end_time": str(z["end_time"]),
            "model": cfg["weather_model"],
            "source_api": cfg["weather_source_api"],
            "license": "Copernicus Climate Change Service (C3S) ERA5 via Open-Meteo (CC BY 4.0)",
        }

    rows = []
    temp_matrix = []
    site_ids = []
    expected_hours = None
    first_time_ref = None
    last_time_ref = None

    total_sites = sum(len(c["sites"]) for c in cfg["clusters"])
    idx = 0
    for cl in cfg["clusters"]:
        for site in cl["sites"]:
            idx += 1
            was_cached = (cache_dir / f"{site['site_id']}.npz").exists()
            res = fetch_open_meteo_site(
                site=site,
                start_date=cfg["weather_start_date"],
                end_date=cfg["weather_end_date"],
                model=cfg["weather_model"],
                api_url=cfg["weather_source_api"],
                cache_dir=cache_dir,
                extra_params=extra_params,
            )
            if expected_hours is None:
                expected_hours = res["n_hours"]
                first_time_ref = res["first_time"]
                last_time_ref = res["last_time"]
            else:
                assert res["n_hours"] == expected_hours, f"Hour count mismatch for {site['site_id']}"
                assert res["first_time"] == first_time_ref
                assert res["last_time"] == last_time_ref

            t_c = res["temp_c100"].astype(np.float64) / 100.0
            n_days = len(t_c) // 24
            daily = t_c.reshape(n_days, 24)
            dtr_mean = float(np.mean(daily.max(axis=1) - daily.min(axis=1)))
            t_mean = float(np.mean(t_c))
            site_ids.append(site["site_id"])
            temp_matrix.append(res["temp_c100"])
            rows.append(
                {
                    "site_index": idx - 1,
                    "site_id": site["site_id"],
                    "site_name": site["name"],
                    "cluster_id": cl["cluster_id"],
                    "split": cl["split"],
                    "continent": cl["continent"],
                    "regime": cl["regime"],
                    "crop": cl["crop"],
                    "req_lat": site["lat"],
                    "req_lon": site["lon"],
                    "era5_grid_lat": res["grid_lat"],
                    "era5_grid_lon": res["grid_lon"],
                    "elevation_m": res["elevation_m"],
                    "n_hours": res["n_hours"],
                    "n_days": n_days,
                    "mean_temp_c": round(t_mean, 4),
                    "mean_dtr_c": round(dtr_mean, 4),
                    "min_temp_c": round(float(t_c.min()), 2),
                    "max_temp_c": round(float(t_c.max()), 2),
                }
            )
            tag = "cached" if was_cached else "fetched"
            print(
                f"  [{idx:02d}/{total_sites}] {site['site_id']} ({tag}): "
                f"elev={res['elevation_m']:.0f}m, Tmean={t_mean:.2f}C, DTR={dtr_mean:.2f}C"
            )
            if not was_cached:
                time.sleep(0.6)

    mat = np.vstack(temp_matrix)  # shape (48, 262992), dtype int16
    assert mat.shape == (48, expected_hours)
    np.savez_compressed(
        out_npz,
        temp_c100=mat,
        site_ids=np.array(site_ids),
        start_time=np.array(first_time_ref),
        end_time=np.array(last_time_ref),
        scale_factor=np.int32(100),
    )
    df_cat = pd.DataFrame(rows)
    df_cat.to_csv(out_catalog, index=False, lineterminator="\n")
    size_mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"\nSaved {out_npz.name}: shape={mat.shape}, dtype={mat.dtype}, size={size_mb:.2f} MB")
    return {
        "npz_filename": out_npz.name,
        "npz_bytes": out_npz.stat().st_size,
        "npz_sha256": sha256_file(out_npz),
        "catalog_filename": out_catalog.name,
        "catalog_sha256": sha256_file(out_catalog),
        "n_sites": len(site_ids),
        "n_hours_per_site": int(expected_hours),
        "n_days_per_site": int(expected_hours // 24),
        "start_time": first_time_ref,
        "end_time": last_time_ref,
        "model": cfg["weather_model"],
        "source_api": cfg["weather_source_api"],
        "license": "Copernicus Climate Change Service (C3S) ERA5 via Open-Meteo (CC BY 4.0)",
    }


def main():
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    raw_dir = PROJECT_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dryad_info = fetch_togashi(cfg, raw_dir)
    weather_info = fetch_all_weather(cfg, raw_dir)

    expected = {
        dryad_info["filename"]: dryad_info["sha256"],
        weather_info["npz_filename"]: weather_info["npz_sha256"],
        weather_info["catalog_filename"]: weather_info["catalog_sha256"],
    }
    for fname, info in dryad_info.get("ncc_companion_files", {}).items():
        expected[fname] = info["sha256"]

    manifest = {
        "togashi_pathogen_db": dryad_info,
        "era5_hourly": weather_info,
        "expected_sha256": expected,
    }
    manifest_path = raw_dir / "expected_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
