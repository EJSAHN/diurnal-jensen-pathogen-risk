#!/usr/bin/env python3
"""SCINet / Ceres Slurm orchestrator for DIURNAL_JENSEN_CERES_CODE2_v2.0.1.

Login-node commands (submit, status, collect, mark-failure) use Python >=3.10 stdlib ONLY.
Compute-node `prepare` runs inside the isolated project-private Python 3.11 runtime created by
setup_tools.sh and builds versioned caches, then immutable per-run input snapshots:
  1. cropgrids_1deg_10crops_v201.npz (CROPGRIDS v1.08 MD5-verified 10 crops; coffee = Arabica+Robusta)
  2. ggcmi_1deg_monthly_weights_v201.npz (GGCMI Phase 3 Zenodo 5062513 20 MD5-verified crop calendars
     converted to monthly calendar fractions for legacy approximate sensitivity only)
  3. era5_1deg_1985_2014_benchmark_v201.npz (WeatherBench2 ARCO-ERA5 6-hourly 1985-2014 global 1-deg
     monthly T/RH climatology for GCM mean-bias correction + 6-hourly ERA5 historical diurnal
     hygro-thermal diagnostic benchmark on active crop cells)
  4. ggcmi_1deg_daily_calendars_v201.npz (20 static alternatives, 8 union envelopes,
     2 perennial annual calendars; missing calendars remain missing)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

PACKAGE_VERSION = "2.0.2"
CROPGRIDS_URL = "https://ndownloader.figshare.com/files/44950942"
CROPGRIDS_FILENAME = "CROPGRIDSv1.08_NC_maps.zip"
CROPGRIDS_MD5 = "2773d0b1f83518cf7a4e271a73e62a57"

ERA5_WB2_ZARR = "weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"

# Study crop key -> exact CROPGRIDSv1.08_<alias>.nc suffix
CROPGRIDS_TARGETS = {
    "wheat": ("wheat",),
    "rice": ("rice",),
    "maize": ("maize",),
    "potato": ("potato",),
    "soybean": ("soybean",),
    "sorghum": ("sorghum",),
    "barley": ("barley",),
    "coffee": ("coffee",),       # CROPGRIDS coffee.nc = Arabica + Robusta combined
    "cacao": ("cocoa", "cacao"),
    "canola": ("rapeseed", "canola"),
}

# Annual crop key -> GGCMI Phase 3 calendar codes (combined irrigated + rainfed)
GGCMI_CROP_GROUPS = {
    "wheat": ("wwh_ir", "wwh_rf", "swh_ir", "swh_rf"),
    "wheat_winter": ("wwh_ir", "wwh_rf"),
    "wheat_spring": ("swh_ir", "swh_rf"),
    "rice": ("ri1_ir", "ri1_rf", "ri2_ir", "ri2_rf"),
    "rice_1": ("ri1_ir", "ri1_rf"),
    "rice_2": ("ri2_ir", "ri2_rf"),
    "maize": ("mai_ir", "mai_rf"),
    "potato": ("pot_ir", "pot_rf"),
    "soybean": ("soy_ir", "soy_rf"),
    "sorghum": ("sor_ir", "sor_rf"),
    "barley": ("bar_ir", "bar_rf"),
    "canola": ("rap_ir", "rap_rf"),
}
PERENNIAL_CROPS = ("coffee", "cacao")

MONTH_DOY_BOUNDS = [
    (1, 31), (32, 59), (60, 90), (91, 120), (121, 151), (152, 181),
    (182, 212), (213, 243), (244, 273), (274, 304), (305, 334), (335, 365),
]


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_fingerprint(kind: str, inputs: tuple[Path, ...] = (), settings: dict | None = None) -> str:
    """Invalidate derived caches when their source code, settings, or inputs change."""
    source_dir = Path(__file__).resolve().parent
    payload = {
        "schema_version": 201, "kind": kind, "settings": settings or {},
        "source_sha256": {p.name: sha256_file(p) for p in sorted(source_dir.glob("*.py"))},
        "inputs_sha256": {p.name: sha256_file(p) for p in inputs},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def cache_is_valid(npz_path: Path, meta_path: Path, fingerprint: str) -> bool:
    if not npz_path.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (meta.get("cache_fingerprint") == fingerprint
                and meta.get("artifact_sha256") == sha256_file(npz_path))
    except (OSError, ValueError):
        return False


def save_npz_atomic(path: Path, **arrays) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_cache_metadata(meta_path: Path, npz_path: Path, fingerprint: str, metadata: dict) -> None:
    save_json(meta_path, dict(metadata, cache_fingerprint=fingerprint,
                             artifact_sha256=sha256_file(npz_path), schema_version=201))


def freeze_package(source_dir: Path, run_dir: Path) -> tuple[Path, dict]:
    """Snapshot only package source and declared inputs before any job is submitted."""
    frozen = run_dir / "package"
    frozen.mkdir()
    candidates = [p for p in source_dir.iterdir()
                  if p.is_file() and (p.suffix in (".py", ".sh") or p.name.startswith(("README", "CHANGELOG", "RESOURCE_PATCH"))
                                     or p.name.lower().startswith("validation") or p.name == "SHA256SUMS.txt")]
    candidates += [p for p in (source_dir / "data").rglob("*") if p.is_file()]
    candidates += [p for p in (source_dir / "tests").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts]
    candidates += [p for p in (source_dir / "validation").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts]
    if (source_dir / "tools").is_dir():
        candidates += [p for p in (source_dir / "tools").rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts]
    hashes = {}
    for src in sorted(candidates):
        relative = src.relative_to(source_dir)
        dst = frozen / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[str(relative)] = sha256_file(dst)
    manifest = {"package_version": PACKAGE_VERSION, "created_utc": now_utc(),
                "original_package_dir": str(source_dir), "sha256": hashes}
    save_json(run_dir / "source_manifest.json", manifest)
    return frozen, manifest


def sbatch(args: list) -> str:
    cmd = ["sbatch", "--parsable"] + args
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if res.returncode != 0:
        raise RuntimeError("sbatch failed: " + res.stderr.strip())
    out = res.stdout.strip().split(";")[0]
    if not re.fullmatch(r"\d+", out):
        raise RuntimeError("Unrecognized sbatch output: " + res.stdout)
    return out


def cmd_submit(args) -> None:
    pkg_dir = Path(__file__).resolve().parent
    original_pkg_dir = pkg_dir
    root = Path(args.project_root).resolve()
    if sys.version_info < (3, 10):
        raise SystemExit("Python >=3.10 is required for submission")
    if args.max_concurrent < 1 or (args.max_gcms is not None and args.max_gcms < 1):
        raise SystemExit("--max-concurrent and --max-gcms must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.account) or not re.fullmatch(r"[A-Za-z0-9_-]+", args.partition):
        raise SystemExit("Invalid Slurm account or partition")

    for sub in ("runs", "exports", "data/raw", "data/raw/ggcmi_phase3", "data/processed", "runtime"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    manifest_src = pkg_dir / "data" / "code2_8gcm_manifest.json"
    ggcmi_src = pkg_dir / "data" / "code2_ggcmi_manifest.json"
    pathogens_src = pkg_dir / "data" / "curated_51_pathogens_v2.csv"
    sites_src = pkg_dir / "data" / "heldout_36_sites.csv"
    for p in (manifest_src, ggcmi_src, pathogens_src, sites_src):
        if not p.exists():
            raise SystemExit(f"Missing required package input: {p}")

    gcm_list = json.loads(manifest_src.read_text(encoding="utf-8"))
    if args.max_gcms:
        gcm_list = gcm_list[: args.max_gcms]
    n_gcm = len(gcm_list)

    run_id = "CODE2_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = root / "runs" / run_id
    for sub in ("logs", "inputs", "gcm_outputs", "analysis"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    pkg_dir, source_manifest = freeze_package(original_pkg_dir, run_dir)
    # All scheduled phases use this snapshot, including its own setup and input files.
    manifest_src = pkg_dir / "data" / "code2_8gcm_manifest.json"
    ggcmi_src = pkg_dir / "data" / "code2_ggcmi_manifest.json"
    pathogens_src = pkg_dir / "data" / "curated_51_pathogens_v2.csv"
    sites_src = pkg_dir / "data" / "heldout_36_sites.csv"
    gcm_list = json.loads(manifest_src.read_text(encoding="utf-8"))
    if args.max_gcms:
        gcm_list = gcm_list[:args.max_gcms]
    n_gcm = len(gcm_list)
    if not n_gcm:
        raise SystemExit("The GCM manifest is empty")

    save_json(run_dir / "inputs" / "gcm_manifest.json", {"gcms": gcm_list})
    shutil.copy2(ggcmi_src, run_dir / "inputs" / "ggcmi_manifest.json")
    shutil.copy2(pathogens_src, run_dir / "inputs" / "curated_51_pathogens_v2.csv")
    shutil.copy2(sites_src, run_dir / "inputs" / "heldout_36_sites.csv")

    job_script = str(pkg_dir / "JOB_CODE2.sh")
    boot_py = sys.executable
    common = ["--account=" + args.account, "--partition=" + args.partition, "--nodes=1", "--ntasks=1"]
    tail = [str(pkg_dir), str(root), str(run_dir), boot_py]

    jobs = {}
    try:
        jobs["prepare"] = sbatch(
            common
            + [
                "--job-name=dj2_prep",
                "--cpus-per-task=4",
                "--mem=48G",
                "--time=12:00:00",
                "--output=" + str(run_dir / "logs" / "prepare_%j.out"),
                "--error=" + str(run_dir / "logs" / "prepare_%j.err"),
                job_script,
                "prepare",
            ]
            + tail
        )
        jobs["gcm_array"] = sbatch(
            common
            + [
                "--job-name=dj2_gcm",
                "--cpus-per-task=4",
                "--mem=48G",
                "--time=24:00:00",
                f"--array=0-{n_gcm - 1}%{args.max_concurrent}",
                "--dependency=afterok:" + jobs["prepare"],
                "--kill-on-invalid-dep=yes",
                "--output=" + str(run_dir / "logs" / "gcm_%A_%a.out"),
                "--error=" + str(run_dir / "logs" / "gcm_%A_%a.err"),
                job_script,
                "gcm",
            ]
            + tail
        )
        jobs["analyze"] = sbatch(
            common
            + [
                "--job-name=dj2_analyze",
                "--cpus-per-task=2",
                "--mem=64G",
                "--time=08:00:00",
                "--dependency=afterany:" + jobs["gcm_array"],
                "--output=" + str(run_dir / "logs" / "analyze_%j.out"),
                "--error=" + str(run_dir / "logs" / "analyze_%j.err"),
                job_script,
                "analyze",
            ]
            + tail
        )
        jobs["collect"] = sbatch(
            common
            + [
                "--job-name=dj2_collect",
                "--cpus-per-task=1",
                "--mem=4G",
                "--time=00:30:00",
                "--dependency=afterany:" + jobs["prepare"] + ":" + jobs["gcm_array"] + ":" + jobs["analyze"],
                "--output=" + str(run_dir / "logs" / "collect_%j.out"),
                "--error=" + str(run_dir / "logs" / "collect_%j.err"),
                job_script,
                "collect",
            ]
            + tail
        )
    except Exception:
        if jobs:
            subprocess.run(["scancel"] + list(jobs.values()), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raise

    meta = {
        "package": "DIURNAL_JENSEN_CERES_CODE2",
        "version": PACKAGE_VERSION,
        "run_id": run_id,
        "submitted_utc": now_utc(),
        "project_root": str(root),
        "package_dir": str(pkg_dir),
        "original_package_dir": str(original_pkg_dir),
        "source_manifest": str(run_dir / "source_manifest.json"),
        "run_dir": str(run_dir),
        "account": args.account,
        "partition": args.partition,
        "n_gcms": n_gcm,
        "gcms": [g["source_id"] for g in gcm_list],
        "jobs": jobs,
    }
    save_json(run_dir / "run_metadata.json", meta)
    save_json(root / "latest_code2_run.json", meta)

    print("SUBMIT_STATUS=OK")
    print(f"RUN_ID={run_id}")
    print(f"RUN_DIR={run_dir}")
    print(f"JOB_PREPARE={jobs['prepare']}")
    print(f"JOB_GCM_ARRAY={jobs['gcm_array']} (0-{n_gcm - 1}%{args.max_concurrent})")
    print(f"JOB_ANALYZE={jobs['analyze']}")
    print(f"JOB_COLLECT={jobs['collect']}")
    print(f"CHECK_STATUS=bash \"{pkg_dir / 'STATUS_CODE2.sh'}\" \"{root}\"")


def _build_cropgrids(root: Path) -> tuple[Path, Path]:
    import netCDF4
    import numpy as np
    import requests

    crop_npz = root / "data" / "processed" / "cropgrids_1deg_10crops_v201.npz"
    crop_meta = root / "data" / "processed" / "cropgrids_1deg_10crops_v201.json"
    fingerprint = cache_fingerprint("cropgrids", settings={"raw_md5": CROPGRIDS_MD5, "targets": CROPGRIDS_TARGETS})
    if cache_is_valid(crop_npz, crop_meta, fingerprint):
        print(f"[prepare] Reusing cached 1-deg CROPGRIDS v2 grid: {crop_npz}", flush=True)
        return crop_npz, crop_meta

    raw_zip = root / "data" / "raw" / CROPGRIDS_FILENAME
    need_dl = True
    if raw_zip.exists():
        got = md5_file(raw_zip)
        if got == CROPGRIDS_MD5:
            print(f"[prepare] Verified cached {raw_zip.name} (MD5={got})", flush=True)
            need_dl = False
        else:
            raw_zip.unlink()

    if need_dl:
        part = raw_zip.with_suffix(".zip.part")
        print(f"[prepare] Downloading CROPGRIDSv1.08 ({CROPGRIDS_URL}) ...", flush=True)
        with requests.get(CROPGRIDS_URL, stream=True, timeout=(20, 300), headers={"User-Agent": "USDA-ARS-Research/2.0"}) as r:
            r.raise_for_status()
            with part.open("wb") as fout:
                for chunk in r.iter_content(chunk_size=4 << 20):
                    if chunk:
                        fout.write(chunk)
        got = md5_file(part)
        if got != CROPGRIDS_MD5:
            raise RuntimeError(f"CROPGRIDS MD5 mismatch: got {got}, expected {CROPGRIDS_MD5}")
        part.replace(raw_zip)

    lat_1deg = np.arange(-89.5, 90.0, 1.0, dtype=np.float64)
    lon_1deg = np.arange(-179.5, 180.0, 1.0, dtype=np.float64)
    crop_arrays = {}
    matched_files = {}
    tmp_nc_dir = root / "runtime" / "tmp" / f"cropgrids_nc_{os.getpid()}"
    tmp_nc_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(raw_zip, "r") as zf:
            nc_names = [n for n in zf.namelist() if n.lower().endswith(".nc") and not n.startswith("__MACOSX")]
            for crop_key, aliases in CROPGRIDS_TARGETS.items():
                hit = None
                for alias in aliases:
                    for nm in nc_names:
                        stem = Path(nm).stem.lower()
                        if stem.endswith("_" + alias) or stem == alias:
                            hit = nm
                            break
                    if hit:
                        break
                if hit is None:
                    raise RuntimeError(f"Could not find NetCDF for crop '{crop_key}'")
                matched_files[crop_key] = hit
                extracted = Path(zf.extract(hit, path=tmp_nc_dir))
                with netCDF4.Dataset(str(extracted), "r") as ds:
                    vnames = list(ds.variables.keys())
                    lat_v = next(v for v in vnames if v.lower() in ("lat", "latitude", "y"))
                    lon_v = next(v for v in vnames if v.lower() in ("lon", "longitude", "x"))
                    area_v = next(
                        (v for v in vnames if "harv" in v.lower()),
                        next((v for v in vnames if "crop" in v.lower() or "area" in v.lower()), None),
                    )
                    lats = np.asarray(ds.variables[lat_v][:], dtype=np.float64)
                    lons = np.asarray(ds.variables[lon_v][:], dtype=np.float64)
                    raw = np.ma.filled(ds.variables[area_v][:], np.nan).astype(np.float64)
                    if raw.ndim == 3:
                        raw = raw[0]
                    raw = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
                    if raw.shape == (len(lons), len(lats)):
                        raw = raw.T
                    if lats[0] > lats[-1]:
                        lats = lats[::-1]
                        raw = raw[::-1, :]
                    if np.nanmax(lons) > 180.5:
                        lons = ((lons + 180.0) % 360.0) - 180.0
                        order = np.argsort(lons)
                        lons = lons[order]
                        raw = raw[:, order]
                    lat_idx = np.clip(np.floor(lats + 90.0).astype(np.int32), 0, 179)
                    lon_idx = np.clip(np.floor(lons + 180.0).astype(np.int32), 0, 359)
                    row_sum = np.zeros((180, len(lons)), dtype=np.float64)
                    np.add.at(row_sum, lat_idx, raw)
                    grid_1deg = np.zeros((180, 360), dtype=np.float64)
                    np.add.at(grid_1deg.T, lon_idx, row_sum.T)
                    crop_arrays[crop_key] = grid_1deg.astype(np.float32)
                    print(f"  [cropgrids] {crop_key:10s} <- {Path(hit).name:28s} | {grid_1deg.sum()/1e6:7.2f} Mha", flush=True)
                extracted.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_nc_dir, ignore_errors=True)

    total_10crops = sum(crop_arrays.values()).astype(np.float32)
    save_npz_atomic(
        crop_npz,
        lat_1deg=lat_1deg.astype(np.float32),
        lon_1deg=lon_1deg.astype(np.float32),
        total_10crops_ha=total_10crops,
        **{f"ha_{k}": v for k, v in crop_arrays.items()},
    )
    save_cache_metadata(
        crop_meta, crop_npz, fingerprint,
        {
            "source": "CROPGRIDS v1.08 (Tang et al., 2024, Scientific Data, DOI: 10.6084/m9.figshare.22491997.v9)",
            "notes": "coffee = Arabica + Robusta combined (CROPS_matching_v17.xlsx Disaggregated!E46); canola = rapeseed.",
            "raw_zip": CROPGRIDS_FILENAME,
            "raw_zip_md5": CROPGRIDS_MD5,
            "matched_nc_files": matched_files,
            "total_mha_by_crop": {k: round(float(v.sum() / 1e6), 3) for k, v in crop_arrays.items()},
            "active_1deg_cells_gt_100ha": int((total_10crops > 100.0).sum()),
        },
    )
    return crop_npz, crop_meta


def _build_ggcmi_monthly_weights(root: Path, run_dir: Path, crop_npz_path: Path) -> tuple[Path, Path]:
    """Legacy monthly-fraction sensitivity; not exact growing-season response integration."""
    import netCDF4
    import numpy as np
    import requests

    out_npz = root / "data" / "processed" / "ggcmi_1deg_monthly_weights_v201.npz"
    out_meta = root / "data" / "processed" / "ggcmi_1deg_monthly_weights_v201.json"
    fingerprint = cache_fingerprint("ggcmi_monthly_sensitivity", (crop_npz_path, run_dir / "inputs" / "ggcmi_manifest.json"))
    if cache_is_valid(out_npz, out_meta, fingerprint):
        print(f"[prepare] Reusing cached GGCMI monthly weights: {out_npz}", flush=True)
        return out_npz, out_meta

    gg_manifest = json.loads((run_dir / "inputs" / "ggcmi_manifest.json").read_text(encoding="utf-8"))
    raw_dir = root / "data" / "raw" / "ggcmi_phase3"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "USDA-ARS-Research/2.0"})

    # Download & MD5-verify all 20 .nc4 files (~1.5 MB total)
    local_nc = {}
    for code, info in gg_manifest.items():
        fp = raw_dir / info["filename"]
        if fp.exists() and md5_file(fp) == info["md5"]:
            local_nc[code] = fp
            continue
        r = sess.get(info["url"], timeout=60)
        r.raise_for_status()
        tmp = fp.with_suffix(".nc4.part")
        tmp.write_bytes(r.content)
        got = md5_file(tmp)
        if got != info["md5"]:
            raise RuntimeError(f"GGCMI MD5 mismatch for {code}: got {got}, expected {info['md5']}")
        tmp.replace(fp)
        local_nc[code] = fp
    print(f"[prepare] Verified {len(local_nc)}/20 GGCMI Phase 3 .nc4 files", flush=True)

    crop_data = dict(np.load(crop_npz_path, allow_pickle=False))
    lat_1deg = crop_data["lat_1deg"].astype(np.float64)
    lon_1deg = crop_data["lon_1deg"].astype(np.float64)

    def read_ggcmi_doy_mask_0p5(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (lat_05, lon_05, valid_05 (H,W), active_doy_05 (H,W,365) bool)."""
        with netCDF4.Dataset(str(nc_path), "r") as ds:
            lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            p_arr = np.ma.filled(ds.variables["planting_day"][:], np.nan).astype(np.float64)
            m_arr = np.ma.filled(ds.variables["maturity_day"][:], np.nan).astype(np.float64)
            if p_arr.ndim == 3:
                p_arr, m_arr = p_arr[0], m_arr[0]
            if lats[0] > lats[-1]:
                lats = lats[::-1]
                p_arr = p_arr[::-1, :]
                m_arr = m_arr[::-1, :]
            if np.nanmax(lons) > 180.5:
                lons = ((lons + 180.0) % 360.0) - 180.0
                ord_x = np.argsort(lons)
                lons = lons[ord_x]
                p_arr = p_arr[:, ord_x]
                m_arr = m_arr[:, ord_x]
        valid = np.isfinite(p_arr) & np.isfinite(m_arr) & (p_arr >= 1.0) & (p_arr <= 366.0) & (m_arr >= 1.0) & (m_arr <= 366.0)
        p_int = np.where(valid, np.clip(np.round(p_arr), 1, 365).astype(np.int16), 0)
        m_int = np.where(valid, np.clip(np.round(m_arr), 1, 365).astype(np.int16), 0)
        doys = np.arange(1, 366, dtype=np.int16)[None, None, :]  # (1,1,365)
        nowrap = (p_int <= m_int) & valid
        wrap = (p_int > m_int) & valid
        act_doy = (nowrap[:, :, None] & (doys >= p_int[:, :, None]) & (doys <= m_int[:, :, None])) | (
            wrap[:, :, None] & ((doys >= p_int[:, :, None]) | (doys <= m_int[:, :, None]))
        )
        return lats, lons, valid, act_doy

    # Precompute spherical coordinates of 1-deg grid for nearest-valid fallback (< 2.5 deg)
    lat_rad_1d = np.radians(lat_1deg)[:, None]
    lon_rad_1d = np.radians(lon_1deg)[None, :]
    xyz_1deg = np.stack([
        np.cos(lat_rad_1d) * np.cos(lon_rad_1d),
        np.cos(lat_rad_1d) * np.sin(lon_rad_1d),
        np.broadcast_to(np.sin(lat_rad_1d), (180, 360)),
    ], axis=-1)  # (180, 360, 3)

    save_dict = {"lat_1deg": lat_1deg.astype(np.float32), "lon_1deg": lon_1deg.astype(np.float32)}
    coverage_report = {}

    for group_key, codes in GGCMI_CROP_GROUPS.items():
        union_doy = None
        union_valid = None
        lats05 = lons05 = None
        for code in codes:
            la, lo, val, ad = read_ggcmi_doy_mask_0p5(local_nc[code])
            if union_doy is None:
                lats05, lons05 = la, lo
                union_doy = ad.copy()
                union_valid = val.copy()
            else:
                union_doy |= ad
                union_valid |= val

        # Convert 0.5-deg active DOY union into 12 calendar-month active fractions (12, H05, W05)
        m_frac_05 = np.zeros((12, len(lats05), len(lons05)), dtype=np.float32)
        for mi, (d0, d1) in enumerate(MONTH_DOY_BOUNDS):
            m_frac_05[mi] = union_doy[:, :, d0 - 1 : d1].mean(axis=2, dtype=np.float32)

        # Aggregate 0.5-deg valid sub-cells onto 1.0-deg (180, 360)
        r_idx = np.clip(np.floor(lats05 + 90.0).astype(np.int32), 0, 179)
        c_idx = np.clip(np.floor(lons05 + 180.0).astype(np.int32), 0, 359)
        # Fast vectorized bin average over valid sub-cells
        cnt_1d = np.zeros((180, 360), dtype=np.float64)
        for i05 in range(len(lats05)):
            np.add.at(cnt_1d[r_idx[i05]], c_idx, union_valid[i05].astype(np.float64))
        w_1deg = np.zeros((12, 180, 360), dtype=np.float32)
        for mi in range(12):
            num = np.zeros((180, 360), dtype=np.float64)
            layer = np.where(union_valid, m_frac_05[mi], 0.0)
            for i05 in range(len(lats05)):
                np.add.at(num[r_idx[i05]], c_idx, layer[i05])
            with np.errstate(divide="ignore", invalid="ignore"):
                w_1deg[mi] = np.where(cnt_1d > 0, num / cnt_1d, np.nan).astype(np.float32)

        direct_valid = cnt_1d > 0
        # For cells with harvested area > 10 ha in the parent crop but missing GGCMI, snap within 2.5 deg (chord dist <= 2*sin(1.25 deg))
        parent_crop = group_key.split("_")[0]
        ha_map = crop_data[f"ha_{parent_crop}"]
        need_cells = (ha_map > 10.0) & (~direct_valid)
        max_chord = 2.0 * np.sin(np.radians(2.5) / 2.0)

        snapped_mask = np.zeros((180, 360), dtype=bool)
        fallback_annual_mask = np.zeros((180, 360), dtype=bool)
        if np.any(need_cells) and np.any(direct_valid):
            vr, vc = np.where(direct_valid)
            v_xyz = xyz_1deg[vr, vc]  # (Nv, 3)
            nr, nc = np.where(need_cells)
            for r0, c0 in zip(nr, nc):
                d2 = np.sum((v_xyz - xyz_1deg[r0, c0]) ** 2, axis=1)
                j = int(np.argmin(d2))
                if np.sqrt(d2[j]) <= max_chord:
                    w_1deg[:, r0, c0] = w_1deg[:, vr[j], vc[j]]
                    snapped_mask[r0, c0] = True
                else:
                    w_1deg[:, r0, c0] = 1.0
                    fallback_annual_mask[r0, c0] = True
        # Fill remaining non-cropped cells with 1.0 only if never used; keep explicit direct_valid mask!
        w_1deg = np.where(np.isfinite(w_1deg), w_1deg, 1.0).astype(np.float32)

        tot_ha = float(ha_map[ha_map > 10.0].sum())
        dir_pct = 100.0 * float(ha_map[(ha_map > 10.0) & direct_valid].sum()) / max(tot_ha, 1.0)
        snap_pct = 100.0 * float(ha_map[snapped_mask].sum()) / max(tot_ha, 1.0)
        ann_pct = 100.0 * float(ha_map[fallback_annual_mask].sum()) / max(tot_ha, 1.0)
        mean_active_mo = float(np.sum(w_1deg.sum(axis=0)[ha_map > 10.0] * ha_map[ha_map > 10.0]) / max(tot_ha, 1.0))

        save_dict[f"w_{group_key}"] = w_1deg
        save_dict[f"direct_{group_key}"] = direct_valid
        coverage_report[group_key] = {
            "ggcmi_codes": list(codes),
            "direct_ggcmi_area_pct": round(dir_pct, 2),
            "nearest_2p5deg_fallback_area_pct": round(snap_pct, 2),
            "annual_fallback_area_pct": round(ann_pct, 2),
            "area_weighted_mean_active_months": round(mean_active_mo, 2),
        }
        print(f"  [ggcmi] {group_key:13s} | direct={dir_pct:6.2f}% snap={snap_pct:5.2f}% ann_fb={ann_pct:4.2f}% | active_mo={mean_active_mo:.2f}", flush=True)

    # Perennials (coffee, cacao): 12 months = 1.0 (explicitly labeled perennial)
    for pc in PERENNIAL_CROPS:
        save_dict[f"w_{pc}"] = np.ones((12, 180, 360), dtype=np.float32)
        save_dict[f"direct_{pc}"] = np.ones((180, 360), dtype=bool)
        coverage_report[pc] = {"is_perennial": True, "area_weighted_mean_active_months": 12.0}

    save_npz_atomic(out_npz, **save_dict)
    save_cache_metadata(
        out_meta, out_npz, fingerprint,
        {
            "source": "GGCMI Phase 3 Crop Calendar v1.01 (Jägermeyr et al., 2021, Zenodo DOI: 10.5281/zenodo.5062513)",
            "aggregation": "0.5-deg planting_day..maturity_day (with year wrapping) -> day-level union across systems/seasons -> 12 calendar-month active fractions -> 1.0-deg mean over valid sub-cells.",
            "use": "Legacy monthly-weighting sensitivity only; multiplying whole-month response means is not exact growing-season integration.",
            "interpretation": "Union-calendar envelope; availability includes extrapolated calendars and does not identify actual season-specific cultivated area.",
            "sub_calendar_note": "Calendar availability includes source extrapolation; parent-crop area is not winter/spring wheat or rice-season acreage. These are alternative-calendar diagnostics.",
            "coverage_by_crop": coverage_report,
        },
    )
    return out_npz, out_meta


def daily_calendar_mask(planting, maturity):
    """Inclusive static 365-day calendar; missing dates remain invalid, including oceans."""
    import numpy as np
    p, m = np.asarray(planting, dtype=float), np.asarray(maturity, dtype=float)
    valid = np.isfinite(p) & np.isfinite(m) & (p >= 1) & (p <= 366) & (m >= 1) & (m <= 366)
    p = np.where(valid, np.clip(np.rint(p), 1, 365), 0).astype(np.int16)
    m = np.where(valid, np.clip(np.rint(m), 1, 365), 0).astype(np.int16)
    doy = np.arange(1, 366, dtype=np.int16)
    active = valid[:, None] & np.where((p <= m)[:, None],
        (doy >= p[:, None]) & (doy <= m[:, None]),
        (doy >= p[:, None]) | (doy <= m[:, None]))
    return active, valid


def aggregate_daily_subcells(active, valid, cell_index, n_cells: int):
    """Mean over available subcell calendars, retaining NaN for absent calendars."""
    import numpy as np
    count = np.bincount(cell_index, weights=valid.astype(float), minlength=n_cells)
    summed = np.zeros((n_cells, 365), dtype=np.float32)
    np.add.at(summed, cell_index, active.astype(np.float32))
    result = np.full_like(summed, np.nan)
    np.divide(summed, count[:, None], out=result, where=count[:, None] > 0)
    return result.T.astype(np.float16)


def _build_ggcmi_daily_calendars(root: Path, run_dir: Path, crop_npz_path: Path) -> tuple[Path, Path]:
    """Retain separate static calendar alternatives and explicitly named union envelopes."""
    import netCDF4
    import numpy as np
    import requests

    out_npz = root / "data" / "processed" / "ggcmi_1deg_daily_calendars_v201.npz"
    out_meta = out_npz.with_suffix(".json")
    manifest_path = run_dir / "inputs" / "ggcmi_manifest.json"
    fingerprint = cache_fingerprint("ggcmi_daily_calendars", (crop_npz_path, manifest_path))
    if cache_is_valid(out_npz, out_meta, fingerprint):
        return out_npz, out_meta
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    crop = dict(np.load(crop_npz_path, allow_pickle=False))
    act_r, act_c = np.where(crop["total_10crops_ha"] > 100.0)
    n_cells = len(act_r)
    flat_to_cell = np.full(180 * 360, -1, dtype=np.int32)
    flat_to_cell[act_r * 360 + act_c] = np.arange(n_cells)
    arrays = {"act_r": act_r.astype(np.int16), "act_c": act_c.astype(np.int16)}
    specs, coverage = [], {}
    raw_dir = root / "data" / "raw" / "ggcmi_phase3"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def read_selected(code):
        info = manifest[code]
        path = raw_dir / info["filename"]
        if not path.exists() or md5_file(path) != info["md5"]:
            response = requests.get(info["url"], timeout=60)
            response.raise_for_status()
            tmp = path.with_suffix(".nc4.part")
            tmp.write_bytes(response.content)
            if md5_file(tmp) != info["md5"]:
                raise RuntimeError(f"GGCMI MD5 mismatch for {code}")
            tmp.replace(path)
        with netCDF4.Dataset(str(path)) as ds:
            lat = np.asarray(ds["lat"][:], dtype=float)
            lon = ((np.asarray(ds["lon"][:], dtype=float) + 180) % 360) - 180
            p = np.ma.filled(ds["planting_day"][:].astype(float), np.nan).squeeze()
            m = np.ma.filled(ds["maturity_day"][:].astype(float), np.nan).squeeze()
        if p.shape != (len(lat), len(lon)) or m.shape != p.shape:
            raise RuntimeError(f"Unexpected GGCMI dimensions: {code} {p.shape}")
        rr = np.clip(np.floor(lat + 90).astype(int), 0, 179)
        cc = np.clip(np.floor(lon + 180).astype(int), 0, 359)
        mapping = flat_to_cell[(rr[:, None] * 360 + cc[None, :]).ravel()]
        selected = np.flatnonzero(mapping >= 0)
        active, valid = daily_calendar_mask(p.ravel()[selected], m.ravel()[selected])
        return active, valid, mapping[selected], lat, lon

    def record(name, crop_key, kind, codes, weight_key, weights):
        arrays[weight_key] = weights
        specs.append({"name": name, "crop": crop_key, "kind": kind,
                      "calendar_codes": list(codes), "weight_key": weight_key})
        hectares = crop[f"ha_{crop_key}"][act_r, act_c].astype(float)
        cropped = hectares > 10.0
        available = np.any(np.isfinite(weights) & (weights > 0), axis=0)
        denominator = float(hectares[cropped].sum())
        coverage[name] = {
            "available_cropland_cells": int(np.count_nonzero(cropped & available)),
            "missing_calendar_cropland_cells": int(np.count_nonzero(cropped & ~available)),
            "parent_crop_harvested_ha": denominator,
            "calendar_available_parent_crop_ha": float(hectares[cropped & available].sum()),
            "calendar_available_parent_crop_pct": (100.0 * float(hectares[cropped & available].sum()) / denominator) if denominator else None,
        }

    for crop_key in CROPGRIDS_TARGETS:
        if crop_key in PERENNIAL_CROPS:
            record(f"{crop_key}_annual", crop_key, "perennial_annual", (),
                   f"w_{crop_key}_annual", np.ones((365, n_cells), dtype=np.float16))
            continue
        codes = GGCMI_CROP_GROUPS[crop_key]
        union_active = union_valid = mapping_ref = lat_ref = lon_ref = None
        for code in codes:
            active, valid, mapping, lat, lon = read_selected(code)
            if mapping_ref is None:
                mapping_ref, lat_ref, lon_ref = mapping, lat, lon
                union_active, union_valid = active.copy(), valid.copy()
            else:
                if not (np.array_equal(mapping, mapping_ref) and np.array_equal(lat, lat_ref) and np.array_equal(lon, lon_ref)):
                    raise RuntimeError(f"GGCMI coordinate mismatch in {crop_key}: {code}")
                union_active |= active
                union_valid |= valid
            weights = aggregate_daily_subcells(active, valid, mapping, n_cells)
            record(f"{crop_key}_{code}", crop_key, "calendar_alternative", (code,), f"w_{code}", weights)
        union_weights = aggregate_daily_subcells(union_active, union_valid, mapping_ref, n_cells)
        record(f"{crop_key}_union", crop_key, "calendar_envelope", codes, f"w_{crop_key}_union", union_weights)
    save_npz_atomic(out_npz, **arrays)
    save_cache_metadata(out_meta, out_npz, fingerprint, {
        "source": "GGCMI Phase 3 v1.01, DOI:10.5281/zenodo.5062513",
        "scenario_specs": specs, "coverage_by_scenario": coverage,
        "calendar_axis": "365-day no-leap day of year, planting and maturity endpoints included; source day366 clipped to365",
        "native_calendar_translation": "canonical_365_within_month_fractional_overlap",
        "aggregation": "Equal mean of available 0.5-degree subcell calendars in each active 1-degree crop cell. Missing calendar cells remain NaN; no annual fallback.",
        "interpretation": "Static gap-filled and extrapolated calendar alternatives. Union scenarios are calendar envelopes, not actual season-area mixtures. Parent-crop harvested area is not season-specific acreage.",
        "n_active_cells": n_cells, "n_scenarios": len(specs),
    })
    return out_npz, out_meta


def era5_complete_day_indices(time_values, year_start: int, year_end: int, slots_per_day: int = 4):
    """Select complete UTC days (4 slots = 00/06/12/18 UTC, or 24 slots = 00..23 UTC);
    reject duplicate or malformed full days."""
    import numpy as np
    if slots_per_day not in (4, 24):
        raise ValueError(f"Unsupported ERA5 slots_per_day={slots_per_day}; expected 4 or 24")
    values = np.asarray(time_values, dtype="datetime64[ns]")
    if values.ndim != 1 or np.any(np.isnat(values)):
        raise ValueError("ERA5 time coordinate must be one-dimensional and contain no NaT")
    start, stop = np.datetime64(f"{year_start}-01-01"), np.datetime64(f"{year_end + 1}-01-01")
    indices = np.flatnonzero((values >= start) & (values < stop))
    indices = indices[np.argsort(values[indices], kind="stable")]
    selected = values[indices]
    if len(np.unique(selected)) != len(selected):
        raise ValueError("ERA5 time coordinate contains duplicate timestamps")
    dates = selected.astype("datetime64[D]")
    unique_dates, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    if np.any(counts > slots_per_day):
        raise ValueError(f"ERA5 date contains more than {slots_per_day} samples")
    complete = indices[counts[inverse] == slots_per_day]
    if len(complete):
        times_d = values[complete].reshape(-1, slots_per_day)
        offsets = (times_d - times_d[:, :1].astype("datetime64[D]")).astype("timedelta64[ns]").astype(np.int64)
        step_hr = 24 // slots_per_day
        expected = np.arange(0, 24, step_hr, dtype=np.int64) * 3_600_000_000_000
        bad = np.flatnonzero(np.any(offsets != expected, axis=1))
        if len(bad):
            day = str(times_d[bad[0], 0].astype("datetime64[D]"))
            raise ValueError(f"ERA5 malformed complete day {day}: require exact unique {slots_per_day}-slot UTC grid")
    expected_days = int((stop - start).astype("timedelta64[D]").astype(int))
    diagnostics = {
        "slots_per_day": int(slots_per_day),
        "expected_days": expected_days, "complete_days": len(complete) // slots_per_day,
        "incomplete_present_days": int(np.count_nonzero(counts < slots_per_day)),
        "missing_dates": expected_days - len(unique_dates),
        "dropped_total_days": expected_days - len(complete) // slots_per_day,
    }
    return complete, diagnostics


def gregorian_expected_month_days(year_start: int, year_end: int):
    import calendar
    import numpy as np
    return np.array([sum(calendar.monthrange(year, month)[1]
                         for year in range(year_start, year_end + 1))
                     for month in range(1, 13)], dtype=np.int64)


def covered_monthly_climatology(sums, counts, expected_days, minimum_fraction: float = 0.90):
    """Reject poorly sampled climatological months without changing raw valid-day counts."""
    import numpy as np
    sums, counts = np.asarray(sums, dtype=float), np.asarray(counts)
    expected = np.asarray(expected_days, dtype=float).reshape((12,) + (1,) * (counts.ndim - 1))
    coverage = counts / expected
    eligible = (counts > 0) & (coverage >= minimum_fraction)
    means = np.full_like(sums, np.nan)
    np.divide(sums, counts, out=means, where=eligible)
    return means.astype(np.float32), coverage.astype(np.float32), eligible


def _build_era5_benchmark(root: Path, run_dir: Path, crop_npz_path: Path) -> tuple[Path, Path]:
    """Stream WeatherBench2 ARCO-ERA5 1-hourly (1985-2014, 240x121, free anonymous GCS) to build:
    1. 12-month ERA5 2m-temperature climatology computed strictly from 2m_temperature ONLY
       (decoupled from dewpoint/RH so humidity outages can never kill _bc temperature bias correction!).
    2. Global ERA5 historical diurnal hygro-thermal covariance benchmarks at BOTH 6-hourly
       (00/06/12/18 UTC) AND 3-hourly (00/03/.../21 UTC) AND 24-hourly (00..23 UTC) sampling.
    3. Global 1985-2014 24-pt (1h) vs 8-pt (3h, phases 0/1/2h) vs 4-pt (6h) temporal sampling
       convergence audit across all 9,287 cropland cells x 51 pathogens!
    """
    import gc
    import gcsfs
    import numpy as np
    import pandas as pd
    import xarray as xr

    out_npz = root / "data" / "processed" / "era5_1deg_1985_2014_benchmark_v202.npz"
    out_meta = root / "data" / "processed" / "era5_1deg_1985_2014_benchmark_v202.json"
    fingerprint = cache_fingerprint("era5_benchmark_1h_v202", (crop_npz_path, run_dir / "inputs" / "curated_51_pathogens_v2.csv"), {"store": ERA5_WB2_ZARR, "period": [1985, 2014], "slots_per_day": 24})
    if cache_is_valid(out_npz, out_meta, fingerprint):
        print(f"[prepare] Reusing cached ERA5 1h 1985-2014 benchmark: {out_npz}", flush=True)
        return out_npz, out_meta

    t0 = time.time()
    crop_npz = dict(np.load(crop_npz_path, allow_pickle=False))
    sp_df = pd.read_csv(run_dir / "inputs" / "curated_51_pathogens_v2.csv")
    lat_1d = crop_npz["lat_1deg"].astype(np.float64)
    lon_1d = crop_npz["lon_1deg"].astype(np.float64)
    act_r, act_c = np.where(crop_npz["total_10crops_ha"] > 100.0)
    c_lat = lat_1d[act_r]
    c_lon = lon_1d[act_c]

    # Build exact 0.01 C Beta TPC LUT (float32)
    i_lo, i_hi = -6000, 6500
    temps_g = np.arange(i_lo, i_hi + 1, dtype=np.float64)[:, None] / 100.0
    t_min = sp_df["t_min"].to_numpy(dtype=np.float64)[None, :]
    t_opt = sp_df["t_opt"].to_numpy(dtype=np.float64)[None, :]
    t_max = sp_df["t_max"].to_numpy(dtype=np.float64)[None, :]
    b = (t_opt - t_min) / (t_max - t_opt)
    inside = (temps_g > t_min) & (temps_g < t_max)
    u = np.where(inside, temps_g - t_min, 1.0)
    v = np.where(inside, t_max - temps_g, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lut = np.clip(np.where(inside, np.exp(np.log(v / (t_max - t_opt)) + b * np.log(u / (t_opt - t_min))), 0.0), 0.0, 1.0).astype(np.float32)
    n_grid, n_s = lut.shape

    gcs = gcsfs.GCSFileSystem(token="anon")
    ds = xr.open_zarr(gcs.get_mapper(ERA5_WB2_ZARR), consolidated=True)
    e_lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    e_lon = np.asarray(ds["longitude"].values, dtype=np.float64) % 360.0
    lsm = np.asarray(ds["land_sea_mask"].transpose("latitude", "longitude").values, dtype=np.float64)

    # Map every active 1-deg cropland cell to nearest ERA5 LAND cell (lsm >= 0.5) via spherical chord distance
    land_r, land_c = np.where(lsm >= 0.5)
    lr_rad = np.radians(e_lat[land_r])
    lc_rad = np.radians(e_lon[land_c])
    land_xyz = np.column_stack([np.cos(lr_rad) * np.cos(lc_rad), np.cos(lr_rad) * np.sin(lc_rad), np.sin(lr_rad)])

    cr_rad = np.radians(c_lat)
    cc_rad = np.radians(c_lon % 360.0)
    crop_xyz = np.column_stack([np.cos(cr_rad) * np.cos(cc_rad), np.cos(cr_rad) * np.sin(cc_rad), np.sin(cr_rad)])

    nearest_land_idx = np.empty(len(act_r), dtype=np.int32)
    for i0 in range(0, len(act_r), 512):
        i1 = min(i0 + 512, len(act_r))
        dots = crop_xyz[i0:i1] @ land_xyz.T
        nearest_land_idx[i0:i1] = np.argmax(dots, axis=1)

    crop_e_ilat = land_r[nearest_land_idx]
    crop_e_ilon = land_c[nearest_land_idx]
    uniq_pairs, crop_to_uniq = np.unique(np.column_stack([crop_e_ilat, crop_e_ilon]), axis=0, return_inverse=True)
    u_ilat, u_ilon = uniq_pairs[:, 0], uniq_pairs[:, 1]
    n_u = len(u_ilat)
    print(f"[prepare] ERA5 1h (240x121): {len(act_r)} cropland cells -> {n_u} unique ERA5 land cells (lsm>=0.5)", flush=True)

    times = pd.to_datetime(ds["time"].values)
    mos = times.month.to_numpy()
    slot_diagnostics = {}

    # DECOUPLED counts: T-only climatology vs joint T+Td humidity/hygro!
    t_mon_sum = np.zeros((12, n_u), dtype=np.float64)
    t_mon_cnt = np.zeros((12, n_u), dtype=np.int64)
    rh_mon_sum = np.zeros((12, n_u), dtype=np.float64)
    rh_mon_cnt = np.zeros((12, n_u), dtype=np.int64)

    # Pure thermal sampling convergence keys (evaluated on fin_t_day!)
    therm_keys = ("therm_24hr", "therm_8hr_p0", "therm_8hr_p1", "therm_8hr_p2", "therm_6hr")
    therm_sum = {k: np.zeros((n_u, n_s), dtype=np.float64) for k in therm_keys}
    therm_cnt = np.zeros(n_u, dtype=np.int64)

    # Hygro-thermal covariance keys at 6h (legacy/GCM-6h matched), 3h (GCM-3h matched), and 24h (1h truth)!
    hyg6_keys = ("coupled_85", "decoupled_85", "daily_naive_85", "coupled_ramp", "decoupled_ramp", "daily_naive_ramp")
    hyg3_keys = ("3hr_coupled_85", "3hr_decoupled_85", "3hr_daily_naive_85", "3hr_coupled_ramp", "3hr_decoupled_ramp", "3hr_daily_naive_ramp")
    hyg24_keys = ("24hr_coupled_85", "24hr_decoupled_85", "24hr_coupled_ramp", "24hr_decoupled_ramp")
    hyg_all_keys = hyg6_keys + hyg3_keys + hyg24_keys
    hyg_ann_sum = {k: np.zeros((n_u, n_s), dtype=np.float64) for k in hyg_all_keys}
    hyg_mon_sum = {k: np.zeros((12, n_u, n_s), dtype=np.float64) for k in ("coupled_85", "decoupled_85", "coupled_ramp", "decoupled_ramp")}
    hyg_cnt = np.zeros((12, n_u), dtype=np.int32)

    da_t = ds["2m_temperature"].transpose("time", "latitude", "longitude")
    da_td = ds["2m_dewpoint_temperature"].transpose("time", "latitude", "longitude")
    s6 = np.array([0, 6, 12, 18], dtype=np.int32)
    s8 = np.array([0, 3, 6, 9, 12, 15, 18, 21], dtype=np.int32)

    def _read_gcs_retry(da_x, sel_idx, label):
        sel_arg = slice(int(sel_idx[0]), int(sel_idx[-1]) + 1) if (len(sel_idx) > 1 and np.all(np.diff(sel_idx) == 1)) else sel_idx
        last_exc = None
        for att in range(4):
            try:
                full = da_x.isel(time=sel_arg).values
                sub = full[:, u_ilat, u_ilon].astype(np.float32)
                del full
                return sub
            except Exception as exc:
                last_exc = exc
                ws = 5 * (2 ** att)
                print(f"  [WARN] ERA5 GCS retry {att+1}/4 for {label} ({exc}); sleeping {ws}s", flush=True)
                time.sleep(ws)
        raise RuntimeError(f"ERA5 GCS read failed for {label}: {last_exc}") from last_exc

    # Stream 1 year at a time (chunks=[48,240,121] -> ~1.3 GB compressed/yr, peak RAM < 3 GB)
    for yr in range(1985, 2015):
        idx, slot_diag = era5_complete_day_indices(times.values, yr, yr, slots_per_day=24)
        slot_diagnostics[str(yr)] = slot_diag
        n_d = len(idx) // 24
        if n_d == 0:
            continue

        t_blk = _read_gcs_retry(da_t, idx, f"era5_1h_t_{yr}") - np.float32(273.15)
        td_blk = _read_gcs_retry(da_td, idx, f"era5_1h_td_{yr}") - np.float32(273.15)

        fin_ttd = np.isfinite(t_blk) & np.isfinite(td_blk)
        t_s = np.where(fin_ttd, t_blk, 0.0)
        td_s = np.where(fin_ttd, td_blk, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            rh_raw = np.clip(
                100.0 * np.exp((17.625 * td_s) / np.maximum(td_s + 243.04, 1.0) - (17.625 * t_s) / np.maximum(t_s + 243.04, 1.0)),
                0.0, 100.0
            )
        rh_blk = np.where(fin_ttd, rh_raw, np.nan).astype(np.float32)
        del td_blk, fin_ttd, t_s, td_s, rh_raw

        t24 = t_blk.reshape(n_d, 24, n_u)
        rh24 = rh_blk.reshape(n_d, 24, n_u)
        day_mos = mos[idx[::24]] - 1  # 0..11

        # DECOUPLED validity masks: T-only climatology vs joint T+RH!
        fin_t_day = np.all(np.isfinite(t24), axis=1)                       # (n_d, n_u)
        fin_tq_day = fin_t_day & np.all(np.isfinite(rh24), axis=1)         # (n_d, n_u)
        t_dmean_24 = np.where(fin_t_day, np.where(fin_t_day[:, None, :], t24, 0.0).mean(axis=1), np.nan).astype(np.float32)
        rh_dmean_24 = np.where(fin_tq_day, np.where(fin_tq_day[:, None, :], rh24, 0.0).mean(axis=1), np.nan).astype(np.float32)
        t_dmean_6 = np.where(fin_tq_day, np.where(fin_tq_day[:, None, :], t24[:, s6, :], 0.0).mean(axis=1), np.nan).astype(np.float32)
        rh_dmean_6 = np.where(fin_tq_day, np.where(fin_tq_day[:, None, :], rh24[:, s6, :], 0.0).mean(axis=1), np.nan).astype(np.float32)
        t_dmean_3 = np.where(fin_tq_day, np.where(fin_tq_day[:, None, :], t24[:, s8, :], 0.0).mean(axis=1), np.nan).astype(np.float32)
        rh_dmean_3 = np.where(fin_tq_day, np.where(fin_tq_day[:, None, :], rh24[:, s8, :], 0.0).mean(axis=1), np.nan).astype(np.float32)

        w85_24 = np.where(np.isfinite(rh24), (rh24 >= 85.0).astype(np.float32), 0.0)
        wr_24 = np.where(np.isfinite(rh24), np.clip((rh24 - 75.0) / 20.0, 0.0, 1.0).astype(np.float32), 0.0)
        w85_bar_24, wr_bar_24 = w85_24.mean(axis=1), wr_24.mean(axis=1)
        w85_bar_6, wr_bar_6 = w85_24[:, s6, :].mean(axis=1), wr_24[:, s6, :].mean(axis=1)
        w85_bar_3, wr_bar_3 = w85_24[:, s8, :].mean(axis=1), wr_24[:, s8, :].mean(axis=1)
        w85_nai_6 = np.where(fin_tq_day, (rh_dmean_6 >= 85.0).astype(np.float32), 0.0)
        wr_nai_6 = np.where(fin_tq_day, np.clip((rh_dmean_6 - 75.0) / 20.0, 0.0, 1.0).astype(np.float32), 0.0)
        w85_nai_3 = np.where(fin_tq_day, (rh_dmean_3 >= 85.0).astype(np.float32), 0.0)
        wr_nai_3 = np.where(fin_tq_day, np.clip((rh_dmean_3 - 75.0) / 20.0, 0.0, 1.0).astype(np.float32), 0.0)

        therm_cnt += fin_t_day.sum(axis=0, dtype=np.int64)
        for mi in range(12):
            dm = np.where(day_mos == mi)[0]
            if len(dm) == 0:
                continue
            vt = fin_t_day[dm]
            vtq = fin_tq_day[dm]
            t_mon_sum[mi] += np.where(vt, t_dmean_24[dm], 0.0).sum(axis=0, dtype=np.float64)
            t_mon_cnt[mi] += vt.sum(axis=0, dtype=np.int64)
            rh_mon_sum[mi] += np.where(vtq, rh_dmean_24[dm], 0.0).sum(axis=0, dtype=np.float64)
            rh_mon_cnt[mi] += vtq.sum(axis=0, dtype=np.int64)
            hyg_cnt[mi] += vtq.sum(axis=0, dtype=np.int32)

            for c0 in range(0, n_u, 128):
                c1 = min(c0 + 128, n_u)
                vt_f = vt[:, c0:c1].astype(np.float32)[:, :, None]
                vtq_f = vtq[:, c0:c1].astype(np.float32)[:, :, None]
                sub_t = t24[dm, :, c0:c1]

                sh = (len(dm), c1 - c0, n_s)
                r24_acc = np.zeros(sh, dtype=np.float32)
                r8_p0 = np.zeros(sh, dtype=np.float32)
                r8_p1 = np.zeros(sh, dtype=np.float32)
                r8_p2 = np.zeros(sh, dtype=np.float32)
                r6_acc = np.zeros(sh, dtype=np.float32)

                c85_24 = np.zeros(sh, dtype=np.float32)
                cr_24 = np.zeros(sh, dtype=np.float32)
                c85_3 = np.zeros(sh, dtype=np.float32)
                cr_3 = np.zeros(sh, dtype=np.float32)
                c85_6 = np.zeros(sh, dtype=np.float32)
                cr_6 = np.zeros(sh, dtype=np.float32)

                for h in range(24):
                    th = sub_t[:, h, :]
                    idx_h = np.clip(np.round(np.where(vt[:, c0:c1], th, 0.0) * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
                    rh_t = lut[idx_h] * vt_f
                    r24_acc += rh_t
                    mod3 = h % 3
                    if mod3 == 0:
                        r8_p0 += rh_t
                    elif mod3 == 1:
                        r8_p1 += rh_t
                    else:
                        r8_p2 += rh_t
                    if h % 6 == 0:
                        r6_acc += rh_t

                    rh_q = rh_t * vtq_f
                    w85_h = w85_24[dm, h, c0:c1, None]
                    wr_h = wr_24[dm, h, c0:c1, None]
                    c85_24 += rh_q * w85_h
                    cr_24 += rh_q * wr_h
                    if mod3 == 0:
                        c85_3 += rh_q * w85_h
                        cr_3 += rh_q * wr_h
                    if h % 6 == 0:
                        c85_6 += rh_q * w85_h
                        cr_6 += rh_q * wr_h

                # Pure thermal sampling convergence (24h vs 8h phases 0/1/2 vs 6h)
                therm_sum["therm_24hr"][c0:c1] += (r24_acc * np.float32(1.0 / 24.0)).sum(axis=0, dtype=np.float64)
                therm_sum["therm_8hr_p0"][c0:c1] += (r8_p0 * np.float32(0.125)).sum(axis=0, dtype=np.float64)
                therm_sum["therm_8hr_p1"][c0:c1] += (r8_p1 * np.float32(0.125)).sum(axis=0, dtype=np.float64)
                therm_sum["therm_8hr_p2"][c0:c1] += (r8_p2 * np.float32(0.125)).sum(axis=0, dtype=np.float64)
                therm_sum["therm_6hr"][c0:c1] += (r6_acc * np.float32(0.25)).sum(axis=0, dtype=np.float64)

                # Hygro-thermal: 6h (matched to GCM 6hr), 3h (matched to GCM 3hr), and 24h (hourly truth)
                er6_q = (r6_acc * np.float32(0.25)) * vtq_f
                er3_q = (r8_p0 * np.float32(0.125)) * vtq_f
                er24_q = (r24_acc * np.float32(1.0 / 24.0)) * vtq_f

                s_c85_6 = (c85_6 * np.float32(0.25)).sum(axis=0, dtype=np.float64)
                s_cr_6 = (cr_6 * np.float32(0.25)).sum(axis=0, dtype=np.float64)
                s_d85_6 = (er6_q * w85_bar_6[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)
                s_dr_6 = (er6_q * wr_bar_6[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)

                hyg_ann_sum["coupled_85"][c0:c1] += s_c85_6
                hyg_ann_sum["coupled_ramp"][c0:c1] += s_cr_6
                hyg_ann_sum["decoupled_85"][c0:c1] += s_d85_6
                hyg_ann_sum["decoupled_ramp"][c0:c1] += s_dr_6
                hyg_mon_sum["coupled_85"][mi, c0:c1] += s_c85_6
                hyg_mon_sum["coupled_ramp"][mi, c0:c1] += s_cr_6
                hyg_mon_sum["decoupled_85"][mi, c0:c1] += s_d85_6
                hyg_mon_sum["decoupled_ramp"][mi, c0:c1] += s_dr_6

                hyg_ann_sum["3hr_coupled_85"][c0:c1] += (c85_3 * np.float32(0.125)).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["3hr_coupled_ramp"][c0:c1] += (cr_3 * np.float32(0.125)).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["3hr_decoupled_85"][c0:c1] += (er3_q * w85_bar_3[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["3hr_decoupled_ramp"][c0:c1] += (er3_q * wr_bar_3[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)

                hyg_ann_sum["24hr_coupled_85"][c0:c1] += (c85_24 * np.float32(1.0 / 24.0)).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["24hr_coupled_ramp"][c0:c1] += (cr_24 * np.float32(1.0 / 24.0)).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["24hr_decoupled_85"][c0:c1] += (er24_q * w85_bar_24[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["24hr_decoupled_ramp"][c0:c1] += (er24_q * wr_bar_24[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)

                # Daily-naive (6h & 3h)
                idx_d6 = np.clip(np.round(np.where(vtq[:, c0:c1], t_dmean_6[dm, c0:c1], 0.0) * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
                r_d6 = lut[idx_d6] * vtq_f
                hyg_ann_sum["daily_naive_85"][c0:c1] += (r_d6 * w85_nai_6[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["daily_naive_ramp"][c0:c1] += (r_d6 * wr_nai_6[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)

                idx_d3 = np.clip(np.round(np.where(vtq[:, c0:c1], t_dmean_3[dm, c0:c1], 0.0) * 100.0).astype(np.int32) - i_lo, 0, n_grid - 1)
                r_d3 = lut[idx_d3] * vtq_f
                hyg_ann_sum["3hr_daily_naive_85"][c0:c1] += (r_d3 * w85_nai_3[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)
                hyg_ann_sum["3hr_daily_naive_ramp"][c0:c1] += (r_d3 * wr_nai_3[dm, c0:c1, None]).sum(axis=0, dtype=np.float64)

        del t_blk, rh_blk, t24, rh24, w85_24, wr_24
        gc.collect()
        if yr in (1985, 1990, 1995, 2000, 2005, 2010, 2014):
            print(f"  [era5 1h] Finished {yr} ({time.time() - t0:.1f}s) | complete_days={slot_diag['complete_days']}", flush=True)

    ds.close()

    with np.errstate(divide="ignore", invalid="ignore"):
        monthly_expected = gregorian_expected_month_days(1985, 2014)
        t_clim, monthly_t_coverage, t_elig = covered_monthly_climatology(t_mon_sum, t_mon_cnt, monthly_expected)
        rh_clim, monthly_rh_coverage, rh_elig = covered_monthly_climatology(rh_mon_sum, rh_mon_cnt, monthly_expected)

        # HARD FAIL-FAST GUARD: refuse to save empty/broken ERA5 climatology or humidity!
        n_t_elig_all12 = int(np.all(t_elig, axis=0).sum())
        n_rh_elig_all12 = int(np.all(rh_elig, axis=0).sum())
        if n_t_elig_all12 < int(0.90 * n_u) or n_rh_elig_all12 < int(0.90 * n_u):
            raise RuntimeError(
                f"ERA5 1h benchmark coverage guard FAILED: T eligible all-12mo={n_t_elig_all12}/{n_u}, "
                f"RH eligible all-12mo={n_rh_elig_all12}/{n_u}, min_t_days_mon={int(t_mon_cnt.min())}, "
                f"min_hyg_days_mon={int(hyg_cnt.min())}"
            )

        annual_hyg_count = hyg_cnt.sum(axis=0, dtype=np.int64)
        expected_days = (datetime.date(2015, 1, 1) - datetime.date(1985, 1, 1)).days
        save_dict = {
            "act_r": act_r.astype(np.int16),
            "act_c": act_c.astype(np.int16),
            "era5_clim_t_mon": t_clim[:, crop_to_uniq],
            "era5_clim_rh_mon": rh_clim[:, crop_to_uniq],
            "era5_valid_days_t_mon": t_mon_cnt[:, crop_to_uniq].astype(np.int32),
            "era5_valid_days_mon": hyg_cnt[:, crop_to_uniq],
            "era5_expected_days_mon": monthly_expected,
            "era5_climatology_coverage_mon": monthly_t_coverage[:, crop_to_uniq],
            "era5_climatology_eligible_mon": t_elig[:, crop_to_uniq],
            "era5_rh_climatology_eligible_mon": rh_elig[:, crop_to_uniq],
            "era5_annual_valid_days_t": therm_cnt[crop_to_uniq],
            "era5_annual_valid_days": annual_hyg_count[crop_to_uniq],
            "era5_annual_expected_days": np.asarray(expected_days, dtype=np.int64),
        }
        for k in therm_keys:
            ann_t = np.full((n_u, n_s), np.nan, dtype=np.float64)
            np.divide(therm_sum[k], therm_cnt[:, None], out=ann_t, where=therm_cnt[:, None] > 0)
            save_dict[f"era5_ann_{k}"] = ann_t[crop_to_uniq].astype(np.float32)
        for k in hyg_all_keys:
            ann_k = np.full((n_u, n_s), np.nan, dtype=np.float64)
            np.divide(hyg_ann_sum[k], annual_hyg_count[:, None], out=ann_k, where=annual_hyg_count[:, None] > 0)
            save_dict[f"era5_ann_{k}"] = ann_k[crop_to_uniq].astype(np.float32)
        for k in hyg_mon_sum:
            mean_k = np.where(hyg_cnt[:, :, None] > 0, hyg_mon_sum[k] / hyg_cnt[:, :, None], np.nan).astype(np.float32)
            save_dict[f"era5_{k}"] = mean_k[:, crop_to_uniq, :]

    save_npz_atomic(out_npz, **save_dict)
    save_cache_metadata(
        out_meta, out_npz, fingerprint,
        {
            "source": f"WeatherBench2 ARCO-ERA5 1h 240x121 (gs://{ERA5_WB2_ZARR})",
            "period": "1985-2014",
            "native_resolution": "1.5 degree, 1-hourly (24 steps/day), conservatively regridded; nearest land-cell mapped to 1-degree crop cells",
            "temperature_climatology_decoupled": True,
            "annual_support": "2m_temperature climatology & pure thermal 24h/8h/6h sampling use all complete 24-slot UTC days with finite T; RH/hygro benchmarks (6h, 3h, 24h) use complete 24-slot UTC days with finite T and Td.",
            "annual_expected_days": expected_days,
            "utc_slot_diagnostics": slot_diagnostics,
            "monthly_climatology_minimum_coverage": 0.90,
            "monthly_expected_days": monthly_expected.tolist(),
            "t_climatology_eligible_all12_unique_cells": n_t_elig_all12,
            "rh_climatology_eligible_all12_unique_cells": n_rh_elig_all12,
            "monthly_t_climatology_ineligible_unique_cells": np.count_nonzero(~t_elig, axis=1).tolist(),
            "monthly_rh_climatology_ineligible_unique_cells": np.count_nonzero(~rh_elig, axis=1).tolist(),
            "n_1deg_cropland_cells": int(len(act_r)),
            "n_unique_era5_land_cells": int(n_u),
            "min_valid_t_days_per_month": int(t_mon_cnt.min()),
            "min_valid_days_per_month": int(hyg_cnt.min()),
            "elapsed_seconds": round(time.time() - t0, 1),
        },
    )
    print(f"[prepare] Built ERA5 1h benchmark -> {out_npz.name} ({out_npz.stat().st_size/(1<<20):.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return out_npz, out_meta


def cmd_prepare(args) -> None:
    import fcntl
    root = Path(args.project_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    tools_path = root / "runtime" / "tools_code2.json"
    tools = json.loads(tools_path.read_text(encoding="utf-8"))
    save_json(run_dir / "runtime_tools.json", tools)

    save_json(run_dir / "prepare_status.json", {"status": "RUNNING", "started_utc": now_utc()})
    snapshot_dir = run_dir / "prepared_data"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    with (root / "runtime" / "prepare_code2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        crop_npz, crop_meta = _build_cropgrids(root)
        ggcmi_npz, ggcmi_meta = _build_ggcmi_monthly_weights(root, run_dir, crop_npz)
        daily_npz, daily_meta = _build_ggcmi_daily_calendars(root, run_dir, crop_npz)
        era5_npz, era5_meta = _build_era5_benchmark(root, run_dir, crop_npz)
        paths = [crop_npz, crop_meta, ggcmi_npz, ggcmi_meta, daily_npz, daily_meta, era5_npz, era5_meta]
        snapshots = []
        for source in paths:
            target = snapshot_dir / source.name
            tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
            shutil.copy2(source, tmp)
            tmp.replace(target)
            snapshots.append(target)
        crop_npz, crop_meta, ggcmi_npz, ggcmi_meta, daily_npz, daily_meta, era5_npz, era5_meta = snapshots
        fcntl.flock(lock, fcntl.LOCK_UN)

    ready = {
        "status": "READY",
        "finished_utc": now_utc(),
        "tools_json": str(run_dir / "runtime_tools.json"),
        "cropgrids_npz": str(crop_npz),
        "cropgrids_meta": str(crop_meta),
        "ggcmi_npz": str(ggcmi_npz),
        "ggcmi_meta": str(ggcmi_meta),
        "ggcmi_daily_npz": str(daily_npz),
        "ggcmi_daily_meta": str(daily_meta),
        "era5_npz": str(era5_npz),
        "era5_meta": str(era5_meta),
        "prepared_sha256": {p.name: sha256_file(p) for p in snapshots},
    }
    save_json(run_dir / "prepare_status.json", ready)
    print("PREPARE_STATUS=READY", flush=True)


def cmd_mark_failure(args) -> None:
    run_dir = Path(args.run_dir).resolve()
    rec = {"status": "FAILED", "phase": args.phase, "detail": args.detail, "time_utc": now_utc()}
    if args.phase == "gcm" and args.task_index is not None:
        p = run_dir / "gcm_outputs" / f"task_{int(args.task_index):02d}_status.json"
        if p.exists():
            try:
                rec["previous_status"] = json.loads(p.read_text(encoding="utf-8")).get("status")
            except (OSError, ValueError):
                pass
        save_json(p, rec)
    elif args.phase == "analyze":
        save_json(run_dir / "analysis" / "analyze_status.json", rec)
    else:
        save_json(run_dir / f"{args.phase}_status.json", rec)


def cmd_collect(args) -> None:
    root = Path(args.project_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    pkg_dir = Path(meta["package_dir"])
    run_id = meta["run_id"]
    out_zip = root / "exports" / f"DIURNAL_JENSEN_CODE2_CERES_REVIEW_{run_id}.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    prep = json.loads((run_dir / "prepare_status.json").read_text(encoding="utf-8")) if (run_dir / "prepare_status.json").exists() else {"status": "MISSING"}
    an_st = json.loads((run_dir / "analysis" / "analyze_status.json").read_text(encoding="utf-8")) if (run_dir / "analysis" / "analyze_status.json").exists() else {"status": "MISSING"}
    gcm_statuses = []
    for i in range(meta["n_gcms"]):
        sp = run_dir / "gcm_outputs" / f"task_{i:02d}_status.json"
        gcm_statuses.append(json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"task_index": i, "status": "MISSING"})

    for i, status in enumerate(gcm_statuses):
        if status.get("status") == "DONE" and not (run_dir / "gcm_outputs" / f"task_{i:02d}_global_1deg_12mo.npz").is_file():
            status["status"] = "MISSING_OUTPUT"
    n_done = sum(1 for s in gcm_statuses if s.get("status") == "DONE")
    overall = "COMPLETE" if (prep.get("status") == "READY" and an_st.get("status") == "DONE"
                               and n_done == meta["n_gcms"] and n_done > 0) else "PARTIAL"
    summary = {
        "overall_status": overall,
        "collected_utc": now_utc(),
        "run_id": run_id,
        "package_version": PACKAGE_VERSION,
        "prepare_status": prep,
        "gcms_done": f"{n_done}/{meta['n_gcms']}",
        "gcm_statuses": gcm_statuses,
        "analyze_status": an_st,
    }
    save_json(run_dir / "collect_summary.json", summary)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(run_dir)
            # Exclude large per-GCM 12-month NPZs from review ZIP (keep compact ensemble analysis + maps)
            if rel.parts[0] == "gcm_outputs" and p.suffix == ".npz":
                continue
            if rel.parts[0] == "prepared_data" and p.suffix == ".npz":
                continue
            zf.write(p, arcname=str(rel).replace("\\", "/"))
        # Include provenance JSONs AND exact frozen source code so review ZIP is 100% self-auditable!
        provenance_extras = [run_dir / "runtime_tools.json"]
        for meta_k in ("cropgrids_meta", "ggcmi_meta", "ggcmi_daily_meta", "era5_meta"):
            if prep.get(meta_k):
                provenance_extras.append(Path(prep[meta_k]))
        for extra in provenance_extras:
            if extra.exists():
                zf.write(extra, arcname="provenance/" + extra.name)
        for src_f in ("code2_control.py", "gcm_worker.py", "analyze_global.py", "calendar_utils.py", "setup_tools.sh", "JOB_CODE2.sh", "CHANGELOG_v2.0.2.md"):
            sf = pkg_dir / src_f
            if sf.exists():
                zf.write(sf, arcname="provenance/code/" + src_f)

    zip_sha = sha256_file(out_zip)
    save_json(run_dir / "collect_manifest.json", {"overall_status": overall, "upload_zip": str(out_zip), "bytes": out_zip.stat().st_size, "sha256": zip_sha})
    print(f"COLLECT_STATUS={overall}")
    print(f"GCMS_DONE={n_done}/{meta['n_gcms']}")
    print(f"UPLOAD_THIS_ZIP={out_zip}")
    print(f"UPLOAD_ZIP_MB={out_zip.stat().st_size / (1<<20):.2f}")
    print(f"UPLOAD_ZIP_SHA256={zip_sha}")


def cmd_status(args) -> None:
    root = Path(args.project_root).resolve()
    latest = root / "latest_code2_run.json"
    if not latest.exists():
        print("NO_RUNS_FOUND")
        return
    meta = json.loads(latest.read_text(encoding="utf-8"))
    run_dir = Path(meta["run_dir"])
    print(f"RUN_ID={meta['run_id']}")
    print(f"RUN_DIR={run_dir}")
    job_ids = ",".join(meta["jobs"].values())
    sq = subprocess.run(["squeue", "-j", job_ids, "-o", "%.12i %.12j %.10T %.10M %.20R"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if sq.stdout.strip():
        print("\n--- Active Slurm Queue ---")
        print(sq.stdout.strip())
    sa = subprocess.run(["sacct", "-j", job_ids, "--format=JobID%18,JobName%14,State%12,ExitCode,Elapsed,MaxRSS"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if sa.stdout.strip():
        print("\n--- Slurm Accounting ---")
        print("\n".join(sa.stdout.strip().splitlines()[:40]))
    cm = run_dir / "collect_manifest.json"
    if cm.exists():
        c = json.loads(cm.read_text(encoding="utf-8"))
        print(f"\nOVERALL_STATUS={c['overall_status']}")
        print(f"UPLOAD_THIS_ZIP={c['upload_zip']} ({c['bytes']/(1<<20):.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--project-root", required=True)
    p_sub.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT", "YOUR_SLURM_ACCOUNT"))
    p_sub.add_argument("--partition", default="ceres")
    p_sub.add_argument("--max-concurrent", type=int, default=4)
    p_sub.add_argument("--max-gcms", type=int, default=None)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--project-root", required=True)
    p_prep.add_argument("--run-dir", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--project-root", required=True)
    p_col.add_argument("--run-dir", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--project-root", required=True)

    p_mf = sub.add_parser("mark-failure")
    p_mf.add_argument("--project-root", required=True)
    p_mf.add_argument("--run-dir", required=True)
    p_mf.add_argument("--phase", required=True)
    p_mf.add_argument("--task-index", type=int, default=None)
    p_mf.add_argument("--detail", required=True)

    args = ap.parse_args()
    {"submit": cmd_submit, "prepare": cmd_prepare, "collect": cmd_collect, "status": cmd_status, "mark-failure": cmd_mark_failure}[args.cmd](args)


if __name__ == "__main__":
    main()
