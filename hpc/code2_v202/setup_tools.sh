#!/usr/bin/env bash
# CODE2 v2.0.2. Creates/reuses an isolated project-private Python 3.11 runtime inside
# <project_root>/runtime/envs/dj_code2_* using SHA-256-verified micromamba 2.3.2.
# Includes s3fs (AWS CMIP6) + gcsfs (WeatherBench2 ARCO-ERA5) + pandas 2.x + xarray 2025.3 + zarr v2.
# Never modifies shared environments.
set -Eeuo pipefail

if [[ $# -ne 1 || "$1" != /* || ! -d "$1" ]]; then
    echo 'Usage: bash setup_tools.sh ABSOLUTE_EXISTING_PROJECT_ROOT' >&2
    exit 2
fi
project_root=$(cd -- "$1" && pwd -P)
runtime_root="$project_root/runtime"
mkdir -p "$runtime_root" "$runtime_root/tmp" "$runtime_root/cache" "$runtime_root/envs"

for cmd in flock timeout curl sha256sum readlink; do
    command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR=Missing utility: $cmd" >&2; exit 2; }
done

exec 9>"$runtime_root/setup_code2.lock"
flock -w 600 9 || { echo 'ERROR=Another setup holds setup_code2.lock' >&2; exit 2; }

status_path="$runtime_root/setup_code2_status.json"
setup_log="$runtime_root/setup_code2.log"
exec > >(tee -a "$setup_log") 2>&1

runtime_python=''
tools_ready=0
finish_setup() {
    local code=$?
    if [[ "$tools_ready" -ne 1 ]]; then
        printf '{"status":"FAILED","exit_code":%s,"detail":"See runtime/setup_code2.log"}\n' "$code" >"$status_path.tmp.$$"
        mv -f -- "$status_path.tmp.$$" "$status_path"
    fi
    return "$code"
}
trap finish_setup EXIT

printf '{"status":"RUNNING"}\n' >"$status_path.tmp.$$"
mv -f -- "$status_path.tmp.$$" "$status_path"
echo "TOOLS_SETUP_CODE2_STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

probe_python_stack() {
    local candidate=$1
    [[ -x "$candidate" ]] || return 1
    timeout 180 "$candidate" -c '
import sys, numpy, scipy, pandas, xarray, zarr, fsspec, s3fs, gcsfs, cftime, netCDF4, openpyxl, requests
from packaging.version import Version
assert sys.version_info >= (3, 10)
assert int(pandas.__version__.split(".")[0]) == 2, f"Need pandas 2.x for xarray 2025.3, got {pandas.__version__}"
assert Version("2025.3") <= Version(xarray.__version__) < Version("2025.4"), f"Need xarray 2025.3.x, got {xarray.__version__}"
assert int(zarr.__version__.split(".")[0]) == 2, f"Need zarr v2 for CMIP6/ERA5 consolidated zarr, got {zarr.__version__}"
coder = xarray.coders.CFDatetimeCoder(use_cftime=True)
sample = xarray.Variable(("time",), [0, 1], attrs={"units": "days since 2000-01-01", "calendar": "noleap"})
decoded = coder.decode(sample).values
assert decoded[0].year == 2000 and decoded[1].day == 2 and decoded[0].calendar == "noleap", "CFDatetimeCoder API probe failed"
print(f"{sys.version.split()[0]}|pd={pandas.__version__}|xr={xarray.__version__}|zarr={zarr.__version__}|s3fs={s3fs.__version__}|gcsfs={gcsfs.__version__}")
'
}

runtime_source=''
active_prefix=''
explicit_spec=''
bootstrap_url='https://github.com/mamba-org/micromamba-releases/releases/download/2.3.2-0/micromamba-linux-64'
bootstrap_sha256='ffc3cb8d52d4d6b354bdbb979c407719c485392b74e462cbd50811aa88e58f85'
stack_info=''

if [[ -f "$runtime_root/active_prefix_code2.txt" ]]; then
    IFS= read -r prev_prefix <"$runtime_root/active_prefix_code2.txt" || true
    if [[ "$prev_prefix" == "$runtime_root"/envs/dj_code2_* && -d "$prev_prefix" ]]; then
        if stack_info=$(probe_python_stack "$prev_prefix/bin/python"); then
            runtime_python=$(readlink -f -- "$prev_prefix/bin/python")
            runtime_source='existing_project_private_environment'
            active_prefix=$prev_prefix
            [[ ! -f "$prev_prefix/explicit-spec.txt" ]] || explicit_spec="$prev_prefix/explicit-spec.txt"
        fi
    fi
fi

if [[ -z "$runtime_source" ]]; then
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'ERROR=Linux x86_64 required' >&2; exit 2; }
    bootstrap_dir="$runtime_root/micromamba-2.3.2-0"
    mkdir -p "$bootstrap_dir"
    manager="$bootstrap_dir/micromamba"
    if [[ -f "$manager" ]]; then
        got=$(sha256sum "$manager"); got=${got%% *}
        [[ "$got" == "$bootstrap_sha256" ]] || { echo 'ERROR=micromamba checksum mismatch' >&2; exit 2; }
    else
        curl --fail --location --silent --show-error --connect-timeout 20 --max-time 180 \
            --retry 3 --retry-delay 3 --output "$manager.part.$$" "$bootstrap_url"
        got=$(sha256sum "$manager.part.$$"); got=${got%% *}
        [[ "$got" == "$bootstrap_sha256" ]] || { echo 'ERROR=downloaded micromamba checksum mismatch' >&2; exit 2; }
        chmod 700 "$manager.part.$$"
        mv -- "$manager.part.$$" "$manager"
    fi
    export MAMBA_ROOT_PREFIX="$runtime_root/mamba-root"
    export CONDA_PKGS_DIRS="$runtime_root/cache/pkgs"
    export TMPDIR="$runtime_root/tmp"
    mkdir -p "$MAMBA_ROOT_PREFIX" "$CONDA_PKGS_DIRS" "$TMPDIR"
    active_prefix="$runtime_root/envs/dj_code2_$(date -u +%Y%m%dT%H:%M:%SZ | tr -d ':')_$$"
    echo "CREATING_PRIVATE_RUNTIME=$active_prefix"
    timeout --signal=TERM --kill-after=30 1800 "$manager" create --no-rc --yes \
        --prefix "$active_prefix" --override-channels --strict-channel-priority \
        --channel https://conda.anaconda.org/conda-forge --lock-timeout 120 \
        'python=3.11' 'numpy>=1.26,<2.2' 'scipy>=1.11' 'pandas>=2.1,<3' \
        'xarray>=2025.3,<2025.4' 'zarr>=2.16,<3' 'numcodecs<0.14' 'fsspec' 's3fs' 'gcsfs' 'aiohttp' \
        'requests' 'cftime' 'netcdf4' 'openpyxl'
    stack_info=$(probe_python_stack "$active_prefix/bin/python") || { echo 'ERROR=Private env validation failed' >&2; exit 2; }
    runtime_python=$(readlink -f -- "$active_prefix/bin/python")
    explicit_spec="$active_prefix/explicit-spec.txt"
    "$manager" list --no-rc --prefix "$active_prefix" --explicit >"$explicit_spec"
    printf '%s\n' "$active_prefix" >"$runtime_root/active_prefix_code2.txt.tmp.$$"
    mv -f -- "$runtime_root/active_prefix_code2.txt.tmp.$$" "$runtime_root/active_prefix_code2.txt"
    runtime_source='new_project_private_environment'
fi

# Metadata plus one scalar data read per source; each read touches its storage
# chunk. Skip chunks above 256 MiB uncompressed and record that limitation.
# This bounded probe is not a throughput or full-dataset validation.
timeout --signal=TERM --kill-after=10 300 "$runtime_python" - "$runtime_root" "$runtime_source" "$active_prefix" "$explicit_spec" \
    "$runtime_python" "$stack_info" "$bootstrap_url" "$bootstrap_sha256" <<'PY'
import datetime, json, math, os, pathlib, sys
import gcsfs, s3fs, xarray as xr
import numpy as np

root, source, prefix, spec, py, stack_info, b_url, b_sha = sys.argv[1:]
root = pathlib.Path(root)

def probe_scalar(var):
    chunks = var.encoding.get("chunks")
    if chunks is None:
        return {"status": "SKIPPED_UNKNOWN_CHUNK_SIZE"}
    chunk_bytes = math.prod(int(n) for n in chunks) * np.dtype(var.dtype).itemsize
    if chunk_bytes > 256 * 1024 * 1024:
        return {"status": "SKIPPED_CHUNK_LIMIT", "uncompressed_chunk_bytes": chunk_bytes}
    # chunks=None in open_zarr avoids aggregation of unrelated storage chunks.
    point = var.isel({dim: (var.sizes[dim] // 2 if dim in ("lat", "latitude") else 0) for dim in var.dims})
    value = float(np.asarray(point.values).item())
    assert math.isfinite(value), f"Non-finite scalar smoke value for {var.name}"
    return {"status": "PASS", "value": value, "uncompressed_chunk_bytes": chunk_bytes}

# 1. AWS S3 CMIP6 smoke test
s3 = s3fs.S3FileSystem(anon=True)
cmip_store = "cmip6-pds/CMIP6/CMIP/CNRM-CERFACS/CNRM-CM6-1/historical/r1i1p1f2/3hr/tas/gr/v20180917"
ds1 = xr.open_zarr(s3.get_mapper(cmip_store), consolidated=True, chunks=None, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
assert "tas" in ds1 and len(ds1.lat) > 50 and len(ds1.lon) > 50, "CMIP6 S3 smoke test failed"
cmip_shape = [int(x) for x in ds1["tas"].shape]
cmip_data_probe = probe_scalar(ds1["tas"])
ds1.close()

# 2. GCS WeatherBench2 ARCO-ERA5 1h smoke test (verifies BOTH 2m_temperature AND 2m_dewpoint_temperature finite >= 99% across 1985-2014!)
import pandas as pd
gcs = gcsfs.GCSFileSystem(token="anon")
era5_store = "weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"
ds2 = xr.open_zarr(gcs.get_mapper(era5_store), consolidated=True, chunks=None)
assert "2m_temperature" in ds2 and "2m_dewpoint_temperature" in ds2 and "land_sea_mask" in ds2, "ARCO-ERA5 GCS smoke test failed"
era5_shape = [int(x) for x in ds2["2m_temperature"].shape]
era5_data_probe = probe_scalar(ds2["2m_temperature"])
era5_td_data_probe = probe_scalar(ds2["2m_dewpoint_temperature"])
t_idx = pd.to_datetime(ds2["time"].values)
era5_t_td_finite_probe = []
for y in (1985, 1995, 2005, 2014):
    for h in (0, 6, 12, 18):
        hits = np.where((t_idx.year == y) & (t_idx.month == 7) & (t_idx.day == 1) & (t_idx.hour == h))[0]
        assert len(hits) == 1, f"Expected exact 1 ERA5 timestamp for {y}-07-01 {h:02d}Z, got {len(hits)}"
        ii = int(hits[0])
        a_t = ds2["2m_temperature"].isel(time=ii).values
        a_td = ds2["2m_dewpoint_temperature"].isel(time=ii).values
        t_frac = float(np.isfinite(a_t).mean())
        td_frac = float(np.isfinite(a_td).mean())
        era5_t_td_finite_probe.append({"year": y, "month": 7, "day": 1, "utc_hour": h, "t_finite_frac": round(t_frac, 6), "td_finite_frac": round(td_frac, 6)})
        assert t_frac >= 0.99, f"ERA5 2m_temperature finite frac too low at {y}-07-01 {h:02d}Z: {t_frac}"
        assert td_frac >= 0.99, f"ERA5 2m_dewpoint_temperature finite frac too low at {y}-07-01 {h:02d}Z: {td_frac}"
ds2.close()

now = datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest = {
    "schema_version": 2,
    "package_version": "2.0.2",
    "status": "READY",
    "created_utc": now,
    "python": py,
    "stack_info": stack_info,
    "source": source,
    "private_prefix": prefix or None,
    "explicit_spec_file": spec or None,
    "bootstrap_url": b_url,
    "bootstrap_sha256": b_sha,
    "cmip6_s3_smoke_test": "PASS",
    "cmip6_smoke_shape": cmip_shape,
    "cmip6_scalar_data_probe": cmip_data_probe,
    "era5_gcs_smoke_test": "PASS",
    "era5_store": "gs://" + era5_store,
    "era5_smoke_shape": era5_shape,
    "era5_scalar_data_probe": era5_data_probe,
    "era5_td_scalar_data_probe": era5_td_data_probe,
    "era5_t_td_finite_probe": era5_t_td_finite_probe,
    "smoke_test_scope": "Metadata, scalar probe, plus 16 historical (1985/1995/2005/2014 x 00/06/12/18Z) full-grid finite-fraction checks on both 2m_temperature and 2m_dewpoint_temperature (>=0.99 required)",
    "shared_environment_modified": False,
}
for name, obj in [("tools_code2.json", manifest), ("setup_code2_status.json", {"status": "READY", "completed_utc": now, "exit_code": 0, "source": source})]:
    tmp = root / f"{name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / name)
PY

tools_ready=1
echo "TOOLS_MANIFEST=$runtime_root/tools_code2.json"
echo "STACK_INFO=$stack_info"
