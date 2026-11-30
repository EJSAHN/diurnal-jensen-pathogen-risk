"""Find nearest NOAA GHCNh hourly stations to our 12 held-out agroclimatic clusters
and probe 2019-2023 PSV availability & columns (temperature, dew_point_temperature, relative_humidity)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()
import pandas as pd
import requests

HEADERS = {"User-Agent": "USDA-ARS-Research/1.0 (mailto:ezekiel.ahn@usda.gov)"}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def parse_station_list(path: Path) -> pd.DataFrame:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if len(ln) < 40:
            continue
        sid = ln[0:11].strip()
        try:
            lat = float(ln[12:20].strip())
            lon = float(ln[21:30].strip())
            elev = float(ln[31:37].strip())
        except ValueError:
            continue
        name = ln[41:71].strip()
        rows.append({"station_id": sid, "lat": lat, "lon": lon, "elev_m": elev, "name": name})
    return pd.DataFrame(rows)


def main():
    st = parse_station_list(PROJECT_ROOT / "scratch" / "ghcnh_station_list.txt")
    sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    held = sites[sites["split"] == "held_out"].copy()

    # For each of the 12 held-out clusters, find candidate stations within 150 km of any of its 3 sites
    # and probe HTTP 200 + size for 2022 & 2023 PSV files
    chosen = []
    for cl_id, g in held.groupby("cluster_id", sort=True):
        cands = []
        for _, srow in g.iterrows():
            # fast bounding box prefilter (+/- 2 deg)
            sub = st[(st["lat"].sub(srow["req_lat"]).abs() < 2.0) & (st["lon"].sub(srow["req_lon"]).abs() < 2.5)].copy()
            for _, r in sub.iterrows():
                d = haversine_km(srow["req_lat"], srow["req_lon"], r["lat"], r["lon"])
                if d <= 150.0:
                    cands.append((d, r["station_id"], r["name"], r["lat"], r["lon"], r["elev_m"], srow["site_id"]))
        cands.sort(key=lambda x: x[0])
        seen = set()
        picked = None
        for d, sid, nm, slat, slon, selev, ref_site in cands:
            if sid in seen:
                continue
            seen.add(sid)
            if len(seen) > 12:
                break
            url23 = f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2023/psv/GHCNh_{sid}_2023.psv"
            url19 = f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2019/psv/GHCNh_{sid}_2019.psv"
            try:
                r23 = requests.head(url23, headers=HEADERS, timeout=8)
                if r23.status_code == 200 and int(r23.headers.get("content-length", 0)) > 1_500_000:
                    r19 = requests.head(url19, headers=HEADERS, timeout=8)
                    if r19.status_code == 200 and int(r19.headers.get("content-length", 0)) > 1_500_000:
                        picked = {
                            "cluster_id": cl_id, "ref_site_id": ref_site, "station_id": sid, "station_name": nm,
                            "station_lat": slat, "station_lon": slon, "station_elev_m": selev, "dist_km": round(d, 1),
                            "bytes_2023": int(r23.headers.get("content-length", 0)),
                            "bytes_2019": int(r19.headers.get("content-length", 0)),
                        }
                        break
            except Exception:
                continue
        print(f"{cl_id:32s} -> {picked}", flush=True)
        if picked:
            chosen.append(picked)

    out_p = PROJECT_ROOT / "scratch" / "ghcnh_matched_stations.json"
    out_p.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nMatched {len(chosen)}/12 clusters to rich 2019-2023 NOAA GHCNh stations!", flush=True)


if __name__ == "__main__":
    main()
