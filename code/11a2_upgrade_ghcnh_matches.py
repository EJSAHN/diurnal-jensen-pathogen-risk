"""Find full 24-hour ASOS/METAR NOAA GHCNh stations (within 250 km) for the 5 clusters
whose nearest 150 km station had sparse synoptic-only reporting (H01, H03, H04, H06, H11)."""
from __future__ import annotations

import io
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
MISSING = {"H01_CoteDIvoire_Cacao", "H03_Andes_Highland_Potato", "H04_Colombia_Andes_Coffee",
           "H06_US_Plains_SorghumWheat", "H11_SEAsia_Lowland_Rice"}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    return 2 * r * math.asin(math.sqrt(min(1.0, math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)))


def parse_station_list(path: Path) -> pd.DataFrame:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if len(ln) < 40:
            continue
        try:
            rows.append({"station_id": ln[0:11].strip(), "lat": float(ln[12:20]), "lon": float(ln[21:30]),
                         "elev_m": float(ln[31:37]), "name": ln[41:71].strip()})
        except ValueError:
            continue
    return pd.DataFrame(rows)


def main():
    st = parse_station_list(PROJECT_ROOT / "scratch" / "ghcnh_station_list.txt")
    sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "site_catalog_48.csv")
    held = sites[sites["cluster_id"].isin(MISSING)].copy()
    matched_path = PROJECT_ROOT / "scratch" / "ghcnh_matched_stations.json"
    existing = json.loads(matched_path.read_text(encoding="utf-8"))
    by_cl = {r["cluster_id"]: r for r in existing}

    for cl_id in sorted(MISSING):
        g = held[held["cluster_id"] == cl_id]
        cands = []
        for _, srow in g.iterrows():
            sub = st[(st["lat"].sub(srow["req_lat"]).abs() < 3.0) & (st["lon"].sub(srow["req_lon"]).abs() < 3.0)]
            for _, r in sub.iterrows():
                # Skip US COOP (USC) which only have daily/precip, prefer USW / airport ICAO stations
                if r["station_id"].startswith("USC"):
                    continue
                d = haversine_km(srow["req_lat"], srow["req_lon"], r["lat"], r["lon"])
                if d <= 280.0:
                    cands.append((d, r["station_id"], r["name"], r["lat"], r["lon"], r["elev_m"], srow["site_id"]))
        cands.sort(key=lambda x: x[0])
        seen = set()
        found = None
        for d, sid, nm, slat, slon, selev, ref_site in cands:
            if sid in seen:
                continue
            seen.add(sid)
            if len(seen) > 15:
                break
            url23 = f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2023/psv/GHCNh_{sid}_2023.psv"
            try:
                rh = requests.head(url23, headers=HEADERS, timeout=6)
                if rh.status_code != 200 or int(rh.headers.get("content-length", 0)) < 3_500_000:
                    continue
                # Quick 2023 completeness verify
                rg = requests.get(url23, headers=HEADERS, timeout=20)
                first_nl = rg.text.find("\n")
                cols = rg.text[:first_nl].strip().split("|")
                if "temperature" not in cols:
                    continue
                df23 = pd.read_csv(io.StringIO(rg.text), sep="|", usecols=["DATE", "temperature"], dtype=str)
                dt = pd.to_datetime(df23["DATE"], errors="coerce", utc=True)
                tv = pd.to_numeric(df23["temperature"], errors="coerce")
                ok = pd.DataFrame({"h": dt.dt.round("h"), "t": tv}).dropna().groupby("h")["t"].mean()
                hrs_per_day = ok.groupby(ok.index.date).size()
                good_days = int((hrs_per_day >= 22).sum())
                print(f"  probe {cl_id} {sid} ({nm}, {d:.1f}km): 2023 good_days(>=22h)={good_days}", flush=True)
                if good_days >= 200:
                    found = {
                        "cluster_id": cl_id, "ref_site_id": ref_site, "station_id": sid, "station_name": nm,
                        "station_lat": slat, "station_lon": slon, "station_elev_m": selev, "dist_km": round(d, 1),
                        "bytes_2023": int(rh.headers.get("content-length", 0)),
                        "good_days_2023": good_days,
                    }
                    break
            except Exception:
                continue
        if found:
            by_cl[cl_id] = found
            print(f"UPGRADED {cl_id} -> {found['station_id']} ({found['station_name']}, {found['dist_km']}km, {found['good_days_2023']}d)", flush=True)
        else:
            print(f"No >=22h/day GHCNh station within 280km for {cl_id}", flush=True)

    updated = [by_cl[k] for k in sorted(by_cl)]
    matched_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Saved updated ghcnh_matched_stations.json", flush=True)


if __name__ == "__main__":
    main()
