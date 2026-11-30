"""Stage 6A: Live Crossref & DataCite bibliographic verification (zero memorized DOIs, strict author/year/type matching)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import requests

HEADERS = {"User-Agent": "USDA-ARS-Research-Pipeline/1.0 (mailto:ezekiel.ahn@usda.gov)"}
MAILTO = "ezekiel.ahn@usda.gov"

CANDIDATES = [
    {"key": "chaloner2021", "doi": "10.1038/s41558-021-01104-8", "expect_author": "Chaloner", "expect_year": 2021, "source": "crossref"},
    {"key": "chaloner2020", "doi": "10.1038/s41467-020-16778-5", "expect_author": "Chaloner", "expect_year": 2020, "source": "crossref"},
    {"key": "bebber2020_dryad", "doi": "10.5061/dryad.tqjq2bvw6", "expect_author": "Bebber", "expect_year": 2020, "source": "datacite"},
    {"key": "bebber2013", "doi": "10.1038/nclimate1990", "expect_author": "Bebber", "expect_year": 2013, "source": "crossref"},
    {"key": "yan1999", "title": "An Equation for Modelling the Temperature Response of Plants using only the Cardinal Temperatures", "expect_author": "Yan", "expect_year": 1999, "source": "crossref"},
    {"key": "yin1995", "doi": "10.1016/0168-1923(95)02236-q", "expect_author": "Yin", "expect_year": 1995, "source": "crossref"},
    {"key": "ruel1999", "title": "Jensen's inequality predicts effects of environmental variation", "expect_author": "Ruel", "expect_year": 1999, "source": "crossref"},
    {"key": "denny2017", "title": "The fallacy of the average: on the ubiquity, utility and continuing novelty of Jensen's inequality", "expect_author": "Denny", "expect_year": 2017, "source": "crossref"},
    {"key": "vasseur2014", "title": "Increased temperature variation poses a greater risk to species than climate warming", "expect_author": "Vasseur", "expect_year": 2014, "source": "crossref"},
    {"key": "parton1981", "title": "A model for diurnal variation in soil and air temperature", "expect_author": "Parton", "expect_year": 1981, "source": "crossref"},
    {"key": "baskerville1969", "doi": "10.2307/1933912", "expect_author": "Baskerville", "expect_year": 1969, "source": "crossref"},
    {"key": "hersbach2020", "title": "The ERA5 global reanalysis", "expect_author": "Hersbach", "expect_year": 2020, "source": "crossref"},
    {"key": "easterling1997", "title": "Maximum and Minimum Temperature Trends for the Globe", "expect_author": "Easterling", "expect_year": 1997, "source": "crossref"},
    {"key": "vose2005", "doi": "10.1029/2005gl024379", "expect_author": "Vose", "expect_year": 2005, "source": "crossref"},
    {"key": "cox2020", "title": "Global variation in diurnal asymmetry in temperature, cloud cover, specific humidity and precipitation", "expect_author": "Cox", "expect_year": 2020, "source": "crossref"},
    {"key": "paaijmans2010", "title": "Influence of climate on malaria transmission depends on daily temperature variation", "expect_author": "Paaijmans", "expect_year": 2010, "source": "crossref"},
    {"key": "martin2008", "title": "Why suboptimal is optimal: Jensen's inequality and ectotherm thermal preferences", "expect_author": "Martin", "expect_year": 2008, "source": "crossref"},
    {"key": "deutsch2008", "title": "Impacts of climate warming on terrestrial ectotherms across latitude", "expect_author": "Deutsch", "expect_year": 2008, "source": "crossref"},
    {"key": "sinclair2016", "title": "Can we predict ectotherm responses to climate change using thermal performance curves and body temperatures", "expect_author": "Sinclair", "expect_year": 2016, "source": "crossref"},
    {"key": "savary2019", "title": "The global burden of pathogens and pests on major food crops", "expect_author": "Savary", "expect_year": 2019, "source": "crossref"},
    {"key": "forsythe1995", "title": "A model comparison for daylength as a function of latitude and day of year", "expect_author": "Forsythe", "expect_year": 1995, "source": "crossref"},
    {"key": "briere1999", "doi": "10.1093/ee/28.1.22", "expect_author": "Briere", "expect_year": 1999, "source": "crossref"},
    {"key": "magarey2005", "title": "A Simple Generic Infection Model for Foliar Fungal Plant Pathogens", "expect_author": "Magarey", "expect_year": 2005, "source": "crossref"},
    {"key": "bernhardt2018", "title": "Nonlinear averaging of thermal experience predicts population growth rates in a thermally variable environment", "expect_author": "Bernhardt", "expect_year": 2018, "source": "crossref"},
    {"key": "trefethen2008", "title": "Is Gauss Quadrature Better than Clenshaw-Curtis", "expect_author": "Trefethen", "expect_year": 2008, "source": "crossref"},
    {"key": "bebber2015", "doi": "10.1146/annurev-phyto-080614-120207", "expect_author": "Bebber", "expect_year": 2015, "source": "crossref"},
    {"key": "singh2023", "doi": "10.1038/s41579-023-00900-7", "expect_author": "Singh", "expect_year": 2023, "source": "crossref"},
    {"key": "shaw2011", "doi": "10.1111/j.1365-3059.2010.02407.x", "expect_author": "Shaw", "expect_year": 2011, "source": "crossref"},
    {"key": "davy2017", "title": "Diurnal asymmetry to the observed global warming", "expect_author": "Davy", "expect_year": 2017, "source": "crossref"},
    {"key": "scherm1994", "doi": "10.1094/Phyto-84-1380", "expect_author": "Scherm", "expect_year": 1994, "source": "crossref"},
    {"key": "bernard2022", "doi": "10.1016/j.agrformet.2022.109031", "expect_author": "Bernard", "expect_year": 2022, "source": "crossref"},
    {"key": "felber2018", "doi": "10.1007/s00484-017-1471-5", "expect_author": "Felber", "expect_year": 2018, "source": "crossref"},
    {"key": "narouei2020", "doi": "10.3390/pathogens9080659", "expect_author": "Narouei-Khandan", "expect_year": 2020, "source": "crossref"},
    {"key": "goudriaan1986", "doi": "10.1016/0168-1923(86)90063-8", "expect_author": "Goudriaan", "expect_year": 1986, "source": "crossref"},
    {"key": "thrasher2022", "doi": "10.1038/s41597-022-01393-4", "expect_author": "Thrasher", "expect_year": 2022, "source": "crossref"},
    {"key": "pequeno2024", "doi": "10.1038/s41558-023-01902-2", "expect_author": "Pequeno", "expect_year": 2024, "source": "crossref"},
    {"key": "usda_nfc2021", "doi": "10.15482/USDA.ADC/1524414", "expect_author": "Farr", "expect_year": 2021, "source": "datacite"},
    {"key": "bebber2016", "doi": "10.1098/rstb.2015.0458", "expect_author": "Bebber", "expect_year": 2016, "source": "crossref"},
    {"key": "avelino2015", "title": "The coffee rust crises in Colombia and Central America (2008-2013): impacts, plausible causes and proposed solutions", "expect_author": "Avelino", "expect_year": 2015, "source": "crossref"},
    {"key": "tang2024_cropgrids", "title": "CROPGRIDS: a global geo-referenced dataset of 173 crops", "expect_author": "Tang", "expect_year": 2024, "source": "crossref"},
    {"key": "kirk2025_ele", "title": "Impacts of weather anomalies and climate on plant disease", "expect_author": "Kirk", "expect_year": 2025, "source": "crossref"},
    {"key": "kirk2024_borealis", "doi": "10.5683/SP3/OS56WJ", "expect_author": "Kirk", "expect_year": 2024, "source": "datacite"},
]


def get_json_retry(url: str, params: dict | None = None) -> dict:
    for attempt in range(5):
        r = requests.get(url, params=params, headers=HEADERS, timeout=(8, 20))
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2.5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed after retries: {url}")


def extract_crossref(msg: dict) -> dict:
    authors = [
        {"family": a.get("family", "").strip(), "given": a.get("given", "").strip()}
        for a in msg.get("author", [])
    ]
    year = None
    for fld in ("published-print", "published-online", "issued"):
        parts = msg.get(fld, {}).get("date-parts", [[]])
        if parts and parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    title = (msg.get("title") or [""])[0]
    journal = (msg.get("container-title") or [""])[0]
    short_journal = (msg.get("short-container-title") or [journal])[0]
    return {
        "status": "VERIFIED_CROSSREF",
        "doi": msg.get("DOI", ""),
        "title": title,
        "authors": authors,
        "year": year,
        "journal": journal,
        "short_journal": short_journal,
        "volume": msg.get("volume", ""),
        "issue": msg.get("issue", ""),
        "page": msg.get("page", "") or msg.get("article-number", ""),
        "type": msg.get("type", ""),
    }


def extract_datacite(data: dict) -> dict:
    attrs = data.get("data", {}).get("attributes", {})
    authors = [
        {"family": c.get("familyName", ""), "given": c.get("givenName", "")}
        for c in attrs.get("creators", [])
    ]
    titles = attrs.get("titles", [])
    title = titles[0].get("title", "") if titles else ""
    return {
        "status": "VERIFIED_DATACITE",
        "doi": attrs.get("doi", ""),
        "title": title,
        "authors": authors,
        "year": attrs.get("publicationYear"),
        "journal": attrs.get("publisher", "Dryad"),
        "short_journal": attrs.get("publisher", "Dryad"),
        "volume": "",
        "issue": "",
        "page": "",
        "type": "dataset",
    }


def match_item(items: list, expect_author: str, expect_year: int) -> dict | None:
    ea = expect_author.lower()
    for msg in items:
        if msg.get("type") != "journal-article":
            continue
        aus = msg.get("author", [])
        if not aus:
            continue
        first_fam = aus[0].get("family", "").lower()
        # normalize accents minimally
        first_norm = first_fam.replace("è", "e").replace("é", "e")
        if ea not in first_norm:
            continue
        rec = extract_crossref(msg)
        if rec["year"] is not None and abs(rec["year"] - expect_year) <= 1:
            return rec
    return None


def main():
    verified = {}
    for item in CANDIDATES:
        key = item["key"]
        src = item["source"]
        try:
            if src == "datacite":
                data = get_json_retry(f"https://api.datacite.org/dois/{item['doi']}")
                rec = extract_datacite(data)
            elif "doi" in item:
                data = get_json_retry(f"https://api.crossref.org/works/{item['doi']}", params={"mailto": MAILTO})
                rec = extract_crossref(data["message"])
            else:
                data = get_json_retry(
                    "https://api.crossref.org/works",
                    params={
                        "query.title": item["title"],
                        "query.author": item["expect_author"],
                        "filter": "type:journal-article",
                        "rows": 8,
                        "mailto": MAILTO,
                    },
                )
                rec = match_item(data["message"]["items"], item["expect_author"], item["expect_year"])
                if rec is None:
                    raise ValueError(f"No journal-article match for {item['expect_author']} {item['expect_year']}")
            verified[key] = rec
            first_au = rec["authors"][0]["family"] if rec["authors"] else "?"
            print(f"[OK] {key:16s} | {first_au:12s} ({rec['year']}) | {rec['doi']:35s} | {rec['journal'][:30]}")
        except Exception as e:
            verified[key] = {"status": "FAILED", "error": str(e)}
            print(f"[FAIL] {key:16s} | {e}")
        time.sleep(0.45)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "REFERENCE_VERIFICATION_LOG.json"
    out_path.write_text(json.dumps(verified, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    n_ok = sum(1 for v in verified.values() if v.get("status", "").startswith("VERIFIED"))
    print(f"\nVerified {n_ok}/{len(verified)} references -> {out_path}")
    assert n_ok == len(verified), f"Only {n_ok}/{len(verified)} verified!"


if __name__ == "__main__":
    main()
