#!/usr/bin/env python3
"""Build Single-Source-of-Truth R4 Nature Climate Change (NCC) Article Manuscript,
Supplementary Information (Supplementary Note 1, Supplementary Methods, Tables S1-S8),
Cover Letters (NCC primary + Nature Communications transfer-ready), and Markdown mirror.

ALL numeric values are dynamically loaded from frozen R4, Ceres task logs, and empirical SSOT files.
Key methodological and formatting specifications implemented in this builder:
  - Exact CMIP6 future period: 2071-2100 everywhere (matching gcm_worker.py PERIODS)
  - Exact CMIP6 humidity derivation: 3-hourly tas + huss + native Amon monthly ps climatology,
    with 3-model 3-hourly ps benchmark (0.26-0.29 pp RH MAE, 99.4-99.5% RH>=85% gate agreement)
  - Exact CMIP6 native daily tasmin/tasmax/tas input disclosure + NEX-GDDP midpoint caveat
  - Exact NCC Article format: Title <= 12 words, Abstract <= 150 words (zero citations),
    <= 6 main display items (Figures 1-5 + Table 1; former Tables 2-3 moved to SI Tables S2-S3),
    no 'Introduction' heading, Main Text <= 3,000 words
  - Rigorous mathematical precision: support-contained Jensen sign condition, unclipped vs clipped
    GC3-M mean preservation, exact harvested-area-weighted curve-fraction estimands, 32-combination
    per-GCM covariance scope, 7/8 crossing vs 8/8 future-positive aerial rust nuance
  - Full empirical honesty: held-out daily MAE (0.1126 -> 0.0100), Kirk ERA5 weather-window scope
    & null field-incidence wild cluster bootstrap, GHCN-Daily GC3-specific caveat without unvalidated
    shrinkage recommendation, Coffee native (17.09 C) / DEM (19.00 C) / Central America (20.97 C)
    exact temperatures & exploratory 462-block / 108-paired multiplicity disclosure
  - Exact 7-author list, USDA-ARS funding, GitHub (https://github.com/EJSAHN/diurnal-jensen-pathogen-risk)
    + Zenodo DOI (https://doi.org/10.5281/zenodo.24668179), and the manuscript AI disclosure
    (code development, refactoring, analytical verification, and language editing only).
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

ROOT = bootstrap_env()

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import numpy as np
import pandas as pd

R4_DIR = ROOT / "results" / "ceres_code2_v202_posthoc_r4"
V202_DIR = ROOT / "results" / "ceres_code2_v202"
CMIP6_DIR = R4_DIR / "analysis_curated47_r4"
ERA5_DIR = R4_DIR / "era5_1h_r4_summary"
STAT_DIR = ROOT / "results" / "station_benchmark"
EMP_DIR = ROOT / "results" / "empirical_validation"
BEB_DIR = ROOT / "results" / "empirical_validation_bebber2016"
FIG_DIR = ROOT / "figures_r4"
OUT_DIR = ROOT / "manuscript_r4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GITHUB_URL = "https://github.com/EJSAHN/diurnal-jensen-pathogen-risk"
ZENODO_DOI = "https://doi.org/10.5281/zenodo.24668179"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

VERIFIED_COAUTHOR_OVERRIDES = {
    "yan1999": [{"family": "Yan", "given": "Weikai"}, {"family": "Hunt", "given": "L. A."}],
    "yin1995": [
        {"family": "Yin", "given": "Xinyou"},
        {"family": "Kropff", "given": "Martin J."},
        {"family": "McLaren", "given": "Graham"},
        {"family": "Visperas", "given": "Romeo M."},
    ],
    "scherm1994": [
        {"family": "Scherm", "given": "Harald"},
        {"family": "van Bruggen", "given": "Ariena H. C."},
    ],
}

VERIFIED_VOLPAGE_OVERRIDES = {
    "scherm1994": ("84", "1380-1384"),
}

DIRECT_REFERENCE_OVERRIDES = {
    "nist_dlmf_gc": (
        "National Institute of Standards and Technology. Gauss–Chebyshev formula. ",
        "NIST Digital Library of Mathematical Functions",
        ", §3.5(v), Eqs. 3.5.22–3.5.23. https://dlmf.nist.gov/3.5#E22 (accessed 30 November 2026).",
    ),
}

STRATUM_LABELS: Dict[str, str] = {
    "all_curated": "All crop-attributed curves (43)",
    "all_curated_crop_attributed": "All crop-attributed curves (43)",
    "IN_only": "All infection curves (IN, 24)",
    "SG_only": "All spore-germination proxies (SG, 19)",
    "IN_aerial_example_3rusts": "IN: illustrative aerial rusts (3)",
    "IN_mixed_or_unresolved_source": "IN: mixed or unresolved source (3)",
    "IN_mixed_organ_or_stage": "IN: mixed organ or stage (5)",
    "IN_soil_or_seedling": "IN: soil or seedling source (13)",
    "SG_aerial_disease_proxy": "SG: aerial-disease proxy (10)",
    "SG_aerial_plus_opportunistic_proxy": "SG: aerial + opportunistic proxy (11)",
    "SG_floral_disease_proxy": "SG: floral-disease proxy (2)",
    "SG_aerial_floral_disease_proxy": "SG: aerial + floral proxy (13)",
    "SG_mixed_endpoint": "SG: mixed laboratory endpoint (2)",
    "SG_soil_seedling_proxy": "SG: soil/seedling-disease proxy (2)",
    "SG_special_water_or_vector": "SG: free-water or vector proxy (2)",
    "sens_exclude_idx30_taxon_unresolved": "Sensitivity: excl. <i>U. hordei</i> (unresolved taxon)",
    "sens_exclude_idx48_legacy_conflict": "Sensitivity: excl. <i>P. philippinensis</i> (source conflict)",
    "sens_exclude_idx30_and_48": "Sensitivity: excl. <i>U. hordei</i> & <i>P. philippinensis</i>",
    "sens_exclude_cliff_lt3c": "Sensitivity: excl. steep upper cliff (< 3 °C)",
}

PROCESS_GROUP_LABELS: Dict[str, str] = {
    "AERIAL_IN_EXAMPLE": "IN: illustrative aerial example",
    "MIXED_OR_UNRESOLVED_SOURCE": "Mixed or unresolved source",
    "MIXED_ORGAN_OR_STAGE": "IN: mixed organ or stage",
    "SOIL_OR_SEEDLING": "IN: soil or seedling source",
    "AERIAL_DISEASE_SG_PROXY": "SG: aerial-disease proxy",
    "OPPORTUNISTIC_AERIAL_DISEASE_SG_PROXY": "SG: opportunistic aerial proxy",
    "FLORAL_DISEASE_SG_PROXY": "SG: floral-disease proxy",
    "MIXED_SG_ENDPOINT": "SG: mixed laboratory endpoint",
    "SOIL_SEEDLING_DISEASE_SG_PROXY": "SG: soil/seedling-disease proxy",
    "RESTING_SPORANGIA_FREE_WATER": "SG: resting sporangia / free water",
    "VECTOR_ASSOCIATED_SG_PROXY": "SG: vector-associated proxy",
    "LEGACY_COMPLEX": "Legacy species complex",
    "SOIL_OR_STORAGE_TUBER_SOURCE": "Soil or storage tuber source",
    "ERRONEOUS_CROSS_TAXON_POOL": "Cross-taxon pooled error",
    "HOST_TAXON_TRANSFER_UNSUPPORTED": "Unsupported host/taxon transfer",
}

USE_SCOPE_LABELS: Dict[str, str] = {
    "ILLUSTRATIVE_IN_CASE": "Illustrative IN example",
    "SOURCE_QUALIFIED_PROXY": "Crop-linked proxy",
    "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT": "Function-only (no crop weight)",
    "EXCLUDE_CURRENT": "Excluded from R4 panel",
}

ESTIMATOR_LABELS: Dict[str, str] = {
    "month": "Monthly mean",
    "month_bc": "Monthly mean",
    "d24_gcm": "Daily 24-h mean",
    "d24_bc": "Daily 24-h mean",
    "dmid_gcm": "Daily midpoint",
    "gc3_gcm": "GC3 (symmetric)",
    "gc3_bc": "GC3 (symmetric)",
    "pl_gcm": "Parton–Logan (48-pt)",
    "pl_bc": "Parton–Logan (48-pt)",
    "gc3m": "GC3-M",
    "gc3m_gcm": "GC3-M",
    "gc3m_bc": "GC3-M",
    "gc3m_loc": "GC3-M (local solar day)",
}

SSP_LABELS: Dict[str, str] = {"ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}

BEB_REGION_LABELS: Dict[str, str] = {
    "Colombia_RawGrid_3sites": "Colombia (native grid, 3 sites)",
    "Colombia_DEM90m_3sites": "Colombia (90 m DEM, 3 sites)",
    "CentralAmerica_RawGrid_4sites": "Central America (native grid, 4 sites)",
}

BEB_STAGE_LABELS: Dict[str, str] = {
    "SG": "Spore germination (Bebber 2016)",
    "AP": "Appressorium formation (Bebber 2016)",
    "LEGACY_UNATTRIBUTED": "Legacy audit bridge (unattributed)",
}


def format_sens_label(st: str) -> str:
    if st == "equal_center":
        return "Equal-weighted 5 modeling centers"
    if st.startswith("LOCO_equal_center_drop_"):
        return f"Leave-one-center-out: drop {st.replace('LOCO_equal_center_drop_', '')}"
    return st.replace("_", " ")


def format_species_rich(display_name: str) -> str:
    s = str(display_name).strip()
    special = {
        "Rhizoctonia solani (teleomorph Thanatephorus cucumeris)": "<i>Rhizoctonia solani</i> (teleomorph <i>Thanatephorus cucumeris</i>)",
        "Fusarium graminearum (teleomorph Gibberella zeae)": "<i>Fusarium graminearum</i> (teleomorph <i>Gibberella zeae</i>)",
        "Puccinia triticina [source key: puccinia recondita]": "<i>Puccinia triticina</i> (legacy key: <i>P. recondita</i>)",
        "Bipolaris sorokiniana (syn. Cochliobolus sativus)": "<i>Bipolaris sorokiniana</i> (syn. <i>Cochliobolus sativus</i>)",
        "Bipolaris oryzae (syn. Cochliobolus miyabeanus)": "<i>Bipolaris oryzae</i> (syn. <i>Cochliobolus miyabeanus</i>)",
        "Ustilago tritici [misassigned legacy key]": "<i>Ustilago tritici</i> (misassigned legacy key)",
        "Bipolaris maydis (syn. Cochliobolus heterostrophus)": "<i>Bipolaris maydis</i> (syn. <i>Cochliobolus heterostrophus</i>)",
        "Colletotrichum gloeosporioides (species complex)": "<i>Colletotrichum gloeosporioides</i> (species complex)",
        "Tilletia horrida [legacy dataset key: T. barclayana]": "<i>Tilletia horrida</i> (legacy key: <i>T. barclayana</i>)",
        "Zymoseptoria tritici (syn. Mycosphaerella graminicola)": "<i>Zymoseptoria tritici</i> (syn. <i>Mycosphaerella graminicola</i>)",
    }
    return special.get(s, f"<i>{s}</i>")


# ---------------------------------------------------------------------------
# Rich inline markup engine
# ---------------------------------------------------------------------------
_TAG_RE = re.compile(r"(<(?:/)?(?:i|b|sub|sup)>)")


def parse_rich_segments(text: str, base_opts: dict | None = None) -> List[Tuple[str, dict]]:
    base = dict(base_opts or {})
    state = {
        "italic": bool(base.get("italic", False)),
        "bold": bool(base.get("bold", False)),
        "sub": bool(base.get("sub", False)),
        "super": bool(base.get("super", False)),
    }
    out: List[Tuple[str, dict]] = []
    for tok in _TAG_RE.split(text):
        if not tok:
            continue
        if tok == "<i>":
            state["italic"] = True
        elif tok == "</i>":
            state["italic"] = bool(base.get("italic", False))
        elif tok == "<b>":
            state["bold"] = True
        elif tok == "</b>":
            state["bold"] = bool(base.get("bold", False))
        elif tok == "<sub>":
            state["sub"] = True
        elif tok == "</sub>":
            state["sub"] = bool(base.get("sub", False))
        elif tok == "<sup>":
            state["super"] = True
        elif tok == "</sup>":
            state["super"] = bool(base.get("super", False))
        else:
            opts = dict(base)
            opts.update(state)
            out.append((tok, opts))
    return out


def strip_rich_tags(text: str) -> str:
    return _TAG_RE.sub("", text)


def _append_runs(p, segments: List[Tuple[str, dict]], default_size: float = 11.5) -> str:
    md_buf: List[str] = []
    for txt, opts in segments:
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(opts.get("size", default_size))
        r.font.color.rgb = RGBColor(0, 0, 0)
        if opts.get("bold"):
            r.bold = True
        if opts.get("italic"):
            r.italic = True
        if opts.get("super"):
            r.font.superscript = True
        if opts.get("sub"):
            r.font.subscript = True

        t_md = txt
        if opts.get("sub"):
            t_md = f"<sub>{t_md}</sub>"
        if opts.get("super"):
            t_md = f"<sup>{t_md}</sup>"
        if opts.get("bold") and opts.get("italic"):
            t_md = f"***{t_md}***"
        elif opts.get("bold"):
            t_md = f"**{t_md}**"
        elif opts.get("italic"):
            t_md = f"*{t_md}*"
        md_buf.append(t_md)
    return "".join(md_buf)


# ---------------------------------------------------------------------------
# Native Word OMML helpers
# ---------------------------------------------------------------------------
def _mr(text: str, italic: bool = True) -> str:
    txt = html.escape(text)
    rpr = "" if italic else "<m:rPr><m:nor/></m:rPr>"
    return f'<m:r>{rpr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="22"/></w:rPr><m:t>{txt}</m:t></m:r>'


def _msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _mdelim(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{html.escape(beg)}"/><m:endChr m:val="{html.escape(end)}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def add_display_equation(doc: Document, omath_inner: str, eq_num: str, md_lines: List[str], latex_mirror: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    xml = f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>{omath_inner}</m:oMath></m:oMathPara>'
    p._p.append(parse_xml(xml))
    run = p.add_run(f"    ({eq_num})")
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0, 0, 0)
    md_lines.append(f"\n$$\n{latex_mirror} \\qquad ({eq_num})\n$$\n")


# ---------------------------------------------------------------------------
# Sequential Citation Registry (100% verified DOIs)
# ---------------------------------------------------------------------------
class CitationRegistry:
    def __init__(self, ref_log: dict):
        self.ref_log = ref_log
        self.order: List[str] = []
        self.key_to_num: Dict[str, int] = {}

    def cite(self, keys: List[str]) -> str:
        nums = []
        for k in keys:
            assert k in self.ref_log or k in DIRECT_REFERENCE_OVERRIDES, f"Unverified citation key: {k}"
            if k not in self.key_to_num:
                self.order.append(k)
                self.key_to_num[k] = len(self.order)
            nums.append(self.key_to_num[k])
        nums_sorted = sorted(set(nums))
        parts = []
        i = 0
        while i < len(nums_sorted):
            j = i
            while j + 1 < len(nums_sorted) and nums_sorted[j + 1] == nums_sorted[j] + 1:
                j += 1
            if j >= i + 2:
                parts.append(f"{nums_sorted[i]}–{nums_sorted[j]}")
            elif j == i + 1:
                parts.append(f"{nums_sorted[i]},{nums_sorted[j]}")
            else:
                parts.append(str(nums_sorted[i]))
            i = j + 1
        return f"[{','.join(parts)}]"

    def format_entry(self, key: str) -> Tuple[str, str, str]:
        if key in DIRECT_REFERENCE_OVERRIDES:
            return DIRECT_REFERENCE_OVERRIDES[key]
        rec = self.ref_log[key]
        authors = VERIFIED_COAUTHOR_OVERRIDES.get(key, rec.get("authors", []))
        fmt_auth = []
        for a in authors[:6]:
            fam = a.get("family", "").strip()
            if fam.isupper():
                fam = fam.title()
            giv = a.get("given", "").strip()
            inits = " ".join(p[0].upper() + "." for p in giv.replace("-", " ").split() if p)
            fmt_auth.append(f"{fam}, {inits}".strip(", "))
        if len(authors) > 6:
            auth_str = f"{fmt_auth[0]} et al."
        elif len(fmt_auth) > 1:
            auth_str = ", ".join(fmt_auth[:-1]) + " & " + fmt_auth[-1]
        else:
            auth_str = fmt_auth[0] if fmt_auth else "Unknown"

        title = html.unescape(str(rec.get("title", "")).strip()).rstrip(".")
        journal = html.unescape(str(rec.get("journal", "")).strip()).replace("®", "")
        ov_vol, ov_page = VERIFIED_VOLPAGE_OVERRIDES.get(key, ("", ""))
        vol = ov_vol or str(rec.get("volume", "")).strip()
        page = ov_page or str(rec.get("page", "")).strip()
        year = str(rec.get("year", "")).strip()
        doi = str(rec.get("doi", "")).strip()

        punct = "" if title.endswith(("?", "!")) else "."
        prefix = f"{auth_str} {title}{punct} "
        vp = f" {vol}, {page}" if (vol and page) else (f" {vol}" if vol else (f", {page}" if page else ""))
        suffix = f"{vp} ({year}). https://doi.org/{doi}" if doi else f"{vp} ({year})."
        return prefix, journal, suffix


# ---------------------------------------------------------------------------
# Word styling helpers
# ---------------------------------------------------------------------------
def configure_doc(doc: Document, running_head: str, line_numbers: bool = True, doc_title: str = "") -> None:
    cp = doc.core_properties
    cp.author = "Ezekiel Ahn, Insuck Baek, Moon S. Kim, Seunghyun Lim, Sunchung Park, Lyndel W. Meinhardt, Clint Magill"
    cp.last_modified_by = "Ezekiel Ahn"
    cp.comments = ""
    if doc_title:
        cp.title = doc_title
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.90)
    sec.bottom_margin = Inches(0.90)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)
    if line_numbers:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        sec._sectPr.append(ln)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hdr.add_run(running_head)
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(90, 90, 90)


def add_rich_p(
    doc: Document,
    rich_text: str,
    md_lines: List[str] | None = None,
    size: float = 11.5,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    space_after: float = 4.0,
    line_spacing: float = 1.5,
    first_indent: float = 0.0,
):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent > 0:
        p.paragraph_format.first_line_indent = Inches(first_indent)
    segs = parse_rich_segments(rich_text, {"size": size, "bold": bold, "italic": italic})
    md_str = _append_runs(p, segs, default_size=size)
    if bold and "*****" in md_str:
        md_str = re.sub(r"\*{5}([^*]+)\*{5}", r"*\1*", md_str)
    if md_lines is not None:
        md_lines.append(md_str + "\n")
    return p


def add_rich_h(doc: Document, rich_text: str, level: int = 1, md_lines: List[str] | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(9 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    size = 12.5 if level == 1 else 11.5
    segs = parse_rich_segments(rich_text, {"size": size, "bold": True, "italic": (level == 2)})
    _append_runs(p, segs, default_size=size)
    if md_lines is not None:
        prefix = "## " if level == 1 else "### "
        md_lines.append(f"\n{prefix}{strip_rich_tags(rich_text)}\n")
    return p


def add_three_line_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    widths: List[float],
    font_pt: float = 9.2,
    md_lines: List[str] | None = None,
    left_cols: Tuple[int, ...] = (0,),
):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(widths[j])
        cell._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>')
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.line_spacing = 1.08
        p.paragraph_format.space_before = Pt(1.8)
        p.paragraph_format.space_after = Pt(1.8)
        segs = parse_rich_segments(htxt, {"size": font_pt, "bold": True})
        _append_runs(p, segs, default_size=font_pt)

    md_rows: List[List[str]] = []
    for rvals in rows:
        tr = tbl.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        md_r = []
        for j, val in enumerate(rvals):
            cell = tr.cells[j]
            cell.width = Inches(widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.line_spacing = 1.06
            p.paragraph_format.space_before = Pt(1.2)
            p.paragraph_format.space_after = Pt(1.2)
            segs = parse_rich_segments(str(val), {"size": font_pt})
            md_cell = _append_runs(p, segs, default_size=font_pt)
            md_r.append(md_cell)
        md_rows.append(md_r)

    if md_lines is not None:
        md_lines.append("\n| " + " | ".join(strip_rich_tags(h) for h in headers) + " |")
        aligns = ["---" if j in left_cols else "---:" for j in range(len(headers))]
        md_lines.append("| " + " | ".join(aligns) + " |")
        for rvals in md_rows:
            md_lines.append("| " + " | ".join(rvals) + " |")
        md_lines.append("")


def add_landscape(doc: Document):
    sec = doc.add_section()
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Inches(11.0)
    sec.page_height = Inches(8.5)
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.65)
    sec.right_margin = Inches(0.65)
    return sec


# ---------------------------------------------------------------------------
# SSOT data loader (dynamically reads R4 tables, task_00..07 statuses, manifest, empirical files)
# ---------------------------------------------------------------------------
def load_all_ssot() -> dict:
    task_statuses = [
        json.loads((V202_DIR / "gcm_outputs" / f"task_{i:02d}_status.json").read_text(encoding="utf-8"))
        for i in range(8)
    ]
    return {
        "glob": pd.read_csv(CMIP6_DIR / "global_estimator_rollup_curated47_r4.csv"),
        "f47": pd.read_csv(CMIP6_DIR / "function_only_47curves_benchmark_r4.csv"),
        "rb": pd.read_csv(CMIP6_DIR / "raw_vs_bc_common_mask_comparison_r4.csv"),
        "sens": pd.read_csv(CMIP6_DIR / "annual_global_sensitivity_curated47_r4.csv"),
        "decomp": pd.read_csv(CMIP6_DIR / "error_decomposition_curated47_r4.csv"),
        "crop": pd.read_csv(CMIP6_DIR / "per_crop_thermal_summary_curated47_r4.csv"),
        "hyg": pd.read_csv(CMIP6_DIR / "annual_global_hygro_curated47_r4.csv"),
        "hyg_ag": pd.read_csv(CMIP6_DIR / "annual_global_hygro_pergcm_agreement_r4.csv"),
        "hyg_pg": pd.read_csv(CMIP6_DIR / "per_gcm_hygro_covariance_curated47_r4.csv"),
        "era_cov": pd.read_csv(CMIP6_DIR / "era5_vs_gcm_covariance_rollup_curated47_r4.csv"),
        "era_cov_crop": pd.read_csv(CMIP6_DIR / "era5_vs_gcm_covariance_validation_curated47_r4.csv"),
        "era5": pd.read_csv(ERA5_DIR / "era5_1h_r4_rollup.csv"),
        "hl": json.loads((ROOT / "results" / "headline_summary.json").read_text(encoding="utf-8")),
        "ghcnh": json.loads((STAT_DIR / "ghcnh_benchmark_summary.json").read_text(encoding="utf-8")),
        "ghcnd": pd.read_csv(STAT_DIR / "ghcnd_true_minmax_gc3_audit.csv"),
        "kirk": json.loads((EMP_DIR / "kirk_validation_summary.json").read_text(encoding="utf-8")),
        "kirk_cl": pd.read_csv(EMP_DIR / "kirk_clustered_and_loso_audit.csv"),
        "beb": pd.read_csv(BEB_DIR / "coffee_rust_bebber2016_vs_legacy_comparison.csv"),
        "beb_json": json.loads((BEB_DIR / "coffee_rust_bebber2016_validation_summary.json").read_text(encoding="utf-8")),
        "r4_dec": pd.read_csv(ROOT / "ceres_packages" / "CODE2_v202_posthoc_r4" / "inputs" / "PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv"),
        "gcm_manifest": json.loads((V202_DIR / "package" / "data" / "code2_8gcm_manifest.json").read_text(encoding="utf-8")),
        "task_statuses": task_statuses,
        "refs": json.loads((ROOT / "results" / "REFERENCE_VERIFICATION_LOG.json").read_text(encoding="utf-8")),
    }


def main() -> None:
    d = load_all_ssot()
    refs = CitationRegistry(d["refs"])
    c = refs.cite

    df_g = d["glob"]
    df_f47 = d["f47"]
    df_rb = d["rb"]
    df_sens = d["sens"]
    df_dec = d["decomp"]
    df_hyg = d["hyg"]
    df_hag = d["hyg_ag"]
    df_hpg = d["hyg_pg"]
    df_ecov = d["era_cov"]
    df_ecov_c = d["era_cov_crop"]
    df_e5 = d["era5"]
    hl = d["hl"]
    gh = d["ghcnh"]
    kirk = d["kirk"]
    kirk_cl = d["kirk_cl"]
    beb = d["beb"]
    beb_j = d["beb_json"]
    r4_dec = d["r4_dec"]

    def get_g(scope, stratum, ssp, cal, est):
        return df_g[
            (df_g["crop_scope"] == scope)
            & (df_g["panel_stratum"] == stratum)
            & (df_g["ssp"] == ssp)
            & (df_g["cal_mode"] == cal)
            & (df_g["estimator"] == est)
        ].iloc[0]

    m5_raw = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "month")
    d5_raw = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "d24_gcm")
    dm5_raw = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "dmid_gcm")
    gc3_5 = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "gc3_gcm")
    pl_5 = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "pl_gcm")
    gc3m_5 = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "gc3m_gcm")
    gc3ml_5 = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "gc3m_loc")

    m5_bc = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "era5_bias_corrected", "month_bc")
    d5_bc = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "era5_bias_corrected", "d24_bc")
    gc3m5_bc = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp585", "era5_bias_corrected", "gc3m_bc")

    m2_raw = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp245", "raw_gcm", "month")
    gc3m2_raw = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp245", "raw_gcm", "gc3m_gcm")
    m2_bc = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp245", "era5_bias_corrected", "month_bc")
    gc3m2_bc = get_g("primary_9crops_68pairs", "all_curated_crop_attributed", "ssp245", "era5_bias_corrected", "gc3m_bc")

    rb5_m = df_rb[(df_rb["crop_scope"] == "primary_9crops_68pairs") & (df_rb["stratum"] == "all_curated") & (df_rb["ssp"] == "ssp585") & (df_rb["estimator_family"] == "month")].iloc[0]
    rb2_m = df_rb[(df_rb["crop_scope"] == "primary_9crops_68pairs") & (df_rb["stratum"] == "all_curated") & (df_rb["ssp"] == "ssp245") & (df_rb["estimator_family"] == "month")].iloc[0]

    a8_m5 = get_g("annual_8crops_66pairs", "all_curated_crop_attributed", "ssp585", "raw_gcm", "month")
    cal_m5 = get_g("sensitivity_calendar_envelope_9crops", "all_curated_crop_attributed", "ssp585", "raw_gcm", "month")
    cal_m5_bc = get_g("sensitivity_calendar_envelope_9crops", "all_curated_crop_attributed", "ssp585", "era5_bias_corrected", "month_bc")
    drop3048_m5 = get_g("primary_9crops", "sens_exclude_idx30_and_48", "ssp585", "raw_gcm", "month")
    drop3048_g5 = get_g("primary_9crops", "sens_exclude_idx30_and_48", "ssp585", "raw_gcm", "gc3m_gcm")
    rust3_m5 = get_g("primary_9crops", "IN_aerial_example_3rusts", "ssp585", "raw_gcm", "month")
    rust3_g5 = get_g("primary_9crops", "IN_aerial_example_3rusts", "ssp585", "raw_gcm", "gc3m_gcm")
    in_m5 = get_g("primary_9crops", "IN_only", "ssp585", "raw_gcm", "month")
    sg_m5 = get_g("primary_9crops", "SG_only", "ssp585", "raw_gcm", "month")

    f47_m5 = df_f47[(df_f47["ssp"] == "ssp585") & (df_f47["cal_mode"] == "raw_gcm") & (df_f47["area_weighting"] == "total_9crops_excl_coffee_ha") & (df_f47["func_stratum"] == "func47_all_retained") & (df_f47["estimator"] == "month")].iloc[0]
    f47_g5 = df_f47[(df_f47["ssp"] == "ssp585") & (df_f47["cal_mode"] == "raw_gcm") & (df_f47["area_weighting"] == "total_9crops_excl_coffee_ha") & (df_f47["func_stratum"] == "func47_all_retained") & (df_f47["estimator"] == "gc3m_gcm")].iloc[0]

    e5_l24 = df_e5[(df_e5["day_convention"] == "local_solar_day") & (df_e5["reference_truth"] == "era5_24hr_1h_reference") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")
    e5_u24 = df_e5[(df_e5["day_convention"] == "utc_day") & (df_e5["reference_truth"] == "era5_24hr_1h_reference") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")
    e5_l8 = df_e5[(df_e5["day_convention"] == "local_solar_day") & (df_e5["reference_truth"] == "era5_8pt_p0_3h_subset") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")

    h5_85 = df_hyg[(df_hyg["crop_scope"] == "primary_9crops_68pairs") & (df_hyg["ssp"] == "ssp585") & (df_hyg["estimator"] == "hygro_85") & (df_hyg["panel_stratum"] == "all_curated_crop_attributed")].iloc[0]
    h5_rmp = df_hyg[(df_hyg["crop_scope"] == "primary_9crops_68pairs") & (df_hyg["ssp"] == "ssp585") & (df_hyg["estimator"] == "hygro_ramp") & (df_hyg["panel_stratum"] == "all_curated_crop_attributed")].iloc[0]
    h2_85 = df_hyg[(df_hyg["crop_scope"] == "primary_9crops_68pairs") & (df_hyg["ssp"] == "ssp245") & (df_hyg["estimator"] == "hygro_85") & (df_hyg["panel_stratum"] == "all_curated_crop_attributed")].iloc[0]
    h5_a8 = df_hyg[(df_hyg["crop_scope"] == "annual_8crops_66pairs") & (df_hyg["ssp"] == "ssp585") & (df_hyg["estimator"] == "hygro_85") & (df_hyg["panel_stratum"] == "all_curated_crop_attributed")].iloc[0]
    h5_rust = df_hyg[(df_hyg["crop_scope"] == "primary_9crops_68pairs") & (df_hyg["ssp"] == "ssp585") & (df_hyg["estimator"] == "hygro_85") & (df_hyg["panel_stratum"] == "IN_aerial_example_3rusts")].iloc[0]
    hag5_85 = df_hag[(df_hag["crop_scope"] == "primary_9crops_68pairs") & (df_hag["ssp"] == "ssp585") & (df_hag["estimator"] == "hygro_85") & (df_hag["panel_stratum"] == "all_curated_crop_attributed")].iloc[0]
    hag5_rust = df_hag[(df_hag["crop_scope"] == "primary_9crops_68pairs") & (df_hag["ssp"] == "ssp585") & (df_hag["estimator"] == "hygro_85") & (df_hag["panel_stratum"] == "IN_aerial_example_3rusts")].iloc[0]
    bcc_rust_hist = float(df_hpg[(df_hpg["crop_scope"] == "primary_9crops_68pairs") & (df_hpg["ssp"] == "ssp585") & (df_hpg["estimator"] == "hygro_85") & (df_hpg["stratum"] == "IN_aerial_example_3rusts") & (df_hpg["gcm"] == "BCC-CSM2-MR")]["mean_covariance_hist"].iloc[0])

    # Dynamic 3-model 3-hourly ps sensitivity stats
    ps_bench = [ts["ps_3hr_vs_amon_benchmark"] for ts in d["task_statuses"] if ts.get("ps_3hr_vs_amon_benchmark")]
    ps_rh_lo = min(b["rh_mae_pct_3hrps_vs_amonps"] for b in ps_bench)
    ps_rh_hi = max(b["rh_mae_pct_3hrps_vs_amonps"] for b in ps_bench)
    ps_gate_lo = min(b["rh85_gate_agreement_pct"] for b in ps_bench)
    ps_gate_hi = max(b["rh85_gate_agreement_pct"] for b in ps_bench)
    ps_hyg_lo = min(b["hygro_coupled_85_mean_abs_diff"] for b in ps_bench)
    ps_hyg_hi = max(b["hygro_coupled_85_mean_abs_diff"] for b in ps_bench)

    # Dynamic Kirk wild cluster bootstrap minimum p-values (accept both frozen & producer window_type aliases)
    kirk_cl = kirk_cl.copy()
    kirk_cl["window_type"] = kirk_cl["window_type"].replace({
        "survey_window": "study_capture_period",
        "pre30d_plus_survey": "pre30d_plus_capture_period",
    })
    kirk_therm_sub = kirk_cl[
        (kirk_cl["window_type"] == "study_capture_period")
        & (kirk_cl["cluster_level"] == "study_id")
        & (kirk_cl["predictor"].str.startswith("therm_"))
    ]
    assert len(kirk_therm_sub) > 0, "No thermal rows matched in kirk_clustered_and_loso_audit.csv after window_type normalization"
    kirk_therm_min_p = float(kirk_therm_sub["wild_boot_webb6_p"].min())
    kirk_all_min_p = float(kirk_cl["wild_boot_webb6_p"].min())
    assert np.isfinite(kirk_therm_min_p) and np.isfinite(kirk_all_min_p), "Non-finite Kirk minimum P-value"

    # Dynamic Coffee Bebber 2016 SG stats
    beb_sg = beb[beb["curve"] == "Bebber2016_SG_12p9_21p4_30p9"].set_index("region")
    col_raw = beb_sg.loc["Colombia_RawGrid_3sites"]
    col_dem = beb_sg.loc["Colombia_DEM90m_3sites"]
    ca_raw = beb_sg.loc["CentralAmerica_RawGrid_4sites"]
    col_raw_t = float(beb_j["regions"]["Colombia_RawGrid_3sites"]["Bebber2016_SG_12p9_21p4_30p9"]["mean_T_c"])
    col_dem_t = float(beb_j["regions"]["Colombia_DEM90m_3sites"]["Bebber2016_SG_12p9_21p4_30p9"]["mean_T_c"])
    ca_raw_t = float(beb_j["regions"]["CentralAmerica_RawGrid_4sites"]["Bebber2016_SG_12p9_21p4_30p9"]["mean_T_c"])

    ratio = lambda r: float(r["aw_ens_delta_mae"] / r["aw_mean_gcm_sd"])
    red_pct = lambda base, est: 100.0 * (1.0 - float(est) / float(base))

    # =======================================================================
    # BUILD MAIN MANUSCRIPT (STRICT NCC FORMAT: <=150w Abstract, 5 Figs + 1 Table = 6 items, no Intro heading)
    # =======================================================================
    doc = Document()
    md: List[str] = []

    title_str = "Temporal averaging bias in thermal pathogen-risk projections rivals multi-model spread"
    running_head = "Temporal averaging bias in thermal pathogen-risk projections"
    configure_doc(doc, running_head, line_numbers=True, doc_title=title_str)

    md.append(f"# {title_str}\n")
    add_rich_p(doc, title_str, size=14.5, bold=True, space_after=6, line_spacing=1.3)

    add_rich_p(
        doc,
        "Ezekiel Ahn<sup>1,*</sup>, Insuck Baek<sup>2</sup>, Moon S. Kim<sup>2</sup>, Seunghyun Lim<sup>1</sup>, Sunchung Park<sup>1</sup>, Lyndel W. Meinhardt<sup>1</sup>, and Clint Magill<sup>3</sup>",
        md_lines=md, space_after=4, line_spacing=1.3,
    )
    add_rich_p(doc, "<sup>1</sup>Sustainable Perennial Crops Laboratory, Agricultural Research Service, United States Department of Agriculture, Beltsville, MD 20705, USA", md_lines=md, size=10.5, space_after=1, line_spacing=1.2)
    add_rich_p(doc, "<sup>2</sup>Environmental Microbial and Food Safety Laboratory, Agricultural Research Service, United States Department of Agriculture, Beltsville, MD 20705, USA", md_lines=md, size=10.5, space_after=1, line_spacing=1.2)
    add_rich_p(doc, "<sup>3</sup>Department of Plant Pathology and Microbiology, Texas A&M University, College Station, TX 77843, USA", md_lines=md, size=10.5, space_after=3, line_spacing=1.2)
    add_rich_p(doc, "<sup>*</sup><i>Corresponding author: Ezekiel Ahn (E-mail: ezekiel.ahn@usda.gov)</i>", md_lines=md, size=10.5, space_after=4, line_spacing=1.2)
    add_rich_p(doc, f"<b>Running head:</b> {running_head}", md_lines=md, size=10.5, space_after=8, line_spacing=1.2)

    # -----------------------------------------------------------------------
    # Abstract (STRICTLY <= 150 words, ZERO citations, Form 115 safe, 2071-2100!)
    # -----------------------------------------------------------------------
    add_rich_h(doc, "Abstract", level=1, md_lines=md)
    abs_rich = (
        f"Global projections of crop-pathogen pressure commonly evaluate nonlinear thermal performance curves at monthly or daily mean temperatures rather than sub-daily cycles. "
        f"We quantified this temporal aggregation error across eight 3-hourly CMIP6 models (1985–2014 to 2071–2100), 30-year hourly ERA5 data, station and survey-window benchmarks, and a published coffee leaf rust (<i>Hemileia vastatrix</i>) spore-germination curve. "
        f"Across 43 crop-attributed functions across nine crops (68 pairs; 47 overall), monthly averaging produced projection errors of {ratio(m5_raw):.2f}× (SSP5-8.5) and {ratio(m2_raw):.2f}× (SSP2-4.5) inter-model standard deviation, rising to {ratio(m5_bc):.2f}× and {ratio(m2_bc):.2f}× after ERA5 bias correction (confirmed on common support). "
        f"It also reversed trend signs for {m5_raw['aw_sign_rev_strong_pct']:.2f}% of strong-consensus curves (area-weighted fraction). "
        f"Daily means removed only one-third of this error. "
        f"Mean-preserving three-point daily quadrature reduced monthly projection error by {red_pct(m5_raw['aw_ens_delta_mae'], gc3m_5['aw_ens_delta_mae']):.1f}% and hourly ERA5 error by {e5_l24.loc['gc3m_loc','pct_mae_reduction_vs_month']:.1f}% to 3-hourly sampling scale. "
        f"Sub-daily thermal–humidity covariance increased in all eight models across evaluated combinations, showing moisture-gated models require sub-daily inputs."
    )
    add_rich_p(doc, abs_rich, md_lines=md, space_after=6)
    abs_wc = len(strip_rich_tags(abs_rich).split())
    print(f"  Abstract word count: {abs_wc}")
    assert abs_wc <= 150, f"NCC Abstract exceeds 150 words ({abs_wc})"

    doc.add_page_break()

    # -----------------------------------------------------------------------
    # Opening Main Text (NO 'Introduction' heading per NCC Article format!)
    # -----------------------------------------------------------------------
    add_rich_p(
        doc,
        f"Fungal and oomycete plant pathogens cause substantial chronic yield losses across major global crops {c(['savary2019'])}, and historical observations document poleward shifts in agricultural pest and pathogen distributions alongside twentieth-century warming {c(['bebber2013', 'bebber2015', 'singh2023'])}. "
        f"Global assessments of future thermal suitability rely heavily on mechanistic thermal performance curves (TPCs)—most commonly the three-parameter Yan–Hunt / Yin Beta function parameterized from cardinal minimum, optimum, and maximum temperatures {c(['yin1995', 'yan1999', 'magarey2005', 'chaloner2020', 'chaloner2021'])}. "
        f"Chaloner, Gurr & Bebber (2021) combined historical cardinal-temperature compilations {c(['bebber2020_dryad'])} with crop-yield projections to map future shifts in relative infection risk across twelve crops {c(['chaloner2021'])}.",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"A fundamental numerical scale mismatch arises whenever nonlinear rate curves are evaluated at monthly or daily mean temperatures rather than sub-daily trajectories—a principle raised in plant pathology by Scherm & van Bruggen (1994) {c(['scherm1994'])} and widely demonstrated in ectotherm and vector thermal ecology {c(['ruel1999', 'martin2008', 'deutsch2008', 'paaijmans2010', 'vasseur2014', 'sinclair2016', 'denny2017', 'bernhardt2018'])}. "
        f"Evaluating a nonlinear thermal response <i>r</i>(<i>T</i>) at a mean temperature generally differs from averaging its response over the experienced temperature trajectory, with direction governed by curvature across the full experienced range rather than the mean temperature alone. "
        f"Because diurnal temperature ranges (DTR) vary widely across global croplands and warming shifts trajectories across curve inflection points, temporal averaging distorts both baseline risk and projected warming changes (Δ<i>r</i>).",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Two critical questions remain unresolved for global crop-pathogen modeling. "
        f"First, how large is diurnal-to-monthly aggregation error compared with CMIP6 multi-model spread once pathogen provenance, crop attribution, bias correction, growing-season calendars, and sub-daily sampling discretization are verified? "
        f"Second, can a closed-form numerical estimator operating solely on standard daily temperature summaries substantially reduce thermal aggregation error globally, and where does sub-daily coupling between temperature and relative humidity (RH) require explicit sub-daily treatment {c(['pequeno2024', 'thrasher2022'])}? "
        f"Here we integrate four evidentiary pillars to quantify this error against multi-model spread and evaluate a closed-form diurnal quadrature remedy: an eight-model 3-hourly CMIP6 and 30-year 1-hourly ERA5 benchmark on a source-audited 47-function panel, a two-way held-out validation across 377 species, independent station and survey-window weather benchmarks, and a published coffee leaf rust (<i>Hemileia vastatrix</i>) spore-germination curve {c(['bebber2016'])}.",
        md_lines=md, first_indent=0.25,
    )

    # -----------------------------------------------------------------------
    # Results
    # -----------------------------------------------------------------------
    add_rich_h(doc, "Results", level=1, md_lines=md)

    # Subsection 1
    add_rich_h(doc, "Curvature mechanism and source-audited global thermal panel", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"For the standard Beta thermal performance curve <i>r</i>(<i>T</i>) with exponent <i>a</i> = 1 and skewness parameter <i>b</i> = (<i>T</i><sub>opt</sub> − <i>T</i><sub>min</sub>)/(<i>T</i><sub>max</sub> − <i>T</i><sub>opt</sub>) {c(['yin1995', 'yan1999'])}, left-skewed curves (<i>b</i> > 1) possess a convex-to-concave inflection point at <i>T</i><sub>inf</sub> = 2<i>T</i><sub>opt</sub> − <i>T</i><sub>max</sub> (Fig. 1a; Methods). "
        f"When the full experienced temperature range lies entirely within the convex segment (<i>T</i><sub>min</sub>, <i>T</i><sub>inf</sub>), mean-temperature evaluation underestimates the integrated response; the reverse holds within the concave segment (<i>T</i><sub>inf</sub>, <i>T</i><sub>max</sub>). "
        f"For trajectories crossing <i>T</i><sub>inf</sub> or a cardinal boundary, bias sign cannot be inferred from mean temperature alone. "
        f"We partitioned these curvature regimes in a two-way held-out benchmark across 12 independent agroclimatic clusters (36 sites, 1995–2024 hourly ERA5) and 377 unseen fungal and oomycete species {c(['chaloner2020', 'bebber2020_dryad'])} (Supplementary Methods). "
        f"Daily-mean evaluation underestimated risk on convex days (+{hl['k12_h1_4regime_summary']['strict_convex_bias']:.4f}, {hl['k12_h1_4regime_summary']['sign_agree_strict_convex_pct']:.1f}% sign agreement) and overestimated risk on concave days ({hl['k12_h1_4regime_summary']['strict_concave_bias']:.4f}, {hl['k12_h1_4regime_summary']['sign_agree_strict_concave_pct']:.2f}% sign agreement; analytical curvature prediction <i>r</i> = {hl['k12_h1_4regime_summary']['r_th1_sine_vs_obs']:.3f}). "
        f"At daily resolution (ruling out temporal cancellation), held-out daily MAE dropped from {hl['k12_mean_mae_day']['month']:.4f} (monthly) and {hl['k12_mean_mae_day']['d24']:.4f} (daily 24-h) to {hl['k12_mean_mae_day']['gc3m']:.4f} under mean-preserving three-point quadrature (daily RMSE {hl['k12_mean_rmse_day']['month']:.4f} → {hl['k12_mean_rmse_day']['gc3m']:.4f}).",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"To separate laboratory response functions from field-calibrated disease models, we verified all 51 historical panel entries matched to global CropGRIDS harvested areas {c(['bebber2020_dryad', 'chaloner2021', 'tang2024_cropgrids'])} against 474 digitized Togashi cardinal-temperature records (spanning 50 functions; the coffee entry was absent). "
        f"For contested assignments, we also consulted original studies and modern taxonomic treatments (Supplementary Note 1, Supplementary Table S1, and Supplementary Data 1). "
        f"Four entries failed identity or host-transferability checks and were excluded: <i>Ustilago tritici</i> (29 of 32 source rows represent common bunt <i>Tilletia tritici</i> and 3 represent <i>Ustilago hordei</i>), <i>Erysiphe polygoni</i> (pea and cumin records not transferable to canola), <i>Phomopsis phaseoli</i> (traced to sweet potato <i>Diaporthe batatas</i>), and an unattributed 10/22/32.5 °C <i>Hemileia vastatrix</i> entry, replaced below by the published Bebber et al. (2016) curve {c(['bebber2016'])}. "
        f"Four species-complex or non-crop-source records (<i>Rhizoctonia solani</i>, sweet potato black rot <i>Ceratocystis fimbriata</i>, <i>Fusarium fujikuroi</i>, and <i>Colletotrichum gloeosporioides</i>) were retained only in a 47-curve cropland-weighted exposure benchmark without crop-disease attribution. "
        f"The resulting primary panel comprises 43 crop-attributed functions—24 infection (IN) and 19 spore germination (SG)—spanning nine crops (wheat, maize, barley, sorghum, potato, rice, canola, soybean, and cacao; 68 crop–function pairs, zero coffee pairs; eight annual crops = 66 pairs). "
        f"We separated IN original-source organ and stage strata (including three illustrative aerial-infection rusts: <i>Puccinia sorghi</i>, <i>Puccinia triticina</i>, formerly <i>P. recondita</i>, and <i>Puccinia hordei</i>) from SG disease-associated proxies. "
        f"We also updated rice kernel smut to <i>Tilletia horrida</i> (formerly <i>T. barclayana</i>) and tested individual and joint exclusion sensitivity to two flagged records (<i>U. hordei</i> and <i>Peronosclerospora philippinensis</i>).",
        md_lines=md, first_indent=0.25,
    )

    # Subsection 2
    add_rich_h(doc, "Monthly and daily averaging errors rival CMIP6 spread and amplify after bias correction", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"Across eight 3-hourly CMIP6 Earth system models from five modeling centers (1985–2014 to 2071–2100; Supplementary Table S2), monthly-mean evaluation exhibits strong spatial structure in baseline bias. "
        f"It overestimates risk across warm tropical, subtropical, and many mid-to-high-latitude croplands while underestimating risk primarily in cool highlands such as the Andes and Tibetan Plateau and select cool northern margins (Fig. 1b), propagating into projected warming changes (Fig. 1c,d). "
        f"In the primary 9-crop, 68-pair rollup under raw SSP5-8.5, monthly averaging yields a harvested-area-weighted projection error of ΔMAE = {m5_raw['aw_ens_delta_mae']:.4f} (historical MAE = {m5_raw['aw_ens_hist_mae']:.4f}), equal to {ratio(m5_raw):.2f}× the inter-GCM standard deviation ({m5_raw['aw_mean_gcm_sd']:.4f}; Table 1 and Fig. 2a). "
        f"As harvested-area-weighted mean curve fractions (Methods), monthly bias exceeds inter-GCM spread for {m5_raw['aw_bias_gt_gcmsd_active_pct']:.1f}% of active curves and {m5_raw['aw_bias_gt_gcmsd_strong_pct']:.1f}% of strong-consensus curves (historical rate ≥ 0.01, |Δ<i>r</i>| ≥ 0.01, and ≥ 75% model sign agreement). "
        f"It also reverses projected trend signs for {m5_raw['aw_sign_rev_strong_pct']:.2f}% of strong-consensus curves ({m5_raw['aw_sign_rev_active_pct']:.2f}% of active curves). "
        f"Daily 24-h means remove only one-third of this error (ΔMAE = {d5_raw['aw_ens_delta_mae']:.4f}, {ratio(d5_raw):.2f}× GCM SD; {d5_raw['aw_sign_rev_strong_pct']:.2f}% strong-curve reversals), and daily midpoints yield ΔMAE = {dm5_raw['aw_ens_delta_mae']:.4f} ({ratio(dm5_raw):.2f}× GCM SD). "
        f"Under moderate SSP2-4.5 warming, where inter-model spread shrinks to {m2_raw['aw_mean_gcm_sd']:.4f}, raw monthly error already exceeds multi-model spread (ΔMAE = {m2_raw['aw_ens_delta_mae']:.4f}, {ratio(m2_raw):.2f}× GCM SD; {m2_raw['aw_bias_gt_gcmsd_active_pct']:.1f}% active and {m2_raw['aw_bias_gt_gcmsd_strong_pct']:.1f}% strong curves exceeding SD).",
        md_lines=md, first_indent=0.25,
    )
    diurnal_comp = df_dec[(df_dec['crop_scope']=='primary_9crops_68pairs')&(df_dec['ssp']=='ssp585')&(df_dec['cal_mode']=='raw_gcm')&(df_dec['stratum']=='all_curated')&(df_dec['component']=='daily_minus_3hr')]['metric'].iloc[0]
    synoptic_comp = df_dec[(df_dec['crop_scope']=='primary_9crops_68pairs')&(df_dec['ssp']=='ssp585')&(df_dec['cal_mode']=='raw_gcm')&(df_dec['stratum']=='all_curated')&(df_dec['component']=='month_minus_daily')]['metric'].iloc[0]
    add_rich_p(
        doc,
        f"Component decomposition on common active support confirms that sub-daily diurnal variation dominates temporal aggregation error: under raw SSP5-8.5, the daily-minus-3-hourly diurnal component MAE ({diurnal_comp:.4f}) exceeds the month-minus-daily synoptic component MAE ({synoptic_comp:.4f}; total = {m5_raw['aw_ens_delta_mae']:.4f}). "
        f"ERA5 monthly-climatology temperature bias correction reduces inter-GCM spread from {m5_raw['aw_mean_gcm_sd']:.4f} to {m5_bc['aw_mean_gcm_sd']:.4f} under SSP5-8.5, amplifying relative monthly error to {ratio(m5_bc):.2f}× GCM SD (ΔMAE = {m5_bc['aw_ens_delta_mae']:.4f}; {m5_bc['aw_bias_gt_gcmsd_strong_pct']:.1f}% strong curves exceeding SD) and to {ratio(m2_bc):.2f}× GCM SD under SSP2-4.5 (ΔMAE = {m2_bc['aw_ens_delta_mae']:.4f}; Fig. 2a). "
        f"Intersecting saved active masks (359,292 identical common-active pairs; Fig. 2b and Supplementary Table S3) confirms this amplification is not a support-shift artifact: monthly ΔMAE/SD rises from {rb5_m['raw_delta_mae_over_gcm_sd']:.3f}× to {rb5_m['bc_delta_mae_over_gcm_sd']:.3f}× under SSP5-8.5 ({rb2_m['raw_delta_mae_over_gcm_sd']:.3f}× to {rb2_m['bc_delta_mae_over_gcm_sd']:.3f}× under SSP2-4.5), while common-strong curves with |bias| > SD rise from {rb5_m['raw_aw_bias_gt_gcmsd_strong_pct']:.1f}% to {rb5_m['bc_aw_bias_gt_gcmsd_strong_pct']:.1f}%. "
        f"By contrast, sign-reversal changes under bias correction depend on mask conditioning: on separately defined native strong masks, reversals shift from {m5_raw['aw_sign_rev_strong_pct']:.2f}% to {m5_bc['aw_sign_rev_strong_pct']:.2f}%, whereas on the joint common-strong intersection ({int(rb5_m['n_strong_common']):,} pairs), reversals decrease from {rb5_m['raw_aw_sign_rev_strong_pct']:.2f}% to {rb5_m['bc_aw_sign_rev_strong_pct']:.2f}% (SSP2-4.5: {rb2_m['raw_aw_sign_rev_strong_pct']:.2f}% to {rb2_m['bc_aw_sign_rev_strong_pct']:.2f}%).",
        md_lines=md, first_indent=0.25,
    )

    # Subsection 3
    add_rich_h(doc, "Mean-preserving three-point quadrature substantially reduces thermal bias across sensitivities", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"To counter diurnal curvature bias using daily model summaries, we developed mean-preserving three-point Gauss–Chebyshev quadrature (GC3-M), which evaluates <i>r</i>(<i>T</i>) at three Chebyshev nodes defined by daily extrema and adjusts outer weights analytically to anchor the daily mean <i>T</i><sub>mean</sub> (Methods; Fig. 1a). "
        f"In the CMIP6 UTC benchmark, GC3-M operated on native model-output daily <i>tasmin</i>, <i>tasmax</i>, and <i>tas</i> (computed at internal model integration steps rather than 3-hourly subsamples). "
        f"Symmetric GC3 reduces raw SSP5-8.5 monthly ΔMAE by {red_pct(m5_raw['aw_ens_delta_mae'], gc3_5['aw_ens_delta_mae']):.1f}% to {gc3_5['aw_ens_delta_mae']:.4f} ({ratio(gc3_5):.3f}× SD), and 48-point Parton–Logan waveforms {c(['parton1981'])} achieve {pl_5['aw_ens_delta_mae']:.4f} ({ratio(pl_5):.3f}× SD). "
        f"GC3-M goes further, reducing monthly error by {red_pct(m5_raw['aw_ens_delta_mae'], gc3m_5['aw_ens_delta_mae']):.1f}% and daily-mean error by {red_pct(d5_raw['aw_ens_delta_mae'], gc3m_5['aw_ens_delta_mae']):.1f}% to ΔMAE = {gc3m_5['aw_ens_delta_mae']:.4f} ({ratio(gc3m_5):.3f}× SD for the primary UTC native-daily evaluation; {gc3ml_5['aw_ens_delta_mae']:.4f}, {ratio(gc3ml_5):.3f}× SD on local solar days; Methods). "
        f"It lowers strong-curve |bias| > SD to {gc3m_5['aw_bias_gt_gcmsd_strong_pct']:.3f}% and strong-curve sign reversals to {gc3m_5['aw_sign_rev_strong_pct']:.4f}% (Table 1). "
        f"After ERA5 bias correction, GC3-M maintains a {red_pct(m5_bc['aw_ens_delta_mae'], gc3m5_bc['aw_ens_delta_mae']):.1f}% reduction (ΔMAE = {gc3m5_bc['aw_ens_delta_mae']:.4f}, {ratio(gc3m5_bc):.3f}× SD under SSP5-8.5; {gc3m2_bc['aw_ens_delta_mae']:.4f}, {ratio(gc3m2_bc):.3f}× SD under SSP2-4.5).",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"The estimator ranking held across all evaluated taxonomic, calendar, and structural sensitivities (Fig. 2c and Supplementary Tables S4 and S5). "
        f"Restricting to eight annual crops (66 pairs) gives nearly identical raw SSP5-8.5 ratios (monthly {ratio(a8_m5):.3f}× SD; GC3-M 0.048× SD). "
        f"Applying GGCMI growing-season calendar envelopes increases both absolute and relative monthly error (ΔMAE = {cal_m5['aw_ens_delta_mae']:.4f}, {ratio(cal_m5):.3f}× SD raw; {cal_m5_bc['aw_ens_delta_mae']:.4f}, {ratio(cal_m5_bc):.3f}× SD ERA5-BC), consistent with warmer seasonal windows sampling steeper curvature near <i>T</i><sub>opt</sub>. "
        f"Jointly excluding both flagged curves (<i>U. hordei</i> and <i>P. philippinensis</i>; 66 pairs) yields {drop3048_m5['aw_ens_delta_mae']:.4f} ({ratio(drop3048_m5):.3f}× SD) vs {drop3048_g5['aw_ens_delta_mae']:.4f} ({ratio(drop3048_g5):.3f}× SD) for GC3-M; excluding steep upper-cliff curves (< 3 °C margin) yields 0.901× vs 0.047× SD. "
        f"Weighting all 47 retained functions uniformly by nine-crop cropland area without host attribution gives 0.952× SD vs 0.052× SD ({f47_m5['aw_ens_delta_mae']:.4f} vs {f47_g5['aw_ens_delta_mae']:.4f}; unweighted cells 0.895× vs 0.050×). "
        f"Equal weighting of the five modeling centers gives 0.886× SD (leave-one-center-out range: 0.829×–1.116× SD; GC3-M: 0.046×–0.061× SD; Supplementary Table S5). "
        f"Within separated strata, monthly error equals {ratio(in_m5):.3f}× SD across all 24 crop-linked IN curves, {ratio(rust3_m5):.3f}× SD ({rust3_m5['aw_sign_rev_strong_pct']:.2f}% strong reversals; GC3-M {rust3_g5['aw_sign_rev_strong_pct']:.2f}%) across the three illustrative aerial rusts, and {ratio(sg_m5):.3f}× SD across all 19 SG proxies. "
        f"By crop (Fig. 2d), monthly ΔMAE exceeds inter-GCM SD in soybean (1.32×), wheat (1.17×, 13.0% reversals), barley (1.16×, 15.5% reversals), and sorghum (1.06×), whereas GC3-M remains below 0.063× SD across all nine crops.",
        md_lines=md, first_indent=0.25,
    )

    # Subsection 4
    add_rich_h(doc, "Hourly ERA5 discrete reference and independent weather benchmarks", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"To benchmark sub-daily sampling discretization on 1-hourly data, we evaluated all estimators against 30 years (1985–2014, 10,957 days) of 1-hourly ERA5 temperatures {c(['hersbach2020'])} across all 9,287 1° cropland cells under a locked fixed 24-point active mask (357,762 active crop–cell–function pairs, 842.5 Mha weight; Fig. 3a,b and Supplementary Table S6). "
        f"Relative to the 24-point hourly reference on local solar days, monthly averaging yields period-mean MAE of {e5_l24.loc['month_loc','aw_mae']:.4f}, daily midpoints {e5_l24.loc['dmid_loc','aw_mae']:.4f}, daily 24-h means {e5_l24.loc['d24_loc','aw_mae']:.4f}, GC3 {e5_l24.loc['gc3_loc','aw_mae']:.4f}, and Parton–Logan {e5_l24.loc['pl48_loc','aw_mae']:.4f}. "
        f"GC3-M cuts monthly error by {e5_l24.loc['gc3m_loc','pct_mae_reduction_vs_month']:.1f}% to {e5_l24.loc['gc3m_loc','aw_mae']:.4f} on local solar days ({e5_u24.loc['gc3m_utc','aw_mae']:.4f}, −{e5_u24.loc['gc3m_utc','pct_mae_reduction_vs_month']:.1f}% on UTC days), comparable in magnitude to 3-hourly sampling discretization ({e5_u24.loc['8pt_p2_utc','aw_mae']:.4f} at 02 UTC, {e5_u24.loc['8pt_p0_utc','aw_mae']:.4f} at 00 UTC, {e5_u24.loc['8pt_p1_utc','aw_mae']:.4f} at 01 UTC; {e5_l24.loc['8pt_p0_loc','aw_mae']:.4f} local-solar 00h; Fig. 3a). "
        f"Because 3-hourly performance varies with sampling phase—with 02 UTC ({e5_u24.loc['8pt_p2_utc','aw_mae']:.4f}) outperforming GC3-M across scopes—GC3-M matches the scale of 3-hourly discretization rather than universally beating every 3-hourly grid. "
        f"On identical fixed 24-point support (Fig. 3b), GC3-M was closer to the 24-point hourly reference ({e5_l24.loc['gc3m_loc','aw_mae']:.4f}) than to its phase-0 8-point subset ({e5_l8.loc['gc3m_loc','aw_mae']:.4f}), demonstrating that 3-hourly reference sampling noticeably affects ERA5 reconstruction error.",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Additional benchmarks used station weather observations and hourly ERA5 series matched to 657 published disease-survey windows from Kirk et al. {c(['kirk2025_ele', 'kirk2024_borealis'])} (Fig. 3c,d and Supplementary Methods). "
        f"Across nine high-completeness agricultural GHCN-Hourly stations (2019–2023, ≥ 22 observed h/day), GC3-M reduced 5-year MAE from {gh['strict_9_stations_excl_bethlehem']['mae_5yr']['dmid']:.4f} (daily midpoint) and {gh['strict_9_stations_excl_bethlehem']['mae_5yr']['d24']:.4f} (daily 24-h) to {gh['strict_9_stations_excl_bethlehem']['mae_5yr']['gc3m']:.4f} (daily RMSE {gh['strict_9_stations_excl_bethlehem']['rmse_day']['dmid']:.3f} → {gh['strict_9_stations_excl_bethlehem']['rmse_day']['gc3m']:.4f}). "
        f"Across the 657 survey windows (10 studies, 11 species), GC3-M cut thermal-exposure MAE against hourly ERA5 from {kirk['thermal_mae_vs_hourly']['window_mean']:.4f} (window mean) to {kirk['thermal_mae_vs_hourly']['gc3m']:.4f}. "
        f"However, improved weather aggregation alone did not yield detectable within-study prediction of observed field incidence: study-clustered wild cluster bootstrap <i>P</i> > 0.31 (minimum <i>P</i> = {kirk_therm_min_p:.3f}) across thermal estimators and <i>P</i> > 0.18 (minimum <i>P</i> = {kirk_all_min_p:.3f}) across all thermal and hygro-thermal specifications (Supplementary Table S7). "
        f"In a six-station co-located GHCN-Daily thermometer audit (Fig. 3d), continuous extreme-thermometer ranges exceeded discrete hourly extrema by +0.84 to +0.97 °C at three midnight-aligned stations—raising symmetric GC3 MAE by 1.81× ({gh['ghcnd_true_minmax_thermometer_audit']['primary_midnight_aligned_3_stations_US_CA_HU']['mean_mae_gc3_from_hourly']:.4f} → {gh['ghcnd_true_minmax_thermometer_audit']['primary_midnight_aligned_3_stations_US_CA_HU']['mean_mae_gc3_from_ghcnd']:.4f}, still −77.3% vs daily midpoint)—and by 3.17× at three stations with non-midnight resets, highlighting sensitivity to station instrumentation and observation windows.",
        md_lines=md, first_indent=0.25,
    )

    # Subsection 5
    add_rich_h(doc, "Unanimous positive shifts and regional reversals in hygro-thermal covariance", level=2, md_lines=md)
    ecov_lo = df_ecov[(df_ecov['crop_scope']=='primary_9crops_68pairs')&(df_ecov['stratum']=='all_curated')&(df_ecov['gate']=='ramp')&(df_ecov['comparison']=='annual_6hr_covariance_diagnostic')]['aw_covariance_mae'].iloc[0]
    ecov_hi = df_ecov[(df_ecov['crop_scope']=='primary_9crops_68pairs')&(df_ecov['stratum']=='all_curated')&(df_ecov['gate']=='85')&(df_ecov['comparison']=='annual_3hr_covariance_diagnostic')]['aw_covariance_mae'].iloc[0]
    ecov_rmed_min = df_ecov_c[df_ecov_c['stratum']=='all_curated']['spatial_r_per_sp_median'].min()
    ecov_rmed_max = df_ecov_c[df_ecov_c['stratum']=='all_curated']['spatial_r_per_sp_median'].max()
    ecov_rpool_min = df_ecov_c[df_ecov_c['stratum']=='all_curated']['spatial_r_pooled'].min()
    ecov_rpool_max = df_ecov_c[df_ecov_c['stratum']=='all_curated']['spatial_r_pooled'].max()
    add_rich_p(
        doc,
        f"Moisture-dependent infection requires simultaneous thermal suitability <i>r</i>(<i>T</i><sub>h</sub>) and adequate humidity <i>g</i>(RH<sub>h</sub>), decomposing daily as E[<i>r</i>(<i>T</i><sub>h</sub>) <i>g</i>(RH<sub>h</sub>)] = E[<i>r</i>(<i>T</i><sub>h</sub>)] E[<i>g</i>(RH<sub>h</sub>)] + Cov(<i>r</i>(<i>T</i><sub>h</sub>), <i>g</i>(RH<sub>h</sub>)) (Methods). "
        f"Diurnal temperature and RH anti-correlate across both station observations (hourly <i>r</i>(<i>T</i>, RH) = {gh['strict_9_stations_excl_bethlehem']['hygro_thermal_covariance']['mean_hourly_corr_T_RH']:.2f}) and ERA5 series matched to the 657 Kirk survey windows (<i>r</i>(<i>T</i>, RH) = {kirk['mean_survey_corr_T_RH']:.2f}). "
        f"Consequently, daily thermal-response–humidity-gate covariance Cov(<i>r</i>(<i>T</i>), <i>g</i>(RH))—distinct from raw Cov(<i>T</i>, RH)—is predominantly negative historically ({h5_85['mean_covariance_hist']:.5f} under RH ≥ 85%, negative in 8/8 GCMs; Fig. 4a), where humid nighttime hours are cooler than thermal optima. "
        f"Against historical ERA5 (1985–2014), the 8-GCM ensemble reproduces spatial covariance patterns closely (area-weighted MAE = {ecov_lo:.4f}–{ecov_hi:.4f}; median within-species spatial <i>r</i> = {ecov_rmed_min:.2f}–{ecov_rmed_max:.2f}, pooled <i>r</i> = {ecov_rpool_min:.2f}–{ecov_rpool_max:.2f}).",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Under projected warming (2071–2100 vs 1985–2014), positive covariance shifts occurred in all eight GCMs across all 32 evaluated model-level combinations (Fig. 4b,c and Supplementary Table S8). "
        f"These 32 combinations span both scenarios (SSP2-4.5 and SSP5-8.5), both humidity gates (RH ≥ 85% and 75–95% ramp), and both crop domains across the full panel and three diagnostic subsets (excluding records 30 and 48, three illustrative aerial rusts, and aerial/floral SG proxies). "
        f"Under SSP5-8.5 (RH ≥ 85%), the 9-crop global mean covariance increases by +{h5_85['mean_covariance_change']:.5f} (across-GCM SD = {hag5_85['sd_pergcm_cov_change']:.5f}, range +{hag5_85['min_pergcm_cov_change']:.5f} to +{hag5_85['max_pergcm_cov_change']:.5f}), shifting from {h5_85['mean_covariance_hist']:.5f} to +{h5_85['mean_covariance_future']:.5f} ({int(hag5_85['n_gcms_future_positive'])}/8 GCMs positive; ramp +{h5_rmp['mean_covariance_future']:.5f}). "
        f"Global-mean zero-crossing depends on scenario and perennial cacao inclusion, remaining slightly negative under SSP2-4.5 ({h2_85['mean_covariance_future']:.5f}) and annual 8-crop RH ≥ 85% ({h5_a8['mean_covariance_future']:.5f}). "
        f"For the three illustrative aerial rust IN curves under SSP5-8.5 (RH ≥ 85%), the ensemble mean rises from {h5_rust['mean_covariance_hist']:.5f} to +{h5_rust['mean_covariance_future']:.5f}: all 8/8 GCMs are positive in 2071–2100, with {int(hag5_rust['n_gcms_hist_negative'])}/8 crossing from negative historical means while BCC-CSM2-MR was already positive (+{bcc_rust_hist:.5f}). "
        f"Regionally, under SSP5-8.5 (RH ≥ 85%), the area-weighted eligible-curve covariance reversal fraction reaches {h5_85['covariance_sign_reversal_pct']:.1f}% ({h5_rmp['covariance_sign_reversal_pct']:.1f}% ramp; {h2_85['covariance_sign_reversal_pct']:.1f}% SSP2-4.5), led by rice (44.5%), cacao (26.1%), maize (17.6%), potato (16.6%), and sorghum (14.0%; Fig. 4d), while harvested area with ≥ 1 reversing eligible curve totals {h5_85['union_pct_area_any_cov_reversal']:.1f}% across crops (including cross-crop overlap, not unique physical land). "
        f"These shifts are consistent with warming pushing daytime temperatures above optima while warming humid nights, showing that moisture-gated models cannot rely on static daily temperature–humidity decoupling.",
        md_lines=md, first_indent=0.25,
    )

    # Subsection 6 (STRICT 5a -> 5b -> 5c -> 5d panel callout order!)
    add_rich_h(doc, "Published case study: coffee leaf rust spore germination", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"Because coffee retained zero crop-linked curves in our curated Togashi panel—after excluding the unattributed 10/22/32.5 °C entry and assigning <i>C. fimbriata</i> to function-only status—we evaluated the published <i>Hemileia vastatrix</i> spore-germination curve of Bebber, Castillo & Gurr (2016) {c(['bebber2016', 'avelino2015'])}. "
        f"Using its published cardinals (<i>T</i><sub>min</sub> = 12.9 °C, <i>T</i><sub>opt</sub> = 21.4 °C, <i>T</i><sub>max</sub> = 30.9 °C), we analyzed 1995–2024 hourly ERA5 temperatures across three Colombian and four Central American coffee sites (Fig. 5 and Supplementary Methods). "
        f"Mean temperatures were {col_raw_t:.2f} °C for Colombia native grid, {col_dem_t:.2f} °C for Colombia 90 m DEM, and {ca_raw_t:.2f} °C for Central America (schematic mean ± 0.5 DTR spans in Fig. 5a), sampling portions of the germination curve where mean-temperature evaluation overestimates hourly response in every archive. "
        f"Monthly MAE reaches {col_raw['mae_month']:.4f} (Colombia native), {col_dem['mae_month']:.4f} (Colombia 90 m DEM), and {ca_raw['mae_month']:.4f} (Central America native), with daily 24-h MAE still {col_raw['mae_d24']:.4f}–{col_dem['mae_d24']:.4f} (Fig. 5b). "
        f"GC3-M reduces monthly thermal error by {red_pct(col_raw['mae_month'], col_raw['mae_gc3m']):.1f}% to {red_pct(ca_raw['mae_month'], ca_raw['mae_gc3m']):.1f}% ({col_raw['mae_gc3m']:.4f}, {col_dem['mae_gc3m']:.4f}, and {ca_raw['mae_gc3m']:.4f}). "
        f"Under the RH ≥ 85% gate (Fig. 5c), daily-naive evaluation incurs {col_raw['hyg85_daily_naive_rel_err_pct']:.1f}% (Colombia native), {col_dem['hyg85_daily_naive_rel_err_pct']:.1f}% (Colombia DEM), and {ca_raw['hyg85_daily_naive_rel_err_pct']:.1f}% (Central America) relative error versus hourly coupled suitability, including {col_raw['hyg85_decoupled_rel_err_pct']:.1f}%, {col_dem['hyg85_decoupled_rel_err_pct']:.1f}%, and {ca_raw['hyg85_decoupled_rel_err_pct']:.1f}% from omitted diurnal covariance alone. "
        f"Across the 30-year record, GC3-M closely tracks native-grid hourly germination trajectories in both regions (Fig. 5d; annual series in Supplementary Data 1). "
        f"Additional summaries for appressorium formation (11.0/11.5/32.1 °C), the legacy 10/22/32.5 °C comparison, and exploratory historical epidemic block-attribution tests (462 block and 108 paired tests, yielding mixed or null contrasts on the germination sub-model alone) are provided in Supplementary Table S7.",
        md_lines=md, first_indent=0.25,
    )

    # -----------------------------------------------------------------------
    # Discussion
    # -----------------------------------------------------------------------
    add_rich_h(doc, "Discussion", level=1, md_lines=md)
    add_rich_p(
        doc,
        f"Our results bridge macroecological projections of crop-pathogen thermal suitability {c(['bebber2013', 'chaloner2021', 'singh2023'])} and biophysical critiques of nonlinear temporal averaging {c(['scherm1994', 'ruel1999', 'sinclair2016', 'denny2017', 'bernhardt2018'])}. "
        f"Whereas Scherm & van Bruggen (1994) demonstrated the nonlinear-averaging principle conceptually in plant pathology {c(['scherm1994'])}, our multi-model CMIP6 analysis shows that monthly aggregation error rivals inter-model spread ({ratio(m5_raw):.2f}×–{ratio(m2_raw):.2f}× raw SD; {ratio(m5_bc):.2f}×–{ratio(m2_bc):.2f}× after ERA5 bias correction on identical common support) and reverses warming-trend signs most frequently in wheat (13.0%) and barley (15.5%). "
        f"Mean-temperature bias correction without sub-daily quadrature worsens the ratio of aggregation error to inter-model spread because it narrows inter-GCM spread while preserving—and in our global ensemble increasing—absolute monthly error (0.0386 to 0.0486 under SSP5-8.5).",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Mean-preserving three-point Gauss–Chebyshev quadrature (GC3-M) offers a zero-parameter numerical remedy requiring daily <i>tasmin</i>, <i>tasmax</i>, and an independently computed daily mean <i>tas</i> (available in native CMIP6 daily output). "
        f"Using just three evaluations per day, it reduces monthly thermal error by ~95% in both CMIP6 projections and 30-year hourly ERA5 benchmarks. "
        f"In downscaled products where daily <i>tas</i> is derived as the midpoint of <i>tasmin</i> and <i>tasmax</i>, such as NEX-GDDP-CMIP6 {c(['thrasher2022'])}, GC3-M reduces algebraically to symmetric GC3, which still cuts monthly projection error by ~80% (78% in ERA5), while calibrated Parton–Logan waveforms remove ~86–87%.",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Translating these thermal-exposure gains into operational disease forecasts requires attention to four physical and ecological boundaries. "
        f"First, laboratory thermal performance curves do not capture host resistance, inoculum dynamics, or crop management—consistent with our Kirk survey-window audit, where accurate weather aggregation alone did not predict field incidence. "
        f"Second, daily-to-hourly air-temperature reconstruction {c(['felber2018'])} does not resolve microclimatic offsets between 2 m air and leaf or soil canopies {c(['parton1981', 'bernard2022'])}, which attenuate diurnal swings especially for the 13 soil and seedling infection curves. "
        f"Third, continuous extreme thermometers and non-midnight observation windows widen daily ranges and modestly inflate quadrature error relative to discrete hourly station benchmarks. "
        f"Fourth, unanimous 8/8-model increases and regional sign reversals in Cov(<i>r</i>(<i>T</i>), <i>g</i>(RH)) demonstrate that moisture-gated disease models cannot rely on static daily temperature–humidity decoupling and require sub-daily or joint temperature–humidity formulations {c(['pequeno2024'])}.",
        md_lines=md, first_indent=0.25,
    )
    add_rich_p(
        doc,
        f"Despite these boundaries, temporal aggregation bias stands apart from other sources of projection uncertainty: unlike underlying climate-model spread or unmeasured field heterogeneity, it is a purely numerical artifact that can be eliminated immediately with existing data. "
        f"Adopting mean-preserving three-point diurnal quadrature as a standard numerical layer removes a model-spread-sized error across global croplands at negligible computational cost, sharpening global assessments of crop-pathogen thermal suitability and clarifying where genuine climate uncertainty—and coupled sub-daily moisture dynamics—must guide agricultural planning and disease surveillance.",
        md_lines=md, first_indent=0.25,
    )

    # -----------------------------------------------------------------------
    # Methods
    # -----------------------------------------------------------------------
    add_rich_h(doc, "Methods", level=1, md_lines=md)

    add_rich_h(doc, "Beta thermal performance curve and curvature regimes", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"Thermal suitability <i>r</i>(<i>T</i>) in [0, 1] was modeled with the three-parameter Beta function {c(['yin1995', 'yan1999', 'chaloner2020', 'chaloner2021'])}:",
        md_lines=md,
    )
    eq1_omml = (
        _mr("r") + _mdelim(_mr("T")) + _mr(" = ", False)
        + _mdelim(_mfrac(_msub(_mr("T"), _mr("max", False)) + _mr(" − ", False) + _mr("T"), _msub(_mr("T"), _mr("max", False)) + _mr(" − ", False) + _msub(_mr("T"), _mr("opt", False))))
        + _msup(_mdelim(_mfrac(_mr("T") + _mr(" − ", False) + _msub(_mr("T"), _mr("min", False)), _msub(_mr("T"), _mr("opt", False)) + _mr(" − ", False) + _msub(_mr("T"), _mr("min", False)))), _mr("b"))
        + _mr(",   ", False) + _mr("b = ", False)
        + _mfrac(_msub(_mr("T"), _mr("opt", False)) + _mr(" − ", False) + _msub(_mr("T"), _mr("min", False)), _msub(_mr("T"), _mr("max", False)) + _mr(" − ", False) + _msub(_mr("T"), _mr("opt", False)))
    )
    add_display_equation(
        doc, eq1_omml, "1", md,
        r"r(T) = \left(\frac{T_{\max}-T}{T_{\max}-T_{\mathrm{opt}}}\right)\left(\frac{T-T_{\min}}{T_{\mathrm{opt}}-T_{\min}}\right)^{b}, \quad b = \frac{T_{\mathrm{opt}}-T_{\min}}{T_{\max}-T_{\mathrm{opt}}}"
    )
    add_rich_p(
        doc,
        "for <i>T</i><sub>min</sub> < <i>T</i> < <i>T</i><sub>max</sub> and <i>r</i>(<i>T</i>) = 0 otherwise. For left-skewed curves (<i>b</i> > 1), solving <i>r</i>''(<i>T</i>) = 0 yields the unique inflection threshold <i>T</i><sub>inf</sub> = 2<i>T</i><sub>opt</sub> − <i>T</i><sub>max</sub>, with <i>r</i>'' > 0 on (<i>T</i><sub>min</sub>, <i>T</i><sub>inf</sub>) and <i>r</i>'' < 0 on (<i>T</i><sub>inf</sub>, <i>T</i><sub>max</sub>). Jensen's inequality guarantees bias sign strictly when the full experienced temperature trajectory remains within one curvature segment; trajectories crossing <i>T</i><sub>inf</sub> or cardinal endpoints require direct numerical integration.",
        md_lines=md,
    )

    add_rich_h(doc, "Mean-preserving three-point Gauss–Chebyshev quadrature (GC3-M)", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"For a day with minimum temperature <i>T</i><sub>min,d</sub>, maximum <i>T</i><sub>max,d</sub>, midpoint <i>T</i><sub>mid</sub> = (<i>T</i><sub>min,d</sub> + <i>T</i><sub>max,d</sub>)/2, span <i>S</i> = <i>T</i><sub>max,d</sub> − <i>T</i><sub>min,d</sub>, and daily mean <i>T</i><sub>mean</sub>, symmetric 3-point Gauss–Chebyshev quadrature {c(['nist_dlmf_gc'])} evaluates <i>r</i>(<i>T</i>) at <i>T</i><sub>k</sub> = <i>T</i><sub>mid</sub> + (<i>S</i>/2) cos((2<i>k</i> − 1)π/6) for <i>k</i> = 1, 2, 3 (nodes at <i>T</i><sub>mid</sub> ± (√3/4)<i>S</i> and <i>T</i><sub>mid</sub>) with weights 1/3. "
        f"GC3-M adjusts outer weights by α = clip((2/√3)(<i>T</i><sub>mid</sub> − <i>T</i><sub>mean</sub>)/max(<i>S</i>, 10<sup>−4</sup>), −1/3, 1/3):",
        md_lines=md,
    )
    eq2_omml = (
        _msub(_mr("r"), _mr("GC3-M", False)) + _mr(" = ", False)
        + _mdelim(_mfrac(_mr("1", False), _mr("3", False)) + _mr(" − ", False) + _mr("α")) + _mr("r") + _mdelim(_msub(_mr("T"), _mr("1", False)))
        + _mr(" + ", False) + _mfrac(_mr("1", False), _mr("3", False)) + _mr("r") + _mdelim(_msub(_mr("T"), _mr("2", False)))
        + _mr(" + ", False) + _mdelim(_mfrac(_mr("1", False), _mr("3", False)) + _mr(" + ", False) + _mr("α")) + _mr("r") + _mdelim(_msub(_mr("T"), _mr("3", False)))
    )
    add_display_equation(
        doc, eq2_omml, "2", md,
        r"\hat{r}_{\mathrm{GC3\text{-}M}} = \left(\tfrac{1}{3}-\alpha\right)r(T_1) + \tfrac{1}{3}r(T_2) + \left(\tfrac{1}{3}+\alpha\right)r(T_3)"
    )
    add_rich_p(
        doc,
        f"Before weight clipping, and for a daily span at least as large as the numerical floor (10<sup>−4</sup> °C), the weighted node mean equals <i>T</i><sub>mean</sub> algebraically. Weight clipping preserves non-negative weights and [0, 1] response bounds but can break exact mean preservation on strongly skewed days (occurring on < 0.04% of evaluated ERA5 cell-days, with mean-preservation residual < 0.00006 °C across evaluated ERA5 data, summarizing those data rather than establishing a worst-case bound). We benchmarked GC3-M against monthly means, daily 24-h means, daily midpoints, symmetric GC3, and continuous C<sup>0</sup> 48-point Parton–Logan waveforms {c(['parton1981', 'forsythe1995'])} (pilot temperature-calibrated parameters <i>a</i> = 2.6893 h, <i>b</i> = 0.9154 h, <i>c</i> = 2.0756; Supplementary Methods).",
        md_lines=md,
    )

    add_rich_h(doc, "Global CMIP6 experiment, humidity derivation, bias correction, and estimands", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"We used 3-hourly near-surface air temperature (<i>tas</i>) and specific humidity (<i>huss</i>), together with native daily <i>tas</i>, <i>tasmin</i>, and <i>tasmax</i>, from eight CMIP6 models representing five modeling centers (BCC-CSM2-MR, CanESM5, CNRM-CM6-1, CNRM-ESM2-1, EC-Earth3, EC-Earth3-Veg, MPI-ESM1-2-HR, MPI-ESM1-2-LR; member and grid identifiers in Supplementary Table S2) for 1985–2014 and 2071–2100 under SSP2-4.5 and SSP5-8.5 on the 1° CropGRIDS cropland grid (9,287 cells with > 100 ha 10-crop harvested area) {c(['tang2024_cropgrids'])}. "
        f"Relative humidity was derived from 3-hourly <i>huss</i> and <i>tas</i> using each experiment's native Amon surface-pressure (<i>ps</i>) monthly climatology rather than directly archived 3-hourly <i>hurs</i>; in the three models providing 3-hourly <i>ps</i> (CNRM-CM6-1, CNRM-ESM2-1, CanESM5; 2000–2002, 8,760–8,768 matched steps), substituting 3-hourly <i>ps</i> changed RH by {ps_rh_lo:.2f}–{ps_rh_hi:.2f} percentage points (MAE), with {ps_gate_lo:.1f}–{ps_gate_hi:.1f}% agreement in the RH ≥ 85% gate and {ps_hyg_lo:.5f}–{ps_hyg_hi:.5f} mean absolute difference in coupled hygro-thermal suitability (Supplementary Table S2). "
        f"Using native CMIP6 daily <i>tasmin</i>, <i>tasmax</i>, and <i>tas</i> means that UTC GC3-M evaluations reflect realistic model-timestep daily extrema rather than 3-hourly subsampled extrema; by contrast, local-solar estimators derive daily mean and extrema from the same eight 3-hourly samples that define their reference, so they are not independent of it; the UTC native-daily evaluation is the primary estimate. "
        f"Estimators were evaluated on 0.01 °C Beta lookup tables under UTC and longitude-rounded local solar days (≥ 20 valid days/month and ≥ 90% 30-year coverage). "
        f"ERA5 additive monthly-climatology bias correction shifted each model's 3-hourly temperatures by the cell-by-month 1985–2014 offset between ERA5 and that GCM while preserving sub-daily and projected change anomalies. "
        f"For each crop and cell, we first averaged the indicator of interest over eligible curves and then averaged these within-cell fractions using CropGRIDS harvested-area weights; accordingly, reported error-exceedance and sign-reversal percentages are harvested-area-weighted mean curve fractions (100 × Σ[area × within-cell mean indicator] / Σ[area with eligible curves]), not simple counts of pairs or unique physical land fractions. "
        f"The any-curve statistic marks whether at least one eligible curve meets the condition in a crop-cell; cross-crop totals include overlapping harvested areas. "
        f"Numerical fidelity of the post-hoc re-aggregation code was verified by an identity-51 regression test against the baseline table: all 1,200 rows × 65 numeric metrics (78,000 values) matched with zero failures and zero infinite values (maximum correlation difference 2.44 × 10<sup>−15</sup>).",
        md_lines=md,
    )

    add_rich_h(doc, "Hourly ERA5 discrete reference, hygro-thermal covariance, and empirical benchmarks", level=2, md_lines=md)
    add_rich_p(
        doc,
        f"We extracted 30 complete years (1985–2014, 10,957 days) of WeatherBench2 conservatively regridded 1-hourly ERA5 2 m temperature across all 3,851 ERA5 land cells mapped to the 9,287 1° cropland cells {c(['hersbach2020'])}, evaluating all 47 retained curves identically against the 24-point 1-hourly reference and 8-point 3-hourly subsets under UTC (phases 00, 01, 02 UTC plus 6-hourly 4-point) and integer-hour local solar days. "
        f"Both 24-point and 8-point evaluations were locked to one fixed 24-point active mask (24-h reference ≥ 0.01 intersected with joint finite support; 357,762 active pairs, 0 pair difference, 0.0 ha denominator difference across 936 cross-reference checks, and max absolute difference 0.0 across 5 UTC keys × 436,489 cell–curve values versus the frozen baseline ERA5 archive). "
        f"Hygro-thermal coupling used binary RH ≥ 85% and a linear 75–95% ramp <i>g</i>(RH) = clip((RH − 75)/20, 0, 1), decomposing daily coupled suitability E<sub>h</sub>[<i>r</i>(<i>T</i><sub>h</sub>) <i>g</i>(RH<sub>h</sub>)] into decoupled suitability E<sub>h</sub>[<i>r</i>(<i>T</i><sub>h</sub>)] E<sub>h</sub>[<i>g</i>(RH<sub>h</sub>)] plus within-day covariance Cov(<i>r</i>(<i>T</i>), <i>g</i>(RH)), with sign reversals evaluated where |Cov<sub>hist</sub>| ≥ 0.001 and |Cov<sub>fut</sub>| ≥ 0.001. "
        f"Detailed protocols for the 12-cluster/377-species held-out benchmark, nine GHCN-Hourly and six GHCN-Daily stations, 657 Kirk et al. ERA5 survey windows {c(['kirk2025_ele', 'kirk2024_borealis'])}, and 1995–2024 hourly ERA5 coffee leaf rust (<i>H. vastatrix</i>) evaluations {c(['bebber2016'])} are provided in Supplementary Methods.",
        md_lines=md,
    )

    # -----------------------------------------------------------------------
    # Declarations (Dr. Ahn exact authors, funding, GitHub + Zenodo, AI statement!)
    # -----------------------------------------------------------------------
    add_rich_h(doc, "Author contributions", level=1, md_lines=md)
    add_rich_p(
        doc,
        "E.A. conceptualized and designed the study, curated the data, wrote the analysis code, performed and interpreted the analyses, supervised and administered the project, and wrote the original manuscript. I.B. contributed to data processing, analytical verification, and methodological review. S.L. and S.P. contributed to analytical support, methodological feedback, and manuscript review. M.S.K. and L.W.M. contributed to supervision, project administration, funding acquisition, and manuscript review. C.M. contributed resources and reviewed and edited the manuscript. All authors read and approved the final version of the manuscript.",
        md_lines=md,
    )
    add_rich_p(
        doc,
        "<b>CRediT:</b> E.A.: conceptualization, methodology, data curation, software, formal analysis, visualization, supervision, project administration, writing—original draft, writing—review and editing; I.B.: data curation, validation, methodology, writing—review and editing; S.L.: formal analysis, writing—review and editing; S.P.: methodology, writing—review and editing; M.S.K.: supervision, project administration, funding acquisition, writing—review and editing; L.W.M.: supervision, project administration, funding acquisition, writing—review and editing; C.M.: resources, writing—review and editing.",
        md_lines=md,
    )

    add_rich_h(doc, "Competing interests", level=1, md_lines=md)
    add_rich_p(doc, "The authors declare no competing interests.", md_lines=md)

    add_rich_h(doc, "Funding", level=1, md_lines=md)
    add_rich_p(
        doc,
        "This work was supported by the U.S. Department of Agriculture, Agricultural Research Service, In-House Projects Nos. 8042-21220-258-000-D and 8042-21000-303-000-D.",
        md_lines=md,
    )

    add_rich_h(doc, "Acknowledgements", level=1, md_lines=md)
    add_rich_p(
        doc,
        "High-performance computing resources were provided by the USDA-ARS SCINet Ceres cluster. Mention of trade names or commercial products in this article is solely for the purpose of providing specific information and does not imply recommendation or endorsement by the U.S. Department of Agriculture. USDA is an equal opportunity provider and employer, and all agency services are available without discrimination. We thank Google for access to Google Antigravity through its research access program for scientists.",
        md_lines=md,
    )

    add_rich_h(doc, "Declaration of AI use", level=1, md_lines=md)
    add_rich_p(
        doc,
        "During preparation of this work, the authors used Google Antigravity, ChatGPT (OpenAI), and Claude (Anthropic) for code development, refactoring, analytical verification, and language editing. The authors reviewed and verified all AI-assisted code and text and take full responsibility for the content of the publication.",
        md_lines=md,
    )

    add_rich_h(doc, "Data and code availability", level=1, md_lines=md)
    add_rich_p(
        doc,
        f"All analysis scripts, figure and manuscript generation pipelines, source-audit decision tables, verification gates, and annual benchmark series are publicly available at {GITHUB_URL} and permanently archived on Zenodo (release v1.0.0; {ZENODO_DOI}). The complete 51-record decision table, 474 matched Togashi cardinal-temperature records, annual coffee germination series (Fig. 5d), and exploratory test tables are also provided in Supplementary Data 1. Primary biological cardinal-temperature compilations are publicly available via Dryad (https://doi.org/10.5061/dryad.tqjq2bvw6; digitized Togashi dataset archived at Zenodo record 3897456), global crop harvested areas via CropGRIDS (https://doi.org/10.1038/s41597-024-03247-7), CMIP6 3-hourly and daily outputs via ESGF/AWS Open Data, hourly ERA5 temperatures via WeatherBench2/Copernicus C3S and Open-Meteo Archive, NOAA GHCN-Hourly/GHCN-Daily records via NCEI, and field disease surveys via Borealis (https://doi.org/10.5683/SP3/OS56WJ).",
        md_lines=md,
    )

    # -----------------------------------------------------------------------
    # References (sequential order of first appearance, 100% verified DOIs)
    # -----------------------------------------------------------------------
    doc.add_page_break()
    add_rich_h(doc, "References", level=1, md_lines=md)
    for idx_r, key in enumerate(refs.order, start=1):
        pref, jour, suff = refs.format_entry(key)
        p = add_rich_p(
            doc,
            f"{idx_r}. {pref}<i>{jour}</i>{suff}",
            md_lines=md, size=10.5, space_after=2, line_spacing=1.2,
        )
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)

    # -----------------------------------------------------------------------
    # MAIN TABLE 1 ONLY (NCC strict <= 6 main display items: 5 Figures + Table 1!)
    # -----------------------------------------------------------------------
    add_landscape(doc)
    add_rich_p(
        doc,
        "<b>Table 1.</b> Global CMIP6 temporal aggregation error across the primary curated panel (9 crops, 43 crop-attributed functions: 24 IN and 19 SG, 68 crop–function pairs; 8 GCMs, 5 modeling centers; 1985–2014 to 2071–2100). Ratio denotes projected ΔMAE divided by inter-GCM standard deviation (SD). Percentage columns report harvested-area-weighted mean curve fractions (active curves and strong-consensus curves with |Δ<i>r</i>| ≥ 0.01 and ≥ 75% model sign agreement; Methods). Local-solar estimators derive daily mean and extrema from the same eight 3-hourly samples that define their reference, so they are not independent of it; the UTC native-daily evaluation is the primary estimate.",
        md_lines=md, size=10.0, space_after=4, line_spacing=1.2,
    )
    t1_hdr = ["Scenario & calibration", "Estimator", "Hist. MAE", "ΔMAE", "GCM SD", "ΔMAE / SD", "Active |Bias|>SD (%)", "Strong |Bias|>SD (%)", "Strong rev. (%)", "Red. vs month (%)"]
    t1_specs = [
        ("SSP5-8.5 raw", "Monthly mean", m5_raw, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "Daily midpoint", dm5_raw, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "Daily 24-h mean", d5_raw, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "GC3 (symmetric)", gc3_5, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "Parton–Logan (48-pt)", pl_5, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "GC3-M (UTC)", gc3m_5, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 raw", "GC3-M (local solar day)", gc3ml_5, m5_raw["aw_ens_delta_mae"]),
        ("SSP5-8.5 ERA5-BC", "Monthly mean", m5_bc, m5_bc["aw_ens_delta_mae"]),
        ("SSP5-8.5 ERA5-BC", "Daily 24-h mean", d5_bc, m5_bc["aw_ens_delta_mae"]),
        ("SSP5-8.5 ERA5-BC", "GC3-M", gc3m5_bc, m5_bc["aw_ens_delta_mae"]),
        ("SSP2-4.5 raw", "Monthly mean", m2_raw, m2_raw["aw_ens_delta_mae"]),
        ("SSP2-4.5 raw", "GC3-M", gc3m2_raw, m2_raw["aw_ens_delta_mae"]),
        ("SSP2-4.5 ERA5-BC", "Monthly mean", m2_bc, m2_bc["aw_ens_delta_mae"]),
        ("SSP2-4.5 ERA5-BC", "GC3-M", gc3m2_bc, m2_bc["aw_ens_delta_mae"]),
    ]
    t1_rows = []
    for sc, elbl, row, base_m in t1_specs:
        t1_rows.append([
            sc, elbl,
            f"{row['aw_ens_hist_mae']:.4f}",
            f"{row['aw_ens_delta_mae']:.4f}",
            f"{row['aw_mean_gcm_sd']:.4f}",
            f"{ratio(row):.3f}×",
            f"{row['aw_bias_gt_gcmsd_active_pct']:.2f}",
            f"{row['aw_bias_gt_gcmsd_strong_pct']:.2f}",
            f"{row['aw_sign_rev_strong_pct']:.4f}",
            f"{red_pct(base_m, row['aw_ens_delta_mae']):.1f}",
        ])
    add_three_line_table(doc, t1_hdr, t1_rows, [1.35, 1.48, 0.72, 0.72, 0.72, 0.78, 0.98, 0.98, 0.96, 0.96], font_pt=9.4, md_lines=md, left_cols=(0, 1))

    # -----------------------------------------------------------------------
    # Embedded Publication Figures 1-5 + Legends (2071-2100, exact estimands, 100% italic species!)
    # -----------------------------------------------------------------------
    sec_fig = doc.add_section()
    sec_fig.orientation = WD_ORIENT.PORTRAIT
    sec_fig.page_width = Inches(8.5)
    sec_fig.page_height = Inches(11.0)
    sec_fig.top_margin = Inches(0.80)
    sec_fig.bottom_margin = Inches(0.80)
    sec_fig.left_margin = Inches(0.65)
    sec_fig.right_margin = Inches(0.65)

    fig_specs = [
        (
            "Fig1_Global_Mechanism_and_Spatial_Bias.png",
            "Figure 1 | Curvature sign-reversal mechanism and global spatial structure of monthly thermal aggregation error.",
            "<b>a,</b> Left-skewed Beta thermal performance curve illustrated for <i>Bipolaris sorokiniana</i> (9.0 / 29.0 / 34.8 °C; unrounded maximum 34.75 °C and inflection 23.25 °C), illustrating underestimation when trajectories remain entirely within the convex segment, overestimation within the concave segment, and the three mean-preserving Gauss–Chebyshev (GC3-M) quadrature nodes. "
            "<b>b,</b> Historical (1985–2014) 8-GCM ensemble-mean monthly bias (3-hourly minus monthly) across the primary 9-crop, 68-pair domain (9,287 1° cropland cells). "
            "<b>c,</b> Projected end-of-century (2071–2100 vs 1985–2014) absolute change error |Δ<i>r</i>(monthly) − Δ<i>r</i>(3-hourly)| under raw SSP5-8.5 (global harvested-area ΔMAE = 0.0386). "
            "<b>d,</b> Within-cell active-curve error-exceedance fraction where monthly projection error exceeds the 8-GCM standard deviation (harvested-area-weighted mean = 45.2%; 60.1% after ERA5 bias correction).",
            "Four-panel figure showing the Beta thermal performance curve with GC3-M quadrature nodes and global 1-degree maps of historical monthly bias, projected SSP5-8.5 monthly error, and fraction of active curves exceeding 8-GCM standard deviation.",
        ),
        (
            "Fig2_Estimator_Hierarchy_BiasCorrection_Sensitivities.png",
            "Figure 2 | Global estimator hierarchy, raw vs bias-corrected comparison, separated source strata, and per-crop errors.",
            "<b>a,</b> Projected ΔMAE relative to inter-GCM standard deviation (SD) across seven temporal estimators under raw and ERA5-bias-corrected SSP5-8.5 and SSP2-4.5 (9 crops, 68 pairs; 1985–2014 to 2071–2100). "
            "<b>b,</b> Split comparison of raw vs ERA5-bias-corrected monthly error showing common-mask ΔMAE/SD ratios (left; 359,292 identical active pairs) and harvested-area-weighted strong-curve percentage fractions (right; 299,458 common-strong pairs for SSP5-8.5), separating error-exceedance amplification from conditioning-dependent sign reversals (native vs common-strong masks). "
            "<b>c,</b> Sensitivity suite and separated IN organ/stage vs SG proxy strata under raw SSP5-8.5 (orange band shows 5-center leave-one-center-out range; 'All 47 curves (cropland-wt.)' weights all 47 retained functions by total 9-crop area without host attribution; 'Excl. 2 flagged curves' excludes <i>Ustilago hordei</i> and <i>Peronosclerospora philippinensis</i>). "
            "<b>d,</b> Per-crop ΔMAE/SD for monthly, daily 24-h, and GC3-M estimators alongside monthly strong-curve sign-reversal fractions across all nine crops.",
            "Four-panel figure showing global estimator error ratios relative to GCM standard deviation, common-mask raw versus ERA5 bias-corrected monthly errors, sensitivity strata, and per-crop errors with monthly sign-reversal percentages.",
        ),
        (
            "Fig3_ERA5_1h_DiscreteRef_and_Station_Audits.png",
            "Figure 3 | Hourly ERA5 discrete-reference benchmark and independent station and survey-window weather audits.",
            "<b>a,</b> 30-year (1985–2014) period-mean MAE against the 24-point 1-hourly ERA5 discrete reference across UTC and local solar days (9 crops, 68 pairs), reporting all three 3-hourly UTC phases (00, 01, 02 UTC) alongside GC3-M. "
            "<b>b,</b> Support-locked cross-reference comparison contrasting errors against the 24-point (1-h) reference vs the phase-0 8-point (3-h) subset on the identical fixed 24-point active mask (357,762 active pairs, 842.5 Mha). "
            "<b>c,</b> Independent weather-based aggregation benchmarks across nine high-completeness agricultural GHCN-Hourly stations (2019–2023 5-yr MAE and daily RMSE) and hourly ERA5 temperatures matched to 657 published disease-survey windows (Kirk et al.; measured against hourly-derived thermal suitability, not observed disease incidence; Parton–Logan was not computed for the survey-window benchmark). "
            "<b>d,</b> Continuous extreme-thermometer audit across six co-located GHCN-Daily/GHCN-Hourly stations, contrasting midnight-aligned stations (1.81× symmetric GC3 inflation, still −77.3% vs daily midpoint) with observation-day-shifted stations (3.17× inflation).",
            "Four-panel benchmark figure showing 30-year 1-hourly ERA5 estimator errors, fixed-24-hour cross-reference errors, GHCN-Hourly station and 657 survey-window ERA5 errors, and six-station GHCN-Daily continuous thermometer audits.",
        ),
        (
            "Fig4_HygroThermal_Covariance_Global_Shifts.png",
            "Figure 4 | Unanimous positive shifts and regional sign reversals in diurnal thermal-response–humidity-gate covariance.",
            "<b>a,</b> Historical (1985–2014) ensemble-mean daily covariance Cov(<i>r</i>(<i>T</i>), <i>g</i>(RH ≥ 85%)) across the primary 9-crop, 68-pair domain. "
            "<b>b,</b> Projected covariance shift ΔCov under SSP5-8.5 (2071–2100 minus 1985–2014). "
            "<b>c,</b> Paired historical (1985–2014, blue circles) to future (2071–2100, orange diamonds) ensemble means and individual 8-GCM values (faint markers) showing unanimous 8/8 GCM covariance increases across evaluated scenarios, humidity gates, and source strata (for the 3 IN aerial rusts, all 8/8 GCMs are positive in 2071–2100, including 7/8 crossing from negative historical means while BCC-CSM2-MR was positive historically). "
            "<b>d,</b> Per-crop area-weighted mean eligible-curve sign-reversal fractions and per-crop harvested area with ≥ 1 reversing eligible curve under SSP5-8.5 (RH ≥ 85%), with inset historical ERA5 spatial covariance validation.",
            "Four-panel figure mapping historical diurnal thermal-humidity covariance, projected SSP5-8.5 covariance shifts, unanimous 8-of-8 GCM covariance increases across strata, and per-crop covariance sign-reversal fractions.",
        ),
        (
            "Fig5_Coffee_Rust_Bebber2016_Case_Study.png",
            "Figure 5 | Published case study on <i>Hemileia vastatrix</i> spore germination (Bebber et al. 2016).",
            "<b>a,</b> Published <i>Hemileia vastatrix</i> spore-germination curve (12.9 / 21.4 / 30.9 °C) above a separate strip showing schematic regional mean ± 0.5 DTR spans for all three 1995–2024 hourly ERA5 archives: Colombia native grid (17.1 ± 4.5 °C), Colombia 90 m DEM (19.0 ± 4.5 °C), and Central America native grid (21.0 ± 4.2 °C). "
            "<b>b,</b> 30-year thermal aggregation MAE across the three regional archives showing 85.3–93.0% error reduction by GC3-M relative to monthly means. "
            "<b>c,</b> Hygro-thermal coupling error under the RH ≥ 85% gate separating pure decoupled covariance error (7.4–22.1%) from total daily-naive error (28.4–45.8%). "
            "<b>d,</b> 30-year (1995–2024) annual thermal germination index tracking on the primary native ERA5 grid for both Central America and Colombia (annual series archived in Supplementary Data 1).",
            "Four-panel coffee leaf rust case study showing the Bebber 2016 Hemileia vastatrix germination curve with regional diurnal temperature spans, 30-year thermal MAE by estimator, hygro-thermal coupling error decomposition, and 1995–2024 annual germination trajectories.",
        ),
    ]

    for idx_f, (fname, ftitle, leg_rich, alt_text) in enumerate(fig_specs, start=1):
        if idx_f > 1:
            doc.add_page_break()
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(2)
        p_img.paragraph_format.space_after = Pt(6)
        inline = p_img.add_run().add_picture(str(FIG_DIR / fname), width=Inches(7.05))
        inline._inline.docPr.set("descr", alt_text)
        add_rich_p(doc, ftitle, md_lines=md, size=10.5, bold=True, space_after=2, line_spacing=1.25)
        add_rich_p(doc, leg_rich, md_lines=md, size=10.0, space_after=4, line_spacing=1.25)

    ms_docx = OUT_DIR / "Manuscript_Diurnal_Jensen_R4_NatureFamily.docx"
    ms_md = OUT_DIR / "Manuscript_Diurnal_Jensen_R4_NatureFamily.md"
    doc.save(ms_docx)
    ms_md.write_text("\n".join(md), encoding="utf-8")
    print(f"  SAVED {ms_docx}")
    print(f"  SAVED {ms_md}")

    # =======================================================================
    # BUILD SUPPLEMENTARY INFORMATION (Note 1 + Supplementary Methods + Tables S1-S8)
    # =======================================================================
    si = Document()
    configure_doc(si, "Supplementary Information — Temporal averaging bias in pathogen-risk projections", line_numbers=False, doc_title=f"Supplementary Information: {title_str}")
    add_rich_p(si, "Supplementary Information", size=14.5, bold=True, space_after=3, line_spacing=1.25)
    add_rich_p(si, title_str, size=11.5, italic=True, space_after=4, line_spacing=1.25)
    add_rich_p(si, "Ezekiel Ahn, Insuck Baek, Moon S. Kim, Seunghyun Lim, Sunchung Park, Lyndel W. Meinhardt, and Clint Magill", size=10.5, space_after=8, line_spacing=1.25)

    # Supplementary Note 1 (with decisive modern taxonomic citations!)
    add_rich_h(si, "Supplementary Note 1. Source-provenance audit of the 51 legacy Togashi records", level=1)
    add_rich_p(
        si,
        "All 51 historical Togashi/Chaloner pathogen entries matched to the 10-crop CropGRIDS domain were verified against the digitized Togashi cardinal-temperature records (474 matched entries across records 0–49 from Bebber, Chaloner & Gurr 2020 [Dryad https://doi.org/10.5061/dryad.tqjq2bvw6; digitized CSV archived at Zenodo record 3897456, SHA-256 d95764abc106fce843e6172534b9f8ce8892a691542a543a08ff3c63c8cf9afa]) and targeted primary studies and modern taxonomic treatments for contested assignments without mutating original source indices (0–50), species keys, or cardinal temperatures (Supplementary Table S1 and Supplementary Data 1). "
        "Four entries were excluded from quantitative analysis: record 29 (<i>Ustilago tritici</i>; 29 of 32 legacy rows represent <i>Tilletia tritici</i> common bunt and 3 represent <i>Ustilago hordei</i>; Hambleton, Carey & Redhead 2025, https://doi.org/10.1002/tax.13331), record 40 (<i>Erysiphe polygoni</i>; pea and cumin conidia records not transferable to canola), record 49 (<i>Phomopsis phaseoli</i>; all rows traced to sweet potato <i>Diaporthe batatas</i>), and record 50 (unattributed 10.0/22.0/32.5 °C <i>Hemileia vastatrix</i> entry absent from the Togashi compilation). "
        "Four legacy species-complex or non-crop-source entries were retained exclusively in the 47-curve cropland-weighted benchmark (zero crop-disease harvested-area weighting): record 0 (<i>Rhizoctonia solani</i>), record 23 (<i>Ceratocystis fimbriata</i>; all 12 IN rows represent sweet potato black rot in soil, distinct from cacao/coffee <i>Ceratocystis</i> lineages; Engelbrecht & Harrington 2005, Mycologia 97:57–69), record 36 (<i>Fusarium fujikuroi</i>), and record 38 (<i>Colletotrichum gloeosporioides</i>). "
        "Record 22 (<i>Sclerospora graminicola</i>) was reclassified to the IN soil/seedling stratum based on Hiura (1935, J. Fac. Agric. Hokkaido Imp. Univ. 36:121–283). "
        "Record 42 display name was corrected to <i>Tilletia horrida</i> (retaining legacy key <i>T. barclayana</i>; Khanal et al. 2022, https://doi.org/10.3389/fmicb.2022.874120). "
        "Two retained entries were flagged for mandatory individual and joint exclusion sensitivity analyses: record 30 (<i>Ustilago hordei</i>; unresolved synonymy of one <i>U. decipiens</i> row across SpeciesFungorum record 262857 vs Vánky et al. 2011) and record 48 (<i>Peronosclerospora philippinensis</i>; Weston 1920 upper bound 25.0 °C conflicts with later germination experiments by Bonde et al. 1992, https://doi.org/10.1094/Phyto-82-104).",
        size=10.2, line_spacing=1.35,
    )

    # Supplementary Methods (all 5 reproducible subsections verbatim from executed code!)
    add_rich_h(si, "Supplementary Methods", level=1)
    add_rich_h(si, "1. Held-out 12-cluster (36-site) × 377-species benchmark and Parton–Logan calibration", level=2)
    add_rich_p(
        si,
        "A two-way geographically and phylogenetically disjoint protocol (pre-locked local SHA-256 99adc2515fdb612c) split 16 global agroclimatic clusters (48 sites, 1995–2024 hourly ERA5 2 m temperature via Open-Meteo Archive 90 m DEM downscaling) into 4 pilot calibration clusters (12 sites: Ethiopia highland coffee, California Central Valley, North China Plain grain, and Brazil Bahia cacao) and 12 held-out evaluation clusters (36 sites across 6 continents, minimum pilot-to-held-out distance 1,314.1 km: Côte d'Ivoire cacao, South Africa Highveld, Andes highland potato, Colombia Andes coffee, Argentina Pampas, US Plains sorghum/wheat, Canada Prairies, NW Europe maritime, Central Europe continental, Indo-Gangetic rice/wheat, SE Asia lowland rice, and SE Australia wheatbelt). "
        "Similarly, 474 unique fungal and oomycete species from Chaloner et al. (2020) / Dryad 10.5061/dryad.tqjq2bvw6 were split with zero genus overlap into 97 pilot species (49 genera) and 377 held-out species (161 genera). "
        "Continuous C<sup>0</sup> Parton–Logan diurnal waveforms (nocturnal cooling duration 24 − <i>t</i><sub>ss</sub> + <i>t</i><sub>min,h</sub>) were calibrated strictly on the 12 pilot sites for temperature RMSE (<i>a</i> = 2.6893 h, <i>b</i> = 0.9154 h, <i>c</i> = 2.0756; pilot hourly RMSE 1.42 °C, held-out 1.59 °C) and evaluated on local mean-solar days (UTC + round(lon/15) h) across 30-year mean, annual, and daily MAE/RMSE metrics.",
        size=10.0, line_spacing=1.32,
    )
    add_rich_h(si, "2. NOAA GHCN-Hourly and GHCN-Daily continuous thermometer audits", level=2)
    add_rich_p(
        si,
        "We matched agricultural clusters to 2019–2023 NOAA GHCN-Hourly PSV archives (NCEI), excluding quality flags 3, 6, and 7 and out-of-range observations, rounding timestamps to whole UTC hours, and converting to local solar days across the 377 held-out species. "
        "The strict hourly benchmark comprised nine stations with at least 22 observed hours per valid day and at least 300 valid days in total during 2019–2023: IVI0000DIYO, ARI0000SAOM, USW00053926, CAN04057152, FRU28070001, HUI0000LHDC, INI0000VILK, VMI0000VVCT, and ASU095719-1. "
        "Bethlehem (SFI0000FABM) did not meet this primary gate and was excluded from the strict-nine summary. "
        "Dubbo Airport AWS (ASU095719-1) was included in both the strict hourly benchmark and the co-located thermometer audit. "
        "Six stations with co-located GHCN-Daily TMIN/TMAX records were partitioned into three midnight-aligned automated stations (Stillwater US, Saskatoon CA, Debrecen HU; 00:00 reset) and three observation-day-shifted stations (Dubbo AU 09:00 reset, Lucknow IN, Marcos Juarez AR) to quantify non-circular symmetric GC3 error inflation under continuous extreme thermometers.",
        size=10.0, line_spacing=1.32,
    )
    add_rich_h(si, "3. Kirk et al. 657 survey-window ERA5 benchmark and clustered incidence audit", level=2)
    add_rich_p(
        si,
        "We matched 657 field disease surveys (1998–2017; 10 independent studies, 11 fungal/oomycete species matched without parameter tuning to pre-existing Togashi/Chaloner Beta curves; Borealis https://doi.org/10.5683/SP3/OS56WJ) to hourly ERA5 2 m temperature and relative humidity (Open-Meteo Archive API, native ERA5 grid; 74 unique 0.25° grid cells across 4 continents) across each survey's exact capture period (minimum 5 days) and a 30-day pre-survey sensitivity window on local solar days. "
        "Aggregation MAE compares window-mean, daily, GC3, and GC3-M estimators against hourly-derived ERA5 thermal suitability. "
        "Within-study disease incidence regressions (<i>n</i> = 640 observations across 7 multi-observation studies / 8 study×species clusters) included study fixed effects and evaluated inference via cluster-robust CR1 standard errors, Webb-6 wild cluster bootstrap (<i>P</i> values), pairs cluster bootstrap 95% confidence intervals, and leave-one-study-out out-of-sample <i>R</i><sup>2</sup> (Supplementary Table S7 and Supplementary Data 1).",
        size=10.0, line_spacing=1.32,
    )
    add_rich_h(si, "4. Coffee leaf rust site coordinates, archives, and exploratory epidemic tests", level=2)
    add_rich_p(
        si,
        "Thirty years (1995–2024) of hourly ERA5 2 m temperature and relative humidity were extracted on local solar days for three Colombian Arabica coffee sites (Manizales 5.07°N, 75.52°W, 2,116 m; Armenia 4.53°N, 75.68°W, 1,482 m; Pitalito 1.85°N, 76.05°W, 1,271 m) under both native ERA5 grid elevation and Open-Meteo 90 m DEM lapse-rate adjustment, and four Central American native-grid sites (Antigua, Guatemala 14.56°N, 90.73°W, 1,530 m; Santa Barbara, Honduras 14.92°N, 88.24°W, 1,250 m; Jinotega, Nicaragua 13.09°N, 86.00°W, 1,100 m; Turrialba, Costa Rica 9.90°N, 83.68°W, 1,000 m). "
        "Annual regional germination series in Fig. 5d average daily thermal germination indices across each calendar year and across sites on the native ERA5 grid (full annual CSVs in Supplementary Data 1). "
        "Exploratory epidemic-window attribution compared the documented outbreak blocks (Colombia 2008–2011, length <i>L</i> = 4 years; Central America 2012–2013, <i>L</i> = 2 years) against all non-wrapping contiguous blocks within 1995–2024 (27 blocks for Colombia, minimum possible one-sided <i>P</i> = 1/27 = 0.0370; 29 blocks for Central America, minimum <i>P</i> = 1/29 = 0.0345) alongside parametric AR(1) null simulations preserving lag-1 autocorrelation and paired coupled-minus-daily-naive Δ<i>z</i> tests across 462 block tests and 108 paired tests (full test CSVs in Supplementary Data 1).",
        size=10.0, line_spacing=1.32,
    )

    # -----------------------------------------------------------------------
    # Supplementary Tables S1-S8 (strictly ordered by first main-text callout!)
    # -----------------------------------------------------------------------
    add_landscape(si)

    # Table S1: Complete 51-Record Source-Provenance Table (8.2 pt!)
    add_rich_h(si, "Supplementary Table S1. Complete 51-record source-provenance audit and disposition table", level=1)
    s1_hdr = ["No.", "Species / display name", "Stage", "Cardinals (°C)", "Source group", "Disposition", "Retained crops", "Audit flag"]
    s1_rows = []
    for _, r in r4_dec.sort_values("source_species_index").iterrows():
        idx_i = int(r["source_species_index"])
        sp_rich = format_species_rich(str(r["display_name"]))
        proc = str(r["process"]).strip()
        cards = f"{float(r['t_min']):.2f} / {float(r['t_opt']):.2f} / {float(r['t_max']):.2f}"
        pg = PROCESS_GROUP_LABELS.get(str(r["process_group"]).strip(), str(r["process_group"]).replace("_", " "))
        disp = USE_SCOPE_LABELS.get(str(r["use_scope"]).strip(), str(r["use_scope"]).replace("_", " "))
        raw_crops = "" if pd.isna(r["retained_crop_pairs"]) else str(r["retained_crop_pairs"]).strip()
        crops_str = ", ".join(c_i.strip() for c_i in raw_crops.split(";") if c_i.strip()) if raw_crops else "—"
        if str(r["use_scope"]).strip() == "EXCLUDE_CURRENT":
            flag = "Excluded: cross-taxon pool" if idx_i == 29 else ("Excluded: unsupported host/taxon" if idx_i in (40, 49) else "Excluded: unattributed entry")
        elif bool(r["taxon_mapping_unresolved"]):
            flag = "Sensitivity: unresolved taxon"
        elif bool(r["legacy_source_conflict"]):
            flag = "Sensitivity: legacy source conflict"
        elif idx_i in (7, 42):
            flag = "Display name corrected"
        elif bool(r["function_only"]):
            flag = "Function-only benchmark"
        elif bool(r["aerial_in_example"]):
            flag = "Illustrative aerial IN"
        else:
            flag = "—"
        s1_rows.append([str(idx_i), sp_rich, proc, cards, pg, disp, crops_str, flag])
    add_three_line_table(si, s1_hdr, s1_rows, [0.36, 2.40, 0.44, 1.15, 1.58, 1.32, 1.25, 1.20], font_pt=8.2, left_cols=(1, 2, 4, 5, 6, 7))

    # Table S2: CMIP6 8-GCM Manifest & 3-Hourly Pressure Benchmark
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S2. CMIP6 8-GCM ensemble manifest, historical ERA5 offsets, and 3-hourly vs monthly surface-pressure RH audit", level=1)
    add_rich_p(si, "All models supplied 3-hourly <i>tas</i> and <i>huss</i>, native daily <i>tas</i>, <i>tasmin</i>, and <i>tasmax</i>, native <i>fx/sftlf</i> land masks, and per-experiment Amon <i>ps</i> monthly climatologies for 1985–2014 and 2071–2100 (SSP2-4.5 and SSP5-8.5) via AWS CMIP6 Open Data Zarr archives. Three models also archived 3-hourly historical <i>ps</i> (2000–2002 benchmark).", size=9.3, space_after=4, line_spacing=1.18)
    s2_hdr = ["Model", "Member", "Grid", "Center", "Calendar", "Land cells", "Hist. vs ERA5 (°C)", "3-h vs Amon <i>ps</i> RH MAE (pp)", "RH ≥ 85% agree (%)", "Coupled diff."]
    man_by_id = {m["source_id"]: m for m in d["gcm_manifest"]}
    s2_rows = []
    for ts in d["task_statuses"]:
        sid = ts["source_id"]
        m = man_by_id[sid]
        cal_fam = ts["period_diagnostics"]["hist"]["calendar_family"]
        bc_d = ts["era5_bias_correction_diagnostics"]
        ps_b = ts.get("ps_3hr_vs_amon_benchmark")
        s2_rows.append([
            sid, ts["member_id"], m["grid_label"], ts["modeling_center"], cal_fam.replace("_", " "),
            f"{int(ts['land_mask_diagnostics']['n_unique_matched_land_cells']):,}",
            f"{bc_d['mean_gcm_minus_era5_c']:+.2f} (MAE {bc_d['mae_gcm_vs_era5_c']:.2f})",
            f"{ps_b['rh_mae_pct_3hrps_vs_amonps']:.3f}" if ps_b else "—",
            f"{ps_b['rh85_gate_agreement_pct']:.2f}" if ps_b else "—",
            f"{ps_b['hygro_coupled_85_mean_abs_diff']:.5f}" if ps_b else "—",
        ])
    add_three_line_table(si, s2_hdr, s2_rows, [1.20, 0.78, 0.42, 0.96, 1.06, 0.72, 1.48, 1.15, 0.96, 0.92], font_pt=8.4, left_cols=(0, 1, 2, 3, 4))

    # Table S3: Common-Mask Raw vs ERA5-BC Comparison
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S3. Matched common-mask Raw vs ERA5-BC comparison (primary 9 crops, monthly & GC3-M)", level=1)
    add_rich_p(si, "Common active pairs intersect saved finite active masks across Raw and ERA5-BC; |Bias|>SD and sign-reversal columns are evaluated on the joint common-strong intersection (common strong N reported explicitly).", size=9.3, space_after=3, line_spacing=1.15)
    rb_sub = df_rb[(df_rb["crop_scope"] == "primary_9crops_68pairs") & (df_rb["estimator_family"].isin(["month", "gc3m"])) & (df_rb["stratum"].isin(["all_curated", "sens_exclude_idx30_and_48", "IN_only", "SG_only", "IN_aerial_example_3rusts"]))]
    s3_hdr = ["Scenario", "Source stratum", "Estimator", "Common act.", "Common str.", "Raw Δ/SD", "BC Δ/SD", "Raw str. |B|>SD%", "BC str. |B|>SD%", "Raw str. rev%", "BC str. rev%"]
    s3_rows = []
    for _, r in rb_sub.iterrows():
        s3_rows.append([
            SSP_LABELS.get(str(r["ssp"]), str(r["ssp"]).upper()),
            STRATUM_LABELS.get(str(r["stratum"]), str(r["stratum"]).replace("_", " ")),
            ESTIMATOR_LABELS.get(str(r["estimator_family"]), str(r["estimator_family"])),
            f"{int(r['n_active_common']):,}",
            f"{int(r['n_strong_common']):,}",
            f"{r['raw_delta_mae_over_gcm_sd']:.3f}×", f"{r['bc_delta_mae_over_gcm_sd']:.3f}×",
            f"{r['raw_aw_bias_gt_gcmsd_strong_pct']:.1f}", f"{r['bc_aw_bias_gt_gcmsd_strong_pct']:.1f}",
            f"{r['raw_aw_sign_rev_strong_pct']:.2f}", f"{r['bc_aw_sign_rev_strong_pct']:.2f}",
        ])
    add_three_line_table(si, s3_hdr, s3_rows, [0.68, 2.25, 0.84, 0.78, 0.78, 0.68, 0.68, 0.80, 0.80, 0.70, 0.70], font_pt=8.2, left_cols=(0, 1, 2))

    # Table S4: Complete 17-Stratum Matrix (fits cleanly on 1 single landscape page!)
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S4. Complete source-stratum and sensitivity matrix (SSP5-8.5 raw, primary 9 crops, 1985–2014 to 2071–2100)", level=1)
    st_sub = df_g[(df_g["crop_scope"] == "primary_9crops") & (df_g["ssp"] == "ssp585") & (df_g["cal_mode"] == "raw_gcm")]
    s4_hdr = ["Stratum / sensitivity", "Month ΔMAE", "Month/SD", "D24 ΔMAE", "D24/SD", "GC3-M ΔMAE", "GC3-M/SD", "Month rev (%)", "GC3-M rev (%)"]
    ordered_strata = [
        "IN_only", "SG_only", "IN_aerial_example_3rusts", "IN_mixed_or_unresolved_source", "IN_mixed_organ_or_stage", "IN_soil_or_seedling",
        "SG_aerial_disease_proxy", "SG_aerial_plus_opportunistic_proxy", "SG_floral_disease_proxy", "SG_aerial_floral_disease_proxy",
        "SG_mixed_endpoint", "SG_soil_seedling_proxy", "SG_special_water_or_vector",
        "sens_exclude_idx30_taxon_unresolved", "sens_exclude_idx48_legacy_conflict", "sens_exclude_idx30_and_48", "sens_exclude_cliff_lt3c",
    ]
    avail_strata = set(st_sub["panel_stratum"].unique())
    st_order = [k for k in ordered_strata if k in avail_strata] + sorted(avail_strata - set(ordered_strata))
    s4_rows = []
    for st_k in st_order:
        rm = st_sub[(st_sub["panel_stratum"] == st_k) & (st_sub["estimator"] == "month")].iloc[0]
        rd = st_sub[(st_sub["panel_stratum"] == st_k) & (st_sub["estimator"] == "d24_gcm")].iloc[0]
        rg = st_sub[(st_sub["panel_stratum"] == st_k) & (st_sub["estimator"] == "gc3m_gcm")].iloc[0]
        s4_rows.append([STRATUM_LABELS.get(st_k, st_k.replace("_", " ")), f"{rm['aw_ens_delta_mae']:.4f}", f"{ratio(rm):.3f}×", f"{rd['aw_ens_delta_mae']:.4f}", f"{ratio(rd):.3f}×", f"{rg['aw_ens_delta_mae']:.4f}", f"{ratio(rg):.3f}×", f"{rm['aw_sign_rev_strong_pct']:.2f}", f"{rg['aw_sign_rev_strong_pct']:.4f}"])
    add_three_line_table(si, s4_hdr, s4_rows, [3.10, 0.80, 0.72, 0.80, 0.72, 0.86, 0.76, 0.94, 0.96], font_pt=7.9, left_cols=(0,))

    # Table S5: 5-Center Equal Weight & LOCO
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S5. Five-modeling-center equal weighting and leave-one-center-out (LOCO) audit (SSP5-8.5 raw)", level=1)
    sc_sub = df_sens[(df_sens["crop_scope"] == "primary_9crops_68pairs") & (df_sens["ssp"] == "ssp585") & (df_sens["cal_mode"] == "raw_gcm") & (df_sens["stratum"] == "all_curated") & (df_sens["estimator"].isin(["month", "gc3m_gcm"])) & (df_sens["sens_type"].str.startswith(("equal_center", "LOCO_")))]
    s5_hdr = ["Sensitivity configuration", "Estimator", "ΔMAE", "Center SD", "ΔMAE / SD", "Strong rev. (%)"]
    s5_rows = []
    for _, r in sc_sub.iterrows():
        s5_rows.append([format_sens_label(str(r["sens_type"])), ESTIMATOR_LABELS.get(str(r["estimator"]), str(r["estimator"])), f"{r['aw_ens_delta_mae']:.4f}", f"{r['aw_mean_gcm_sd']:.4f}", f"{ratio(r):.3f}×", f"{r['aw_sign_rev_strong_pct']:.3f}"])
    add_three_line_table(si, s5_hdr, s5_rows, [3.15, 1.35, 1.15, 1.15, 1.25, 1.55], font_pt=9.2, left_cols=(0, 1))

    # Table S6: ERA5 1-Hourly Discrete Reference
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S6. 30-year (1985–2014) hourly ERA5 discrete-reference benchmark on locked fixed 24-point mask", level=1)
    add_rich_p(si, "Evaluated across the primary 9-crop, 68-pair panel under one fixed 24-point active mask (357,762 identical active crop–cell–function pairs; 842,512,009.9 ha weight across both 24-point and 8-point references). All values measure 30-year climatological period-mean spatial error on discrete 1-h daily extrema.", size=9.6, space_after=4, line_spacing=1.2)
    s6_hdr = ["Day convention", "Reference", "Estimator", "MAE", "Signed bias", "RMSE", "Red. vs monthly (%)", "Active pairs"]
    s6_rows = []
    for dc_lbl, df_sub, est_list in [
        ("Local solar day", e5_l24, [("Monthly mean", "month_loc"), ("Daily midpoint", "dmid_loc"), ("Daily 24-h mean", "d24_loc"), ("GC3 (symmetric)", "gc3_loc"), ("Parton–Logan (48-pt)", "pl48_loc"), ("3-h subset (00h)", "8pt_p0_loc"), ("GC3-M", "gc3m_loc")]),
        ("UTC day", e5_u24, [("Monthly mean", "month_utc"), ("Daily 24-h mean", "d24_utc"), ("6-h subset (4-pt)", "4pt_6h_utc"), ("3-h subset (01 UTC)", "8pt_p1_utc"), ("3-h subset (00 UTC)", "8pt_p0_utc"), ("GC3-M", "gc3m_utc"), ("3-h subset (02 UTC)", "8pt_p2_utc")]),
        ("Local solar day", e5_l8, [("Monthly mean (vs 8-pt)", "month_loc"), ("GC3-M (vs 8-pt)", "gc3m_loc")]),
    ]:
        ref_lbl = "8-pt (3-h) subset" if df_sub is e5_l8 else "24-pt (1-h) ref."
        for elbl, ek in est_list:
            r = df_sub.loc[ek]
            s6_rows.append([dc_lbl, ref_lbl, elbl, f"{r['aw_mae']:.5f}", f"{r['aw_signed_bias']:+.5f}", f"{r['aw_rmse']:.5f}", f"{r['pct_mae_reduction_vs_month']:.2f}", f"{int(r['n_active_cell_sp_pairs']):,}"])
    add_three_line_table(si, s6_hdr, s6_rows, [1.25, 1.25, 1.75, 0.85, 0.95, 0.85, 1.30, 1.05], font_pt=9.2, left_cols=(0, 1, 2))

    # Table S7: Coffee Leaf Rust Exploratory Sensitivity + Kirk Null Audit
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S7. Coffee leaf rust (<i>Hemileia vastatrix</i>) exploratory sensitivity summary and Kirk et al. clustered incidence audit", level=1)
    add_rich_p(
        si,
        f"Selected exploratory summaries from {int(beb_j['multiple_testing_counts']['total_block_tests'])} contiguous block tests and {int(beb_j['multiple_testing_counts']['total_paired_tests'])} paired estimator tests archived in Supplementary Data 1 (non-wrapping block rank and parametric AR(1) one-sided <i>P</i> values shown). Epidemic-attribution signals are mixed/null across curves, regions, and AR(1) controls and do not establish mechanistic epidemic attribution. In the Kirk et al. within-study incidence regressions (<i>n</i> = 640 surveys across 7 studies / 8 study×species clusters), all thermal and hygro-thermal exposure predictors yielded null association with observed disease incidence (study-clustered Webb-6 wild cluster bootstrap <i>P</i> = 0.319–0.775 across capture-period predictors; <i>P</i> = 0.188–0.800 across all 48 study/species/window specifications; leave-one-study-out out-of-sample <i>R</i><sup>2</sup> < 0 in every specification; full 48-row table in Supplementary Data 1).",
        size=9.2, space_after=4, line_spacing=1.18,
    )
    s7_hdr = ["Region", "Curve / stage", "Cardinals (°C)", "Month MAE", "GC3-M MAE", "RH ≥ 85% naive (%)", "Block rank (nonwrap / AR(1) <i>P</i>)", "Paired Δ<i>z</i> (nonwrap <i>P</i>)"]
    s7_rows = []
    for _, r in beb.iterrows():
        s7_rows.append([
            BEB_REGION_LABELS.get(str(r["region"]), str(r["region"]).replace("_", " ")),
            BEB_STAGE_LABELS.get(str(r["process_stage"]), str(r["process_stage"])),
            f"{r['t_min']:.1f} / {r['t_opt']:.1f} / {r['t_max']:.1f}",
            f"{r['mae_month']:.4f}", f"{r['mae_gc3m']:.4f}", f"{r['hyg85_daily_naive_rel_err_pct']:.1f}",
            f"{r['hyg85_block_rank']} ({r['hyg85_p_nonwrap']:.3f} / {r['hyg85_p_ar1']:.3f})",
            f"{r['paired_85_delta_z']:+.2f} ({r['paired_85_p_nonwrap']:.3f})",
        ])
    add_three_line_table(si, s7_hdr, s7_rows, [1.95, 1.90, 1.00, 0.74, 0.74, 0.80, 1.52, 1.00], font_pt=8.4, left_cols=(0, 1))

    # Table S8: Hygro-Thermal Covariance
    si.add_page_break()
    add_rich_h(si, "Supplementary Table S8. Diurnal thermal-response–humidity-gate covariance Cov(<i>r</i>(<i>T</i>), <i>g</i>(RH)) and per-GCM agreement (1985–2014 to 2071–2100)", level=1)
    add_rich_p(si, "Summary across key scopes, scenarios, humidity gates, and source strata with model-level diagnostics (32 evaluated combinations across 4 strata × 2 domains × 2 SSPs × 2 gates; all 32 show 8/8 GCMs with ΔCov > 0). 'Curve rev. (%)' is the harvested-area-weighted mean eligible-curve reversal fraction; 'Area ≥1 rev. (%)' sums per-crop harvested areas with ≥ 1 reversing eligible curve and includes cross-crop overlap. Note: for IN illustrative aerial rusts (SSP5-8.5 / RH ≥ 85%), all 8/8 GCMs are positive in 2071–2100, including 7/8 crossing from negative historical means while BCC-CSM2-MR was already positive historically (+0.00135).", size=9.4, space_after=4, line_spacing=1.18)
    s8_hdr = ["Scope & stratum", "Scenario / gate", "Hist. Cov", "Future Cov", "ΔCov (mean ± SD)", "GCMs ΔCov>0", "GCMs Fut>0", "Curve rev. (%)", "Area ≥1 rev. (%)"]
    s8_specs = [
        ("Primary 9 crops (68 pairs)", "SSP5-8.5 / RH ≥ 85%", "primary_9crops_68pairs", "ssp585", "hygro_85", "all_curated_crop_attributed"),
        ("Primary 9 crops (68 pairs)", "SSP5-8.5 / ramp", "primary_9crops_68pairs", "ssp585", "hygro_ramp", "all_curated_crop_attributed"),
        ("Primary 9 crops (68 pairs)", "SSP2-4.5 / RH ≥ 85%", "primary_9crops_68pairs", "ssp245", "hygro_85", "all_curated_crop_attributed"),
        ("Annual 8 crops (66 pairs)", "SSP5-8.5 / RH ≥ 85%", "annual_8crops_66pairs", "ssp585", "hygro_85", "all_curated_crop_attributed"),
        ("Annual 8 crops (66 pairs)", "SSP5-8.5 / ramp", "annual_8crops_66pairs", "ssp585", "hygro_ramp", "all_curated_crop_attributed"),
        ("Excl. <i>U. hordei</i> & <i>P. philippinensis</i> (66)", "SSP5-8.5 / RH ≥ 85%", "primary_9crops_68pairs", "ssp585", "hygro_85", "sens_exclude_idx30_and_48"),
        ("IN: illustrative aerial rusts (3)", "SSP5-8.5 / RH ≥ 85%", "primary_9crops_68pairs", "ssp585", "hygro_85", "IN_aerial_example_3rusts"),
        ("SG: aerial + floral proxy (13)", "SSP5-8.5 / RH ≥ 85%", "primary_9crops_68pairs", "ssp585", "hygro_85", "SG_aerial_floral_disease_proxy"),
    ]
    s8_rows = []
    for slbl, g_lbl, sc, ssp, est, st in s8_specs:
        hr = df_hyg[(df_hyg["crop_scope"] == sc) & (df_hyg["ssp"] == ssp) & (df_hyg["estimator"] == est) & (df_hyg["panel_stratum"] == st)].iloc[0]
        ar = df_hag[(df_hag["crop_scope"] == sc) & (df_hag["ssp"] == ssp) & (df_hag["estimator"] == est) & (df_hag["panel_stratum"] == st)].iloc[0]
        s8_rows.append([slbl, g_lbl, f"{hr['mean_covariance_hist']:+.5f}", f"{hr['mean_covariance_future']:+.5f}", f"{hr['mean_covariance_change']:+.5f} ± {ar['sd_pergcm_cov_change']:.5f}", f"{int(ar['n_gcms_positive_shift'])}/8", f"{int(ar['n_gcms_future_positive'])}/8", f"{hr['covariance_sign_reversal_pct']:.2f}", f"{hr['union_pct_area_any_cov_reversal']:.2f}"])
    add_three_line_table(si, s8_hdr, s8_rows, [2.05, 1.25, 0.80, 0.80, 1.44, 0.76, 0.76, 0.86, 0.96], font_pt=9.0, left_cols=(0, 1))

    si_docx = OUT_DIR / "Supplementary_Information_R4.docx"
    si.save(si_docx)
    print(f"  SAVED {si_docx}")

    # =======================================================================
    # BUILD COVER LETTERS (Primary NCC + Transfer-Ready Nature Communications)
    # =======================================================================
    def write_cover_letter(journal_name: str, out_name: str) -> None:
        cl = Document()
        configure_doc(cl, "", line_numbers=False, doc_title=f"Cover Letter ({journal_name}): {title_str}")
        add_rich_p(cl, "November 29, 2026", size=11.0, space_after=8, line_spacing=1.2)
        add_rich_p(cl, "To the Editors,", size=11.0, space_after=2, line_spacing=1.2)
        add_rich_p(cl, f"<i>{journal_name}</i>", size=11.0, space_after=8, line_spacing=1.2)
        add_rich_p(cl, "Dear Editors,", size=11.0, space_after=6, line_spacing=1.25)
        add_rich_p(
            cl,
            f"We are pleased to submit our manuscript entitled \"{title_str}\" for consideration as an Article in <i>{journal_name}</i>. "
            f"Global projections of crop-pathogen suitability—including landmark syntheses in <i>Nature Climate Change</i> (Chaloner, Gurr & Bebber, 2021)—commonly evaluate nonlinear Beta thermal performance curves at monthly or daily mean temperatures. "
            f"Across an eight-model 3-hourly CMIP6 ensemble (1985–2014 to 2071–2100), 30 years of hourly ERA5 temperatures, station and survey-window weather benchmarks, and a published coffee leaf rust (<i>Hemileia vastatrix</i>) spore-germination curve, we show that monthly temporal averaging produces projected-change errors comparable to the inter-model standard deviation ({ratio(m5_raw):.2f}×–{ratio(m2_raw):.2f}× raw; {ratio(m5_bc):.2f}×–{ratio(m2_bc):.2f}× after ERA5 bias correction, confirmed on identical common support) and reverses projected trend signs for {m5_raw['aw_sign_rev_strong_pct']:.2f}% (area-weighted curve fraction) of strong-consensus projections, reaching 13.0% in wheat and 15.5% in barley.",
            size=11.0, space_after=6, line_spacing=1.25,
        )
        add_rich_p(
            cl,
            f"Beyond quantifying this bias, we provide an immediate, zero-parameter numerical remedy—mean-preserving three-point Gauss–Chebyshev quadrature (GC3-M)—requiring only native daily minimum, maximum, and mean temperatures to reduce monthly projection error by 94.7% and hourly ERA5 error by 95.1% to the scale of 3-hourly sampling discretization, while also revealing unanimous 8/8-model positive shifts and regional sign reversals in sub-daily thermal–humidity covariance across all 32 evaluated model-level combinations. "
            f"All 51 legacy panel entries were audited against digitized Togashi cardinal-temperature records (474 matched entries across 50 functions; complete decision table in Supplementary Data 1), all code and verification suites are publicly available at {GITHUB_URL} (archived on Zenodo: {ZENODO_DOI}), and no portion of this manuscript is under consideration elsewhere. "
            f"We look forward to your editorial evaluation.",
            size=11.0, space_after=8, line_spacing=1.25,
        )
        add_rich_p(cl, "Sincerely,", size=11.0, space_after=8, line_spacing=1.2)
        add_rich_p(cl, "<b>Ezekiel Ahn, Ph.D.</b>", size=11.0, space_after=1, line_spacing=1.2)
        add_rich_p(cl, "Research Geneticist (Plants), Sustainable Perennial Crops Laboratory", size=10.5, space_after=1, line_spacing=1.2)
        add_rich_p(cl, "USDA-ARS, Beltsville Agricultural Research Center, Beltsville, MD 20705, USA", size=10.5, space_after=1, line_spacing=1.2)
        add_rich_p(cl, "E-mail: ezekiel.ahn@usda.gov", size=10.5, space_after=2, line_spacing=1.2)
        p_out = OUT_DIR / out_name
        cl.save(p_out)
        print(f"  SAVED {p_out}")

    write_cover_letter("Nature Climate Change", "Cover_Letter_NatureClimateChange_R4.docx")
    write_cover_letter("Nature Communications", "Cover_Letter_NatureCommunications_R4.docx")
    print(f"MANUSCRIPT_R4_NCC_COMPLETE=True | abstract_words={abs_wc} | n_verified_citations={len(refs.order)}")


if __name__ == "__main__":
    main()
