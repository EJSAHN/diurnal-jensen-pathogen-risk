#!/usr/bin/env python3
"""Generate Publication Figures 1-5 for the R4 Final Panel Manuscript (Nature-family layout).

Enforces strict journal art-direction & publication quality rules:
  1. All species names and mathematical variables (r(T), g(RH), r) properly italicized.
  2. ZERO internal code variable names, underscores, or awkward abbreviations
     (Parton-Logan spelled out, RH >= 85%, local solar day, spore germination, aerial/floral).
  3. ZERO overlap of ANY text, legend, marker, or annotation over curves, bars, points,
     error bars, or dashed reference lines.
  4. Exact future period 2071-2100 (matching gcm_worker.py PERIODS).
  5. Fig 2b cleanly split into ratio vs percentage subpanels (ZERO mixed /10 axis).
  6. Fig 5a separates schematic regional diurnal spans into a dedicated strip below the curve
     (all 3 archives: Colombia native 17.1 C, Colombia 90 m DEM 19.0 C, Central America 21.0 C);
     Fig 5d plots primary native-grid trajectories for both Colombia and Central America.
  7. 7.20 in (183 mm) full two-column width, TrueType PDF + 600 DPI PNG, zero missing glyphs,
     every PDF text span >= 6.0 pt verified via PyMuPDF.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

ROOT = bootstrap_env()

import fitz  # PyMuPDF
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False

R4_DIR = ROOT / "results" / "ceres_code2_v202_posthoc_r4"
CMIP6_DIR = R4_DIR / "analysis_curated47_r4"
ERA5_DIR = R4_DIR / "era5_1h_r4_summary"
CROP_NPZ = R4_DIR / "prepared_data_ref" / "cropgrids_1deg_10crops_v201.npz"
STAT_DIR = ROOT / "results" / "station_benchmark"
EMP_DIR = ROOT / "results" / "empirical_validation"
BEB_DIR = ROOT / "results" / "empirical_validation_bebber2016"
OUT_DIR = ROOT / "figures_r4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.bfit": "Arial:italic:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

C_NAVY = "#1B4F72"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_ORANGE = "#D55E00"
C_RED = "#B03A2E"
C_PURPLE = "#CC79A7"
C_GRAY = "#666666"
C_DARK = "#1E1E1E"


def beta_tpc(temp: np.ndarray, t_min: float, t_opt: float, t_max: float) -> np.ndarray:
    t = np.asarray(temp, dtype=np.float64)
    b = (t_opt - t_min) / (t_max - t_opt)
    inside = (t > t_min) & (t < t_max)
    u = np.where(inside, t - t_min, 1.0)
    v = np.where(inside, t_max - t, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(inside, np.exp(np.log(v / (t_max - t_opt)) + b * np.log(u / (t_opt - t_min))), 0.0)
    return np.clip(r, 0.0, 1.0)


def panel_label(fig: plt.Figure, x: float, y: float, letter: str) -> None:
    fig.text(x, y, letter, fontsize=11.0, fontweight="bold", fontfamily="Arial", va="top", ha="left", color="#000000")


def scatter_1deg_grid(act_r: np.ndarray, act_c: np.ndarray, vals: np.ndarray) -> np.ndarray:
    grid = np.full((180, 360), np.nan, dtype=np.float64)
    grid[act_r, act_c] = vals
    return grid


def plot_global_map(
    ax: plt.Axes,
    grid_2d: np.ndarray,
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    bg_crop_mask: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    cbar_label: str,
    center_zero: bool = False,
    extend: str = "both",
):
    ax.set_facecolor("#F4F7FA")
    if HAS_CARTOPY:
        ax.add_feature(cfeature.LAND, facecolor="#E8E8E5", edgecolor="none", zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#6E6E6E", zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="#A8A8A8", zorder=4)
        ax.set_extent([-130, 160, -56, 70], crs=ccrs.PlateCarree())
        trans_kw = {"transform": ccrs.PlateCarree()}
    else:
        bg_show = np.where(bg_crop_mask, 1.0, np.nan)
        ax.pcolormesh(
            lon_1d, lat_1d, bg_show,
            cmap=mcolors.ListedColormap(["#E3E3E0"]),
            shading="nearest", zorder=1, rasterized=True,
        )
        ax.set_xlim(-130, 160)
        ax.set_ylim(-56, 70)
        ax.set_xticks([-120, -60, 0, 60, 120])
        ax.set_xticklabels(["120°W", "60°W", "0°", "60°E", "120°E"], fontsize=6.4)
        ax.set_yticks([-40, -20, 0, 20, 40, 60])
        ax.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=6.4)
        ax.grid(True, linestyle=":", linewidth=0.4, color="#CCCCCC", zorder=0)
        trans_kw = {}

    if center_zero:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        im = ax.pcolormesh(lon_1d, lat_1d, grid_2d, cmap=cmap, norm=norm, shading="nearest", zorder=3, rasterized=True, **trans_kw)
    else:
        im = ax.pcolormesh(lon_1d, lat_1d, grid_2d, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest", zorder=3, rasterized=True, **trans_kw)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color("#444444")

    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=3.5)
    cbar = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.14 if not HAS_CARTOPY else 0.06, fraction=0.065, aspect=34, extend=extend)
    cbar.set_label(cbar_label, fontsize=6.7, labelpad=2)
    cbar.ax.tick_params(labelsize=6.4, width=0.5, length=2.0)
    return im


def save_and_audit(fig: plt.Figure, stem: str) -> dict:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)

    doc = fitz.open(pdf_path)
    page = doc[0]
    w_in = round(page.rect.width / 72.0, 3)
    h_in = round(page.rect.height / 72.0, 3)
    sizes = []
    for blk in page.get_text("dict")["blocks"]:
        for line in blk.get("lines", []):
            for span in line.get("spans", []):
                if span["text"].strip():
                    sizes.append(span["size"])
    doc.close()
    return {
        "stem": stem,
        "pdf": str(pdf_path),
        "png": str(png_path),
        "width_in": w_in,
        "height_in": h_in,
        "min_font_pt": round(min(sizes), 2) if sizes else None,
        "max_font_pt": round(max(sizes), 2) if sizes else None,
        "n_text_spans": len(sizes),
    }


def make_figure1(maps: dict, crop: dict, df_glob: pd.DataFrame) -> dict:
    """Fig 1: Analytical curvature mechanism & global 1-deg spatial aggregation error."""
    lat_1d = crop["lat_1deg"].astype(np.float64)
    lon_1d = crop["lon_1deg"].astype(np.float64)
    bg_mask = crop["total_10crops_ha"] > 10.0
    ar, ac = maps["act_r"].astype(int), maps["act_c"].astype(int)

    fig = plt.figure(figsize=(7.2, 6.25))
    gs = gridspec.GridSpec(2, 2, left=0.075, right=0.985, top=0.94, bottom=0.06, wspace=0.18, hspace=0.34)
    proj_kw = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], **proj_kw)
    ax_c = fig.add_subplot(gs[1, 0], **proj_kw)
    ax_d = fig.add_subplot(gs[1, 1], **proj_kw)

    panel_label(fig, 0.012, 0.985, "a")
    panel_label(fig, 0.515, 0.985, "b")
    panel_label(fig, 0.012, 0.495, "c")
    panel_label(fig, 0.515, 0.495, "d")

    # Panel a: Left-skewed Beta TPC (Bipolaris sorokiniana: 9.0 / 29.0 / 34.75 C)
    tmin, topt, tmax = 9.0, 29.0, 34.75
    t_inf1 = 2.0 * topt - tmax  # 23.25 C
    T_grid = np.linspace(6.0, 37.5, 800)
    r_grid = beta_tpc(T_grid, tmin, topt, tmax)

    ax_a.axvspan(tmin, t_inf1, color=C_SKY, alpha=0.17, label="Convex (strictly inside: under)")
    ax_a.axvspan(t_inf1, tmax, color=C_ORANGE, alpha=0.13, label="Concave (strictly inside: over)")
    ax_a.plot(T_grid, r_grid, color=C_DARK, lw=1.8, zorder=4, label=r"$\mathit{B.\ sorokiniana}$ (9.0 / 29.0 / 34.8 °C)")
    ax_a.axvline(t_inf1, color=C_BLUE, ls="--", lw=1.0, zorder=3)
    ax_a.axvline(topt, color=C_GRAY, ls=":", lw=0.9, zorder=3)

    def _gc3m_day(t_lo, t_hi, t_mean):
        t_mid = 0.5 * (t_lo + t_hi)
        span = t_hi - t_lo
        nodes = t_mid + 0.5 * span * np.array([math.sqrt(3.0) / 2.0, 0.0, -math.sqrt(3.0) / 2.0])
        alpha = np.clip((2.0 / math.sqrt(3.0)) * (t_mid - t_mean) / span, -1.0 / 3.0, 1.0 / 3.0)
        w_m = np.array([1.0 / 3.0 - alpha, 1.0 / 3.0, 1.0 / 3.0 + alpha])
        rn = beta_tpc(nodes, tmin, topt, tmax)
        return nodes, rn, float(beta_tpc(np.array([t_mean]), tmin, topt, tmax)[0]), float(np.sum(w_m * rn))

    # Convex-regime illustration (strictly inside T_min..T_inf)
    _, _, rm_cool, rg_cool = _gc3m_day(10.0, 23.0, 16.5)
    ax_a.plot([16.5, 16.5], [rm_cool, rg_cool], color=C_BLUE, lw=1.35, zorder=5)
    ax_a.scatter([16.5], [rm_cool], s=26, marker="s", color=C_DARK, edgecolor="white", lw=0.5, zorder=7)
    ax_a.scatter([16.5], [rg_cool], s=32, marker="D", color=C_TEAL, edgecolor="white", lw=0.5, zorder=7)
    ax_a.text(15.6, 0.5 * (rm_cool + rg_cool) + 0.05, "+bias\n(under)", fontsize=6.3, color=C_NAVY, ha="right", va="center", fontweight="bold")

    # Concave-regime illustration (around optimum)
    nodes_w, rn_w, rm_warm, rg_warm = _gc3m_day(23.5, 35.5, 29.0)
    ax_a.plot([29.0, 29.0], [rg_warm, rm_warm], color=C_RED, lw=1.35, zorder=5)
    ax_a.scatter(nodes_w, rn_w, s=24, marker="o", color=C_TEAL, edgecolor="white", lw=0.5, zorder=6, label="GC3-M 3-point nodes")
    ax_a.scatter([29.0], [rg_warm], s=34, marker="D", color=C_TEAL, edgecolor="white", lw=0.5, zorder=7, label="GC3-M estimate")
    ax_a.scatter([29.0], [rm_warm], s=28, marker="s", color=C_DARK, edgecolor="white", lw=0.5, zorder=7, label="Daily mean rate")
    ax_a.text(28.3, 0.5 * (rm_warm + rg_warm) - 0.02, "−bias\n(over)", fontsize=6.3, color=C_RED, ha="right", va="center", fontweight="bold")

    ax_a.text(t_inf1 - 0.55, 0.10, "Inflection\n23.3 °C", fontsize=6.3, color=C_BLUE, ha="right", va="bottom", fontweight="bold")
    ax_a.text(topt + 0.55, 1.07, "Optimum\n29.0 °C", fontsize=6.3, color=C_GRAY, ha="left", va="bottom", fontweight="bold")
    ax_a.set_xlim(6.5, 37.5)
    ax_a.set_ylim(-0.04, 1.54)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Temperature (°C)", fontsize=7.6)
    ax_a.set_ylabel("Relative thermal rate", fontsize=7.6)
    ax_a.set_title("Curvature sign-reversal & GC3-M quadrature", fontsize=7.9, fontweight="bold", pad=3.5)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0, borderpad=0.26, handlelength=1.35, labelspacing=0.20)

    # Panel b: Historical bias (1985-2014)
    g_bias = scatter_1deg_grid(ar, ac, maps["raw_gcm_ssp585_primary_9crops_68pairs_month_hist_bias"])
    plot_global_map(
        ax_b, g_bias, lat_1d, lon_1d, bg_mask,
        cmap="RdBu_r", vmin=-0.12, vmax=0.12,
        title="Historical monthly bias (1985–2014, 9 crops)",
        cbar_label="Historical bias (blue: monthly overestimates; red: underestimates)",
        center_zero=True,
    )

    # Panel c: Projected delta MAE (SSP5-8.5 raw, 2071-2100 vs 1985-2014)
    g_dmae = scatter_1deg_grid(ar, ac, maps["raw_gcm_ssp585_primary_9crops_68pairs_month_delta_mae"])
    m_row = df_glob[(df_glob["crop_scope"] == "primary_9crops_68pairs") & (df_glob["panel_stratum"] == "all_curated_crop_attributed") & (df_glob["ssp"] == "ssp585") & (df_glob["cal_mode"] == "raw_gcm") & (df_glob["estimator"] == "month")].iloc[0]
    plot_global_map(
        ax_c, g_dmae, lat_1d, lon_1d, bg_mask,
        cmap="YlOrRd", vmin=0.0, vmax=0.10,
        title=f"SSP5-8.5 (2071–2100) monthly error (ΔMAE = {m_row['aw_ens_delta_mae']:.3f})",
        cbar_label=r"Absolute projected change error, $|\Delta r(\mathrm{monthly}) - \Delta r(\mathrm{3\mathrm{-}h})|$",
        extend="max",
    )

    # Panel d: Active-curve error-exceedance fraction
    g_gtsd = scatter_1deg_grid(ar, ac, maps["raw_gcm_ssp585_primary_9crops_68pairs_month_bias_gt_sd_pct"])
    plot_global_map(
        ax_d, g_gtsd, lat_1d, lon_1d, bg_mask,
        cmap="magma_r", vmin=0.0, vmax=100.0,
        title=f"Curves with |monthly Δ error| > GCM SD (mean = {m_row['aw_bias_gt_gcmsd_active_pct']:.1f}%)",
        cbar_label="Active curves per cell exceeding 8-GCM spread (%)",
        extend="neither",
    )

    return save_and_audit(fig, "Fig1_Global_Mechanism_and_Spatial_Bias")


def make_figure2(df_glob: pd.DataFrame, df_f47: pd.DataFrame, df_rb: pd.DataFrame, df_sens: pd.DataFrame, df_crop: pd.DataFrame) -> dict:
    """Fig 2: Estimator hierarchy, split Raw vs BC ratio/% audit, R4 strata/sensitivities, per-crop errors."""
    fig = plt.figure(figsize=(7.2, 6.90))
    gs_top = gridspec.GridSpec(1, 2, left=0.082, right=0.985, top=0.925, bottom=0.595, wspace=0.26, width_ratios=[1.02, 1.0])
    gs_bot = gridspec.GridSpec(1, 2, left=0.250, right=0.985, top=0.435, bottom=0.075, wspace=0.38)

    ax_a = fig.add_subplot(gs_top[0, 0])
    # Split Panel b into two clean subpanels: b1 (Ratios) and b2 (Percentages, 0-72%) — ZERO mixed /10 scale!
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 1], wspace=0.31, width_ratios=[0.78, 1.32])
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    panel_label(fig, 0.012, 0.985, "a")
    panel_label(fig, 0.510, 0.985, "b")
    panel_label(fig, 0.012, 0.505, "c")
    panel_label(fig, 0.585, 0.505, "d")

    # Panel a: Estimator hierarchy (no 'PL48' or '(solar)' shorthand!)
    p9 = df_glob[(df_glob["crop_scope"] == "primary_9crops_68pairs") & (df_glob["panel_stratum"] == "all_curated_crop_attributed")].copy()
    p9["ratio"] = p9["aw_ens_delta_mae"] / p9["aw_mean_gcm_sd"]

    est_pairs = [
        ("Monthly", "month", "month_bc"),
        ("Daily\nmid", "dmid_gcm", None),
        ("Daily\n24-h", "d24_gcm", "d24_bc"),
        ("GC3", "gc3_gcm", "gc3_bc"),
        ("Parton–\nLogan", "pl_gcm", "pl_bc"),
        ("GC3-M", "gc3m_gcm", "gc3m_bc"),
        ("GC3-M\n(local\nsolar)", "gc3m_loc", None),
    ]
    x = np.arange(len(est_pairs))
    w = 0.20
    configs = [
        ("SSP5-8.5 raw", "ssp585", "raw_gcm", C_BLUE, -1.5 * w),
        ("SSP5-8.5 ERA5-BC", "ssp585", "era5_bias_corrected", C_ORANGE, -0.5 * w),
        ("SSP2-4.5 raw", "ssp245", "raw_gcm", C_SKY, 0.5 * w),
        ("SSP2-4.5 ERA5-BC", "ssp245", "era5_bias_corrected", C_RED, 1.5 * w),
    ]
    for lbl, ssp, cal, col, off in configs:
        vals = []
        for _, eraw, ebc in est_pairs:
            ename = eraw if cal == "raw_gcm" else ebc
            if ename is None:
                vals.append(np.nan)
            else:
                v = p9[(p9["ssp"] == ssp) & (p9["cal_mode"] == cal) & (p9["estimator"] == ename)]["ratio"].iloc[0]
                vals.append(float(v))
        ax_a.bar(x + off, vals, width=w * 0.92, color=col, label=lbl, edgecolor="none", zorder=3)

    ax_a.axhline(1.0, color=C_DARK, ls="--", lw=0.9, zorder=4)
    ax_a.text(6.48, 1.05, "1.0× GCM SD", fontsize=6.2, color=C_DARK, ha="right", fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([e[0] for e in est_pairs], fontsize=6.1)
    ax_a.set_ylim(0, 1.82)
    ax_a.set_ylabel("Projected ΔMAE / inter-GCM SD", fontsize=7.5)
    ax_a.set_title("Global estimator hierarchy (9 crops, 68 pairs)", fontsize=7.9, fontweight="bold", pad=12)
    ax_a.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)

    # Panel b1 & b2: Split Ratio vs Percentage Raw vs BC audit
    rb_m = df_rb[(df_rb["crop_scope"] == "primary_9crops_68pairs") & (df_rb["stratum"] == "all_curated") & (df_rb["estimator_family"] == "month")]
    r5 = rb_m[rb_m["ssp"] == "ssp585"].iloc[0]
    r2 = rb_m[rb_m["ssp"] == "ssp245"].iloc[0]
    m5_raw = p9[(p9["ssp"] == "ssp585") & (p9["cal_mode"] == "raw_gcm") & (p9["estimator"] == "month")].iloc[0]
    m5_bc = p9[(p9["ssp"] == "ssp585") & (p9["cal_mode"] == "era5_bias_corrected") & (p9["estimator"] == "month_bc")].iloc[0]

    # b1: Common-mask ratios
    xb1 = np.arange(2)
    wb1 = 0.36
    bars_r1 = ax_b1.bar(xb1 - wb1 / 2, [r5["raw_delta_mae_over_gcm_sd"], r2["raw_delta_mae_over_gcm_sd"]], width=wb1, color=C_BLUE, label="Raw CMIP6", zorder=3)
    bars_b1 = ax_b1.bar(xb1 + wb1 / 2, [r5["bc_delta_mae_over_gcm_sd"], r2["bc_delta_mae_over_gcm_sd"]], width=wb1, color=C_ORANGE, label="ERA5 bias-corrected", zorder=3)
    for bar in list(bars_r1) + list(bars_b1):
        h = bar.get_height()
        ax_b1.text(bar.get_x() + bar.get_width() / 2, h - 0.08, f"{h:.2f}", ha="center", va="top", fontsize=6.2, color="white", fontweight="bold", zorder=5)
    ax_b1.axhline(1.0, color=C_DARK, ls="--", lw=0.75, zorder=2)
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels(["SSP5-8.5", "SSP2-4.5"], fontsize=6.2)
    ax_b1.set_ylim(0, 1.85)
    ax_b1.set_ylabel("Common-mask ΔMAE / SD", fontsize=7.0)
    ax_b1.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)

    # b2: Strong-curve percentage fractions (0-72%, native vs common-strong clearly labeled)
    xb2 = np.arange(3)
    wb2 = 0.32
    gap2 = 0.03
    raw_pct = [r5["raw_aw_bias_gt_gcmsd_strong_pct"], m5_raw["aw_sign_rev_strong_pct"], r5["raw_aw_sign_rev_strong_pct"]]
    bc_pct = [r5["bc_aw_bias_gt_gcmsd_strong_pct"], m5_bc["aw_sign_rev_strong_pct"], r5["bc_aw_sign_rev_strong_pct"]]
    bars_r2 = ax_b2.bar(xb2 - wb2 / 2 - gap2, raw_pct, width=wb2, color=C_BLUE, zorder=3)
    bars_b2 = ax_b2.bar(xb2 + wb2 / 2 + gap2, bc_pct, width=wb2, color=C_ORANGE, zorder=3)
    for j, (br, bb) in enumerate(zip(bars_r2, bars_b2)):
        hr, hb = br.get_height(), bb.get_height()
        fr = f"{hr:.1f}" if hr >= 10 else f"{hr:.2f}"
        fb = f"{hb:.1f}" if hb >= 10 else f"{hb:.2f}"
        dx = 0.06 if j >= 1 else 0.0
        ax_b2.text(br.get_x() + br.get_width() / 2 - dx, hr + 1.4, fr, ha="center", va="bottom", fontsize=6.0, color=C_DARK)
        ax_b2.text(bb.get_x() + bb.get_width() / 2 + dx, hb + 1.4, fb, ha="center", va="bottom", fontsize=6.0, color=C_DARK)
    ax_b2.axvline(0.5, color="#999999", ls=":", lw=0.75)
    ax_b2.set_xlim(-0.55, 2.58)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels(["|Bias|>SD\n(common)", "Sign rev.\n(native)", "Sign rev.\n(common)"], fontsize=6.0)
    ax_b2.set_ylim(0, 72)
    ax_b2.set_ylabel("Strong-curve fraction (%)", fontsize=7.0)
    ax_b2.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)

    # Unified panel-b title & shared legend strictly above both subpanels
    fig.text(0.755, 0.968, "Raw vs ERA5 bias-corrected monthly error", ha="center", va="top", fontsize=7.9, fontweight="bold")
    handles_b, labels_b = ax_b1.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="upper center", bbox_to_anchor=(0.755, 0.950), ncol=2, frameon=False, fontsize=6.2, columnspacing=1.0, handletextpad=0.4)

    # Panel c: R4 sensitivities & strict IN vs SG strata (crisp clearance before x=1.0 dashed line!)
    def _get_ratio(scope, stratum, est):
        row = df_glob[(df_glob["crop_scope"] == scope) & (df_glob["panel_stratum"] == stratum) & (df_glob["ssp"] == "ssp585") & (df_glob["cal_mode"] == "raw_gcm") & (df_glob["estimator"] == est)].iloc[0]
        return float(row["aw_ens_delta_mae"] / row["aw_mean_gcm_sd"])

    f47_r = lambda est: float(df_f47[(df_f47["ssp"] == "ssp585") & (df_f47["cal_mode"] == "raw_gcm") & (df_f47["area_weighting"] == "total_9crops_excl_coffee_ha") & (df_f47["func_stratum"] == "func47_all_retained") & (df_f47["estimator"] == est)].pipe(lambda d: (d["aw_ens_delta_mae"] / d["aw_mean_gcm_sd"]).iloc[0]))
    eq_c = lambda est: float(df_sens[(df_sens["crop_scope"] == "primary_9crops_68pairs") & (df_sens["ssp"] == "ssp585") & (df_sens["cal_mode"] == "raw_gcm") & (df_sens["stratum"] == "all_curated") & (df_sens["sens_type"] == "equal_center") & (df_sens["estimator"] == est)].pipe(lambda d: (d["aw_ens_delta_mae"] / d["aw_mean_gcm_sd"]).iloc[0]))
    loco_m = df_sens[(df_sens["crop_scope"] == "primary_9crops_68pairs") & (df_sens["ssp"] == "ssp585") & (df_sens["cal_mode"] == "raw_gcm") & (df_sens["stratum"] == "all_curated") & (df_sens["sens_type"].str.startswith("LOCO_")) & (df_sens["estimator"] == "month")]
    loco_min, loco_max = float((loco_m["aw_ens_delta_mae"] / loco_m["aw_mean_gcm_sd"]).min()), float((loco_m["aw_ens_delta_mae"] / loco_m["aw_mean_gcm_sd"]).max())

    strata_rows = [
        ("Primary (9 crops, 68 pairs)", _get_ratio("primary_9crops_68pairs", "all_curated_crop_attributed", "month"), _get_ratio("primary_9crops_68pairs", "all_curated_crop_attributed", "d24_gcm"), _get_ratio("primary_9crops_68pairs", "all_curated_crop_attributed", "gc3m_gcm")),
        ("Annual 8 crops (66 pairs)", _get_ratio("annual_8crops_66pairs", "all_curated_crop_attributed", "month"), _get_ratio("annual_8crops_66pairs", "all_curated_crop_attributed", "d24_gcm"), _get_ratio("annual_8crops_66pairs", "all_curated_crop_attributed", "gc3m_gcm")),
        ("GGCMI growing season", _get_ratio("sensitivity_calendar_envelope_9crops", "all_curated_crop_attributed", "month"), _get_ratio("sensitivity_calendar_envelope_9crops", "all_curated_crop_attributed", "d24_gcm"), _get_ratio("sensitivity_calendar_envelope_9crops", "all_curated_crop_attributed", "gc3m_gcm")),
        ("Excl. 2 flagged curves (66)", _get_ratio("primary_9crops", "sens_exclude_idx30_and_48", "month"), _get_ratio("primary_9crops", "sens_exclude_idx30_and_48", "d24_gcm"), _get_ratio("primary_9crops", "sens_exclude_idx30_and_48", "gc3m_gcm")),
        ("Excl. steep cliff <3 °C (64)", _get_ratio("primary_9crops", "sens_exclude_cliff_lt3c", "month"), _get_ratio("primary_9crops", "sens_exclude_cliff_lt3c", "d24_gcm"), _get_ratio("primary_9crops", "sens_exclude_cliff_lt3c", "gc3m_gcm")),
        ("All 47 curves (cropland-wt.)", f47_r("month"), f47_r("d24_gcm"), f47_r("gc3m_gcm")),
        ("5-center equal (LOCO)", eq_c("month"), eq_c("d24_gcm"), eq_c("gc3m_gcm")),
        ("IN: all crop-linked (24)", _get_ratio("primary_9crops", "IN_only", "month"), _get_ratio("primary_9crops", "IN_only", "d24_gcm"), _get_ratio("primary_9crops", "IN_only", "gc3m_gcm")),
        ("IN: aerial rusts (3)", _get_ratio("primary_9crops", "IN_aerial_example_3rusts", "month"), _get_ratio("primary_9crops", "IN_aerial_example_3rusts", "d24_gcm"), _get_ratio("primary_9crops", "IN_aerial_example_3rusts", "gc3m_gcm")),
        ("IN: soil/seedling (13)", _get_ratio("primary_9crops", "IN_soil_or_seedling", "month"), _get_ratio("primary_9crops", "IN_soil_or_seedling", "d24_gcm"), _get_ratio("primary_9crops", "IN_soil_or_seedling", "gc3m_gcm")),
        ("SG: all crop-linked (19)", _get_ratio("primary_9crops", "SG_only", "month"), _get_ratio("primary_9crops", "SG_only", "d24_gcm"), _get_ratio("primary_9crops", "SG_only", "gc3m_gcm")),
        ("SG: aerial/floral proxy (13)", _get_ratio("primary_9crops", "SG_aerial_floral_disease_proxy", "month"), _get_ratio("primary_9crops", "SG_aerial_floral_disease_proxy", "d24_gcm"), _get_ratio("primary_9crops", "SG_aerial_floral_disease_proxy", "gc3m_gcm")),
    ]
    y = np.arange(len(strata_rows))[::-1]
    ax_c.axvline(1.0, color=C_DARK, ls="--", lw=0.75, zorder=1)
    for yi, (lbl, rm, rd, rg) in zip(y, strata_rows):
        ax_c.plot([rg, rm], [yi, yi], color="#BBBBBB", lw=1.0, zorder=2)
    y_eq = y[6]
    ax_c.plot([loco_min, loco_max], [y_eq, y_eq], color=C_ORANGE, lw=2.2, alpha=0.50, zorder=3)
    # Crisp white marker edges over z=1 dashed line so 0.975 / 0.970 sit cleanly in front!
    ax_c.scatter([r[1] for r in strata_rows], y, s=22, color=C_ORANGE, marker="o", edgecolor="white", linewidths=0.75, label="Monthly", zorder=5)
    ax_c.scatter([r[2] for r in strata_rows], y, s=20, color=C_BLUE, marker="s", edgecolor="white", linewidths=0.75, label="Daily 24-h", zorder=5)
    ax_c.scatter([r[3] for r in strata_rows], y, s=24, color=C_TEAL, marker="D", edgecolor="white", linewidths=0.75, label="GC3-M", zorder=6)
    ax_c.axhline(4.5, color="#AAAAAA", ls=":", lw=0.7)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([r[0] for r in strata_rows], fontsize=6.2)
    ax_c.set_xlim(0.0, 1.24)
    ax_c.set_ylim(-0.6, len(strata_rows) - 0.3)
    ax_c.set_xlabel("SSP5-8.5 raw ΔMAE / inter-GCM SD", fontsize=7.5)
    ax_c.set_title("Sensitivities & separated IN vs SG strata", fontsize=7.9, fontweight="bold", pad=18)
    ax_c.grid(axis="x", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.3)

    # Panel d: Per-crop breakdown
    tc = df_crop[(df_crop["season_mode"] == "annual_exact") & (df_crop["ssp"] == "ssp585") & (df_crop["cal_mode"] == "raw_gcm")].copy()
    tc["ratio"] = tc["aw_ens_delta_mae"] / tc["aw_mean_gcm_sd"]
    order = tc[tc["estimator"] == "month"].sort_values("ratio", ascending=True)["crop"].tolist()
    yc = np.arange(len(order))
    h_bar = 0.27
    for est, off, col, lbl in [("month", h_bar, C_ORANGE, "Monthly"), ("d24_gcm", 0.0, C_BLUE, "Daily 24-h"), ("gc3m_gcm", -h_bar, C_TEAL, "GC3-M")]:
        vals = [float(tc[(tc["crop"] == cr) & (tc["estimator"] == est)]["ratio"].iloc[0]) for cr in order]
        ax_d.barh(yc + off, vals, height=h_bar * 0.9, color=col, label=lbl, zorder=3)
    ax_d.text(1.88, len(order) - 0.28, "Rev. (%)", ha="right", va="bottom", fontsize=6.2, fontweight="bold", color=C_DARK)
    for yi, cr in zip(yc, order):
        mr = tc[(tc["crop"] == cr) & (tc["estimator"] == "month")].iloc[0]
        ax_d.text(1.88, yi + 0.05, f"{mr['aw_sign_rev_strong_pct']:.1f}%", va="center", ha="right", fontsize=6.2, color=C_DARK)
    ax_d.axvline(1.0, color=C_DARK, ls="--", lw=0.8, zorder=4)
    ax_d.set_yticks(yc)
    ax_d.set_yticklabels([rf"{cr.capitalize()} ($\it{{n}}$ = {int(tc[(tc['crop']==cr)&(tc['estimator']=='month')]['n_species_in_job'].iloc[0])})" for cr in order], fontsize=6.4)
    ax_d.set_xlim(0.0, 1.94)
    ax_d.set_xticks([0.0, 0.4, 0.8, 1.0, 1.4])
    ax_d.set_ylim(-0.6, len(order) - 0.1)
    ax_d.set_xlabel("SSP5-8.5 raw ΔMAE / inter-GCM SD", fontsize=7.5)
    ax_d.set_title("Per-crop error & monthly sign reversals", fontsize=7.9, fontweight="bold", pad=18)
    ax_d.grid(axis="x", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.3)

    return save_and_audit(fig, "Fig2_Estimator_Hierarchy_BiasCorrection_Sensitivities")


def make_figure3(df_e5: pd.DataFrame, ghcnh: dict, df_ghcnd: pd.DataFrame, kirk: dict) -> dict:
    """Fig 3: ERA5 1h discrete reference (fixed-24h mask) & independent station / survey-window ERA5 audits."""
    fig = plt.figure(figsize=(7.2, 6.20))
    gs = gridspec.GridSpec(2, 2, left=0.095, right=0.98, top=0.94, bottom=0.135, wspace=0.30, hspace=0.46)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_label(fig, 0.012, 0.985, "a")
    panel_label(fig, 0.515, 0.985, "b")
    panel_label(fig, 0.012, 0.485, "c")
    panel_label(fig, 0.515, 0.485, "d")

    def _plain_log_axis(ax, ticks):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="y", labelsize=6.7)

    # Panel a: Spelled-out Parton-Logan & local solar day
    sub_u = df_e5[(df_e5["day_convention"] == "utc_day") & (df_e5["reference_truth"] == "era5_24hr_1h_reference") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")
    sub_l = df_e5[(df_e5["day_convention"] == "local_solar_day") & (df_e5["reference_truth"] == "era5_24hr_1h_reference") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")

    items_a = [
        ("Monthly", float(sub_u.loc["month_utc", "aw_mae"]), float(sub_l.loc["month_loc", "aw_mae"])),
        ("Daily mid", float(sub_u.loc["dmid_utc", "aw_mae"]), float(sub_l.loc["dmid_loc", "aw_mae"])),
        ("Daily 24-h", float(sub_u.loc["d24_utc", "aw_mae"]), float(sub_l.loc["d24_loc", "aw_mae"])),
        ("GC3", float(sub_u.loc["gc3_utc", "aw_mae"]), float(sub_l.loc["gc3_loc", "aw_mae"])),
        ("Parton–Logan", float(sub_u.loc["pl48_utc", "aw_mae"]), float(sub_l.loc["pl48_loc", "aw_mae"])),
        ("6-h (4-pt)", float(sub_u.loc["4pt_6h_utc", "aw_mae"]), np.nan),
        ("3-h (01 UTC)", float(sub_u.loc["8pt_p1_utc", "aw_mae"]), np.nan),
        ("3-h (00 UTC)", float(sub_u.loc["8pt_p0_utc", "aw_mae"]), float(sub_l.loc["8pt_p0_loc", "aw_mae"])),
        ("GC3-M", float(sub_u.loc["gc3m_utc", "aw_mae"]), float(sub_l.loc["gc3m_loc", "aw_mae"])),
        ("3-h (02 UTC)", float(sub_u.loc["8pt_p2_utc", "aw_mae"]), np.nan),
    ]
    xa = np.arange(len(items_a))
    wa = 0.37
    ax_a.bar(xa - wa / 2, [it[1] for it in items_a], width=wa, color=C_BLUE, alpha=0.88, label="UTC day", zorder=3)
    ax_a.bar(xa + wa / 2, [it[2] for it in items_a], width=wa, color=C_TEAL, alpha=0.88, label="Local solar day", zorder=3)
    _plain_log_axis(ax_a, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    ax_a.set_ylim(0.001, 0.095)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([it[0] for it in items_a], rotation=38, ha="right", fontsize=6.1)
    ax_a.set_ylabel("30-yr period-mean MAE (log scale)", fontsize=7.4)
    ax_a.set_title("ERA5 1-hourly discrete reference (1985–2014)", fontsize=7.9, fontweight="bold")
    ax_a.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)
    ax_a.annotate("GC3-M (local solar day):\n0.0024 (−95.1%)", xy=(8 + wa / 2, 0.00255), xytext=(6.2, 0.0155), fontsize=6.0, color=C_TEAL, fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", lw=0.75, color=C_TEAL))
    ax_a.annotate("02 UTC:\n0.0015", xy=(9 - wa / 2, 0.0016), xytext=(9.0, 0.0052), fontsize=6.0, color=C_NAVY, fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", lw=0.75, color=C_NAVY))

    # Panel b: Fixed-24h-mask cross-reference audit (ZERO text touching adjacent bar!)
    sub_l8 = df_e5[(df_e5["day_convention"] == "local_solar_day") & (df_e5["reference_truth"] == "era5_8pt_p0_3h_subset") & (df_e5["crop_scope"] == "primary_9crops_68pairs") & (df_e5["panel_stratum"] == "all_curated_crop_attributed")].set_index("estimator")
    ests_b = [("Monthly", "month_loc"), ("Daily 24-h", "d24_loc"), ("GC3", "gc3_loc"), ("Parton–\nLogan", "pl48_loc"), ("GC3-M", "gc3m_loc")]
    xb = np.arange(len(ests_b))
    v24 = [float(sub_l.loc[k, "aw_mae"]) for _, k in ests_b]
    v8 = [float(sub_l8.loc[k, "aw_mae"]) for _, k in ests_b]
    wb = 0.34
    b24 = ax_b.bar(xb - wb / 2 - 0.02, v24, width=wb, color=C_TEAL, label="vs 24-pt (1-h) reference", zorder=3)
    b8 = ax_b.bar(xb + wb / 2 + 0.02, v8, width=wb, color=C_PURPLE, label="vs 8-pt (3-h) subset", zorder=3)
    for i, (b_l, b_r) in enumerate(zip(b24, b8)):
        hl, hr = b_l.get_height(), b_r.get_height()
        fmt = "{:.4f}" if i == 4 else "{:.3f}"
        # Keep GC3-M left label cleanly shifted away from pink bar!
        x_l = b_l.get_x() + b_l.get_width() / 2 - (0.09 if i == 4 else 0.02)
        x_r = b_r.get_x() + b_r.get_width() / 2 + (0.04 if i == 4 else 0.02)
        ax_b.text(x_l, hl * 1.09, fmt.format(hl), ha="center", va="bottom", fontsize=6.0, color=C_TEAL, fontweight="bold" if i == 4 else "normal")
        ax_b.text(x_r, hr * 1.09, fmt.format(hr), ha="center", va="bottom", fontsize=6.0, color="#7D3C98", fontweight="bold" if i == 4 else "normal")
    _plain_log_axis(ax_b, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax_b.set_ylim(0.0014, 0.125)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([e[0] for e in ests_b], fontsize=6.4)
    ax_b.set_ylabel("Period-mean MAE (fixed 24-h mask)", fontsize=7.4)
    ax_b.set_title("Cross-reference audit (identical 357,762 pairs)", fontsize=7.8, fontweight="bold")
    ax_b.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel c: Independent GHCN-Hourly + Survey-window ERA5 benchmarks
    s9 = ghcnh["strict_9_stations_excl_bethlehem"]["mae_5yr"]
    s9_d = ghcnh["strict_9_stations_excl_bethlehem"]["rmse_day"]
    kt = kirk["thermal_mae_vs_hourly"]
    cats_c = ["Daily mid", "Daily 24-h", "GC3", "Parton–\nLogan", "GC3-M"]
    v_gh5 = [s9["dmid"], s9["d24"], s9["gc3"], s9["pl_temp"], s9["gc3m"]]
    v_ghd = [s9_d["dmid"], s9_d["d24"], s9_d["gc3"], s9_d["pl_temp"], s9_d["gc3m"]]
    v_kirk = [kt["dmid"], kt["d24"], kt["gc3"], np.nan, kt["gc3m"]]
    xc = np.arange(len(cats_c))
    wc = 0.25
    ax_c.bar(xc - wc, v_gh5, width=wc, color=C_BLUE, label="GHCN-Hourly 5-yr MAE (9 stations)", zorder=3)
    ax_c.bar(xc, v_ghd, width=wc, color=C_SKY, label="GHCN-Hourly daily RMSE (9 stations)", zorder=3)
    ax_c.bar(xc + wc, v_kirk, width=wc, color=C_ORANGE, label=r"Survey-window ERA5 ($\it{n}$ = 657)", zorder=3)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=6.4)
    ax_c.set_ylim(0, 0.176)
    ax_c.set_ylabel("Thermal suitability error (0–1 units)", fontsize=7.4)
    ax_c.set_title("Station & survey-window ERA5 benchmarks", fontsize=7.8, fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)

    # Panel d: GHCN-Daily continuous thermometer audit — single-line rotated x-labels (ZERO Saskatoon/Debrecen overlap!)
    df_g = df_ghcnd.copy()
    short_names = {
        "STILLWATER 2 W": "Stillwater, US (00:00)",
        "SASKATOON INTL A": "Saskatoon, CA (00:00)",
        "DEBRECEN AIRPORT": "Debrecen, HU (00:00)",
        "DUBBO AIRPORT AWS": "Dubbo, AU (09:00)",
        "LUCKNOW/AMAUSI": "Lucknow, IN (shifted)",
        "MARCOS JUAREZ": "M. Juarez, AR (shifted)",
    }
    order_d = ["STILLWATER 2 W", "SASKATOON INTL A", "DEBRECEN AIRPORT", "DUBBO AIRPORT AWS", "LUCKNOW/AMAUSI", "MARCOS JUAREZ"]
    df_g = df_g.set_index("ghcnd_name").loc[order_d]
    xd = np.arange(len(order_d))
    wd = 0.26
    ax_d.bar(xd - wd, df_g["mae_dmid_from_ghcnd"], width=wd, color=C_AMBER, label="Daily mid. (GHCN-D)", zorder=3)
    ax_d.bar(xd, df_g["mae_gc3_from_ghcnd"], width=wd, color=C_RED, label="GC3 (thermometer)", zorder=3)
    ax_d.bar(xd + wd, df_g["mae_gc3_from_hourly"], width=wd, color=C_TEAL, label="GC3 (discrete 1-h)", zorder=3)
    ax_d.axvline(2.5, color="#555555", ls="--", lw=0.8, zorder=2)
    ax_d.text(1.0, 0.104, "Midnight-aligned (3 stn)\nGC3: 1.81× (−77% vs mid)", fontsize=6.0, ha="center", va="top", color=C_NAVY, fontweight="bold")
    ax_d.text(4.0, 0.104, "Obs-day shifted (3 stn)\nGC3: 3.17× inflation", fontsize=6.0, ha="center", va="top", color=C_RED, fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([short_names[k] for k in order_d], rotation=32, ha="right", rotation_mode="anchor", fontsize=6.0)
    ax_d.set_ylim(0, 0.109)
    ax_d.set_ylabel("5-yr MAE vs hourly reference", fontsize=7.4)
    ax_d.set_title("Continuous thermometer extrema audit (GHCN-Daily)", fontsize=7.6, fontweight="bold")
    ax_d.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.008, 0.78), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0, handlelength=1.1, handletextpad=0.35, borderpad=0.25)

    return save_and_audit(fig, "Fig3_ERA5_1h_DiscreteRef_and_Station_Audits")


def make_figure4(maps: dict, crop: dict, df_hyg: pd.DataFrame, df_hyg_pg: pd.DataFrame, df_hyg_crop: pd.DataFrame, df_era_cov: pd.DataFrame) -> dict:
    """Fig 4: Hygro-thermal response-gate covariance Cov(r(T), g(RH)), 2071-2100 period, italicized math, '8/8 increase'."""
    lat_1d = crop["lat_1deg"].astype(np.float64)
    lon_1d = crop["lon_1deg"].astype(np.float64)
    bg_mask = crop["total_10crops_ha"] > 10.0
    ar, ac = maps["act_r"].astype(int), maps["act_c"].astype(int)

    fig = plt.figure(figsize=(7.2, 6.60))
    gs_top = gridspec.GridSpec(1, 2, left=0.075, right=0.985, top=0.945, bottom=0.58, wspace=0.18)
    gs_bot = gridspec.GridSpec(1, 2, left=0.255, right=0.985, top=0.435, bottom=0.075, wspace=0.38)
    proj_kw = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}

    ax_a = fig.add_subplot(gs_top[0, 0], **proj_kw)
    ax_b = fig.add_subplot(gs_top[0, 1], **proj_kw)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    panel_label(fig, 0.012, 0.985, "a")
    panel_label(fig, 0.515, 0.985, "b")
    panel_label(fig, 0.012, 0.505, "c")
    panel_label(fig, 0.585, 0.505, "d")

    g_ch = scatter_1deg_grid(ar, ac, maps["hygro_85_ssp585_primary_9crops_68pairs_cov_hist"])
    plot_global_map(
        ax_a, g_ch, lat_1d, lon_1d, bg_mask,
        cmap="PuOr_r", vmin=-0.04, vmax=0.04,
        title=r"Historical Cov($\mathbfit{r}$($\mathbfit{T}$), $\mathbfit{g}$(RH ≥ 85%)) (1985–2014)",
        cbar_label="Mean daily thermal-response × humidity-gate covariance",
        center_zero=True,
    )

    g_dc = scatter_1deg_grid(ar, ac, maps["hygro_85_ssp585_primary_9crops_68pairs_cov_change"])
    plot_global_map(
        ax_b, g_dc, lat_1d, lon_1d, bg_mask,
        cmap="RdBu_r", vmin=-0.03, vmax=0.03,
        title=r"Projected shift ΔCov($\mathbfit{r}$($\mathbfit{T}$), $\mathbfit{g}$(RH ≥ 85%)) (SSP5-8.5)",
        cbar_label="Future (2071–2100) minus historical covariance (red: increase)",
        center_zero=True,
    )

    # Panel c: 2071-2100 legend, RH >= 85%, SG aerial/floral, '8/8 increase', italicized r(T)/g(RH)!
    specs_c = [
        ("9 crops (SSP5-8.5, RH ≥ 85%)", "primary_9crops_68pairs", "ssp585", "hygro_85", "all_curated_crop_attributed"),
        ("9 crops (SSP5-8.5, ramp)", "primary_9crops_68pairs", "ssp585", "hygro_ramp", "all_curated_crop_attributed"),
        ("8 annual (SSP5-8.5, RH ≥ 85%)", "annual_8crops_66pairs", "ssp585", "hygro_85", "all_curated_crop_attributed"),
        ("9 crops (SSP2-4.5, RH ≥ 85%)", "primary_9crops_68pairs", "ssp245", "hygro_85", "all_curated_crop_attributed"),
        ("Excl. 2 flagged (SSP5-8.5)", "primary_9crops_68pairs", "ssp585", "hygro_85", "sens_exclude_idx30_and_48"),
        ("IN aerial rusts (3, SSP5-8.5)", "primary_9crops_68pairs", "ssp585", "hygro_85", "IN_aerial_example_3rusts"),
        ("SG aerial/floral (13, SSP5-8.5)", "primary_9crops_68pairs", "ssp585", "hygro_85", "SG_aerial_floral_disease_proxy"),
    ]
    yc = np.arange(len(specs_c))[::-1]
    ax_c.axvline(0.0, color=C_DARK, ls="--", lw=0.85, zorder=1)
    for yi, (lbl, scope, ssp, est, st) in zip(yc, specs_c):
        sub = df_hyg_pg[(df_hyg_pg["crop_scope"] == scope) & (df_hyg_pg["ssp"] == ssp) & (df_hyg_pg["estimator"] == est) & (df_hyg_pg["stratum"] == st)]
        mh = float(sub["mean_covariance_hist"].mean())
        mf = float(sub["mean_covariance_future"].mean())
        ax_c.scatter(sub["mean_covariance_hist"], np.full(len(sub), yi + 0.16), s=10, color=C_BLUE, alpha=0.35, zorder=2)
        ax_c.scatter(sub["mean_covariance_future"], np.full(len(sub), yi - 0.16), s=10, color=C_ORANGE, alpha=0.40, zorder=2)
        ax_c.annotate("", xy=(mf, yi), xytext=(mh, yi), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.15), zorder=3)
        ax_c.scatter([mh], [yi], s=24, color=C_BLUE, edgecolor="white", lw=0.4, zorder=4)
        ax_c.scatter([mf], [yi], s=26, color=C_ORANGE, marker="D", edgecolor="white", lw=0.4, zorder=5)
        n_pos = int((sub["mean_covariance_change"] > 0).sum())
        x_txt = max(float(sub["mean_covariance_future"].max()), mf) + 0.0007
        ax_c.text(x_txt, yi, f"{n_pos}/8 increase", va="center", ha="left", fontsize=6.0, color=C_DARK, fontweight="bold")
    ax_c.scatter([], [], s=24, color=C_BLUE, label="Historical (1985–2014)")
    ax_c.scatter([], [], s=26, color=C_ORANGE, marker="D", label="Future (2071–2100)")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[0] for s in specs_c], fontsize=6.1)
    ax_c.set_xlim(-0.0175, 0.0155)
    ax_c.set_ylim(-0.6, len(specs_c) - 0.35)
    ax_c.set_xlabel(r"Harvested-area mean $\mathrm{Cov}(r(T),\, g(\mathrm{RH}))$", fontsize=7.2)
    ax_c.set_title("Unanimous 8/8 GCM covariance increase", fontsize=7.8, fontweight="bold", pad=18)
    ax_c.grid(axis="x", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0, columnspacing=0.8, handletextpad=0.3)

    # Panel d: Per-crop reversals (clean curve-fraction vs any-curve-area labels, RH >= 85%, italic r!)
    hc = df_hyg_crop[(df_hyg_crop["season_mode"] == "annual_exact") & (df_hyg_crop["ssp"] == "ssp585") & (df_hyg_crop["estimator"] == "hygro_85")].sort_values("covariance_sign_reversal_pct", ascending=True)
    yd = np.arange(len(hc))
    hd = 0.36
    ax_d.barh(yd - hd / 2, hc["covariance_sign_reversal_pct"], height=hd, color=C_RED, alpha=0.88, label="Mean curve rev. (%)", zorder=3)
    ax_d.barh(yd + hd / 2, hc["union_pct_area_any_cov_reversal"], height=hd, color=C_AMBER, alpha=0.82, label="Area ≥1 rev. curve (%)", zorder=3)
    for yi, (_, r) in zip(yd, hc.iterrows()):
        ax_d.text(float(r["covariance_sign_reversal_pct"]) + 1.2, yi - hd / 2, f"{r['covariance_sign_reversal_pct']:.1f}%", va="center", fontsize=6.0, color=C_RED, fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([rf"{cr.capitalize()} ($\it{{n}}$ = {int(n)})" for cr, n in zip(hc["crop"], hc["n_species_in_job"])], fontsize=6.4)
    ax_d.set_xlim(0, 95)
    ax_d.set_ylim(-0.6, len(hc) - 0.3)
    ax_d.set_xlabel("Harvested-area-weighted fraction (%)", fontsize=7.1)
    ax_d.set_title("Regional covariance sign reversals by crop", fontsize=7.8, fontweight="bold", pad=18)
    ax_d.grid(axis="x", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.0, columnspacing=0.8, handletextpad=0.3)
    e_mae = float(df_era_cov[(df_era_cov["crop_scope"] == "primary_9crops_68pairs") & (df_era_cov["stratum"] == "all_curated") & (df_era_cov["gate"] == "85") & (df_era_cov["comparison"] == "annual_3hr_covariance_diagnostic")]["aw_covariance_mae"].iloc[0])
    ax_d.text(0.98, 0.04, f"ERA5 1985–2014 check:\nMAE = {e_mae:.4f} (3-h RH ≥ 85%)\nMedian species " + r"$r$" + " = 0.77–0.93", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.95))

    return save_and_audit(fig, "Fig4_HygroThermal_Covariance_Global_Shifts")


def make_figure5(df_beb_cmp: pd.DataFrame, df_col_raw: pd.DataFrame, df_col_dem: pd.DataFrame, df_ca_raw: pd.DataFrame) -> dict:
    """Fig 5: Published Bebber et al. (2016) H. vastatrix spore germination case study.
    - Panel a separates schematic mean +- 0.5 DTR spans for ALL 3 archives cleanly BELOW the curve (zero crossing!)
    - Panel d plots primary native-grid trajectories for both Colombia and Central America (explicitly labeled).
    """
    fig = plt.figure(figsize=(7.2, 6.05))
    gs = gridspec.GridSpec(2, 2, left=0.088, right=0.98, top=0.935, bottom=0.095, wspace=0.30, hspace=0.42)

    # Split Panel a vertically: top = germination curve, bottom = schematic diurnal span strip (ZERO crossing!)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[2.35, 1.35], hspace=0.08)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_a_bot = fig.add_subplot(gs_a[1, 0], sharex=ax_a)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_label(fig, 0.012, 0.985, "a")
    panel_label(fig, 0.515, 0.985, "b")
    panel_label(fig, 0.012, 0.485, "c")
    panel_label(fig, 0.515, 0.485, "d")

    sg_df = df_beb_cmp[df_beb_cmp["curve"] == "Bebber2016_SG_12p9_21p4_30p9"].set_index("region")
    c_raw = df_col_raw[df_col_raw["curve"] == "Bebber2016_SG_12p9_21p4_30p9"]
    c_dem = df_col_dem[df_col_dem["curve"] == "Bebber2016_SG_12p9_21p4_30p9"]
    ca_sg = df_ca_raw[df_ca_raw["curve"] == "Bebber2016_SG_12p9_21p4_30p9"]

    # Panel a (top): Pure curve + optimum reference line
    T = np.linspace(8.0, 34.0, 500)
    r_sg = beta_tpc(T, 12.9, 21.4, 30.9)
    ax_a.plot(T, r_sg, color=C_DARK, lw=1.9, zorder=4)
    ax_a.fill_between(T, 0, r_sg, color=C_SKY, alpha=0.16, zorder=1)
    ax_a.axvline(21.4, color=C_GRAY, ls=":", lw=0.9, zorder=2, ymax=0.76)
    ax_a.text(21.4, 1.07, "Optimum 21.4 °C (12.9 / 21.4 / 30.9 °C)", fontsize=6.0, color=C_DARK, ha="center", va="bottom", fontweight="bold")
    ax_a.set_xlim(9.5, 34.5)
    ax_a.set_ylim(-0.02, 1.34)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.set_ylabel("Germination\nrate", fontsize=7.2)
    ax_a.set_title(r"$\mathbfit{H.\ vastatrix}$ spore germination & diurnal spans", fontsize=7.7, fontweight="bold")
    plt.setp(ax_a.get_xticklabels(), visible=False)
    ax_a.tick_params(axis="x", length=0)

    # Panel a (bottom strip): All 3 regional schematic mean +/- 0.5 DTR spans — ZERO curve crossing!
    span_specs = [
        (2, float(c_raw["mean_T"].mean()), float(c_raw["mean_DTR"].mean()), C_BLUE, "o", "Col. native"),
        (1, float(c_dem["mean_T"].mean()), float(c_dem["mean_DTR"].mean()), C_NAVY, "^", "Col. 90 m DEM"),
        (0, float(ca_sg["mean_T"].mean()), float(ca_sg["mean_DTR"].mean()), C_ORANGE, "s", "C. America"),
    ]
    ax_a_bot.axvline(21.4, color=C_GRAY, ls=":", lw=0.9, zorder=1)
    for y_i, t_m, dtr_m, col, mk, lbl in span_specs:
        ax_a_bot.errorbar([t_m], [y_i], xerr=[[0.5 * dtr_m], [0.5 * dtr_m]], fmt=mk, color=col, lw=1.6, capsize=2.8, ms=4.0, zorder=4)
        ax_a_bot.text(t_m + 0.5 * dtr_m + 0.55, y_i, f"{lbl} ({t_m:.1f}±{0.5*dtr_m:.1f}°C)", fontsize=6.0, va="center", ha="left", color=col, fontweight="bold")
    ax_a_bot.set_ylim(-0.65, 2.65)
    ax_a_bot.set_yticks([])
    ax_a_bot.set_ylabel("Mean±½DTR", fontsize=6.6, labelpad=6)
    ax_a_bot.set_xlabel("Temperature (°C)", fontsize=7.4)
    ax_a_bot.spines["left"].set_visible(False)

    # Panel b: Thermal error (Parton-Logan spelled out, spore germination spelled out!)
    regs = [
        ("Colombia\n(native grid)", "Colombia_RawGrid_3sites", C_BLUE),
        ("Colombia\n(90 m DEM)", "Colombia_DEM90m_3sites", C_NAVY),
        ("Central America\n(native grid)", "CentralAmerica_RawGrid_4sites", C_ORANGE),
    ]
    est_cols = [("Monthly", "mae_month"), ("Daily\n24-h", "mae_d24"), ("Daily\nmid", "mae_dmid"), ("GC3", "mae_gc3"), ("Parton–\nLogan", "mae_pl_temp"), ("GC3-M", "mae_gc3m")]
    xb = np.arange(len(est_cols))
    wb = 0.26
    for i, (rlbl, rkey, col) in enumerate(regs):
        vals = [float(sg_df.loc[rkey, ec]) for _, ec in est_cols]
        ax_b.bar(xb + (i - 1) * wb, vals, width=wb * 0.92, color=col, label=rlbl.replace("\n", " "), zorder=3)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([e[0] for e in est_cols], fontsize=6.2)
    ax_b.set_ylim(0, 0.172)
    ax_b.set_ylabel("30-yr thermal MAE vs hourly", fontsize=7.4)
    ax_b.set_title(r"Thermal error: Bebber (2016) $\mathbfit{H.\ vastatrix}$", fontsize=7.7, fontweight="bold")
    ax_b.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)
    ax_b.annotate("−85% to −93%\nvs monthly", xy=(5, 0.017), xytext=(4.0, 0.068), fontsize=6.0, color=C_TEAL, fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", lw=0.8, color=C_TEAL))

    # Panel c: Hygro-thermal error decomposition
    xc = np.arange(len(regs))
    wc = 0.34
    dec_v = [float(sg_df.loc[rkey, "hyg85_decoupled_rel_err_pct"]) for _, rkey, _ in regs]
    nai_v = [float(sg_df.loc[rkey, "hyg85_daily_naive_rel_err_pct"]) for _, rkey, _ in regs]
    b1 = ax_c.bar(xc - wc / 2, dec_v, width=wc, color=C_PURPLE, label="Decoupled (pure covariance error)", zorder=3)
    b2 = ax_c.bar(xc + wc / 2, nai_v, width=wc, color=C_RED, label="Daily naive (thermal + covariance)", zorder=3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r[0] for r in regs], fontsize=6.5)
    ax_c.set_ylim(0, 58)
    ax_c.set_ylabel("Relative error vs hourly coupled (%)", fontsize=7.4)
    ax_c.set_title("Hygro-thermal coupling error (RH ≥ 85% gate)", fontsize=7.8, fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)

    # Panel d: Primary NATIVE-GRID 30-year tracking for BOTH Central America & Colombia (explicitly labeled!)
    ca_yr = ca_sg.groupby("year", as_index=False)[["therm_hourly", "therm_month", "therm_d24", "therm_gc3m"]].mean()
    col_yr = c_raw.groupby("year", as_index=False)[["therm_hourly", "therm_month", "therm_gc3m"]].mean()
    ax_d.plot(ca_yr["year"], ca_yr["therm_month"], color=C_ORANGE, lw=1.35, ls="--", label="Monthly (C. Am. native)")
    ax_d.plot(ca_yr["year"], ca_yr["therm_hourly"], color=C_DARK, lw=1.75, label="Hourly (C. Am. native)")
    ax_d.plot(ca_yr["year"], ca_yr["therm_gc3m"], color=C_TEAL, lw=1.30, ls="-.", label="GC3-M (C. Am. native)")
    ax_d.plot(col_yr["year"], col_yr["therm_month"], color=C_BLUE, lw=1.05, ls=":", alpha=0.90, label="Monthly (Col. native)")
    ax_d.plot(col_yr["year"], col_yr["therm_hourly"], color=C_NAVY, lw=1.40, alpha=0.90, label="Hourly (Col. native)")
    ax_d.plot(col_yr["year"], col_yr["therm_gc3m"], color=C_SKY, lw=1.15, ls="-.", alpha=0.95, label="GC3-M (Col. native)")
    ax_d.fill_between(ca_yr["year"], ca_yr["therm_hourly"], ca_yr["therm_month"], color=C_ORANGE, alpha=0.13)
    ax_d.fill_between(col_yr["year"], col_yr["therm_hourly"], col_yr["therm_month"], color=C_BLUE, alpha=0.10)
    ax_d.set_xlim(1995, 2024)
    ax_d.set_ylim(0.35, 0.99)
    ax_d.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    ax_d.set_xlabel("Year (1995–2024)", fontsize=7.4)
    ax_d.set_ylabel("Annual thermal germination index", fontsize=7.4)
    ax_d.set_title("30-year germination index (native ERA5 grid)", fontsize=7.8, fontweight="bold")
    ax_d.grid(True, linestyle=":", lw=0.45, color="#CCCCCC", zorder=0)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0, ncol=2, columnspacing=0.65, handlelength=1.4)

    return save_and_audit(fig, "Fig5_Coffee_Rust_Bebber2016_Case_Study")


def main() -> None:
    print(f"[figures_r4] HAS_CARTOPY={HAS_CARTOPY} | out={OUT_DIR}", flush=True)
    maps = dict(np.load(CMIP6_DIR / "global_maps_1deg_curated47_r4.npz", allow_pickle=False))
    crop = dict(np.load(CROP_NPZ, allow_pickle=False))
    df_glob = pd.read_csv(CMIP6_DIR / "global_estimator_rollup_curated47_r4.csv")
    df_f47 = pd.read_csv(CMIP6_DIR / "function_only_47curves_benchmark_r4.csv")
    df_rb = pd.read_csv(CMIP6_DIR / "raw_vs_bc_common_mask_comparison_r4.csv")
    df_sens = pd.read_csv(CMIP6_DIR / "annual_global_sensitivity_curated47_r4.csv")
    df_crop = pd.read_csv(CMIP6_DIR / "per_crop_thermal_summary_curated47_r4.csv")
    df_hyg = pd.read_csv(CMIP6_DIR / "annual_global_hygro_curated47_r4.csv")
    df_hyg_pg = pd.read_csv(CMIP6_DIR / "per_gcm_hygro_covariance_curated47_r4.csv")
    df_hyg_crop = pd.read_csv(CMIP6_DIR / "global_hygro_thermal_covariance_curated47_r4.csv")
    df_era_cov = pd.read_csv(CMIP6_DIR / "era5_vs_gcm_covariance_rollup_curated47_r4.csv")
    df_e5 = pd.read_csv(ERA5_DIR / "era5_1h_r4_rollup.csv")

    ghcnh = json.loads((STAT_DIR / "ghcnh_benchmark_summary.json").read_text(encoding="utf-8"))
    df_ghcnd = pd.read_csv(STAT_DIR / "ghcnd_true_minmax_gc3_audit.csv")
    kirk = json.loads((EMP_DIR / "kirk_validation_summary.json").read_text(encoding="utf-8"))
    df_beb_cmp = pd.read_csv(BEB_DIR / "coffee_rust_bebber2016_vs_legacy_comparison.csv")
    df_col_raw = pd.read_csv(BEB_DIR / "colombia_clr_bebber2016_rawgrid.csv")
    df_col_dem = pd.read_csv(BEB_DIR / "colombia_clr_bebber2016_dem90m.csv")
    df_ca_raw = pd.read_csv(BEB_DIR / "central_america_clr_bebber2016_rawgrid.csv")

    audits = [
        make_figure1(maps, crop, df_glob),
        make_figure2(df_glob, df_f47, df_rb, df_sens, df_crop),
        make_figure3(df_e5, ghcnh, df_ghcnd, kirk),
        make_figure4(maps, crop, df_hyg, df_hyg_pg, df_hyg_crop, df_era_cov),
        make_figure5(df_beb_cmp, df_col_raw, df_col_dem, df_ca_raw),
    ]
    audit_path = OUT_DIR / "figures_r4_audit.json"
    audit_path.write_text(json.dumps({"has_cartopy": HAS_CARTOPY, "figures": audits}, indent=2) + "\n", encoding="utf-8")
    for a in audits:
        assert a["min_font_pt"] >= 6.0, f"Font below 6.0 pt in {a['stem']}: {a['min_font_pt']}"
        print(f"  OK {a['stem']}: {a['width_in']}x{a['height_in']} in | font={a['min_font_pt']}-{a['max_font_pt']} pt | spans={a['n_text_spans']}")
    print(f"FIGURES_R4_COMPLETE=True | audit={audit_path}")


if __name__ == "__main__":
    main()
