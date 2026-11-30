#!/usr/bin/env python3
"""CODE2 v2.0.1: matched-support annual and daily-calendar scenario analysis.

Annual crop-area rollups sum metric-specific numerators and eligible harvested
areas. GGCMI system calendars are alternative exposure scenarios; their parent
crop areas are never summed as measured season-specific production areas.
The retained ERA5 comparison is an annual/monthly-climatology diagnostic.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

CROPS_10 = ("wheat", "rice", "maize", "potato", "soybean", "sorghum", "barley", "canola", "coffee", "cacao")
ANNUAL_CROPS_8 = ("wheat", "rice", "maize", "potato", "soybean", "sorghum", "barley", "canola")
SUB_CALENDARS = (("wheat_winter", "wheat"), ("wheat_spring", "wheat"), ("rice_1", "rice"), ("rice_2", "rice"))
DAYS_PER_MONTH = np.array([31.0, 28.25, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0], dtype=np.float32)

THERM_RAW_ESTS = ("month", "d24_gcm", "dmid_gcm", "gc3_gcm", "gc3m_gcm", "pl_gcm", "d24_loc", "gc3_loc", "gc3m_loc", "pl_loc")
THERM_BC_ESTS = ("month_bc", "d24_bc", "gc3_bc", "gc3m_bc", "pl_bc")


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def safe_wmean(vals: np.ndarray, weights: np.ndarray) -> float:
    """Strict NumPy finite-masked renormalized weighted mean; returns np.nan (NEVER 0.0!) if no finite support."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    fin = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(fin):
        return float("nan")
    ws = float(w[fin].sum())
    if ws <= 0.0:
        return float("nan")
    return float(np.sum(v[fin] * w[fin]) / ws)


def r_round(x: float | None, nd: int = 6) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), nd)


def collapse_months(arr_g12cs: np.ndarray, w_m12_c: np.ndarray) -> np.ndarray:
    """Weighted average over month axis (axis=1) for array (G, 12, C, S) and month weights (12, C).
    Strictly masks non-finite months and renormalizes weights per (G, C, S); returns (G, C, S) float64."""
    w = np.asarray(w_m12_c, dtype=np.float64)[None, :, :, None]  # (1, 12, C, 1)
    fin = np.isfinite(arr_g12cs) & (w > 0.0)
    num = np.where(fin, arr_g12cs * w, 0.0).sum(axis=1, dtype=np.float64)
    den = np.where(fin, w, 0.0).sum(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / den, np.nan)


def collapse_months_era5(arr_12cs: np.ndarray, w_m12_c: np.ndarray) -> np.ndarray:
    """Weighted average over month axis (axis=0) for ERA5 (12, C, S) -> (C, S) float64."""
    w = np.asarray(w_m12_c, dtype=np.float64)[:, :, None]
    fin = np.isfinite(arr_12cs) & (w > 0.0)
    num = np.where(fin, arr_12cs * w, 0.0).sum(axis=0, dtype=np.float64)
    den = np.where(fin, w, 0.0).sum(axis=0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / den, np.nan)


def collapse_months_paired(arrays: list[np.ndarray], weights: np.ndarray,
                           min_weight_coverage: float = 0.95) -> list[np.ndarray]:
    """Diagnostic only: collapse all arrays on identical, adequately covered months.

    Primary annual and calendar estimates are accumulated daily by the worker.
    This helper prevents independent missing-month renormalization in diagnostics.
    """
    common = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    w = np.asarray(weights, dtype=float)[None, :, :, None]
    expected = np.where(w > 0, w, 0).sum(axis=1)
    observed = np.where(common & (w > 0), w, 0).sum(axis=1)
    good = (expected > 0) & (observed >= min_weight_coverage * expected)
    return [np.where(good, collapse_months(np.where(common, a, np.nan), weights), np.nan)
            for a in arrays]


def weighted_ens_stats(arr_gcs: np.ndarray, g_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted ensemble mean, unweighted SD (ddof=1), and valid GCM count across axis 0.
    Returns (ens_mean, sd_gcm, n_valid) each (C, S)."""
    w = np.asarray(g_weights, dtype=np.float64)[:, None, None]
    fin = np.isfinite(arr_gcs)
    n_val = fin.sum(axis=0)
    num = np.where(fin, arr_gcs * w, 0.0).sum(axis=0, dtype=np.float64)
    den = np.where(fin, w, 0.0).sum(axis=0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ens_mean = np.where(den > 0.0, num / den, np.nan)
        # Unweighted inter-GCM SD (ddof=1 where n_val >= 2)
        mean_unw = np.where(n_val > 0, np.where(fin, arr_gcs, 0.0).sum(axis=0) / np.maximum(n_val, 1), np.nan)
        ss = np.where(fin, (arr_gcs - mean_unw[None, :, :]) ** 2, 0.0).sum(axis=0)
        sd_gcm = np.where(n_val >= 2, np.sqrt(ss / np.maximum(n_val - 1, 1)), np.nan)
    return ens_mean, sd_gcm, n_val


def strong_consensus_mask(
    ens_r3_hist: np.ndarray, d_r3_gcs: np.ndarray, ens_d_r3: np.ndarray,
    g_weights: np.ndarray, tau: float = 0.01, thresh: float = 0.75, min_gcms: int = 2,
    active_threshold: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """FIXED strong consensus mask:
      1. active: finite & ens_r3_hist >= 0.01 & n_valid_gcms >= min_gcms
      2. strong: active & |ens_d_r3| >= tau & weighted fraction of valid GCMs whose sign
         STRICTLY MATCHES sign(ens_d_r3) >= thresh!
    Explicitly eliminates the CODE1 counterexample ([+0.02]*6 + [-0.12]*2, mean=-0.015)."""
    fin_g = np.isfinite(d_r3_gcs)
    n_val = fin_g.sum(axis=0)
    active = np.isfinite(ens_r3_hist) & np.isfinite(ens_d_r3) & (ens_r3_hist >= active_threshold) & (n_val >= min_gcms)

    w = np.asarray(g_weights, dtype=np.float64)[:, None, None]
    ens_sgn = np.sign(ens_d_r3)  # -1, 0, +1
    agree_g = fin_g & (np.sign(d_r3_gcs) == ens_sgn[None, :, :]) & (ens_sgn[None, :, :] != 0.0)
    w_agree = np.where(agree_g, w, 0.0).sum(axis=0)
    w_tot = np.where(fin_g, w, 0.0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_agree = np.where(w_tot > 0.0, w_agree / w_tot, 0.0)
    strong = active & (np.abs(ens_d_r3) >= tau) & (frac_agree >= thresh)
    return active, strong


def per_pathogen_spatial_r(est_cs: np.ndarray, ref_cs: np.ndarray, mask_cs: np.ndarray) -> tuple[float, float, float, float]:
    """True Chaloner-style per-pathogen spatial correlation across grid cells (median, p25, p75) + pooled r."""
    rs = []
    for j in range(est_cs.shape[1]):
        m = mask_cs[:, j] & np.isfinite(est_cs[:, j]) & np.isfinite(ref_cs[:, j])
        if m.sum() >= 20:
            x, y = est_cs[m, j], ref_cs[m, j]
            if x.std() > 1e-9 and y.std() > 1e-9:
                rs.append(float(np.corrcoef(x, y)[0, 1]))
    med_r = float(np.median(rs)) if rs else float("nan")
    q25_r = float(np.percentile(rs, 25)) if rs else float("nan")
    q75_r = float(np.percentile(rs, 75)) if rs else float("nan")
    pm = mask_cs & np.isfinite(est_cs) & np.isfinite(ref_cs)
    if pm.sum() >= 20 and est_cs[pm].std() > 1e-9 and ref_cs[pm].std() > 1e-9:
        pool_r = float(np.corrcoef(est_cs[pm], ref_cs[pm])[0, 1])
    else:
        pool_r = float("nan")
    return med_r, q25_r, q75_r, pool_r


def area_weighted_cell_sp_mean(mat_cs: np.ndarray, mask_cs: np.ndarray, w_cell: np.ndarray) -> float:
    """Area-weighted mean across cells of the mean over valid pathogens in each cell (strictly finite!)."""
    m = mask_cs & np.isfinite(mat_cs)
    cnt = m.sum(axis=1)
    ok = (cnt > 0) & np.isfinite(w_cell) & (w_cell > 0.0)
    if not np.any(ok):
        return float("nan")
    cell_val = np.where(m[ok], mat_cs[ok], 0.0).sum(axis=1) / cnt[ok]
    return safe_wmean(cell_val, w_cell[ok])


def collapse_by_center(arr_gcs: np.ndarray, centers: list[str], uniq_centers: list[str]) -> np.ndarray:
    """Average sibling GCMs within each modeling center FIRST to form independent center trajectories (K_centers, C, S)."""
    out = np.full((len(uniq_centers), arr_gcs.shape[1], arr_gcs.shape[2]), np.nan, dtype=np.float64)
    for ci, ctr in enumerate(uniq_centers):
        idx = [gi for gi, c in enumerate(centers) if c == ctr]
        sub = arr_gcs[idx]
        fin = np.isfinite(sub)
        cnt = fin.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ci] = np.where(cnt > 0, np.where(fin, sub, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
    return out


def paired_arrays(*arrays: np.ndarray) -> list[np.ndarray]:
    """Apply a common GCM/cell/species mask BEFORE any ensemble/center averaging."""
    common = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return [np.where(common, a, np.nan) for a in arrays]


def paired_centers(arrays: list[np.ndarray], centers: list[str], unique: list[str]) -> list[np.ndarray]:
    return [collapse_by_center(a, centers, unique) for a in paired_arrays(*arrays)]


def cell_metric(mat: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Metric = sum(cell species-mean * harvested ha) / eligible harvested ha.

    The numerator includes the metric's scale (e.g. percent for percentage metrics).
    These additive terms, not total crop areas, define global rollups.
    """
    m = mask & np.isfinite(mat)
    n = m.sum(axis=1)
    eligible = (n > 0) & np.isfinite(weights) & (weights > 0)
    den = float(weights[eligible].sum())
    if den <= 0:
        return float('nan'), 0.0, 0.0
    vals = np.where(m, mat, 0).sum(axis=1) / np.maximum(n, 1)
    num = float((vals[eligible] * weights[eligible]).sum())
    return num / den, num, den


def evaluate_crop_matrix(
    r3_h_g: np.ndarray, d3_g: np.ndarray, re_h_g: np.ndarray, de_g: np.ndarray,
    w_cell: np.ndarray, g_weights: np.ndarray, tau: float = 0.01, thresh: float = 0.75,
    min_gcms: int = 2, active_threshold: float = 0.01, return_fields: bool = False
) -> dict:
    """Matched-support metrics; table and map callers share these exact fields."""
    rh, dr, eh, de = paired_arrays(r3_h_g, d3_g, re_h_g, de_g)
    pair = np.isfinite(rh)
    h3, _, n = weighted_ens_stats(rh, g_weights)
    d3, sd, _ = weighted_ens_stats(dr, g_weights)
    he, _, _ = weighted_ens_stats(eh, g_weights)
    delta_e, _, _ = weighted_ens_stats(de, g_weights)
    observed = (n >= min_gcms) & np.isfinite(h3) & np.isfinite(d3)
    active, strong = strong_consensus_mask(h3, dr, d3, g_weights, tau, thresh, min_gcms, active_threshold)
    abs_h, abs_d = np.abs(he - h3), np.abs(delta_e - d3)
    pg_h, _, _ = weighted_ens_stats(np.abs(eh-rh), g_weights)
    pg_d, _, _ = weighted_ens_stats(np.abs(de-dr), g_weights)
    pg_rev, _, _ = weighted_ens_stats(np.where(pair, (de*dr < 0).astype(float), np.nan), g_weights)
    reversal = delta_e * d3 < 0
    valid_sd = np.isfinite(sd) & (sd > 1e-9)
    gt_sd = abs_d > sd
    out = {}
    metric_specs = {
        'aw_ens_hist_mae': (abs_h, active),
        'aw_ens_delta_mae': (abs_d, active),
        'aw_pergcm_hist_mae': (pg_h, active),
        'aw_pergcm_delta_mae': (pg_d, active),
        'aw_mean_abs_delta_3hr': (np.abs(d3), active),
        'aw_mean_gcm_sd': (sd, active & valid_sd),
        'aw_sign_rev_active_pct': (100.0*reversal, active),
        'aw_sign_rev_strong_pct': (100.0*reversal, strong),
        'aw_within_gcm_rev_active_pct': (100.0*pg_rev, active),
        'aw_within_gcm_rev_strong_pct': (100.0*pg_rev, strong),
        'aw_bias_gt_gcmsd_active_pct': (100.0*gt_sd, active & valid_sd),
        'aw_bias_gt_gcmsd_strong_pct': (100.0*gt_sd, strong & valid_sd),
    }
    for key, (values, mask) in metric_specs.items():
        val, num, den = cell_metric(values, mask, w_cell)
        out[key], out[key+'_numerator'], out[key+'_denominator_ha'] = val, num, den
    obs_cell = np.any(observed, axis=1)
    observed_ha = float(w_cell[obs_cell].sum())
    total_ha = float(w_cell[np.isfinite(w_cell) & (w_cell > 0)].sum())
    for key, selected in [
        ('union_pct_area_any_strong_rev', np.any(strong & reversal, axis=1)),
        ('union_pct_area_any_strong_gtsd', np.any(strong & valid_sd & gt_sd, axis=1)),
        ('pct_area_has_strong_signal', np.any(strong, axis=1)),
    ]:
        num = 100.0 * float(w_cell[selected & obs_cell].sum())
        out[key] = num/observed_ha if observed_ha > 0 else float('nan')
        out[key+'_numerator'], out[key+'_denominator_ha'] = num, observed_ha
    out.update(eligible_observed_ha=observed_ha, total_host_crop_ha=total_ha,
               pct_crop_area_observed=100*observed_ha/total_ha if total_ha>0 else float('nan'),
               min_required_gcms=int(min_gcms), n_active_cell_sp_pairs=int(active.sum()),
               n_strong_cell_sp_pairs=int(strong.sum()), n_observed_cell_sp_pairs=int(observed.sum()),
               n_valid_gcm_min=int(n.min()) if n.size else 0,
               n_valid_gcm_median=float(np.median(n)) if n.size else float('nan'))
    rh_r = per_pathogen_spatial_r(he, h3, active)
    rd_r = per_pathogen_spatial_r(delta_e, d3, active)
    out.update(spatial_r_hist_per_sp_median=rh_r[0], spatial_r_hist_per_sp_q25=rh_r[1],
               spatial_r_hist_per_sp_q75=rh_r[2], spatial_r_hist_pooled=rh_r[3],
               spatial_r_delta_per_sp_median=rd_r[0], spatial_r_delta_per_sp_q25=rd_r[1],
               spatial_r_delta_per_sp_q75=rd_r[2], spatial_r_delta_pooled=rd_r[3])
    gcm_terms = [cell_metric(np.abs(de[gi]-dr[gi]), active & pair[gi], w_cell) for gi in range(len(rh))]
    gcm_maes = np.array([v[0] for v in gcm_terms]); finite = np.isfinite(gcm_maes)
    out['sd_across_gcm_delta_mae'] = float(np.std(gcm_maes[finite],ddof=1)) if finite.sum()>=2 else float('nan')
    if return_fields:
        out['_fields'] = dict(h3=h3, d3=d3, he=he, de=delta_e, sd=sd, active=active,
                              strong=strong, observed=observed, n_gcms=n,
                              paired_arrays=[rh,dr,eh,de], gcm_terms=gcm_terms)
    return out


def rollup_additive(rows: pd.DataFrame, group_keys: list[str]) -> pd.DataFrame:
    """Only additive metrics are pooled; correlations and SDs cannot be averaged."""
    result = []
    if rows.empty:
        return pd.DataFrame()
    metrics = [c[:-len('_numerator')] for c in rows.columns if c.endswith('_numerator')]
    for key, group in rows.groupby(group_keys, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_keys, key))
        row['total_host_crop_ha'] = float(group['total_host_crop_ha'].sum())
        row['eligible_observed_ha'] = float(group['eligible_observed_ha'].sum())
        row['pct_crop_area_observed'] = 100*row['eligible_observed_ha']/row['total_host_crop_ha'] if row['total_host_crop_ha']>0 else np.nan
        for metric in metrics:
            nums = pd.to_numeric(group[metric+'_numerator'],errors='coerce').to_numpy(float)
            dens = pd.to_numeric(group[metric+'_denominator_ha'],errors='coerce').to_numpy(float)
            good = np.isfinite(nums)&np.isfinite(dens)&(dens>0)
            num, den = float(nums[good].sum()), float(dens[good].sum())
            row[metric] = num/den if den>0 else np.nan
            row[metric+'_numerator'], row[metric+'_denominator_ha'] = num,den
        result.append(row)
    return pd.DataFrame(result)


def main() -> None:
    from functools import lru_cache
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--min-coverage', type=float, default=0.90)
    ap.add_argument('--min-gcm-fraction', type=float, default=0.75)
    ap.add_argument('--allow-partial', action='store_true', help='Explicit diagnostic only; no complete-run verdict.')
    args = ap.parse_args()
    if not 0.90 <= args.min_coverage <= 1 or not 0 < args.min_gcm_fraction <= 1:
        ap.error('min-coverage must be 0.90..1 (worker floor=0.90); min-gcm-fraction must be (0,1].')
    root, run_dir = Path(args.project_root).resolve(), Path(args.run_dir).resolve()
    an_dir = run_dir/'analysis'; an_dir.mkdir(parents=True,exist_ok=True)
    meta = json.loads((run_dir/'run_metadata.json').read_text())
    sp_df = pd.read_csv(run_dir/'inputs'/'curated_51_pathogens_v2.csv')
    prep = json.loads((run_dir/'prepare_status.json').read_text())
    if prep.get('status') != 'READY':
        raise RuntimeError('Run-local prepared inputs are not READY.')
    def processed(field):
        path = Path(prep[field])
        if not path.is_file():
            raise FileNotFoundError(f'Prepared run input missing ({field}): {path}')
        return path
    crop = dict(np.load(processed('cropgrids_npz'), allow_pickle=False))
    done = []
    pl_audit_rows = []
    for i in range(meta['n_gcms']):
        st_path = run_dir/'gcm_outputs'/f'task_{i:02d}_status.json'
        output = run_dir/'gcm_outputs'/f'task_{i:02d}_global_1deg_12mo.npz'
        if st_path.exists() and output.exists():
            st = json.loads(st_path.read_text())
            if st.get('status') == 'DONE':
                done.append((i,st['source_id'],st.get('modeling_center',st['source_id']),output))
                for period, diag in st.get('period_diagnostics', {}).items():
                    row = dict(gcm=st['source_id'], period=period,
                               scope='Sampled numerical-resolution diagnostic; not a uniform error bound')
                    row.update({k: v for k, v in diag.items() if k.startswith('pl_audit_')})
                    difference = row.get('pl_audit_abs_48_vs_96_max')
                    row['sampled_difference_exceeds_0p001'] = (float(difference) > .001) if difference is not None else None
                    pl_audit_rows.append(row)
    if not done or (len(done) != meta['n_gcms'] and not args.allow_partial):
        detail = f'Completed {len(done)}/{meta["n_gcms"]} GCMs; complete set required.'
        save_json(an_dir/'analyze_status.json',dict(status='FAILED',detail=detail,time_utc=now_utc()))
        raise RuntimeError(detail)
    handles = [np.load(t[3],allow_pickle=False) for t in done]
    n_g = len(handles); names=[t[1] for t in done]; centers=[t[2] for t in done]
    unique = sorted(set(centers)); wg=np.ones(n_g)/n_g
    required = max(2,int(np.ceil(args.min_gcm_fraction*meta['n_gcms'])))
    if args.allow_partial:
        required=max(2,int(np.ceil(args.min_gcm_fraction*n_g)))
    center_required = max(2,int(np.ceil(args.min_gcm_fraction*len(unique))))
    ar,ac = handles[0]['act_r'].astype(int), handles[0]['act_c'].astype(int)
    n_c=len(ar)
    for h in handles:
        if not np.array_equal(h['act_r'],ar) or not np.array_equal(h['act_c'],ac):
            raise ValueError('GCM crop grids differ.')
    scenarios=json.loads(str(handles[0]['scenario_specs'].item()))
    if isinstance(scenarios,dict): scenarios=scenarios['scenario_specs']
    for h in handles[1:]:
        if json.loads(str(h['scenario_specs'].item())) != json.loads(str(handles[0]['scenario_specs'].item())):
            raise ValueError('Scenario specifications differ across workers.')
    hosts={cr:np.where(sp_df['crops_matched'].fillna('').apply(lambda x:cr in x.split(';')).to_numpy())[0] for cr in CROPS_10}
    ha={cr:crop[f'ha_{cr}'][ar,ac].astype(float) for cr in CROPS_10}
    jobs=[]
    for cr in CROPS_10:
        jobs.append(dict(name=cr,crop=cr,kind='annual',mode='annual_exact',cells=np.where(ha[cr]>10)[0],species=hosts[cr]))
    for spec in scenarios:
        name=spec['name']; cells=handles[0][f'season_cells_{name}'].astype(int); species=handles[0][f'season_species_{name}'].astype(int)
        if not set(species).issubset(set(hosts[spec['crop']])):
            raise ValueError(f'Scenario {name} contains species outside curated hosts.')
        for h in handles[1:]:
            if not np.array_equal(h[f'season_cells_{name}'],cells) or not np.array_equal(h[f'season_species_{name}'],species):
                raise ValueError(f'Scenario {name} index mismatch.')
        jobs.append(dict(spec,mode='calendar_scenario',cells=cells,species=species))
    jobs=[j for j in jobs if len(j['cells']) and len(j['species'])]
    coverage_rows=[]
    @lru_cache(maxsize=6)
    def stack(key):
        missing=[names[i] for i,h in enumerate(handles) if key not in h]
        if missing: raise KeyError(f'Missing required worker key {key}: {missing}')
        return np.stack([h[key] for h in handles],axis=0)
    def load(job,tag,kind,est):
        prefix=f'annual_{tag}' if job['mode']=='annual_exact' else f'season_{tag}_{job["name"]}'
        vals=stack(f'{prefix}_{kind}_{est}').astype(np.float64)
        counts=stack(f'{prefix}_count_{est}').astype(np.float64)
        exp=stack(f'{prefix}_expected_days').astype(np.float64)
        if exp.ndim==1: exp=np.broadcast_to(exp[:,None],counts.shape)
        if job['mode']=='annual_exact':
            vals=vals[:,job['cells'],:][:,:,job['species']]
            counts,exp=counts[:,job['cells']],exp[:,job['cells']]
        if vals.shape[1:] != (len(job['cells']),len(job['species'])) or counts.shape!=vals.shape[:2]:
            raise ValueError(f'Invalid shape for {prefix}/{est}')
        with np.errstate(divide='ignore',invalid='ignore'):
            cov=np.where(exp>0,counts/exp,np.nan)
        if np.any(np.isfinite(cov)&(cov>1+1e-5)):
            raise ValueError(f'Valid counts exceed expected support: {prefix}/{est}')
        good=np.isfinite(cov)&(cov>=args.min_coverage)&(exp>0)
        vals=np.where(good[:,:,None],vals,np.nan)
        weights=ha[job['crop']][job['cells']]
        for gi,name in enumerate(names):
            coverage_rows.append(dict(scenario=job['name'],season_mode=job['mode'],crop=job['crop'],period=tag,
                estimator=est,kind=kind,gcm=name,expected_weighted_days=float(np.nansum(exp[gi])),
                valid_weighted_days=float(np.nansum(counts[gi])),min_cell_coverage=float(np.nanmin(cov[gi])) if np.isfinite(cov[gi]).any() else np.nan,
                area_weighted_coverage=safe_wmean(cov[gi],weights),coverage_eligible_ha=float(weights[good[gi]].sum()),
                total_host_crop_ha=float(weights.sum()),coverage_threshold=args.min_coverage))
        return vals
    def base(job,ssp,cal,est):
        return dict(scenario=job['name'],crop=job['crop'],calendar_kind=job['kind'],season_mode=job['mode'],
            ssp=ssp,cal_mode=cal,estimator=est,
            parent_crop_total_ha=float(ha[job['crop']][ha[job['crop']]>10].sum()),
            calendar_available_ha=float(ha[job['crop']][job['cells']].sum()),
            area_interpretation='harvested crop area' if job['mode']=='annual_exact' else 'parent-crop area with calendar coverage under an alternative; not observed system area')
    thermal=[]; singles=[]; sensitivities=[]; gcm_rows=[]; hygro=[]; era_rows=[]; errors=[]
    map_pack=dict(act_r=ar.astype(np.int16),act_c=ac.astype(np.int16),gcms=np.array(names,dtype=str),centers=np.array(centers,dtype=str))
    map_acc={}
    def add_map(job,ssp,cal,est,fields,weights):
        # Annual crops form one harvested-area composite; alternatives get separate maps.
        scope='annual_composite' if job['mode']=='annual_exact' else job['name']
        key=f'{cal}_{ssp}_{scope}_{est}'
        if key not in map_acc:
            map_acc[key]={k:np.zeros(n_c) for k in ('bias_num','delta_mae_num','reversal_num','eligible_ha','observed_ha','host_ha')}
        a=map_acc[key]; ci=job['cells']; active=fields['active']; count=active.sum(axis=1);good=count>0
        def cell_mean(v): return np.where(active,v,0).sum(axis=1)/np.maximum(count,1)
        a['bias_num'][ci[good]]+=cell_mean(fields['h3']-fields['he'])[good]*weights[good]
        a['delta_mae_num'][ci[good]]+=cell_mean(np.abs(fields['de']-fields['d3']))[good]*weights[good]
        a['reversal_num'][ci[good]]+=100*cell_mean((fields['de']*fields['d3']<0).astype(float))[good]*weights[good]
        a['eligible_ha'][ci[good]]+=weights[good]
        a['observed_ha'][ci[np.any(fields['observed'],axis=1)]]+=weights[np.any(fields['observed'],axis=1)]
        a['host_ha'][ci]+=weights
    for cal,ests in [('raw_gcm',THERM_RAW_ESTS),('era5_bias_corrected',THERM_BC_ESTS)]:
        for ssp in ('ssp245','ssp585'):
            for est in ests:  # At most one estimator pair is loaded, not a 20-stack cache.
                print(f'[analyze] {cal} {ssp} {est}',flush=True)
                ref='3hr_bc' if cal!='raw_gcm' else ('3hr_loc' if est.endswith('_loc') else '3hr')
                for job in jobs:
                    w=ha[job['crop']][job['cells']]
                    h3,f3,he,fe=paired_arrays(load(job,'hist','therm',ref),load(job,ssp,'therm',ref),
                                             load(job,'hist','therm',est),load(job,ssp,'therm',est))
                    d3,de=f3-h3,fe-he
                    info=base(job,ssp,cal,est)
                    metric=evaluate_crop_matrix(h3,d3,he,de,w,wg,min_gcms=required,return_fields=True)
                    fields=metric.pop('_fields'); thermal.append(dict(info,**metric))
                    add_map(job,ssp,cal,est,fields,w)
                    # Per-pathogen results use identical support and eligibility definitions.
                    for sj,spidx in enumerate(job['species']):
                        vals=[a[:,:,sj:sj+1] for a in (h3,d3,he,de)]
                        m=evaluate_crop_matrix(*vals,w,wg,min_gcms=required)
                        sr=sp_df.iloc[spidx]
                        singles.append(dict(info,species_index=int(spidx),species=str(sr.get('species_clean',spidx)),
                            process=str(sr['process']),iconic_disease_label=str(sr.get('iconic_disease_label','')),**m))
                    for gi,(value,num,den) in enumerate(fields['gcm_terms']):
                        gcm_rows.append(dict(info,gcm=names[gi],modeling_center=centers[gi],aw_delta_mae=value,numerator=num,denominator_ha=den))
                    # Center means must be formed after pairing sibling-model support.
                    ctr=paired_centers([h3,d3,he,de],centers,unique)
                    mc=evaluate_crop_matrix(*ctr,w,np.ones(len(unique))/len(unique),min_gcms=center_required)
                    sensitivities.append(dict(info,sens_type='equal_center',**mc))
                    if ssp=='ssp585' and cal=='raw_gcm':
                        for tau in (.005,.01,.02):
                            for threshold in (.667,.75,.875):
                                mt=evaluate_crop_matrix(h3,d3,he,de,w,wg,tau=tau,thresh=threshold,min_gcms=required)
                                sensitivities.append(dict(info,sens_type=f'threshold_tau{tau:g}_agree{threshold:g}',**mt))
                        for label,mask in [('IN',sp_df['process'].to_numpy()=='IN'),('SG',sp_df['process'].to_numpy()=='SG'),
                                           ('exclude_cliff',sp_df['is_cliff_lt3c'].to_numpy()==0)]:
                            keep=mask[job['species']]
                            if np.any(keep):
                                ms=evaluate_crop_matrix(*[a[:,:,keep] for a in (h3,d3,he,de)],w,wg,min_gcms=required)
                                sensitivities.append(dict(info,sens_type=label,**ms))
                        # Drop a center from center trajectories: remaining centers retain equal weights.
                        for ci,name in enumerate(unique):
                            keep=[x for x in range(len(unique)) if x!=ci]
                            if len(keep)>=2:
                                ml=evaluate_crop_matrix(*[a[keep] for a in ctr],w,np.ones(len(keep))/len(keep),
                                    min_gcms=max(2,int(np.ceil(args.min_gcm_fraction*len(keep)))))
                                sensitivities.append(dict(info,sens_type=f'LOCO_equal_center_drop_{name}',**ml))
                    if est in ('month','month_bc'):
                        dk='d24_gcm' if cal=='raw_gcm' else 'd24_bc'
                        arrays=paired_arrays(h3,f3,he,fe,load(job,'hist','therm',dk),load(job,ssp,'therm',dk))
                        hh,ff,mh,mf,dh,df=arrays
                        z=evaluate_crop_matrix(hh,ff-hh,mh,mf-mh,w,wg,min_gcms=required,return_fields=True)
                        active=z['_fields']['active']
                        dm,_,_=weighted_ens_stats(mf-mh,wg);dd,_,_=weighted_ens_stats(df-dh,wg);dr,_,_=weighted_ens_stats(ff-hh,wg)
                        syn,num,den=cell_metric(np.abs(dm-dd),active,w)
                        diu,num2,den2=cell_metric(np.abs(dd-dr),active,w)
                        errors.append(dict(info,component='month_minus_daily',metric=syn,numerator=num,denominator_ha=den))
                        errors.append(dict(info,component='daily_minus_3hr',metric=diu,numerator=num2,denominator_ha=den2))
                stack.cache_clear()
    # Hygro differences use one common historical/future model mask BEFORE means.
    for ssp in ('ssp245','ssp585'):
        for gate in ('85','ramp'):
            for job in jobs:
                w=ha[job['crop']][job['cells']]
                keys=[f'3hr_coupled_{gate}',f'3hr_decoupled_{gate}',f'daily_naive_{gate}']
                arr=paired_arrays(*[load(job,tag,'hygro',key) for tag in ('hist',ssp) for key in keys])
                hc,hd,hn,fc,fd,fn=arr
                met=evaluate_crop_matrix(hc,fc-hc,hn,fn-hn,w,wg,tau=.005,active_threshold=.005,min_gcms=required,return_fields=True)
                fld=met.pop('_fields');eligible=fld['observed']
                covh,_,_=weighted_ens_stats(hc-hd,wg);covf,_,_=weighted_ens_stats(fc-fd,wg)
                for key,v in [('mean_covariance_hist',covh),('mean_covariance_future',covf),('mean_abs_covariance_hist',np.abs(covh)),
                              ('mean_covariance_change',covf-covh)]:
                    val,num,den=cell_metric(v,eligible,w);met[key]=val;met[key+'_numerator']=num;met[key+'_denominator_ha']=den
                # Covariance reversal is a different event from the naive-vs-coupled trend reversal.
                eligible_cov=eligible&(np.abs(covh)>=.001)&(np.abs(covf)>=.001)
                val,num,den=cell_metric(100*(covh*covf<0),eligible_cov,w)
                met['covariance_sign_reversal_pct']=val;met['covariance_sign_reversal_pct_numerator']=num;met['covariance_sign_reversal_pct_denominator_ha']=den
                hygro.append(dict(base(job,ssp,'raw_gcm',f'hygro_{gate}'),**met))
            stack.cache_clear()
    # ERA5 comparison: annual matched at BOTH 6-hour (00/06/12/18 UTC) AND 3-hour (8-slot) sampling,
    # plus global 24-pt (1h) vs 8-pt (3h, phases 0/1/2h) vs 4-pt (6h) sampling convergence audit!
    epath=processed('era5_npz')
    era5_sampling_rows=[]
    with np.load(epath,allow_pickle=False) as e5:
        ecount=e5['era5_annual_valid_days'];eexpected=float(e5['era5_annual_expected_days'])
        evalid=ecount>=args.min_coverage*eexpected
        e5_files=set(e5.files)
        for gate in ('85','ramp'):
            ec=e5[f'era5_ann_coupled_{gate}'];ed=e5[f'era5_ann_decoupled_{gate}']
            has_3h_e5=(f'era5_ann_3hr_coupled_{gate}' in e5_files) and (f'era5_ann_3hr_decoupled_{gate}' in e5_files)
            ec3=e5[f'era5_ann_3hr_coupled_{gate}'] if has_3h_e5 else None
            ed3=e5[f'era5_ann_3hr_decoupled_{gate}'] if has_3h_e5 else None
            for job in [j for j in jobs if j['mode']=='annual_exact']:
                ci,si=job['cells'],job['species'];w=ha[job['crop']][ci]
                # 1. Exact 6-hour matched covariance diagnostic (00/06/12/18 UTC)
                gc,gd=paired_arrays(load(job,'hist','hygro',f'6hr_coupled_{gate}'),load(job,'hist','hygro',f'6hr_decoupled_{gate}'))
                cov,_,nv=weighted_ens_stats(gc-gd,wg)
                eref=(ec-ed)[ci][:,si]
                valid=np.isfinite(cov)&np.isfinite(eref)&(nv>=required)&evalid[ci,None]
                r=per_pathogen_spatial_r(cov,eref,valid)
                v,num,den=cell_metric(np.abs(cov-eref),valid,w)
                era_rows.append(dict(crop=job['crop'],gate=gate,comparison='annual_6hr_covariance_diagnostic',
                    aw_covariance_mae=v,numerator=num,denominator_ha=den,spatial_r_per_sp_median=r[0],
                    spatial_r_per_sp_q25=r[1],spatial_r_per_sp_q75=r[2],spatial_r_pooled=r[3],
                    n_valid_cell_sp_pairs=int(valid.sum()),min_required_gcms=required))
                # 2. Exact 3-hour matched covariance diagnostic (00/03/06/09/12/15/18/21 UTC, v2.0.2 1h ERA5)
                if has_3h_e5:
                    gc3,gd3=paired_arrays(load(job,'hist','hygro',f'3hr_coupled_{gate}'),load(job,'hist','hygro',f'3hr_decoupled_{gate}'))
                    cov3,_,nv3=weighted_ens_stats(gc3-gd3,wg)
                    eref3=(ec3-ed3)[ci][:,si]
                    valid3=np.isfinite(cov3)&np.isfinite(eref3)&(nv3>=required)&evalid[ci,None]
                    r3=per_pathogen_spatial_r(cov3,eref3,valid3)
                    v3,num3,den3=cell_metric(np.abs(cov3-eref3),valid3,w)
                    era_rows.append(dict(crop=job['crop'],gate=gate,comparison='annual_3hr_covariance_diagnostic',
                        aw_covariance_mae=v3,numerator=num3,denominator_ha=den3,spatial_r_per_sp_median=r3[0],
                        spatial_r_per_sp_q25=r3[1],spatial_r_per_sp_q75=r3[2],spatial_r_pooled=r3[3],
                        n_valid_cell_sp_pairs=int(valid3.sum()),min_required_gcms=required))
        # 3. Global 24-pt (1h) vs 8-pt (3h, phases 0/1/2h) vs 4-pt (6h) ERA5 temporal sampling audit
        if {'era5_ann_therm_24hr','era5_ann_therm_8hr_p0','era5_ann_therm_8hr_p1','era5_ann_therm_8hr_p2','era5_ann_therm_6hr'}.issubset(e5_files):
            t_cnt=e5['era5_annual_valid_days_t'] if 'era5_annual_valid_days_t' in e5_files else ecount
            t_ok=t_cnt>=args.min_coverage*eexpected
            w_tot=crop['total_10crops_ha'][ar,ac].astype(float)
            r24=e5['era5_ann_therm_24hr'].astype(np.float64)
            r8_0=e5['era5_ann_therm_8hr_p0'].astype(np.float64)
            r8_1=e5['era5_ann_therm_8hr_p1'].astype(np.float64)
            r8_2=e5['era5_ann_therm_8hr_p2'].astype(np.float64)
            r6=e5['era5_ann_therm_6hr'].astype(np.float64)
            has_hyg24={'era5_ann_24hr_coupled_85','era5_ann_3hr_coupled_85','era5_ann_coupled_85'}.issubset(e5_files)
            h24=e5['era5_ann_24hr_coupled_85'].astype(np.float64) if has_hyg24 else None
            h8=e5['era5_ann_3hr_coupled_85'].astype(np.float64) if has_hyg24 else None
            h6=e5['era5_ann_coupled_85'].astype(np.float64) if has_hyg24 else None
            for sp_i in range(len(sp_df)):
                sr=sp_df.iloc[sp_i]
                m_sp=t_ok&np.isfinite(r24[:,sp_i])&np.isfinite(r8_0[:,sp_i])&(r24[:,sp_i]>=0.01)
                d8_0=np.abs(r8_0[:,sp_i]-r24[:,sp_i])
                d8_1=np.abs(r8_1[:,sp_i]-r24[:,sp_i])
                d8_2=np.abs(r8_2[:,sp_i]-r24[:,sp_i])
                d6=np.abs(r6[:,sp_i]-r24[:,sp_i])
                row_s=dict(
                    species_index=int(sp_i), species=str(sr.get('species_clean',sp_i)),
                    process=str(sr['process']), upper_margin_c=float(sr['upper_margin_c']) if 'upper_margin_c' in sr else float('nan'),
                    is_cliff_lt3c=int(sr['is_cliff_lt3c']) if 'is_cliff_lt3c' in sr else 0,
                    n_active_cells=int(m_sp.sum()),
                    aw_mae_8pt_p0_vs_24pt=safe_wmean(d8_0[m_sp],w_tot[m_sp]) if np.any(m_sp) else float('nan'),
                    aw_mae_8pt_p1_vs_24pt=safe_wmean(d8_1[m_sp],w_tot[m_sp]) if np.any(m_sp) else float('nan'),
                    aw_mae_8pt_p2_vs_24pt=safe_wmean(d8_2[m_sp],w_tot[m_sp]) if np.any(m_sp) else float('nan'),
                    max_abs_8pt_p0_vs_24pt=float(np.max(d8_0[m_sp])) if np.any(m_sp) else float('nan'),
                    aw_mae_4pt_6h_vs_24pt=safe_wmean(d6[m_sp],w_tot[m_sp]) if np.any(m_sp) else float('nan'),
                )
                if has_hyg24:
                    mh=evalid&np.isfinite(h24[:,sp_i])&np.isfinite(h8[:,sp_i])&(h24[:,sp_i]>=0.005)
                    row_s['aw_hygro85_mae_8pt_vs_24pt']=safe_wmean(np.abs(h8[mh,sp_i]-h24[mh,sp_i]),w_tot[mh]) if np.any(mh) else float('nan')
                    row_s['aw_hygro85_mae_4pt_vs_24pt']=safe_wmean(np.abs(h6[mh,sp_i]-h24[mh,sp_i]),w_tot[mh]) if np.any(mh) else float('nan')
                era5_sampling_rows.append(row_s)
        stack.cache_clear()
    for key,a in map_acc.items():
        den=a['eligible_ha'];good=den>0
        for name,source in [('hist_bias','bias_num'),('delta_mae','delta_mae_num'),('reversal_pct','reversal_num')]:
            out=np.full(n_c,np.nan,dtype=np.float32);out[good]=a[source][good]/den[good]
            map_pack[f'{key}_{name}']=out
        for name in ('eligible_ha','observed_ha','host_ha'):map_pack[f'{key}_{name}']=a[name].astype(np.float32)
    df=pd.DataFrame(thermal);ds=pd.DataFrame(sensitivities);dg=pd.DataFrame(gcm_rows);dh=pd.DataFrame(hygro)
    global_parts=[];sensitivity_parts=[];hygro_parts=[]
    group=['cal_mode','ssp','estimator']
    for scope,crops in [('all_10_crops',CROPS_10),('annual_8_crops',ANNUAL_CROPS_8)]:
        keep=(df.season_mode=='annual_exact')&df.crop.isin(crops)
        glob=rollup_additive(df[keep],group);glob['crop_scope']=scope;glob['season_mode']='annual_exact'
        # SD of global per-GCM MAE, computed after geographic pooling, not mean of crop SDs.
        per=dg[(dg.season_mode=='annual_exact')&dg.crop.isin(crops)]
        sdrows=[]
        for key,g in per.groupby(group,sort=True):
            vals=[]
            for _,gm in g.groupby('gcm'):
                den=float(gm.denominator_ha.sum());vals.append(float(gm.numerator.sum())/den if den>0 else np.nan)
            vals=np.array(vals);vals=vals[np.isfinite(vals)]
            sdrows.append(dict(zip(group,key),sd_across_gcm_delta_mae=float(np.std(vals,ddof=1)) if len(vals)>=2 else np.nan))
        if sdrows:glob=glob.merge(pd.DataFrame(sdrows),on=group,how='left')
        global_parts.append(glob)
        sx=rollup_additive(ds[(ds.season_mode=='annual_exact')&ds.crop.isin(crops)],group+['sens_type']);sx['crop_scope']=scope
        sensitivity_parts.append(sx)
        hx=rollup_additive(dh[(dh.season_mode=='annual_exact')&dh.crop.isin(crops)],group);hx['crop_scope']=scope
        hygro_parts.append(hx)
    global_df=pd.concat(global_parts,ignore_index=True)
    cov_df=pd.DataFrame(coverage_rows).drop_duplicates()
    outputs={
        'global_estimator_rollup_v2.csv':global_df,
        'per_crop_thermal_summary_v2.csv':df,
        'single_pathogen_global_exposure_v2.csv':pd.DataFrame(singles),
        'sensitivity_thresholds_and_centers_v2.csv':pd.DataFrame(sensitivities),
        'annual_global_sensitivity_v201.csv':pd.concat(sensitivity_parts,ignore_index=True),
        'per_gcm_error_v201.csv':dg,
        'error_decomposition_v201.csv':pd.DataFrame(errors),
        'global_hygro_thermal_covariance_v2.csv':dh,
        'annual_global_hygro_v201.csv':pd.concat(hygro_parts,ignore_index=True),
        'era5_vs_gcm_covariance_validation_v2.csv':pd.DataFrame(era_rows),
        'era5_24hr_vs_8hr_sampling_audit_v202.csv':pd.DataFrame(era5_sampling_rows),
        'coverage_v201.csv':cov_df,
        'pl_resolution_audit_v201.csv':pd.DataFrame(pl_audit_rows),
    }
    for filename,frame in outputs.items():frame.to_csv(an_dir/filename,index=False,lineterminator='\n')
    np.savez_compressed(an_dir/'global_maps_1deg_v2.npz',**map_pack)
    with pd.ExcelWriter(an_dir/'GLOBAL_CMIP6_CODE2_SUMMARY.xlsx',engine='openpyxl') as xw:
        for sheet,frame in [('Annual_Global',global_df),('Thermal_Scenarios',df),('Hygro_Scenarios',dh),('ERA5_Annual',pd.DataFrame(era_rows)),
                            ('Coverage',cov_df),('Annual_Sensitivity',pd.concat(sensitivity_parts,ignore_index=True))]:
            frame.to_excel(xw,sheet_name=sheet,index=False)
        iconic=pd.DataFrame(singles)
        iconic=iconic[iconic.iconic_disease_label.fillna('').isin(['','nan'])==False]
        iconic.to_excel(xw,sheet_name='Iconic_Pathogens',index=False)
        pd.DataFrame(pl_audit_rows).to_excel(xw,sheet_name='PL_Resolution',index=False)
        if era5_sampling_rows:
            pd.DataFrame(era5_sampling_rows).to_excel(xw,sheet_name='ERA5_24h_vs_8h_Sampling',index=False)
    verdict=dict(package_version='2.0.2',status='DONE' if n_g==meta['n_gcms'] else 'PARTIAL_DIAGNOSTIC',
        n_gcms_completed=n_g,gcms=names,modeling_centers=unique,coverage_threshold=args.min_coverage,
        min_required_gcms=required,min_required_centers=center_required,
        ensemble_metrics_available=bool(n_g>=required),
        model_count_note='A one-model smoke run verifies execution only; ensemble metrics require at least two models and remain unavailable.',
        calendar_scenarios=scenarios,calendar_area_interpretation='Parent-crop harvested area under alternative calendars; scenarios are not summed into actual seasonal area.',
        global_definition='Annual only. Each metric is pooled using its own eligible harvested-ha numerator and denominator; crop areas may overlap geographically.',
        union_definition='Area with >=1 reversing strong pathogen / observed host-crop harvested area; unavailable area reported separately.',
        era5_definition='Annual covariance diagnostic from 1h ARCO-ERA5 240x121 at matched 6-hour AND 3-hour sampling, plus global 24-pt vs 8-pt (phases 0/1/2h) vs 4-pt sampling audit.',
        pl_resolution_review_recommended=any(r.get('sampled_difference_exceeds_0p001') is True for r in pl_audit_rows),
        pl_resolution_definition='PL48 baseline; sampled 48/96/192 differences are in pl_resolution_audit_v201.csv. A sampled difference above 0.001 flags resolution review, not a uniform error bound or a validated error tolerance.',
        correlation_definition='Within-pathogen spatial correlations summarized within each crop/scenario; no mean-of-medians global correlation.',
        decomposition_definition='Month-minus-daily and daily-minus-3hr component MAEs use common support; absolute component MAEs are not additive percentage shares of total MAE.',
        elapsed_seconds=round(time.time()-t0,1))
    save_json(an_dir/'GLOBAL_CODE2_VERDICT.json',verdict)
    save_json(an_dir/'analyze_status.json',dict(status=verdict['status'],n_gcms=n_g,finished_utc=now_utc(),elapsed_seconds=verdict['elapsed_seconds']))
    for h in handles:h.close()
    print(f'ANALYZE_STATUS={verdict["status"]}',flush=True)


if __name__ == '__main__':
    main()
