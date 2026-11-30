#!/usr/bin/env python3
"""Hardened Identity-51 regression gate for analyze_curated47_r4.py.

Compares per_crop_thermal_summary_curated47_r4.csv (run with IDENTITY51_REGRESSION_DECISION_R4.csv)
against the frozen v2.0.2 per_crop_thermal_summary_v2.csv across all shared numeric metrics.

Hardening over V3 comparator (per R4 audit):
  - Explicitly checks NaN mask mismatches AND Inf mask / value mismatches AND rejects ANY Inf
    values on either side (closing the latent finite-vs-Inf skip hole).
  - Verifies exact 1-to-1 key alignment with zero duplicate or missing keys.
  - Exit code 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["scenario", "crop", "season_mode", "ssp", "cal_mode", "estimator"]


def compare_identity_csvs(
    v202_csv: Path,
    r4_csv: Path,
    out_json: Path,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict:
    a = pd.read_csv(v202_csv)
    b = pd.read_csv(r4_csv)
    for k in KEYS:
        if k not in a.columns or k not in b.columns:
            raise ValueError(f"Key column {k!r} missing")

    dup_a = int(a.duplicated(KEYS).sum())
    dup_b = int(b.duplicated(KEYS).sum())
    m = a.merge(b, on=KEYS, how="outer", suffixes=("_v202", "_r4"), indicator=True)
    only_v202 = int((m["_merge"] == "left_only").sum())
    only_r4 = int((m["_merge"] == "right_only").sum())
    both = m[m["_merge"] == "both"]

    shared = sorted(
        c for c in set(a.columns) & set(b.columns)
        if c not in KEYS and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])
    )
    per_metric = {}
    n_fail_cells = 0
    total_inf_cells = 0
    for c in shared:
        x = both[f"{c}_v202"].to_numpy(dtype=np.float64)
        y = both[f"{c}_r4"].to_numpy(dtype=np.float64)
        nan_mismatch = int(np.sum(np.isnan(x) != np.isnan(y)))
        any_inf = int(np.sum(np.isinf(x) | np.isinf(y)))
        inf_mismatch = int(np.sum((np.isinf(x) != np.isinf(y)) | (np.isinf(x) & np.isinf(y) & (x != y))))
        fin = np.isfinite(x) & np.isfinite(y)
        close = np.isclose(x[fin], y[fin], rtol=rtol, atol=atol)
        n_not_close = int((~close).sum())
        n_bad = n_not_close + nan_mismatch + any_inf
        n_fail_cells += n_bad
        total_inf_cells += any_inf
        per_metric[c] = {
            "n_compared_finite": int(fin.sum()),
            "n_not_close": n_not_close,
            "nan_mask_mismatch": nan_mismatch,
            "any_inf_count": any_inf,
            "inf_mask_mismatch": inf_mismatch,
            "max_abs_diff": float(np.max(np.abs(x[fin] - y[fin]))) if fin.any() else None,
        }

    passed = (
        dup_a == 0
        and dup_b == 0
        and only_v202 == 0
        and only_r4 == 0
        and len(both) > 0
        and len(shared) > 0
        and total_inf_cells == 0
        and n_fail_cells == 0
    )
    report = {
        "v202_csv": str(v202_csv),
        "r4_csv": str(r4_csv),
        "rows_v202": int(len(a)),
        "rows_r4": int(len(b)),
        "rows_matched": int(len(both)),
        "rows_only_in_v202": only_v202,
        "rows_only_in_r4": only_r4,
        "duplicate_keys_v202": dup_a,
        "duplicate_keys_r4": dup_b,
        "n_shared_numeric_metrics": len(shared),
        "total_inf_values": total_inf_cells,
        "n_failing_values": n_fail_cells,
        "per_metric": per_metric,
        "IDENTITY_REGRESSION_PASS": bool(passed),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v202-csv", required=True)
    ap.add_argument("--r4-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-12)
    args = ap.parse_args()

    report = compare_identity_csvs(
        Path(args.v202_csv),
        Path(args.r4_csv),
        Path(args.out_json),
        rtol=args.rtol,
        atol=args.atol,
    )
    worst = sorted(report["per_metric"].items(), key=lambda kv: -(kv[1]["max_abs_diff"] or 0))[:5]
    print(
        f"rows v202={report['rows_v202']} r4={report['rows_r4']} matched={report['rows_matched']} "
        f"only_v202={report['rows_only_in_v202']} only_r4={report['rows_only_in_r4']}"
    )
    print(
        f"shared metrics={report['n_shared_numeric_metrics']} "
        f"total_inf={report['total_inf_values']} failing_values={report['n_failing_values']}"
    )
    for k, v in worst:
        print(
            f"  {k}: max_abs_diff={v['max_abs_diff']} not_close={v['n_not_close']} "
            f"nan_mismatch={v['nan_mask_mismatch']} any_inf={v['any_inf_count']}"
        )
    print(f"IDENTITY_REGRESSION_PASS={report['IDENTITY_REGRESSION_PASS']}")
    sys.exit(0 if report["IDENTITY_REGRESSION_PASS"] else 1)


if __name__ == "__main__":
    main()
