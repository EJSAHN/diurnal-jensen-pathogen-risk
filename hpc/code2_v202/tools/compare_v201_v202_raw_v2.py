#!/usr/bin/env python3
"""Bit-for-bit reproducibility verifier comparing v2.0.1 completed GCM raw outputs vs v2.0.2.

Usage (on Ceres after v2.0.2 completes):
    python3 tools/compare_v201_v202_raw.py \
        --v201-run <HPC_PROJECT_ROOT>/runs/CODE2_20261128T041159Z_414f7db8 \
        --v202-run <HPC_PROJECT_ROOT>/runs/<NEW_V202_RUN_ID> \
        --out-json <HPC_PROJECT_ROOT>/runs/<NEW_V202_RUN_ID>/analysis/v201_vs_v202_raw_reproducibility.json

Checks every non-_bc numerical array (raw thermal, local-solar, hygro-thermal 3hr & 6hr,
climatology, valid-day counts, and all 30 daily GGCMI calendar scenarios) across all GCM tasks
that completed in v2.0.1 (expected tasks 0, 3, 4, 5, 6, 7). Also verifies that _bc keys are now
populated (finite) in v2.0.2 where they were all-NaN in v2.0.1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SKIP_KEYS = {"schema_version"}


def is_bc_key(key: str) -> bool:
    return key.endswith("_bc") or "_therm_3hr_bc" in key or "_therm_month_bc" in key or "_therm_d24_bc" in key or "_therm_gc3_bc" in key or "_therm_gc3m_bc" in key or "_therm_pl_bc" in key or "_count_3hr_bc" in key or "_count_month_bc" in key or "_count_d24_bc" in key or "_count_gc3_bc" in key or "_count_gc3m_bc" in key or "_count_pl_bc" in key


def compare_npz(p201: Path, p202: Path) -> dict:
    """Strictly verify:
    1. Symmetric raw key-set equality (no raw key may be missing on either side!).
    2. True byte-level equality (`tobytes()`) on every raw array (strict IEEE-754 bit identity,
       not just `equal_nan=True` which treats -0.0==+0.0 and distinct NaN payloads as equal).
    3. Separate `equal_nan` numeric check reported alongside byte identity for full diagnostics.
    """
    with np.load(p201, allow_pickle=False) as z1, np.load(p202, allow_pickle=False) as z2:
        raw_k1 = {k for k in z1.files if not is_bc_key(k) and k not in SKIP_KEYS}
        raw_k2 = {k for k in z2.files if not is_bc_key(k) and k not in SKIP_KEYS}
        only_in_v201 = sorted(raw_k1 - raw_k2)
        only_in_v202 = sorted(raw_k2 - raw_k1)
        raw_keys_match = (len(only_in_v201) == 0 and len(only_in_v202) == 0)

        common_raw = sorted(raw_k1 & raw_k2)
        bc_keys = sorted(
            k for k in (set(z1.files) & set(z2.files))
            if is_bc_key(k) and "_count_" not in k and "valid_days_" not in k
        )

        n_checked = 0
        n_byte_exact = 0
        n_value_equal_nan = 0
        mismatches = []
        for k in common_raw:
            a1, a2 = np.ascontiguousarray(z1[k]), np.ascontiguousarray(z2[k])
            n_checked += 1
            if a1.shape != a2.shape or a1.dtype != a2.dtype:
                mismatches.append({"key": k, "reason": f"shape/dtype {a1.shape}/{a1.dtype} vs {a2.shape}/{a2.dtype}"})
                continue
            byte_eq = (a1.tobytes() == a2.tobytes())
            if byte_eq:
                n_byte_exact += 1
                n_value_equal_nan += 1
            else:
                if np.issubdtype(a1.dtype, np.floating):
                    val_eq = bool(np.array_equal(a1, a2, equal_nan=True))
                    if val_eq:
                        n_value_equal_nan += 1
                    fin = np.isfinite(a1) & np.isfinite(a2)
                    max_abs = float(np.max(np.abs(a1[fin] - a2[fin]))) if np.any(fin) else float("nan")
                    nan_diff = int(np.sum(np.isnan(a1) != np.isnan(a2)))
                    mismatches.append({
                        "key": k, "byte_exact": False, "value_equal_nan": val_eq,
                        "max_abs_diff": max_abs, "nan_mask_diffs": nan_diff,
                    })
                else:
                    mismatches.append({"key": k, "byte_exact": False, "reason": "non-float bytes differ"})

        bc_v201_finite = float(np.mean([np.isfinite(z1[k]).mean() for k in bc_keys])) if bc_keys else 0.0
        bc_v202_finite = float(np.mean([np.isfinite(z2[k]).mean() for k in bc_keys])) if bc_keys else 0.0

    return {
        "raw_key_sets_identical": raw_keys_match,
        "raw_keys_only_in_v201": only_in_v201,
        "raw_keys_only_in_v202": only_in_v202,
        "n_raw_keys_checked": n_checked,
        "n_raw_keys_byte_exact": n_byte_exact,
        "n_raw_keys_value_equal_nan": n_value_equal_nan,
        "all_raw_bit_exact": (raw_keys_match and n_checked > 0 and n_byte_exact == n_checked),
        "mismatches": mismatches[:20],
        "n_mismatches_total": len(mismatches),
        "n_bc_keys_checked": len(bc_keys),
        "bc_mean_finite_frac_v201": round(bc_v201_finite, 6),
        "bc_mean_finite_frac_v202": round(bc_v202_finite, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v201-run", required=True)
    ap.add_argument("--v202-run", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    r201 = Path(args.v201_run).resolve()
    r202 = Path(args.v202_run).resolve()
    results = {}
    all_ok = True

    for i in range(8):
        s1 = r201 / "gcm_outputs" / f"task_{i:02d}_status.json"
        p1 = r201 / "gcm_outputs" / f"task_{i:02d}_global_1deg_12mo.npz"
        p2 = r202 / "gcm_outputs" / f"task_{i:02d}_global_1deg_12mo.npz"
        if not (s1.exists() and p1.exists()):
            continue
        st1 = json.loads(s1.read_text(encoding="utf-8"))
        if st1.get("status") != "DONE":
            continue
        src = st1.get("source_id", f"task_{i:02d}")
        if not p2.exists():
            results[src] = {"task_index": i, "status": "MISSING_IN_V202"}
            all_ok = False
            continue
        rep = compare_npz(p1, p2)
        rep["task_index"] = i
        results[src] = rep
        if not rep["all_raw_bit_exact"] or rep["bc_mean_finite_frac_v202"] <= 0.5:
            all_ok = False
        print(
            f"[task {i:02d} {src:14s}] raw_keys_identical={rep['raw_key_sets_identical']} "
            f"| raw byte-exact={rep['n_raw_keys_byte_exact']}/{rep['n_raw_keys_checked']} "
            f"| _bc finite: v201={rep['bc_mean_finite_frac_v201']:.4f} -> v202={rep['bc_mean_finite_frac_v202']:.4f}"
        )

    report = {
        "v201_run": str(r201),
        "v202_run": str(r202),
        "n_models_compared": len(results),
        "overall_bit_exact_raw_reproducibility": all_ok and len(results) > 0,
        "by_model": results,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote reproducibility report: {out_p}")
    print(f"OVERALL_BIT_EXACT_RAW_REPRODUCIBILITY={report['overall_bit_exact_raw_reproducibility']}")
    if not report["overall_bit_exact_raw_reproducibility"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
