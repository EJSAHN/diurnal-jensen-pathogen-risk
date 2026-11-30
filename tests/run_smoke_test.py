#!/usr/bin/env python3
"""Cross-platform (Linux/macOS/Windows) offline smoke test & frozen R4 integrity suite.

Always writes `tests/SMOKE_TEST_REPORT.json` (when `--write-report` is set) inside a
try/finally block so failed runs never leave a stale PASS report on disk.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
from env_setup import bootstrap_env

bootstrap_env()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_subprocess(cmd: list[str], cwd: Path, display_cmd: str) -> dict:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {display_cmd}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return {"status": "passed", "executed": True, "cmd": display_cmd, "returncode": proc.returncode}


def run_preflight_checks() -> dict:
    required = [
        "config.json",
        "protocol/preanalysis_protocol.json",
        "data/stations/ghcnh_matched_stations.json",
        "scratch/ghcnh_matched_stations.json",
        "hpc/code2_v202/data/code2_8gcm_manifest.json",
        "hpc/code2_v202/data/code2_ggcmi_manifest.json",
        "hpc/code2_v202/tools/compare_v201_v202_raw_v2.py",
        "hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py",
        "hpc/era5_1h_truth/panel_decision_utils.py",
        "hpc/era5_1h_truth/inputs/PATHOGEN_51_PANEL_DECISION.csv",
        "ceres_packages/CODE2_v202_posthoc_r4/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv",
        "ceres_packages/CODE2_v202_posthoc_r4/inputs/PANEL_DECISIONS_51_EN.csv",
        "code/04b_run_rawgrid_sensitivity.py",
        "code/04c_build_rawgrid_paired_delta.py",
        "code/11a_match_ghcnh_stations.py",
        "code/11a2_upgrade_ghcnh_matches.py",
    ]
    missing = [r for r in required if not (REPO_ROOT / r).is_file()]
    assert not missing, f"Preflight missing required files: {missing}"

    # Verify config.json matches protocol 16 clusters / 48 sites
    cfg = json.loads((REPO_ROOT / "config.json").read_text(encoding="utf-8"))
    assert len(cfg["clusters"]) == 16
    assert sum(len(c["sites"]) for c in cfg["clusters"]) == 48

    # Verify canonical station match file matches mirror byte-for-byte
    assert sha256(REPO_ROOT / "data/stations/ghcnh_matched_stations.json") == sha256(REPO_ROOT / "scratch/ghcnh_matched_stations.json")

    # Verify ERA5 v3 module + helper import unconditionally, and CLI --help when gcsfs/zarr are installed
    era5_dir = REPO_ROOT / "hpc/era5_1h_truth"
    run_subprocess(
        [sys.executable, "-c", "import sys; sys.path.insert(0, '.'); import panel_decision_utils, era5_1h_direct_truth_benchmark_v3; print('OK')"],
        cwd=era5_dir,
        display_cmd="python -c 'import panel_decision_utils, era5_1h_direct_truth_benchmark_v3'",
    )
    missing_era5 = [p for p in ("gcsfs", "zarr", "xarray") if importlib.util.find_spec(p) is None]
    if missing_era5:
        era5_help = {"status": "skipped", "executed": False, "missing_optional_packages": missing_era5}
    else:
        era5_help = run_subprocess(
            [sys.executable, str(era5_dir / "era5_1h_direct_truth_benchmark_v3.py"), "--help"],
            cwd=era5_dir,
            display_cmd="python hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py --help",
        )
    return {"status": "passed", "executed": True, "required_files_present": len(required), "era5_v3_module_import": "passed", "era5_v3_cli_help": era5_help}


def run_step_py_compile() -> dict:
    py_files = sorted(p for p in REPO_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    return {"status": "passed", "executed": True, "n_files_compiled": len(py_files)}


def run_panel_en_parity_check() -> dict:
    frozen = pd.read_csv(REPO_ROOT / "ceres_packages/CODE2_v202_posthoc_r4/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv").sort_values("source_species_index").reset_index(drop=True)
    en = pd.read_csv(REPO_ROOT / "ceres_packages/CODE2_v202_posthoc_r4/inputs/PANEL_DECISIONS_51_EN.csv").sort_values("source_species_index").reset_index(drop=True)
    assert len(frozen) == 51 and len(en) == 51
    for col in ("source_species_index", "species_clean", "recommended_action", "use_scope", "function_only"):
        assert (frozen[col].astype(str) == en[col].astype(str)).all(), f"Parity mismatch on column {col}"
    f_pairs = frozen["retained_crop_pairs"].fillna("").astype(str).str.strip()
    e_pairs = en["retained_crop_pairs"].fillna("").astype(str).str.strip()
    assert (f_pairs == e_pairs).all(), "Parity mismatch on retained_crop_pairs"

    en_txt = (REPO_ROOT / "ceres_packages/CODE2_v202_posthoc_r4/inputs/PANEL_DECISIONS_51_EN.csv").read_text(encoding="utf-8")
    assert not re.search(r"[\uac00-\ud7a3]", en_txt), "Korean characters found in PANEL_DECISIONS_51_EN.csv"
    assert "PENDING_AUTHOR_REVIEW" not in en_txt, "PENDING_AUTHOR_REVIEW found in PANEL_DECISIONS_51_EN.csv"
    assert (en["author_decision"].str.strip() == "APPROVED_R4_PANEL").all()
    assert (en["author_reviewed_by"].str.strip().str.len() > 0).all()
    return {"status": "passed", "executed": True, "n_rows_verified": 51, "zero_korean_chars": True, "all_rows_author_approved": True}


def run_optional_hpc_unittest(test_rel: str, req_pkgs: list[str]) -> dict:
    missing = [p for p in req_pkgs if importlib.util.find_spec(p) is None]
    if missing:
        return {
            "status": "skipped",
            "executed": False,
            "reason": "optional_hpc_deps_missing",
            "missing_optional_packages": missing,
            "cmd": f"python -m unittest {test_rel}",
        }
    return run_subprocess(
        [sys.executable, "-m", "unittest", str(REPO_ROOT / test_rel)],
        cwd=REPO_ROOT / "hpc" / "code2_v202",
        display_cmd=f"python -m unittest {test_rel}",
    )


def run_synthetic_hygro_jensen_check() -> dict:
    from importlib import import_module
    dj = import_module("02_diurnal_jensen_lib")

    tmin, topt, tmax = 9.0, 29.0, 34.75
    hrs = np.arange(24, dtype=np.float64)
    T_warm = 27.0 + 5.5 * np.sin(2.0 * np.pi * (hrs - 9.0) / 24.0)
    RH = np.clip(78.0 - 16.0 * np.sin(2.0 * np.pi * (hrs - 9.0) / 24.0), 20.0, 100.0)
    r_h = dj.beta_tpc(T_warm, tmin, topt, tmax, a=1.0)
    g_h = (RH >= 85.0).astype(np.float64)

    coupled = float(np.mean(r_h * g_h))
    decoupled = float(np.mean(r_h) * np.mean(g_h))
    cov_rg = float(np.mean((r_h - np.mean(r_h)) * (g_h - np.mean(g_h))))
    decomp_err = abs(coupled - (decoupled + cov_rg))
    assert decomp_err < 1e-14, f"Hygro decomposition residual too large: {decomp_err}"

    t_mean = float(np.mean(T_warm))
    t_min_d, t_max_d = float(np.min(T_warm)), float(np.max(T_warm))
    r_true = float(np.mean(r_h))
    r_d24 = float(dj.beta_tpc(np.array([t_mean]), tmin, topt, tmax, a=1.0)[0])
    r_gc3m = float(dj.eval_gc3_mean_daily(np.array([t_min_d]), np.array([t_max_d]), np.array([t_mean]), tmin, topt, tmax, a=1.0)[0])
    err_d24 = abs(r_d24 - r_true)
    err_gc3m = abs(r_gc3m - r_true)
    assert err_gc3m < 0.1 * err_d24

    T_cool = 16.0 + 5.5 * np.sin(2.0 * np.pi * (hrs - 9.0) / 24.0)
    r_cool_true = float(np.mean(dj.beta_tpc(T_cool, tmin, topt, tmax, a=1.0)))
    r_cool_d24 = float(dj.beta_tpc(np.array([np.mean(T_cool)]), tmin, topt, tmax, a=1.0)[0])
    assert r_cool_true > r_cool_d24

    return {
        "status": "passed",
        "executed": True,
        "hygro_decomp_abs_err": decomp_err,
        "synthetic_concave_d24_err": round(err_d24, 6),
        "synthetic_concave_gc3m_err": round(err_gc3m, 6),
        "synthetic_convex_true_minus_d24": round(r_cool_true - r_cool_d24, 6),
    }


def verify_checksums_and_invariants() -> dict:
    cs_file = REPO_ROOT / "checksums" / "SHA256SUMS_GITHUB_RELEASE.txt"
    assert cs_file.is_file(), f"Missing {cs_file}"
    n_checked = 0
    for line in cs_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel_path = line.split("  ", 1)
        p = REPO_ROOT / rel_path
        assert p.is_file(), f"Missing checksummed file: {rel_path}"
        actual = sha256(p)
        assert actual == expected, f"SHA-256 mismatch for {rel_path}: {actual} != {expected}"
        n_checked += 1

    dec = pd.read_csv(REPO_ROOT / "ceres_packages/CODE2_v202_posthoc_r4/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv")
    assert len(dec) == 51
    assert int((dec["use_scope"] != "EXCLUDE_CURRENT").sum()) == 47
    assert int((~dec["use_scope"].isin(["EXCLUDE_CURRENT", "FUNCTION_ONLY_NO_DISEASE_AREA_WEIGHT"])).sum()) == 43

    df_g = pd.read_csv(REPO_ROOT / "results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/global_estimator_rollup_curated47_r4.csv")
    m5 = df_g[(df_g["crop_scope"] == "primary_9crops_68pairs") & (df_g["panel_stratum"] == "all_curated_crop_attributed") & (df_g["ssp"] == "ssp585") & (df_g["cal_mode"] == "raw_gcm") & (df_g["estimator"] == "month")].iloc[0]
    g5 = df_g[(df_g["crop_scope"] == "primary_9crops_68pairs") & (df_g["panel_stratum"] == "all_curated_crop_attributed") & (df_g["ssp"] == "ssp585") & (df_g["cal_mode"] == "raw_gcm") & (df_g["estimator"] == "gc3m_gcm")].iloc[0]
    m5_bc = df_g[(df_g["crop_scope"] == "primary_9crops_68pairs") & (df_g["panel_stratum"] == "all_curated_crop_attributed") & (df_g["ssp"] == "ssp585") & (df_g["cal_mode"] == "era5_bias_corrected") & (df_g["estimator"] == "month_bc")].iloc[0]

    assert abs(float(m5["aw_ens_delta_mae"]) - 0.038616) < 5e-5
    assert abs(float(m5["aw_ens_delta_mae"] / m5["aw_mean_gcm_sd"]) - 0.9147) < 5e-4
    assert abs(float(m5_bc["aw_ens_delta_mae"] / m5_bc["aw_mean_gcm_sd"]) - 1.410) < 1e-3
    assert abs(100.0 * (1.0 - float(g5["aw_ens_delta_mae"]) / float(m5["aw_ens_delta_mae"])) - 94.7) < 0.1

    df_hag = pd.read_csv(REPO_ROOT / "results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/annual_global_hygro_pergcm_agreement_r4.csv")
    assert len(df_hag) == 32 and int((df_hag["n_gcms_positive_shift"] == 8).sum()) == 32

    kirk_cl = pd.read_csv(REPO_ROOT / "results/empirical_validation/kirk_clustered_and_loso_audit.csv")
    assert len(kirk_cl) == 48
    assert float(kirk_cl["wild_boot_webb6_p"].min()) > 0.18
    assert bool((kirk_cl["loso_within_study_oos_r2_pct"] < 0).all())

    # Verify Kirk window_type alias normalization yields identical thermal & global minimum P values
    alias_map = {
        "survey_window": "study_capture_period",
        "pre30d_plus_survey": "pre30d_plus_capture_period",
    }
    kirk_producer = kirk_cl.copy()
    kirk_producer["window_type"] = kirk_producer["window_type"].replace({
        "study_capture_period": "survey_window",
        "pre30d_plus_capture_period": "pre30d_plus_survey",
    })
    for df_k in (kirk_cl, kirk_producer):
        norm_wt = df_k["window_type"].replace(alias_map)
        therm_sub = df_k[
            (norm_wt == "study_capture_period")
            & (df_k["cluster_level"] == "study_id")
            & (df_k["predictor"].str.startswith("therm_"))
        ]
        assert len(therm_sub) == 5, f"Expected 5 Kirk thermal rows, got {len(therm_sub)}"
        assert abs(float(therm_sub["wild_boot_webb6_p"].min()) - 0.3194) < 1e-4
        assert abs(float(df_k["wild_boot_webb6_p"].min()) - 0.1877) < 1e-4

    fm = json.loads((REPO_ROOT / "results/FREEZE_MANIFEST_R4.json").read_text(encoding="utf-8"))
    unmodified_checked = 0
    for art in fm["artifacts"]:
        rp = art["rel_path"]
        if (
            rp.endswith(".zip")
            or rp.endswith("VERDICT.json")
            or rp.endswith("verdict.json")
            or "logs_posthoc_r4" in rp
            or rp.endswith("coffee_rust_bebber2016_validation_summary.json")
        ):
            continue
        p = REPO_ROOT / rp
        assert p.is_file(), f"Missing frozen manifest artifact: {rp}"
        assert sha256(p) == art["sha256"], f"Upstream freeze hash mismatch: {rp}"
        unmodified_checked += 1

    return {
        "status": "passed",
        "executed": True,
        "checksums_verified": n_checked,
        "upstream_freeze_exact_matches": unmodified_checked,
        "headline_ssp585_raw_ratio": round(float(m5["aw_ens_delta_mae"] / m5["aw_mean_gcm_sd"]), 4),
        "headline_ssp585_bc_ratio": round(float(m5_bc["aw_ens_delta_mae"] / m5_bc["aw_mean_gcm_sd"]), 4),
        "hygro_32_of_32_8of8_pass": True,
    }


def run_manuscript_rebuild_test() -> dict:
    with tempfile.TemporaryDirectory(prefix="dj_r4_rebuild_") as td:
        tmp_root = Path(td) / "repo"
        for sub in ("code", "ceres_packages", "results", "figures_r4"):
            shutil.copytree(REPO_ROOT / sub, tmp_root / sub)
        run_subprocess(
            [sys.executable, str(tmp_root / "code/19_build_manuscript_r4.py")],
            cwd=tmp_root,
            display_cmd="python code/19_build_manuscript_r4.py (isolated clean temp copy)",
        )
        md_p = tmp_root / "manuscript_r4/Manuscript_Diurnal_Jensen_R4_NatureFamily.md"
        docx_p = tmp_root / "manuscript_r4/Manuscript_Diurnal_Jensen_R4_NatureFamily.docx"
        si_p = tmp_root / "manuscript_r4/Supplementary_Information_R4.docx"
        assert md_p.is_file() and docx_p.is_file() and si_p.is_file()

        sub_mf = json.loads((REPO_ROOT / "results/FREEZE_MANIFEST_R4_SUBMISSION.json").read_text(encoding="utf-8"))
        exp_md_sha = next(a["sha256"] for a in sub_mf["submission_artifacts"] if a["path"].endswith(".md"))

        raw_bytes = md_p.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        crlf_bytes = raw_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        crlf_sha = hashlib.sha256(crlf_bytes).hexdigest()
        raw_match = (raw_sha == exp_md_sha)
        norm_match = (crlf_sha == exp_md_sha)
        assert norm_match, f"Rebuilt manuscript text differs from frozen submission: crlf_norm={crlf_sha} != {exp_md_sha}"

        # Regression test: rename Kirk window_type to producer labels (survey_window / pre30d_plus_survey)
        # and verify code/19_build_manuscript_r4.py reproduces bit-for-bit identical manuscript Markdown.
        kirk_csv = tmp_root / "results/empirical_validation/kirk_clustered_and_loso_audit.csv"
        df_k = pd.read_csv(kirk_csv)
        df_k["window_type"] = df_k["window_type"].replace({
            "study_capture_period": "survey_window",
            "pre30d_plus_capture_period": "pre30d_plus_survey",
        })
        df_k.to_csv(kirk_csv, index=False)
        run_subprocess(
            [sys.executable, str(tmp_root / "code/19_build_manuscript_r4.py")],
            cwd=tmp_root,
            display_cmd="python code/19_build_manuscript_r4.py (Kirk producer-label alias regression)",
        )
        alias_sha = hashlib.sha256(md_p.read_bytes()).hexdigest()
        assert alias_sha == raw_sha, f"Kirk producer-label rebuild diverged: {alias_sha} != {raw_sha}"

        return {
            "status": "passed",
            "executed": True,
            "raw_byte_match": raw_match,
            "normalized_text_match": norm_match,
            "kirk_producer_alias_exact_match": (alias_sha == raw_sha),
            "rebuilt_md_sha256_raw": raw_sha,
            "rebuilt_md_sha256_crlf_normalized": crlf_sha,
            "expected_frozen_windows_md_sha256": exp_md_sha,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-manuscript", action="store_true", help="Also run code/19_build_manuscript_r4.py in an isolated temp copy and verify text match against frozen submission")
    ap.add_argument("--write-report", action="store_true", help="Compatibility flag (tests/SMOKE_TEST_REPORT.json is always written by default unless --no-write-report is passed)")
    ap.add_argument("--no-write-report", action="store_true", help="Do not write tests/SMOKE_TEST_REPORT.json")
    args = ap.parse_args()

    results: dict = {}
    all_pass = False
    error_detail: str | None = None

    def _run_step(key: str, fn) -> None:
        try:
            results[key] = fn()
        except Exception as exc:
            results[key] = {"status": "failed", "executed": True, "error": f"{type(exc).__name__}: {exc}"}
            raise

    try:
        _run_step("0_preflight_required_files_and_cli", run_preflight_checks)
        _run_step("1_py_compile_all", run_step_py_compile)
        _run_step("2_panel_decisions_en_parity", run_panel_en_parity_check)

        with tempfile.TemporaryDirectory(prefix="dj_r4_ut_") as td:
            tmp_u = Path(td) / "repo"
            shutil.copytree(REPO_ROOT / "code", tmp_u / "code")
            (tmp_u / "results").mkdir(parents=True, exist_ok=True)
            _run_step("3_unit_tests_02b", lambda: run_subprocess([sys.executable, str(tmp_u / "code/02b_unit_tests.py")], cwd=tmp_u, display_cmd="python code/02b_unit_tests.py"))
            _run_step("4_day_window_tests_02c", lambda: run_subprocess([sys.executable, str(tmp_u / "code/02c_day_window_tests.py")], cwd=tmp_u, display_cmd="python code/02c_day_window_tests.py"))

        _run_step("5_r4_posthoc_suite", lambda: run_subprocess(
            [sys.executable, "-m", "unittest", "discover", "-s", str(REPO_ROOT / "ceres_packages/CODE2_v202_posthoc_r4/tests"), "-p", "test_*.py"],
            cwd=REPO_ROOT,
            display_cmd="python -m unittest discover -s ceres_packages/CODE2_v202_posthoc_r4/tests -p test_*.py",
        ))
        _run_step("6a_code2_reproducibility_v2", lambda: run_subprocess(
            [sys.executable, "-m", "unittest", str(REPO_ROOT / "hpc/code2_v202/tests/test_reproducibility.py")],
            cwd=REPO_ROOT / "hpc/code2_v202",
            display_cmd="python -m unittest hpc/code2_v202/tests/test_reproducibility.py",
        ))
        _run_step("6b_code2_calendar_tests", lambda: run_optional_hpc_unittest("hpc/code2_v202/tests/test_calendar.py", ["cftime", "xarray"]))
        _run_step("6c_code2_worker_tests", lambda: run_optional_hpc_unittest("hpc/code2_v202/tests/test_worker.py", ["cftime", "xarray"]))
        _run_step("6d_code2_analysis_tests", lambda: run_optional_hpc_unittest("hpc/code2_v202/tests/test_analysis.py", ["cftime", "xarray"]))
        _run_step("6e_code2_control_tests", lambda: run_optional_hpc_unittest("hpc/code2_v202/tests/test_control.py", ["cftime", "xarray"]))
        _run_step("6f_code2_integration_tests", lambda: run_optional_hpc_unittest("hpc/code2_v202/tests/test_integration.py", ["cftime", "xarray"]))
        _run_step("7_synthetic_hygro_jensen", run_synthetic_hygro_jensen_check)
        _run_step("8_frozen_checksums_and_invariants", verify_checksums_and_invariants)
        if args.rebuild_manuscript:
            _run_step("9_clean_manuscript_rebuild", run_manuscript_rebuild_test)
        all_pass = True
    except Exception as exc:
        error_detail = f"{type(exc).__name__}: {exc}"
    finally:
        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": sys.version.split()[0],
            "all_smoke_tests_pass": all_pass,
            "error": error_detail,
            "steps": results,
        }
        if not args.no_write_report:
            (REPO_ROOT / "tests/SMOKE_TEST_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(report, indent=2))
        print(f"SMOKE_TEST_ALL_PASS={all_pass}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
