#!/usr/bin/env bash
set -euo pipefail
# One-shot non-destructive Slurm runner for CODE2 v2.0.2 Post-Hoc R4 Final Panel.
#
# Submits ONE Slurm job (dj2_r4_all, ~28 min total, ZERO GCM recomputation, ZERO ERA5 GCS streaming):
#   Step 1: analyze_curated47_r4.py (47 functions / 43 crop-linked / 9 crops / 68 pairs) -> <RUN>/analysis_curated47_r4
#   Step 2: resummarize_era5_1h_r4.py (reads saved V3 ERA5 1h arrays, fixed-24h mask)     -> <RUN>/era5_1h_r4_summary
#   Step 3: analyze_curated47_r4.py (IDENTITY51 regression check)                        -> <RUN>/analysis_identity51_r4_check
#   Step 4: compare_identity_regression_r4.py (hardened Inf/NaN gate vs frozen v2.0.2)
#   Step 5: verify_r4_outputs.py (all R4 completeness, zero-leakage, fixed-mask, zero-Inf gates)
#   Step 6: collect -> <PROJECT_ROOT>/DIURNAL_JENSEN_POSTHOC_R4_REVIEW_<RUN_ID>.zip + SHA-256
#
# NEVER modifies frozen v2.0.2 dirs (analysis, gcm_outputs, prepared_data, inputs) OR v3 dirs.
#
# Usage:
#   bash RUN_ALL_R4_CERES.sh submit-all <ABS_PKG_DIR> <ABS_PROJECT_ROOT> <ABS_RUN_DIR>

action="${1:-help}"
pkg_dir="${2:-}"
project_root="${3:-}"
run_dir="${4:-}"
slurm_account="${SLURM_ACCOUNT:-YOUR_SLURM_ACCOUNT}"
slurm_partition="${SLURM_PARTITION:-ceres}"

if [[ "$action" = "help" || -z "$pkg_dir" || -z "$project_root" || -z "$run_dir" ]]; then
    echo "Usage: bash $0 {submit-all|run-inside-job|collect} <ABS_PKG_DIR> <ABS_PROJECT_ROOT> <ABS_RUN_DIR>" >&2
    exit 2
fi

for p in "$pkg_dir" "$project_root" "$run_dir"; do
    [[ "$p" = /* ]] || { echo "ERROR=All paths must be absolute: $p" >&2; exit 2; }
done

for req in \
    "$pkg_dir/panel_decision_utils_r4.py" \
    "$pkg_dir/analyze_curated47_r4.py" \
    "$pkg_dir/resummarize_era5_1h_r4.py" \
    "$pkg_dir/compare_identity_regression_r4.py" \
    "$pkg_dir/verify_r4_outputs.py" \
    "$pkg_dir/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv" \
    "$pkg_dir/inputs/IDENTITY51_REGRESSION_DECISION_R4.csv" \
    "$run_dir/runtime_tools.json" \
    "$run_dir/era5_1h_direct_truth_v3/era5_1h_direct_truth_arrays_v3.npz" \
    "$run_dir/analysis/per_crop_thermal_summary_v2.csv"
do
    [[ -f "$req" ]] || { echo "ERROR=Missing required file: $req" >&2; exit 2; }
done

runtime_py="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$run_dir/runtime_tools.json")"
[[ -x "$runtime_py" ]] || { echo "ERROR=Locked runtime python not executable: $runtime_py" >&2; exit 2; }

log_dir="$run_dir/logs_posthoc_r4"
mkdir -p "$log_dir"

collect_bundle() {
    local run_id
    run_id="$(basename "$run_dir")"
    local out_zip="$project_root/DIURNAL_JENSEN_POSTHOC_R4_REVIEW_${run_id}.zip"
    "$runtime_py" - "$run_dir" "$pkg_dir" "$out_zip" <<'PYEOF'
import hashlib, json, sys, zipfile
from pathlib import Path

run_dir = Path(sys.argv[1]).resolve()
pkg_dir = Path(sys.argv[2]).resolve()
out_zip = Path(sys.argv[3]).resolve()

dirs = [
    ("analysis_curated47_r4", run_dir / "analysis_curated47_r4"),
    ("era5_1h_r4_summary", run_dir / "era5_1h_r4_summary"),
    ("logs_posthoc_r4", run_dir / "logs_posthoc_r4"),
    ("posthoc_r4_code", pkg_dir),
]
missing = [name for name, d in dirs[:2] if not d.is_dir()]
if missing:
    raise SystemExit(f"ERROR=Missing required output directories before collect: {missing}")

prep = json.loads((run_dir / "prepare_status.json").read_text(encoding="utf-8"))
crop_npz = Path(prep["cropgrids_npz"])
if not crop_npz.is_file():
    raise SystemExit(f"ERROR=Missing prepared cropgrids_npz: {crop_npz}")

tmp_zip = out_zip.with_suffix(".zip.part")
count = 0
with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for prefix, base in dirs:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, f"{prefix}/{p.relative_to(base).as_posix()}")
                count += 1
    # Include compact read-only CropGRIDS 1-deg reference so offline local ERA5 recomputation is 100% self-contained
    zf.write(crop_npz, f"prepared_data_ref/{crop_npz.name}")
    count += 1
tmp_zip.replace(out_zip)

h = hashlib.sha256()
with out_zip.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
size_mb = out_zip.stat().st_size / (1 << 20)
print(f"COLLECTED_ZIP={out_zip}", flush=True)
print(f"FILES={count} | SIZE_MB={size_mb:.2f} | SHA256={h.hexdigest()}", flush=True)
PYEOF
}

run_inside_job() {
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export HDF5_USE_FILE_LOCKING=FALSE

    local out_r4="$run_dir/analysis_curated47_r4"
    local out_era5="$run_dir/era5_1h_r4_summary"
    local out_id="$run_dir/analysis_identity51_r4_check"
    local id_report="$log_dir/identity51_r4_regression_report.json"
    local gate_report="$log_dir/R4_VERIFICATION_GATE_REPORT.json"

    echo "=== [1/6] Running analyze_curated47_r4.py (R4 47 functions / 43 crop-linked / 9 crops / 68 pairs) ==="
    "$runtime_py" "$pkg_dir/analyze_curated47_r4.py" \
        --project-root "$project_root" \
        --run-dir "$run_dir" \
        --decision-csv "$pkg_dir/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv" \
        --out-dir "$out_r4"

    echo "=== [2/6] Running resummarize_era5_1h_r4.py (saved V3 ERA5 1h arrays, fixed-24h active mask) ==="
    "$runtime_py" "$pkg_dir/resummarize_era5_1h_r4.py" \
        --project-root "$project_root" \
        --run-dir "$run_dir" \
        --decision-csv "$pkg_dir/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv" \
        --v3-arrays-npz "$run_dir/era5_1h_direct_truth_v3/era5_1h_direct_truth_arrays_v3.npz" \
        --out-dir "$out_era5"

    echo "=== [3/6] Running IDENTITY-51 regression check on analyze_curated47_r4.py ==="
    "$runtime_py" "$pkg_dir/analyze_curated47_r4.py" \
        --project-root "$project_root" \
        --run-dir "$run_dir" \
        --decision-csv "$pkg_dir/inputs/IDENTITY51_REGRESSION_DECISION_R4.csv" \
        --out-dir "$out_id"

    echo "=== [4/6] Running hardened compare_identity_regression_r4.py ==="
    "$runtime_py" "$pkg_dir/compare_identity_regression_r4.py" \
        --v202-csv "$run_dir/analysis/per_crop_thermal_summary_v2.csv" \
        --r4-csv "$out_id/per_crop_thermal_summary_curated47_r4.csv" \
        --out-json "$id_report"

    echo "=== [5/6] Running verify_r4_outputs.py (all R4 completeness, zero-leakage, fixed-mask, zero-Inf gates) ==="
    "$runtime_py" "$pkg_dir/verify_r4_outputs.py" \
        --cmip6-dir "$out_r4" \
        --era5-dir "$out_era5" \
        --identity-report "$id_report" \
        --out-json "$gate_report"

    echo "=== [6/6] Collecting final R4 review ZIP ==="
    collect_bundle
    echo "R4_PIPELINE_COMPLETE=True"
}

submit_all() {
    local jid
    jid="$(sbatch --parsable \
        --account="$slurm_account" \
        --partition="$slurm_partition" \
        --job-name=dj2_r4_all \
        --cpus-per-task=2 \
        --mem=32G \
        --time=03:00:00 \
        --output="$log_dir/r4_all_%j.out" \
        --error="$log_dir/r4_all_%j.err" \
        --export=ALL,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1,HDF5_USE_FILE_LOCKING=FALSE \
        --wrap="bash \"$pkg_dir/RUN_ALL_R4_CERES.sh\" run-inside-job \"$pkg_dir\" \"$project_root\" \"$run_dir\"")"
    echo "SUBMITTED_R4_ALL_JOB_ID=$jid | log=$log_dir/r4_all_${jid}.out"
}

case "$action" in
    submit-all)
        submit_all
        ;;
    run-inside-job)
        run_inside_job
        ;;
    collect)
        collect_bundle
        ;;
    *)
        echo "ERROR=Unknown action: $action" >&2
        exit 2
        ;;
esac
