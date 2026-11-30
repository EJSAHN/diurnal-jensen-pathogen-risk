#!/usr/bin/env bash
set -euo pipefail
# Slurm spools this script to /var/spool/slurmd: never infer package/root from $0.
phase="${1:?Missing phase}"
package_dir="${2:?Missing absolute package directory}"
project_root="${3:?Missing absolute project directory}"
run_dir="${4:?Missing absolute run directory}"
bootstrap_python="${5:?Missing absolute bootstrap Python}"

for p in "$package_dir" "$project_root" "$run_dir" "$bootstrap_python"; do
    [[ "$p" = /* ]] || { echo "ERROR=All job paths must be absolute: $p" >&2; exit 2; }
done
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "ERROR=Use START_CODE2.sh to submit Slurm jobs" >&2; exit 2; }

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

handle_exit() {
    local rc=$?
    trap - EXIT
    if [[ "$rc" -ne 0 && "$phase" = prepare ]]; then
        "$bootstrap_python" "$package_dir/code2_control.py" mark-failure \
            --project-root "$project_root" --run-dir "$run_dir" --phase prepare \
            --detail "Prepare job exited $rc; inspect runtime_setup.log and prepare Slurm log" || true
    elif [[ "$rc" -ne 0 && "$phase" = gcm && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        "$bootstrap_python" "$package_dir/code2_control.py" mark-failure \
            --project-root "$project_root" --run-dir "$run_dir" --phase gcm \
            --task-index "$SLURM_ARRAY_TASK_ID" \
            --detail "GCM array task ${SLURM_ARRAY_TASK_ID} exited $rc; inspect gcm Slurm log" || true
    elif [[ "$rc" -ne 0 && "$phase" = analyze ]]; then
        "$bootstrap_python" "$package_dir/code2_control.py" mark-failure \
            --project-root "$project_root" --run-dir "$run_dir" --phase analyze \
            --detail "Global analysis job exited $rc; inspect analyze Slurm log" || true
    fi
    return "$rc"
}
trap handle_exit EXIT

case "$phase" in
    prepare)
        bash "$package_dir/setup_tools.sh" "$project_root" >"$run_dir/logs/runtime_setup.log" 2>&1
        runtime_python="$("$bootstrap_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$project_root/runtime/tools_code2.json")"
        "$runtime_python" "$package_dir/code2_control.py" prepare --project-root "$project_root" --run-dir "$run_dir"
        ;;
    gcm)
        runtime_python="$("$bootstrap_python" -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s.get("status")=="READY", "prepare not READY"; print(json.load(open(s["tools_json"]))["python"])' "$run_dir/prepare_status.json")"
        "$runtime_python" "$package_dir/gcm_worker.py" \
            --project-root "$project_root" \
            --run-dir "$run_dir" \
            --task-index "${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}"
        ;;
    analyze)
        runtime_python="$("$bootstrap_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$run_dir/runtime_tools.json")"
        "$runtime_python" "$package_dir/analyze_global.py" \
            --project-root "$project_root" \
            --run-dir "$run_dir"
        ;;
    collect)
        "$bootstrap_python" "$package_dir/code2_control.py" collect --project-root "$project_root" --run-dir "$run_dir"
        ;;
    *)
        echo "ERROR=Unknown phase: $phase" >&2
        exit 2
        ;;
esac
