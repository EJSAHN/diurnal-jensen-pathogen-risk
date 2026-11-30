#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$package_dir/BOOTSTRAP.sh"
bootstrap_python="$(find_bootstrap_python)"
project_root="${1:-${PROJECT_ROOT:-./diurnal_jensen_global}}"
if [[ $# -gt 0 ]]; then shift; fi
exec "$bootstrap_python" "$package_dir/code2_control.py" submit --project-root "$project_root" "$@"
