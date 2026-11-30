#!/usr/bin/env bash
# CODE2 v2.0.2. Sourced only; never modifies shared environments on login nodes.
find_bootstrap_python() {
    local candidate
    for candidate in python3 python python3.11 python3.10; do
        if command -v "$candidate" >/dev/null 2>&1 &&
           "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' >/dev/null 2>&1; then
            "$candidate" -c 'import sys; print(sys.executable)'
            return 0
        fi
    done
    echo 'ERROR=Python >=3.10 is needed for CODE2 submission and status. Load a suitable Ceres Python module (module spider python) and rerun.' >&2
    return 1
}
