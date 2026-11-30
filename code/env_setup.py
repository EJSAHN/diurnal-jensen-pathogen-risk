"""Windows Anaconda DLL and thread-safety bootstrap for all project scripts."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def bootstrap_env() -> Path:
    """Configure Windows DLL directories and single-threaded BLAS/OMP flags."""
    env_root = Path(sys.executable).resolve().parent
    dll_dirs = [
        env_root / "Library" / "bin",
        env_root / "Library" / "mingw-w64" / "bin",
        env_root / "DLLs",
    ]
    existing = [str(p) for p in dll_dirs if p.exists()]
    if existing:
        os.environ["PATH"] = os.pathsep.join(existing) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for d in existing:
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    return Path(__file__).resolve().parent.parent
