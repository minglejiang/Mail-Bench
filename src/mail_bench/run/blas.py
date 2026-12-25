"""numpy's CPU-dependent arithmetic, pinned for LIBERO: a scene's identity is a settled state, which follows it.

:func:`pin` comes before anything imports numpy.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
from pathlib import Path
import sys
from typing import Any, Optional

OPENBLAS = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"}
#: The names of numpy's AVX-512 paths, by the first version that uses them.
AVX512 = {(1, 0): "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL",
          (2, 4): "X86_V4 AVX512_ICL AVX512_SPR"}
CPU_FEATURES = "NPY_DISABLE_CPU_FEATURES"


def pinned_environment() -> dict[str, str]:
    """For the installed numpy, which is not imported."""
    version = tuple(int(part) for part in importlib.metadata.version("numpy").split(".")[:2])
    return {**OPENBLAS, CPU_FEATURES: AVX512[max(key for key in AVX512 if key <= max(version, (1, 0)))]}


def pin() -> dict[str, str]:
    """Set :func:`pinned_environment`; refused once numpy is imported."""
    if "numpy" in sys.modules:
        raise SystemExit("numpy is already imported, by something that Python runs when it starts (a sitecustomize "
                         "module or a .pth file): LIBERO pins OpenBLAS's kernel and numpy's SIMD paths before it loads")
    values = pinned_environment()
    for key, value in values.items():
        inherited = os.environ.get(key)
        if inherited is not None and inherited != value:
            raise SystemExit(f"{key}={inherited!r} is set; a LIBERO run pins {key}={value!r}: unset it")
        os.environ[key] = value
    return values


def openblas_core() -> Optional[str]:
    """The kernel of numpy's OpenBLAS, or None."""
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return None
    import ctypes

    maps = Path("/proc/self/maps")
    paths = dict.fromkeys(line.split(maxsplit=5)[-1] for line in maps.read_text().splitlines()
                          if "openblas" in line.lower() and "/" in line) if maps.exists() else ()
    # numpy's wheels use the first two names, OpenCV's own OpenBLAS the last.
    for name in ("scipy_openblas_get_corename64_", "openblas_get_corename64_", "openblas_get_corename"):
        for path in paths:
            with contextlib.suppress(OSError, AttributeError):
                function = getattr(ctypes.CDLL(path), name)
                function.restype = ctypes.c_char_p
                return function().decode("ascii", "replace")
    return None


def selected() -> dict[str, Any]:
    """What numpy computes with, for the record."""
    try:
        version = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"numpy": version, "openblas_core": openblas_core(),
            **{key: os.environ.get(key) for key in (*OPENBLAS, CPU_FEATURES)}}
