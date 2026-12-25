"""What a kernel or a policy server runs on: its software, renderer, GPUs and checkout."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Optional, Sequence
from urllib.parse import unquote, urlsplit

from ..kernel.manifest import semantic_sha256
from . import blas
from .io import PathLike

#: Where an untracked file can change a run.
CODE_DIRECTORIES = ("src/", "scripts/", "configs/")


def _output(*command: str) -> Optional[bytes]:
    """What a command prints, or None; git without a hook's variables."""
    environment = {key: value for key, value in os.environ.items() if key not in (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR")}
    try:
        return subprocess.run(command, check=True, capture_output=True, timeout=60, env=environment).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git(root: PathLike, *args: str) -> Optional[str]:
    printed = _output("git", "-C", str(root), *args)
    return None if printed is None else printed.decode("utf-8", errors="replace").strip()


def worktree_changes(root: PathLike) -> Optional[list[str]]:
    """The changes that can alter what runs."""
    status = _output("git", "-C", str(root), "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    if status is None:
        return None
    entries = [(entry[:2], entry[3:]) for entry in status.decode("utf-8", errors="replace").split("\0") if entry]
    return [path for code, path in entries if code != "??" or path.startswith(CODE_DIRECTORIES)]


def _checkout(directory: PathLike) -> dict[str, Any]:
    """The commit that holds ``directory``, and whether its checkout was changed."""
    commit = git(directory, "rev-parse", "HEAD") if git(directory, "ls-files", "--", ".") else None
    status = git(directory, "status", "--porcelain", "--untracked-files=normal") if commit else None
    return {"git_commit": commit, "git_worktree_dirty": None if status is None else bool(status)}


def installed_version(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _installed_commit(distribution: str) -> Optional[str]:
    """The commit a distribution was installed from, unless its checkout was changed."""
    try:
        installed = importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    if "vcs_info" in origin:
        return origin["vcs_info"].get("commit_id")
    # ``setup.py develop`` leaves the metadata in the checkout.
    editable = (origin.get("dir_info") or {}).get("editable")
    checkout = unquote(urlsplit(origin["url"]).path) if editable else str(installed.locate_file(""))
    # RoboCasa downloads its assets into its own checkout.
    changed = git(checkout, "status", "--porcelain", "--untracked-files=no")
    return None if changed else _checkout(checkout)["git_commit"]


def _nvidia_driver() -> Optional[str]:
    printed = _output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader") or b""
    return ",".join(sorted({line.strip() for line in printed.decode().splitlines() if line.strip()})) or None


def _libero_checkout() -> Optional[dict[str, Any]]:
    """The LIBERO that would be imported; importing it asks for its configuration."""
    found = importlib.util.find_spec("libero")
    if found is None or not found.submodule_search_locations:
        return None
    directory = Path(list(found.submodule_search_locations)[0]).resolve()
    return {"path": str(directory), **_checkout(directory)}


def _gl_renderer() -> Optional[str]:
    """The renderer of MuJoCo's own context, or None."""
    if not os.environ.get("MUJOCO_GL"):
        return None
    try:
        import mujoco
        from OpenGL import GL

        context = mujoco.GLContext(16, 16)
        context.make_current()
        try:
            name = GL.glGetString(GL.GL_RENDERER)
        finally:
            context.free()
    except Exception:  # noqa: BLE001
        return None
    return name.decode("utf-8", "replace") if isinstance(name, bytes) else name


def source_sha256(*paths: PathLike) -> str:
    return hashlib.sha256(b"".join(Path(path).read_bytes() for path in paths)).hexdigest()


def inference_code(module: Any, packages: Sequence[str]) -> dict[str, Any]:
    return {"module": module.__name__, **_checkout(Path(module.__file__).resolve().parent),
            "packages": {name: installed_version(name) for name in packages}}


def collect_runtime_fingerprint(benchmark_root: PathLike, *, simulator: bool = False) -> dict[str, Any]:
    """What this process computes with; ``simulator`` adds the simulator and the renderer."""
    changes = worktree_changes(benchmark_root)
    difference = _output("git", "-C", str(benchmark_root), "diff", "--binary", "HEAD")
    fingerprint: dict[str, Any] = {
        "schema_version": 3,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "packages": {name: installed_version(name) for name in ("numpy", "torch", "mujoco", "robosuite", "robocasa")
                     + (("libero", "bddl") if simulator else ())},
        "rendering": {key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM")},
        "nvidia_driver_version": _nvidia_driver(),
        "benchmark_git_commit": git(benchmark_root, "rev-parse", "HEAD"),
        "benchmark_worktree_dirty": None if changes is None else bool(changes),
        "benchmark_diff_hash": semantic_sha256(difference.hex()) if difference else None,
        "cuda_version": None, "cuda_available": False, "gpu_names": [],
    }
    if simulator:
        macros: dict[str, Any] = {}
        with contextlib.suppress(ImportError):
            from robosuite import macros as robosuite_macros

            macros = vars(robosuite_macros)
        fingerprint["rendering"].update(robosuite_image_convention=macros.get("IMAGE_CONVENTION"),
                                        gl_renderer=_gl_renderer())
        fingerprint["simulation"] = {"robosuite_simulation_timestep": macros.get("SIMULATION_TIMESTEP"),
                                     "numpy_arithmetic": blas.selected(), "libero_checkout": _libero_checkout(),
                                     "robocasa_commit": _installed_commit("robocasa")}
    with contextlib.suppress(ImportError):
        import torch

        fingerprint.update(cuda_version=torch.version.cuda, cuda_available=torch.cuda.is_available(), gpu_names=[
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())])
    fingerprint["fingerprint_hash"] = semantic_sha256(fingerprint)
    return fingerprint
