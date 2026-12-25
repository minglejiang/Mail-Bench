"""One run root holds one run: ``run_binding.json`` records what it is and what it was produced under, and every later
invocation is held to it.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..kernel.manifest import plain, semantic_sha256
from ..policy_api.identity import flat, identity_parts
from .io import PathLike, RootError, certificates, read_record, write_json
from .runlock import lock, other_live_writers

BINDING_FILE = "run_binding.json"
BINDING_SCHEMA = 3
#: What a shared healthy phase leaves in a root (mail_bench.run.sharing).
HEALTHY_SOURCE_FILE = "healthy_source.json"
HEALTHY_SOURCE_DIR = "healthy_source"


def run_binding(identity: Mapping[str, Any], fingerprint: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    """The binding of an invocation: the run, the policy server and the kernel."""
    gpus, simulation = fingerprint.get("gpu_names"), dict(fingerprint.get("simulation") or {})
    if simulation.get("libero_checkout"):
        simulation["libero_checkout"] = {k: v for k, v in simulation["libero_checkout"].items() if k != "path"}
    return plain({
        "schema": BINDING_SCHEMA,
        "run": dict(run),
        **identity_parts(identity),
        "renderer_nvidia_driver": fingerprint.get("nvidia_driver_version"),
        "kernel": {
            "checkout": {key: fingerprint.get(f"benchmark_{key}")
                         for key in ("git_commit", "worktree_dirty", "diff_hash")},
            **{key: fingerprint.get(key) for key in ("python_version", "python_implementation")},
            "packages": dict(fingerprint.get("packages") or {}),
            "rendering": dict(fingerprint.get("rendering") or {}),
            "simulation": simulation,
            "gpu_models": sorted(set(gpus)) if isinstance(gpus, list) else None,
        },
    })


def binding_digest(binding: Mapping[str, Any]) -> str:
    """Carried by every cell and certificate of a binding."""
    return semantic_sha256(binding)


def differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The fields in which two bindings differ."""
    left, right = flat(a), flat(b)
    return sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))


def behaviour_changes(source: Mapping[str, Any], binding: Mapping[str, Any]) -> list[str]:
    """How the server, kernel or renderer of a shared healthy phase (``source``) differs from this run's. Kernel fields
    that only one side records are left out."""
    left, right = flat(source), flat(binding)
    return [key for key in differences(source, binding)
            if key.partition(".")[0] not in ("schema", "run", "track") and not key.startswith("kernel.checkout.")
            and (not key.startswith("kernel.") or (key in left and key in right))]


def unaccepted(differing: Iterable[str], accepted: Iterable[str]) -> list[str]:
    """The differing fields that ``accepted`` does not name; a name covers the fields below it."""
    names = tuple(accepted)
    return [field for field in differing if not any(f"{field}.".startswith(f"{name}.") for name in names)]


def read_binding(root: PathLike) -> Optional[dict[str, Any]]:
    written = read_record(Path(root) / BINDING_FILE)
    if written is not None and not isinstance(written.get("binding"), dict):
        raise RootError(f"{Path(root) / BINDING_FILE} names no binding: restore it, or start a new run root")
    return written


@contextlib.contextmanager
def root_lock(root: PathLike):
    """Workers that enter a root at once take turns."""
    fd = os.open(Path(root) / ".run_root.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        lock(fd, fcntl.LOCK_EX, root)
        yield
    finally:
        os.close(fd)


def check_binding(root: PathLike, binding: Mapping[str, Any],
                  accept: Sequence[str] = ()) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Without writing: "recorded" (no cell yet), "matched" or "accepted_change"; the binding the cells carry; the
    changes accepted so far."""
    root, written = Path(root), read_binding(root)
    holds = any((root / "cells").glob("*.json")) or any(root.glob("certificate*.json"))
    if written is None or written["binding"].get("schema") != BINDING_SCHEMA:
        if holds:
            raise RootError(f"{root} holds " + (
                f"cells without their {BINDING_FILE}: copy it along with them, or start a new run root"
                if written is None else "the cells of an earlier MAIL-Bench: scripts/score.py scores it as it is, and "
                                        "a run starts in a new run root"))
        return "recorded", dict(binding), []
    recorded, history = written["binding"], list(written.get("accepted_changes") or [])
    differing = differences(recorded, binding)
    if not differing:
        return "matched", recorded, history
    writers = [] if holds else other_live_writers(root)
    if not holds and not writers:
        return "recorded", dict(binding), []        # left by an invocation that stopped before it wrote a cell
    left, right = flat(recorded), flat(binding)
    another = [f"{key}: {left.get(key)!r} there, {right.get(key)!r} here"
               for key in differing if key.startswith("run.")]
    if another:
        raise RootError(f"{root} holds another run ({'; '.join(another)}): one root holds one run, so give this one "
                        "its own --run-root (a track or an experiment shares the healthy phase with --healthy-from)")
    if not unaccepted(differing, accept):
        return "accepted_change", dict(binding), history + [{"from": recorded, "fields": differing}]
    if writers:
        raise RootError(f"{root} is being written by pid {', '.join(map(str, writers))} under another server, kernel "
                        f"or renderer ({', '.join(differing)} differ): wait for it to finish, or start a new run root")
    commit = left.get("kernel.checkout.git_commit")
    raise RootError(f"{root} was produced under another server, kernel or renderer ({', '.join(differing)} differ): "
                    + (f"go back to the commit it was made at, {commit}, " if commit != right.get(
                        "kernel.checkout.git_commit") else "")
                    + f"start a new run root, or pass --accept-binding-change {' '.join(differing)} to resume as an "
                    "experiment")


def bind(root: PathLike, binding: Mapping[str, Any], accept: Sequence[str] = ()) -> tuple[str, dict[str, Any]]:
    """Hold an invocation to the root's record, and record what is new."""
    with root_lock(root):
        outcome, in_effect, history = check_binding(root, binding, accept)
        if outcome != "matched":
            write_json({"binding": in_effect, "accepted_changes": history}, Path(root) / BINDING_FILE)
    return outcome, in_effect


def binding_of(root: PathLike, digest: Optional[str]) -> Optional[dict[str, Any]]:
    """The binding that has ``digest``, the present one or an earlier one."""
    written = read_binding(root) or {}
    held = [written.get("binding"), *(change.get("from") for change in written.get("accepted_changes") or [])]
    return next((binding for binding in held if binding and binding_digest(binding) == digest), None)


def audit_run_binding(root: PathLike, cells: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """What keeps a root from being one official run, and the changes that were accepted."""
    root = Path(root)
    written, shared = read_binding(root) or {}, read_record(root / HEALTHY_SOURCE_FILE) or {}
    copied = {Path(entry["file"]).name for entry in shared.get("healthy_cells", [])}
    bound, source, problems = written.get("binding"), shared.get("source_binding"), []
    if bound is None:
        carried = any(cells[name].get("run_binding_sha256") for name in cells.keys() - copied)
        problems.append(f"no {BINDING_FILE}: " + ("copy it along with the cells, which name it" if carried else
                                                  "the cells of MAIL-Bench 1.0.0, or of no one run"))
    for record, directory, names, on_record in (
            (BINDING_FILE, root, cells.keys() - copied, bound),
            (HEALTHY_SOURCE_FILE, root / HEALTHY_SOURCE_DIR, cells.keys() & copied, source)):
        digests = {cells[name].get("run_binding_sha256") for name in names}
        digests |= {(c.get("runtime") or {}).get("run_binding_sha256") for c in certificates(directory).values()}
        if on_record is not None and digests - {None} and digests != {binding_digest(on_record)}:
            problems.append(f"the cells and certificates carry another run binding than {record} records")
    accepted = shared.get("accepted_binding_differences") or []
    differing = unaccepted(behaviour_changes(source, bound), accepted) if source and bound else []
    # An older binding does not say whether its run was official.
    if source and ((bound or {}).get("run") or {}).get("official") and not (
            source.get("run") or {"official": True})["official"]:
        problems.append("the shared healthy phase is not an --official main grid's")
    if differing:
        problems.append("the shared healthy phase ran under another server, kernel or renderer "
                        f"({', '.join(differing)})")
    changes = [field for change in written.get("accepted_changes") or [] for field in change.get("fields") or []]
    return {"problems": problems, "accepted_changes": changes + [f"healthy source: {field}" for field in accepted]}
