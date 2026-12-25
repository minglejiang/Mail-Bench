"""The healthy phase that a run shares from another run root (``--healthy-from``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..kernel.cellerrors import is_retryable
from .io import SET_ASIDE, PathLike, RootError, certificates, read_record, replace_atomically, write_json
from .runbinding import (HEALTHY_SOURCE_DIR, HEALTHY_SOURCE_FILE, behaviour_changes, binding_of, root_lock,
                         unaccepted)


def healthy_certificates(root: PathLike) -> list[str]:
    return [name for name, certificate in certificates(root).items() if certificate.get("phase") in ("healthy", "all")]


def healthy_phase(source: PathLike, target: PathLike, files: Mapping[tuple[str, int], str], binding: Mapping[str, Any],
                  accept: Sequence[str] = ()) -> dict[str, Any]:
    """The healthy cells of ``source`` for ``files``, its binding and the accepted differences; refused with every
    reason, writing nothing."""
    source, target = Path(source), Path(target)
    cells, results, missing, reasons = {}, [], [], []
    if not healthy_certificates(source):
        reasons.append("it holds no certificate of a healthy phase: let that run end, or run it with --phase healthy "
                       "first")
    for (task, episode), name in files.items():
        path, copy = source / "cells" / name, target / "cells" / name
        try:
            data = path.read_bytes()
            results.append(json.loads(data)["result"])
        except FileNotFoundError:
            missing.append(f"{task} episode {episode}")
            continue
        except (OSError, ValueError, KeyError, TypeError) as error:
            reasons.append(f"{path} cannot be read ({type(error).__name__}): in {source}, {SET_ASIDE}")
            continue
        cells[name] = data
        if copy.exists() and copy.read_bytes() != data:
            reasons.append(f"{copy} exists with other content: a damaged copy is moved aside, another healthy phase "
                           "needs a --run-root of its own")
    if missing:
        reasons.append(f"{len(missing)} of this run's {len(files)} scenes have no healthy cell of this suite, method, "
                       f"weights and configuration there, {missing[0]} for one")
    raised = [result["cell_id"] for result in results if is_retryable(result)]
    if raised:
        reasons.append(f"{len(raised)} of its healthy cells raised ({raised[0]}): run them again there with "
                       "--retry-invalid")
    digests = {result.get("run_binding_sha256") for result in results}
    certified = {(certificate.get("runtime") or {}).get("run_binding_sha256") for certificate in certificates(
        source).values() if certificate.get("phase") in ("healthy", "all")} - {None}
    if binding["run"]["official"] and results and certified - digests:
        reasons.append("its certificate and its healthy cells are of two run bindings: a change was accepted after the "
                       "cells were run")
    ran_under = binding_of(source, digests.pop()) if len(digests) == 1 else None
    if binding["run"]["official"] and ran_under and not (ran_under.get("run") or {}).get("official"):
        reasons.append("that run does not say that it is an --official main grid, whose healthy phase a ranked track "
                       "shares")
    if results and ran_under is None:
        reasons.append("its healthy cells do not carry the digest of the binding it records")
    # None: an older root, which holds no declaration.
    declared, mine = ((side.get("run") or {}).get("evaluation_scenes_used") for side in (ran_under or {}, binding))
    if declared not in (None, mine) and mine != "undeclared":
        reasons.append(f"its --evaluation-scenes-used is {declared}, this run's is {mine}")
    if reasons:
        raise RootError(f"--healthy-from {source} cannot share its healthy phase with this run: {'; '.join(reasons)}")
    earlier, differing = read_record(target / HEALTHY_SOURCE_FILE) or {}, behaviour_changes(ran_under, binding)
    if earlier.get("source_binding") == ran_under:         # accepted from this source by an earlier invocation
        accept = [*accept, *earlier["accepted_binding_differences"]]
    if unaccepted(differing, accept):
        raise RootError(f"--healthy-from {source} ran under another server, kernel or renderer ({', '.join(differing)} "
                        f"differ): pass --accept-binding-change {' '.join(differing)} to share it as an experiment")
    return {"cells": cells, "source_binding": ran_under, "accepted_binding_differences": differing}


def copy_healthy_phase(source: PathLike, target: PathLike, phase: Mapping[str, Any]) -> None:
    """Copy a source's healthy cells and certificates as they are, with their sha256."""
    source, target = Path(source), Path(target)

    def copied(name: str, data: bytes) -> dict[str, str]:
        path = target / name
        if path.parent.name == "cells" and path.exists() and path.read_bytes() != data:
            raise RootError(f"{path} exists with other content: another healthy phase was shared into this root")
        if not path.exists() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            replace_atomically(path, data)
        return {"file": name, "sha256": hashlib.sha256(data).hexdigest()}

    with root_lock(target):
        write_json({
            "source_root": str(source.resolve()),
            "healthy_cells": [copied(f"cells/{name}", data) for name, data in sorted(phase["cells"].items())],
            "certificates": [copied(f"{HEALTHY_SOURCE_DIR}/{name}", (source / name).read_bytes())
                             for name in healthy_certificates(source)],
            "source_binding": phase["source_binding"],
            "accepted_binding_differences": phase["accepted_binding_differences"],
        }, target / HEALTHY_SOURCE_FILE)


def verify_healthy_source(root: PathLike) -> list[str]:
    root = Path(root)
    summary = read_record(root / HEALTHY_SOURCE_FILE)
    if summary is None:
        return [f"no {HEALTHY_SOURCE_FILE}: the healthy phase was not shared from the main grid's run"]
    listed = {entry["file"]: entry["sha256"] for entry in [*summary["healthy_cells"], *summary["certificates"]]}
    held = {f"{HEALTHY_SOURCE_DIR}/{name}" for name in certificates(root / HEALTHY_SOURCE_DIR)}
    return [f"{name}: missing or changed since it was shared" for name, digest in listed.items()
            if not (root / name).is_file() or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest] + [
        f"{name}: not listed in {HEALTHY_SOURCE_FILE}" for name in sorted(held - listed.keys())] + (
        [] if held else ["no healthy certificate was shared with the healthy cells"])
