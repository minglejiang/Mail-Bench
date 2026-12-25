"""A run root's files, written whole or not at all."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Optional, Union

PathLike = Union[str, Path]

SET_ASIDE = ("move it aside, and a resume runs it again; a healthy cell goes with the fault cells of its scene, whose "
             "onsets follow from it")


class RootError(ValueError):
    """A run root that cannot be used as asked."""


def replace_atomically(path: PathLike, data: Union[str, bytes]) -> None:
    """Write ``data`` beside ``path`` and rename it: a reader never sees a part."""
    target = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o644)
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(record: dict[str, Any], path: PathLike) -> None:
    replace_atomically(path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def given_path(text: str) -> Path:
    """A path of the command line; an empty one would mean the current directory."""
    if not text:
        raise argparse.ArgumentTypeError("the path is empty")
    return Path(text)


def read_record(path: PathLike) -> Optional[dict[str, Any]]:
    """A JSON object of a run root, or None when the file is absent."""
    path = Path(path)
    if not path.exists():
        return None
    # Cells and certificates can be made again, the binding cannot.
    cure = "restore it, or start a new run root"
    if path.parent.name == "cells":
        cure = SET_ASIDE
    elif path.name.startswith("certificate"):
        cure = ("the run command with --healthy-from copies it again" if path.parent.name == "healthy_source" else
                f"the run command of {path.parent} writes it again")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RootError(f"{path} cannot be read ({type(error).__name__}: {error}): {cure}") from error
    if not isinstance(data, dict):
        raise RootError(f"{path} is not a JSON object: {cure}")
    return data


def certificates(directory: PathLike) -> dict[str, dict[str, Any]]:
    return {path.name: read_record(path) for path in sorted(Path(directory).glob("certificate*.json"))}
