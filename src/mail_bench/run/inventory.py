"""The digest that names a checkpoint, a directory or one file."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from ..kernel.manifest import semantic_sha256
from .io import PathLike


def file_digest(path: PathLike) -> tuple[int, str]:
    """A file's size and sha256; one that changes meanwhile is refused."""
    digest, stamps = hashlib.sha256(), []
    with open(path, "rb") as handle:
        stamps.append(os.fstat(handle.fileno()))
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
        stamps += [os.fstat(handle.fileno()), os.stat(path)]
    if len({(stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns) for stamp in stamps}) != 1:
        raise RuntimeError(f"{path} changed while it was read")
    return stamps[0].st_size, digest.hexdigest()


def inventory_digest(root: PathLike) -> str:
    """The digest of a directory: every file's path, size and sha256, without ``.cache/huggingface``."""
    def refuse(error: OSError) -> None:
        raise error

    root, found = Path(root).resolve(), {}
    for directory, below, names in os.walk(root, onerror=refuse):
        linked = [name for name in below if (Path(directory) / name).is_symlink()]
        if linked:
            raise ValueError(f"{Path(directory) / linked[0]} is a link to a directory; a checkpoint holds its files "
                             "itself")
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root)
            if relative.parts[:2] != (".cache", "huggingface"):
                found[relative.as_posix()] = path
    if not found:
        raise ValueError(f"{root} holds no files")
    files = [dict(zip(("relative_path", "size", "sha256"), (name, *file_digest(found[name]))))
             for name in sorted(found)]
    return semantic_sha256({"schema_version": 1, "files": files})


def checkpoint_digest(checkpoint: PathLike) -> dict[str, str]:
    """The identity field that names a checkpoint, and its digest."""
    if Path(checkpoint).is_dir():
        return {"inventory_sha256": inventory_digest(checkpoint)}
    return {"checkpoint_sha256": file_digest(checkpoint)[1]}
