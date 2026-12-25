"""One writer per worker of a run root: an exclusive lock, released when the process ends."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator

from .io import PathLike, RootError


#: Held by this process.
_MINE: set[Path] = set()


def lock(fd: int, how: int, root: PathLike) -> None:
    """``flock``, with a clear error on a file system without locks."""
    try:
        fcntl.flock(fd, how)
    except BlockingIOError:
        raise
    except OSError as error:
        raise RootError(f"{root} cannot be locked ({error}): a run root lies on a file system that has file locks"
                        ) from None


def _held(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        lock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB, path.parent)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)                    # also drops the shared lock if it was taken
    return False


def _holder(path: Path) -> dict[str, Any]:
    """What a lock's writer wrote into it, once it has."""
    for _ in range(40):
        with contextlib.suppress(OSError, ValueError):
            return dict(json.loads(path.read_text(encoding="utf-8")))
        time.sleep(0.025)
    return {}


@contextlib.contextmanager
def writer_lock(root: PathLike, worker_index: int, workers: int) -> Iterator[None]:
    """Hold one worker's lock; refused while another process holds it or writes with another worker count."""
    root, path = Path(root), Path(root) / f".writer_worker{int(worker_index)}.lock"
    try:
        root.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as error:
        raise RootError(f"{root} cannot be written ({error})") from None
    try:
        for attempt in range(20):  # another start may be probing it (_held)
            try:
                lock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, root)
                break
            except BlockingIOError:
                time.sleep(0.025)
        else:
            raise RootError(f"{root}: process {_holder(path).get('pid', 'unknown')} already runs --worker-index "
                            f"{int(worker_index)}; each process has its own")
        _MINE.add(path.resolve())
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps({"pid": os.getpid(), "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  "workers": int(workers)}).encode(), 0)
        for other in sorted(root.glob(".writer_worker*.lock")):
            record = _holder(other) if other != path and _held(other) else {"workers": workers}
            if record.get("workers") != workers:
                raise RootError(f"{root}: process {record.get('pid', 'unknown')} writes it as one of "
                                f"{record.get('workers', 'unknown')} workers, this one as one of {workers}: let it end "
                                "before changing the count")
        yield
    finally:
        _MINE.discard(path.resolve())
        os.close(fd)  # releases the lock


def other_live_writers(root: PathLike) -> list[int]:
    """The pids of the root's other writers, told by lock: two containers may share a pid."""
    return [_holder(path).get("pid") for path in sorted(Path(root).glob(".writer_worker*.lock"))
            if path.resolve() not in _MINE and _held(path)]
