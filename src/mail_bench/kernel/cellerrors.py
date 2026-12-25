"""What a cell that raised is recorded as, and which errors stop the run instead."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Iterable, Optional, Union

#: ``--retry-invalid`` runs the first again; the second is scored as a failure.
RETRYABLE_REASONS = ("simulator_exception", "policy_timeout", "invalid_action_shape", "protocol_error", "other")
POLICY_FAILURE_REASONS = ("invalid_action_nonfinite",)
CELL_ERROR_REASONS = RETRYABLE_REASONS + POLICY_FAILURE_REASONS

#: An absolute path; a slash after a letter or digit is part of a name (``observation/images/wrist``).
_PATH = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]:)?(?:[\\/][^\s\\/'\"]+){2,}[\\/]?")


class CellError(RuntimeError):
    """An error that ends a rollout, with its reason."""

    reason = "other"


class InvalidActionShape(CellError, ValueError):
    reason = "invalid_action_shape"


class NonFiniteAction(CellError):
    reason = "invalid_action_nonfinite"


class FatalRunError(RuntimeError):
    """An error of the run, not of one cell."""


def attributed(origin: str, call: Callable[..., Any]) -> Callable[..., Any]:
    """``call``, its exceptions marked with ``origin`` ("environment" or "policy")."""
    def marked(*args: Any, **kwargs: Any) -> Any:
        try:
            return call(*args, **kwargs)
        except Exception as error:
            error._mail_bench_origin = origin
            raise

    return marked


class Attributed:
    def __init__(self, inner: Any, origin: str) -> None:
        self._inner, self._origin = inner, origin

    def __getattr__(self, name: str) -> Any:
        return attributed(self._origin, getattr(self._inner, name))


def classify(error: BaseException) -> Optional[str]:
    """The reason a cell that raised ``error`` is recorded under; None when the run must stop."""
    if isinstance(error, FatalRunError):
        return None
    if isinstance(error, CellError):
        return error.reason
    origin = getattr(error, "_mail_bench_origin", None)
    if origin == "policy":
        return "policy_timeout" if isinstance(error, TimeoutError) else "protocol_error"
    return "simulator_exception" if origin == "environment" else "other"


def first_line(error: BaseException) -> str:
    """The first line of an exception's message, clipped."""
    lines = str(error).encode("utf-8", "backslashreplace").decode("utf-8").strip().splitlines()
    return _clipped(lines[0] if lines else "")


def one_line(error: BaseException) -> str:
    """:func:`first_line` with every path written ``<path>``, for a record."""
    lines = str(error).encode("utf-8", "backslashreplace").decode("utf-8").strip().splitlines()
    return _clipped(_PATH.sub("<path>", lines[0] if lines else ""))


def _clipped(text: str) -> str:
    return text if len(text) <= 300 else text[:297] + "..."


def recorded_reason(result: dict[str, Any]) -> Optional[str]:
    """The reason a cell that raised counts under, or None."""
    if result.get("error_type") is None:
        return None
    reason = result.get("invalid_reason")
    return reason if reason in CELL_ERROR_REASONS else "other"


def is_retryable(result: dict[str, Any]) -> bool:
    """Whether ``--retry-invalid`` runs the cell again."""
    return recorded_reason(result) in RETRYABLE_REASONS


def retry_invalid(root: Union[str, Path], units: Iterable[tuple[str, int]], phase: str) -> tuple[int, str]:
    """Move the retryable cells of ``units`` to ``.history/<time>/cells/``; how many, and where to."""
    from ..run.io import RootError, read_record

    root = Path(root)
    mine = {f"{task}|ep{episode}|" for task, episode in units}
    kinds = {"healthy": {"clean"}, "fault": {"fault"}}.get(phase, {"clean", "fault"})
    history = root / ".history" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) / "cells"
    moved = 0
    for path in sorted((root / "cells").glob("*.json")):
        try:
            result = (read_record(path) or {})["result"]         # None: another worker has moved it away
        except (RootError, KeyError):
            continue
        if is_retryable(result) and result["clean_or_fault"] in kinds and result["cell_id"].startswith(tuple(mine)):
            history.mkdir(parents=True, exist_ok=True)
            shutil.move(path, history / path.name)
            moved += 1
    return moved, history.relative_to(root).as_posix()
