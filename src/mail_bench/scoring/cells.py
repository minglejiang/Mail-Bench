"""A run root's cells: read back, checked, and written as the published export."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable, Optional

from ..kernel.cellerrors import RETRYABLE_REASONS, recorded_reason
from ..kernel.seeds import episode_seed, fault_seed, policy_seed
from ..kernel.semantic_states import state_of
from ..run.io import PathLike, RootError, read_record
from ..scenes.bank import published_identities, scene_key
from ..scenes.suite import horizons, suite

#: ``FaultManifest.cell_id``; MAIL-Bench 1.0.0 also wrote ``rec=`` and ``dur=0.5``.
CELL_ID = re.compile(
    r"(?P<task>.+)\|ep(?P<episode>\d+)\|(?P<mode>[a-z_]+)\|miss=(?P<cameras>[^|]+)\|onset=(?P<onset>[^|]+)\|"
    r"(?:dur=(?P<duration>[^|]+)|(?P<recovery>rec=[^|]+))(?:\|(?:stale|burst)=(?P<steps>\d+))?")

MEASUREMENT = ("method_id", "checkpoint_hash", "method_config_hash", "runner_config_hash", "dataset_authorization_hash")
#: How much of the fault the policy saw.
EXPOSURE = ("faulted_observations_consumed", "post_fault_action_steps", "max_actions_after_fault_query",
            "native_action_chunk_length", "mean_query_interval", "post_onset_query_count")


@dataclass(frozen=True)
class Cell:
    """One cell, its id taken apart."""

    file: str
    task: str
    episode_index: int
    fault_mode: str
    cameras: tuple[str, ...]
    onset_fraction: float
    #: In control steps.
    steps: Optional[int]
    duration: str
    result: dict[str, Any]

    @property
    def healthy(self) -> bool:
        return self.fault_mode == "healthy"


def read_cells(root: PathLike) -> list[Cell]:
    directory, cells = Path(root) / "cells", []
    if directory.is_symlink() or any(path.is_symlink() for path in directory.glob("*.json")):
        raise RootError(f"{directory} holds symbolic links; a run root holds its cells itself: copy them into it")
    for path in sorted(path for path in directory.glob("*.json") if not path.name.startswith(".")):
        cell = read_record(path)
        if cell is None:                            # moved away since it was listed (--retry-invalid)
            continue
        result = cell.get("result")
        named = CELL_ID.fullmatch(str(result.get("cell_id"))) if isinstance(result, dict) else None
        if named is None:
            raise RootError(f"{path} is not a cell: move it out of the run root")
        cells.append(Cell(
            file=path.name, task=named["task"], episode_index=int(named["episode"]), fault_mode=named["mode"],
            cameras=() if named["cameras"] == "none" else tuple(sorted(named["cameras"].split("+"))),
            onset_fraction=float(named["onset"]), steps=int(named["steps"]) if named["steps"] else None,
            duration=named["duration"] or named["recovery"], result=result))
    if not cells:
        raise RootError(f"no cells under {directory}")
    return cells


def platform_of(cells: Iterable[Cell]) -> str:
    tasks = {cell.task for cell in cells}
    for platform in ("robocasa365", "libero"):
        if tasks <= set(horizons(platform)):
            return platform
    raise RootError(f"the tasks {sorted(tasks)[:5]} belong to neither frozen suite")


def cell_problems(cell: Cell, platform: str) -> list[str]:
    """What is wrong with a cell: its seeds, its scene or its verdict."""
    result, benchmark = cell.result, suite(platform)["dataset"]["id"]
    unit, metrics = (benchmark, cell.task, cell.episode_index), result.get("official_metrics") or {}
    wrong = []
    if (result.get("policy_seed"), result.get("environment_seed")) != (policy_seed(*unit), episode_seed(*unit)) or (
            not cell.healthy and result.get("fault_seed") != fault_seed(
                *unit, cell.fault_mode, cell.cameras, cell.onset_fraction)):
        wrong.append("a seed that is not the scene's")
    # A cell that raised before its scene was built names no scene.
    if metrics or result.get("error_type") is None:
        published = published_identities(platform).get(scene_key(cell.task, cell.episode_index))
        if published is None or metrics.get("scene_identity") != published:
            wrong.append("a scene that is not the published one")
    if result.get("error_type") is None and result.get("invalid_reason") in RETRYABLE_REASONS:
        wrong.append("an error's reason without the error")
    if not cell.healthy:
        if not isinstance(result.get("fault_cell_valid"), bool) or result.get("onset_step") is None:
            wrong.append("no onset or no exposure verdict")
        elif result["fault_cell_valid"] and not (result.get("faulted_observations_consumed")
                                                 and result.get("realized_onset_step") is not None):
            wrong.append("a valid verdict without a faulted observation")
    return wrong


def export_rows(cells: Iterable[Cell], platform: str) -> list[dict[str, Any]]:
    """The published export: per task and scene, the healthy cell, then its fault cells."""
    rows = [{
        "cell_id": cell.result["cell_id"],
        "semantic_key": cell.file.removesuffix(".json"),
        "task": cell.task,
        "episode_index": cell.episode_index,
        "fault_mode": cell.fault_mode,
        # null: a combination of cameras that is no missing state.
        "state": state_of(platform, cell.cameras),
        "onset_fraction": cell.onset_fraction,
        "parameter": cell.steps,
        "duration": cell.duration,
        "onset_step": cell.result.get("onset_step"),
        "realized_onset_step": cell.result.get("realized_onset_step"),
        "success": bool(cell.result.get("success_or_valid")),
        "fault_cell_valid": bool(cell.result["fault_cell_valid"]) if "fault_cell_valid" in cell.result else None,
        "action_execution_count": cell.result.get("action_execution_count"),
        # "no_fault_exposure": the rollout ended before the fault reached the policy.
        "invalid_reason": (recorded_reason(cell.result) if cell.result.get("error_type") is not None else
                           "no_fault_exposure" if not cell.healthy and cell.result.get("fault_cell_valid") is False
                           else None),
        "error_type": cell.result.get("error_type"),
        **{field: cell.result.get(field) for field in EXPOSURE},
    } for cell in cells]
    return sorted(rows, key=lambda row: (row["task"], row["episode_index"], row["fault_mode"] != "healthy",
                                         row["cell_id"], row["semantic_key"]))


def encode_export(rows: Iterable[dict[str, Any]]) -> bytes:
    """The export's file; equal rows give equal bytes."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
    return buffer.getvalue()
