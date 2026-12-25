"""The frozen suites (``configs/<platform>.yaml``) and the failure forms' grids
(``configs/failure_form_tracks.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional

from .._paths import config
from ..kernel.manifest import semantic_sha256
from ..kernel.operators import control_steps_for
from ..kernel.semantic_states import RANKING_ONSETS

PLATFORMS = ("robocasa365", "libero")
TRACKS = ("blackout", "freeze", "stale", "burst")


def suite(platform: str) -> Mapping[str, Any]:
    return config(f"{platform}.yaml")


def horizons(platform: str) -> dict[str, int]:
    """Each task's horizon in control steps."""
    return {task["id"]: task["horizon"] for task in suite(platform)["tasks"]}


def libero_suites() -> dict[str, tuple[str, ...]]:
    tasks = suite("libero")["tasks"]
    return {name: tuple(task["id"] for task in tasks if task["suite"] == name)
            for name in dict.fromkeys(task["suite"] for task in tasks)}


def dataset_authorization_hash(platform: str) -> str:
    """The digest of the platform's dataset, part of every cell's key."""
    dataset = suite(platform)["dataset"]
    return semantic_sha256({"dataset_id": dataset["id"], "stage": "stage_1", "mock": False, "pinned": True,
                            **{key: dataset[key] for key in ("revision", "inventory_sha256", "accessed_on")}})


@dataclass(frozen=True)
class Form:
    """A failure form and its grid: the onsets and, for stale and burst, the lengths."""

    mode: str = "hard_missing"
    onsets: tuple[float, ...] = RANKING_ONSETS
    lengths_ms: tuple[float, ...] = ()
    #: Of a burst's later blocks.
    available_rate: Optional[float] = None
    #: None: the main grid.
    track: Optional[str] = None

    def steps(self, control_hz: float) -> dict[Optional[int], Optional[float]]:
        """Control steps -> milliseconds; ``{None: None}`` without lengths."""
        return {control_steps_for(ms, control_hz): ms for ms in self.lengths_ms} or {None: None}


def ranked_form(track: Optional[str]) -> Form:
    """A track's form, or the main grid's (None)."""
    if track is None:
        return Form()
    frozen = config("failure_form_tracks.yaml")[track]
    return Form(mode=frozen["mode"], onsets=tuple(frozen["onsets"]), lengths_ms=tuple(frozen.get("lengths_ms", ())),
                available_rate=frozen.get("available_rate"), track=track)


def verify_against_platform(tasks: Iterable[str], horizon_of: Callable[[str], int]) -> None:
    """Refuse a RoboCasa with other tasks or horizons than the frozen suite's."""
    from ..kernel.cellerrors import FatalRunError

    frozen, offered = horizons("robocasa365"), set(tasks)
    if set(frozen) != offered:
        raise FatalRunError(f"the installed RoboCasa's Atomic-Seen is not the frozen suite: it lacks "
                            f"{sorted(set(frozen) - offered)} and adds {sorted(offered - set(frozen))}")
    other = {task: int(horizon_of(task)) for task in frozen if int(horizon_of(task)) != frozen[task]}
    if other:
        raise FatalRunError(f"the installed RoboCasa's horizons are not the frozen suite's: {other}")
