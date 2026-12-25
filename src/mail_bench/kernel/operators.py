"""When a fault begins, and what a lost camera delivers from then on:

- ``hard_missing``: no frame, ``available=False``;
- ``blackout``: an all-zero frame;
- ``freeze``: the last frame before the onset;
- ``stale_k``: the frame captured ``k`` steps earlier;
- ``burst_dropout``: blocks of steps, the first missing, each later one available with probability ``available_rate``.

Where ``freeze`` or ``stale_k`` has no earlier frame, the camera is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Mapping, Optional

FAULT_MODES = ("hard_missing", "blackout", "freeze", "stale_k", "burst_dropout")


def onset_step(fraction: float, completion_step: int, official_horizon: int) -> int:
    """``half_up(fraction * completion_step)``, at most the horizon's last step."""
    return min(int(official_horizon) - 1, int(fraction * int(completion_step) + 0.5))


def control_steps_for(milliseconds: float, control_hz: float) -> int:
    """Milliseconds as control steps, rounded half-up, at least one."""
    return max(1, int(milliseconds * control_hz / 1000.0 + 0.5))


def burst_available(fault_seed: int, step: int, burst_frames: int, available_rate: float) -> bool:
    """Whether the camera delivers: never in the first block, then by one draw per block."""
    block = step // burst_frames
    if block == 0:
        return False
    # Frozen: another form would draw other bursts.
    digest = hashlib.sha256(f"mcr_bench.burst|{int(fault_seed)}|{block}|avail".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < available_rate


def burst_hash(fault_seed: int, n_steps: int, burst_frames: int, available_rate: float) -> str:
    """The digest of a burst's availability, part of its cell's identity."""
    bits = (burst_available(fault_seed, step, burst_frames, available_rate) for step in range(int(n_steps)))
    return hashlib.sha256("".join("1" if bit else "0" for bit in bits).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class FaultSchedule:
    """One cell's fault; its digest is part of the cell's key."""

    faulted_cameras: frozenset[str]
    mode: str = "hard_missing"
    onset_step: int = 0
    stale_k: Optional[int] = None
    burst_frames: Optional[int] = 15
    available_rate: float = 0.5
    fault_seed: int = 0
    end_step: None = field(default=None, init=False)
    recovery: str = field(default="none", init=False)


@dataclass
class Delivery:
    """What the policy receives at one step."""

    cameras: dict[str, Any]
    source_step: dict[str, Optional[int]]
    faulted: bool

    @property
    def availability(self) -> dict[str, bool]:
        return {camera: step is not None for camera, step in self.source_step.items()}


class FaultInjector:
    """Applies a schedule to a rollout's healthy observations, in step order."""

    def __init__(self, schedule: FaultSchedule) -> None:
        self.schedule = schedule
        self._history: dict[str, dict[int, Any]] = {}
        self._pre_onset: dict[str, tuple[int, Any]] = {}
        self._last_step = -1

    def _keep(self, step: int, healthy: Mapping[str, Any]) -> None:
        sched = self.schedule
        for camera in sched.faulted_cameras & healthy.keys():
            if sched.mode == "freeze" and step < sched.onset_step:
                self._pre_onset[camera] = (step, healthy[camera])
            elif sched.mode == "stale_k":
                history = self._history.setdefault(camera, {})
                history[step] = healthy[camera]
                history.pop(step - sched.stale_k - 1, None)

    def _deliver(self, camera: str, step: int, frame: Any) -> tuple[Optional[int], Any]:
        """The step a lost camera's frame was captured at (None: unavailable), and the frame."""
        sched = self.schedule
        if sched.mode == "blackout":
            import numpy as np

            return step, np.zeros_like(frame)
        if sched.mode == "freeze":
            return self._pre_onset.get(camera, (None, None))
        if sched.mode == "stale_k":
            earlier = step - sched.stale_k
            return (earlier, self._history[camera][earlier]) if earlier in self._history[camera] else (None, None)
        if sched.mode == "burst_dropout" and burst_available(sched.fault_seed, step - sched.onset_step,
                                                             sched.burst_frames, sched.available_rate):
            return step, frame
        return None, None

    def apply(self, step: int, healthy: Mapping[str, Any]) -> Delivery:
        """What reaches the policy at ``step``."""
        if step <= self._last_step:
            raise ValueError(f"steps must be strictly increasing (got {step} after {self._last_step})")
        self._last_step = step
        self._keep(step, healthy)
        lost = self.schedule.faulted_cameras if step >= self.schedule.onset_step else frozenset()
        sent = {camera: self._deliver(camera, step, frame) if camera in lost else (step, frame)
                for camera, frame in healthy.items()}
        return Delivery(cameras={camera: frame for camera, (_, frame) in sent.items()},
                        source_step={camera: at for camera, (at, _) in sent.items()},
                        faulted=any(at != step or sent[camera][1] is not healthy[camera]
                                    for camera, (at, _) in sent.items()))
