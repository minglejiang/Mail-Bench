"""The three missing states: the wrist view, the third-person view or all vision, with every camera that serves it."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

#: In ranking order.
MISSING_STATES = ("wrist_missing", "agentview_missing", "all_vision_missing")
#: Fractions of the policy's own healthy completion step.
RANKING_ONSETS = (0.30, 0.45, 0.60)

PLATFORM_ROLES: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "robocasa365": {
        "wrist": ("robot0_eye_in_hand",),
        "third_person": ("robot0_agentview_left", "robot0_agentview_right"),
    },
    "libero": {
        "wrist": ("robot0_eye_in_hand",),
        "third_person": ("agentview",),
    },
}


def roles_for(platform: str) -> Mapping[str, tuple[str, ...]]:
    return PLATFORM_ROLES[platform]


def platform_cameras(platform: str) -> tuple[str, ...]:
    return tuple(sorted(camera for cameras in PLATFORM_ROLES[platform].values() for camera in cameras))


def state_cameras(platform: str, state: str) -> tuple[str, ...]:
    roles = PLATFORM_ROLES[platform]
    return {"wrist_missing": roles["wrist"], "agentview_missing": roles["third_person"],
            "all_vision_missing": platform_cameras(platform)}[state]


def state_of(platform: str, faulted_cameras: Sequence[str]) -> Optional[str]:
    """The state that a set of lost cameras is: ``"healthy"`` for none, None for a partial combination."""
    faulted = tuple(sorted(map(str, faulted_cameras)))
    if not faulted:
        return "healthy"
    return next((state for state in MISSING_STATES if faulted == state_cameras(platform, state)), None)
