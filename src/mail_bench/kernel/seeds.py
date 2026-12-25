"""The seeds of scenes, policies and faults: sha256 over canonical JSON, the same on every platform and Python."""

from __future__ import annotations

import hashlib
from typing import Any

from .manifest import PROTOCOL_VERSION, canonical_json


def derive_seed(namespace: str, *parts: Any) -> int:
    payload = canonical_json({"namespace": namespace, "parts": parts})
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def episode_seed(benchmark: str, task: str, episode_index: int) -> int:
    return derive_seed("mcr.env", benchmark, task, int(episode_index), PROTOCOL_VERSION)


def policy_seed(benchmark: str, task: str, episode_index: int) -> int:
    """A scene's policy seed, shared by its healthy rollout and every fault cell."""
    return derive_seed("mcr.policy", benchmark, task, int(episode_index), PROTOCOL_VERSION)


def fault_seed(benchmark: str, task: str, episode_index: int, *fault: Any) -> int:
    """A cell's fault seed, which draws its bursts; ``fault`` is its mode, cameras and onset."""
    return derive_seed("mcr.fault", benchmark, task, int(episode_index), PROTOCOL_VERSION, *fault)
