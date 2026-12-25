"""What the kernel exchanges with a simulator and a policy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from .operators import Delivery


@dataclass(frozen=True)
class CanonicalObservation:
    """One observation at a control step. Each mapping is keyed by camera."""

    step: int
    #: HxWx3 uint8 frames; None for a camera that is not available.
    cameras: Mapping[str, Any]
    availability: Mapping[str, bool]
    #: The proprioceptive vector (docs/REFERENCE_ENVIRONMENT.md).
    robot_state: Any = None
    #: The task's instruction.
    language: str = ""
    #: Episode time in ms; a capture time that is not known is None.
    capture_time_ms: Mapping[str, Optional[float]] = field(default_factory=dict)
    arrival_time_ms: Mapping[str, Optional[float]] = field(default_factory=dict)
    sequence_id: Mapping[str, Optional[int]] = field(default_factory=dict)
    #: Whether the frame is this step's own, the step it was captured at, and its age in steps.
    new_frame: Mapping[str, bool] = field(default_factory=dict)
    source_step: Mapping[str, Optional[int]] = field(default_factory=dict)
    source_age_steps: Mapping[str, Optional[int]] = field(default_factory=dict)

    def delivered(self, delivery: "Delivery") -> "CanonicalObservation":
        """The observation the policy receives; an earlier frame is not new, and its capture time is unknown."""
        ages = {camera: None if at is None else self.step - at for camera, at in delivery.source_step.items()}
        fresh = {camera: age == 0 for camera, age in ages.items()}
        return replace(
            self, cameras=delivery.cameras, availability=delivery.availability, source_step=delivery.source_step,
            source_age_steps=ages, new_frame=fresh,
            sequence_id={camera: self.sequence_id[camera] if new else None for camera, new in fresh.items()},
            capture_time_ms={camera: self.capture_time_ms[camera] if new else None for camera, new in fresh.items()})


@dataclass(frozen=True)
class EnvironmentStep:
    observation: CanonicalObservation
    terminated: bool = False


@dataclass(frozen=True)
class PolicyOutput:
    actions: Sequence[Any]


class EnvironmentAdapter(ABC):
    @abstractmethod
    def reset(self, environment_seed: int) -> CanonicalObservation:
        """Restore the frozen scene; its observation at step 0."""

    @abstractmethod
    def step(self, action: Any) -> EnvironmentStep:
        ...

    @abstractmethod
    def official_metrics(self) -> Mapping[str, Any]:
        """The platform's own metrics of the episode so far."""

    @abstractmethod
    def success(self) -> bool:
        ...

    def close(self) -> None:
        ...


@dataclass(frozen=True)
class EpisodeContext:
    """What a deployed policy knows before an episode starts."""

    task: Optional[str] = None
    episode_index: Optional[int] = None
    official_horizon: Optional[int] = None
    instruction: Optional[str] = None

    def as_message_fields(self) -> dict[str, Any]:
        return asdict(self)


class PolicyAdapter(ABC):
    def announce_episode(self, context: EpisodeContext) -> None:
        """Which episode the next ``reset`` starts."""

    @abstractmethod
    def reset(self, policy_seed: int) -> None:
        ...

    @abstractmethod
    def act(self, observation: CanonicalObservation) -> PolicyOutput:
        ...

    def invalidate_action_chunk(self, reason: str, step: int) -> None:
        """The policy's queued actions were dropped."""

    def close(self) -> None:
        ...
