"""What the two simulators' adapters share."""

from __future__ import annotations

from abc import abstractmethod
import contextlib
from typing import Any, Mapping, Optional, Sequence

from ..kernel.cellerrors import FatalRunError, InvalidActionShape
from ..kernel.interfaces import CanonicalObservation, EnvironmentAdapter, EnvironmentStep
from ..scenes.bank import FrozenEpisode, SceneBank
from ..scenes.suite import horizons, suite

#: robosuite's row order (``macros.IMAGE_CONVENTION``): bottom-up.
IMAGE_CONVENTION = "opengl"


def require_image_convention() -> None:
    """Refuse a robosuite that renders in another row order."""
    from robosuite import macros

    if macros.IMAGE_CONVENTION != IMAGE_CONVENTION:
        raise FatalRunError(f"robosuite's IMAGE_CONVENTION is {macros.IMAGE_CONVENTION!r}; the frames of a run are in "
                            f"its {IMAGE_CONVENTION!r} row order")


def flat_action(action: Any, dimension: int) -> Any:
    import numpy as np

    flat = np.asarray(action)
    if flat.shape != (dimension,):
        raise InvalidActionShape(f"the platform executes a flat action of {dimension} values, got shape {flat.shape}")
    return flat


def require_versions(fingerprint: Mapping[str, Any], frozen: Mapping[str, Any]) -> None:
    """Refuse a robosuite or MuJoCo other than the suite's (``frozen``)."""
    for name in ("robosuite", "mujoco"):
        if fingerprint["packages"][name] != frozen[f"{name}_version"]:
            raise FatalRunError(f"--official needs {name} {frozen[f'{name}_version']}; this process imports "
                                f"{fingerprint['packages'][name] or 'none'}")


class FrozenSceneAdapter(EnvironmentAdapter):
    """A simulator holding one frozen scene, every camera available."""

    PLATFORM: str
    #: Canonical camera id -> the simulator's key.
    CAMERA_KEYS: Mapping[str, str]
    #: The state vector: the simulator's keys and widths, in its own order.
    STATE_LAYOUT: Sequence[tuple[str, int]]
    ACTION_DIM: int
    #: In a scene's metadata.
    LANGUAGE_KEY: str

    def __init__(self, environment: Any, episode: FrozenEpisode, ep_meta: Mapping[str, Any], model_xml: str,
                 state0: Any) -> None:
        self.environment, self.episode, self.ep_meta = environment, episode, dict(ep_meta)
        self.model_xml, self.state0 = model_xml, state0
        self.language = str(ep_meta.get(self.LANGUAGE_KEY, ""))
        self.official_horizon = horizons(self.PLATFORM)[episode.task]
        self.control_hz = float(suite(self.PLATFORM)["control_hz"])
        self._begin(None)
        # Fault lengths in ms are converted at this rate.
        simulator = getattr(getattr(environment, "unwrapped", environment), "env", environment)
        if float(simulator.control_freq) != self.control_hz:
            self.close()
            raise FatalRunError(f"the simulator controls at {simulator.control_freq:g} Hz, the frozen suite at "
                                f"{self.control_hz:g} Hz")

    @classmethod
    @abstractmethod
    def open(cls, bank: SceneBank, task: str, episode_index: int) -> "FrozenSceneAdapter":
        """A new simulator for a scene of the bank."""

    @staticmethod
    @abstractmethod
    def check_installed(fingerprint: Mapping[str, Any]) -> None:
        """Refuse a simulator other than the one the suite was frozen on."""

    @abstractmethod
    def _replay(self) -> tuple[Mapping[str, Any], str]:
        """Restore the frozen scene: its first observation, and the digest of the state it landed on."""

    @abstractmethod
    def _execute(self, action: Any) -> tuple[Mapping[str, Any], float, bool, bool]:
        """The observation, the reward, whether the platform calls it a success, and whether the episode ended."""

    def _begin(self, environment_seed: Optional[int]) -> None:
        self._step, self._reward = 0, 0.0
        self._success = self._done = self._horizon_reached = False
        self._start_state_sha256: Optional[str] = None
        self._requested_environment_seed = environment_seed

    def reset(self, environment_seed: int) -> CanonicalObservation:
        """Replay the frozen scene; the seed is only recorded."""
        self._begin(int(environment_seed))
        observation, self._start_state_sha256 = self._replay()
        return self._canonical(observation)

    def step(self, action: Any) -> EnvironmentStep:
        observation, reward, success, ended = self._execute(action)
        self._step += 1
        self._reward, self._success = float(reward), bool(success)
        self._horizon_reached = self._step >= self.official_horizon
        self._done = bool(ended or self._horizon_reached)
        return EnvironmentStep(self._canonical(observation), terminated=self._done or self._success)

    def _canonical(self, observation: Mapping[str, Any]) -> CanonicalObservation:
        import numpy as np

        # Copies: a simulator may reuse its render buffers.
        cameras = {camera: np.array(observation[key], copy=True, order="C") for camera, key in self.CAMERA_KEYS.items()}
        parts = [np.asarray(observation[key], dtype=np.float32).reshape(-1) for key, _ in self.STATE_LAYOUT]
        if [part.size for part in parts] != [width for _, width in self.STATE_LAYOUT]:
            raise ValueError(f"the simulator publishes a state of {[part.size for part in parts]} values, the layout "
                             f"is {list(self.STATE_LAYOUT)}")
        time_ms = self._step * 1000.0 / self.control_hz

        def every(value: Any) -> dict[str, Any]:
            return dict.fromkeys(cameras, value)

        return CanonicalObservation(
            step=self._step, cameras=cameras, availability=every(True), robot_state=np.concatenate(parts),
            language=self.language, capture_time_ms=every(time_ms), arrival_time_ms=every(time_ms),
            sequence_id=every(self._step), new_frame=every(True), source_step=every(self._step),
            source_age_steps=every(0))

    def success(self) -> bool:
        return self._success

    def official_metrics(self) -> Mapping[str, Any]:
        """The platform's outcome, the frozen scene and the state the rollout started from."""
        return {
            "success": self._success, "reward": self._reward, "environment_done": self._done,
            "control_steps": self._step, "official_horizon": self.official_horizon,
            "horizon_reached": self._horizon_reached,
            "horizon_exhausted": self._horizon_reached and not self._success,
            "task": self.episode.task, "episode_index": self.episode.episode_index,
            "scene_identity": self.episode.identity, "state0_sha256": self.episode.state0_sha256,
            "start_state_sha256": self._start_state_sha256,
            "requested_environment_seed": self._requested_environment_seed}

    def close(self) -> None:
        with contextlib.suppress(Exception):  # must not mask how the rollout ended
            self.environment.close()
