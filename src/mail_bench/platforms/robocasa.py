"""RoboCasa365's adapter: a frozen scene restored in robosuite, actions executed through RoboCasa's gym wrapper."""

from __future__ import annotations

import copy
import os
import re
from typing import Any, Mapping
import xml.etree.ElementTree as ElementTree

from ..kernel.cellerrors import FatalRunError
from ..kernel.seeds import episode_seed
from ..scenes.bank import FrozenEpisode, SceneBank, ScenePairingError, state_digest
from ..scenes.suite import suite, verify_against_platform
from .adapter import FrozenSceneAdapter, flat_action, require_image_convention, require_versions

#: The end effector relative to the base, the base, and the gripper's two joints.
ROBOCASA_STATE_LAYOUT = (
    ("state.end_effector_position_relative", 3),
    ("state.end_effector_rotation_relative", 4),
    ("state.base_position", 3),
    ("state.base_rotation", 4),
    ("state.gripper_qpos", 2),
)
ROBOCASA_STATE_DIM = sum(width for _, width in ROBOCASA_STATE_LAYOUT)

#: The slots of RoboCasa's flat action.
ROBOCASA_ACTION_SLOTS = (
    ("action.end_effector_position", 0, 3),
    ("action.end_effector_rotation", 3, 6),
    ("action.gripper_close", 6, 7),
    ("action.base_motion", 7, 11),
    ("action.control_mode", 11, 12),
)
ROBOCASA_ACTION_DIM = 12

#: robosuite's own (models/assets/base.xml): a replay needs them for the masses and inertias it froze.
ROBOSUITE_COMPILER = {"inertiagrouprange": "0 0", "autolimits": "true"}


def convert_action(action: Any) -> dict[str, Any]:
    flat = flat_action(action, ROBOCASA_ACTION_DIM).copy()
    return {name: flat[start:stop] for name, start, stop in ROBOCASA_ACTION_SLOTS}


class RoboCasaScene(FrozenSceneAdapter):
    PLATFORM = "robocasa365"
    CAMERA_KEYS = {camera: f"video.{camera}"
                   for camera in ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")}
    STATE_LAYOUT = ROBOCASA_STATE_LAYOUT
    ACTION_DIM = ROBOCASA_ACTION_DIM
    LANGUAGE_KEY = "lang"
    _wrapper_reset = False

    @classmethod
    def open(cls, bank: SceneBank, task: str, episode_index: int) -> "RoboCasaScene":
        import gymnasium
        import robocasa  # noqa: F401 - registers the environments

        require_image_convention()
        require_robosuite_compiler()
        scene = bank.read(task, episode_index)
        seed = episode_seed(suite(cls.PLATFORM)["dataset"]["id"], task, episode_index)
        return cls(gymnasium.make(f"robocasa/{task}", split=scene[0].split, seed=seed), *scene)

    @staticmethod
    def check_installed(fingerprint: Mapping[str, Any]) -> None:
        frozen, found = suite("robocasa365"), fingerprint["simulation"]["robocasa_commit"]
        if found != frozen["dataset"]["revision"]:
            raise FatalRunError(f"--official needs RoboCasa {frozen['dataset']['revision']}; this process imports "
                                + (found or "one whose commit is not known, or that was changed: read it from a clean "
                                            "checkout of that commit, or install requirements/robocasa365.txt"))
        require_versions(fingerprint, frozen)
        from robocasa.utils.dataset_registry import TARGET_TASKS
        from robocasa.utils.dataset_registry_utils import get_task_horizon

        verify_against_platform(TARGET_TASKS["atomic_seen"], get_task_horizon)

    def _replay(self) -> tuple[Mapping[str, Any], str]:
        # gym wants a reset of its own before the first step.
        if not self._wrapper_reset:
            self.environment.reset(seed=int(self.episode.episode_seed))
            self._wrapper_reset = True
        wrapper = self.environment.unwrapped
        landed = restore_episode(wrapper.env, self.episode, self.ep_meta, self.model_xml, self.state0)
        return wrapper.get_observation(observe_as_reset(wrapper.env)), landed

    def _execute(self, action: Any) -> tuple[Mapping[str, Any], float, bool, bool]:
        observation, reward, terminated, truncated, info = self.environment.step(convert_action(action))
        return observation, reward, info["success"], terminated or truncated


# ---------------------------------------------------------------------------
# The restore of a frozen scene
# ---------------------------------------------------------------------------
def require_robosuite_compiler() -> None:
    """Refuse a robosuite with other compiler settings."""
    from robosuite.models import assets_root

    path = os.path.join(assets_root, "base.xml")
    compiler = ElementTree.parse(path).getroot().find("compiler")
    found = {} if compiler is None else compiler.attrib
    differing = {key: found.get(key) for key, value in ROBOSUITE_COMPILER.items() if found.get(key) != value}
    if differing:
        raise FatalRunError(f"robosuite compiles its models with {differing} ({path}); a restore compiles the frozen "
                            f"model with {ROBOSUITE_COMPILER}")


def with_robosuite_compiler(xml: str) -> str:
    tags = re.findall(r"<compiler\b[^>]*>", xml)
    if len(tags) != 1:
        raise ScenePairingError(f"the frozen model XML has {len(tags)} compiler elements, not one")
    compiler = tags[0]
    for key, value in ROBOSUITE_COMPILER.items():
        compiler, held = re.subn(rf'\b{key}="[^"]*"', f'{key}="{value}"', compiler)
        if not held:
            compiler = re.sub(r"\s*(/?)>$", rf' {key}="{value}"\1>', compiler)
    return xml.replace(tags[0], compiler, 1)


def restore_episode(environment: Any, episode: FrozenEpisode, ep_meta: Mapping[str, Any], model_xml: str,
                    state0: Any) -> str:
    """Restore a frozen scene as RoboCasa's own replay does; the digest of the state it landed on."""
    import numpy as np

    # A copy: loading the model edits the metadata.
    environment.set_ep_meta(copy.deepcopy(dict(ep_meta)))
    # Seeded, so that a replay does not depend on the episodes before it.
    environment.rng = np.random.Generator(np.random.PCG64(int(episode.episode_seed)))
    environment.reset()
    environment.reset_from_xml_string(with_robosuite_compiler(environment.edit_model_xml(model_xml)))
    # The frozen model sets the physics step, robosuite the substeps per action.
    timestep = environment.sim.model.opt.timestep
    if float(environment.model_timestep) != float(timestep):
        raise FatalRunError(f"robosuite's model_timestep {environment.model_timestep!r} is not the frozen model's "
                            f"timestep {timestep!r} (macros.SIMULATION_TIMESTEP changes the substeps per action)")
    environment.sim.reset()
    environment.sim.set_state_from_flattened(np.asarray(state0, dtype=np.float64))
    environment.sim.forward()
    _frozen_fixture_poses(environment)
    landed = state_digest(environment.sim.get_state().flatten())
    if landed != episode.state0_sha256:
        raise ScenePairingError(f"replay of {episode.task} #{episode.episode_index} landed on state {landed[:12]}, not "
                                f"the frozen {episode.state0_sha256[:12]}")
    return landed


def observe_as_reset(inner: Any) -> Mapping[str, Any]:
    """The current state, observed as after robosuite's own reset."""
    inner._obs_cache = {}
    for observable in inner._observables.values():
        observable.reset()
    return inner._get_observations(force_update=True)


def _frozen_body_pose(environment: Any, fixture: Any) -> tuple[Any, float]:
    """A fixture's pose in the frozen model."""
    import numpy as np

    model, data = environment.sim.model, environment.sim.data
    body = f"{fixture.name}_main"
    if body not in {model.body_id2name(index) for index in range(model.nbody)}:
        raise ScenePairingError(f"the frozen model has no body {body!r} for the fixture {fixture.name!r}")
    index = model.body_name2id(body)
    matrix = np.asarray(data.body_xmat[index], dtype=float).reshape(3, 3)
    return np.array(data.body_xpos[index], dtype=float), float(np.arctan2(matrix[1, 0], matrix[0, 0]))


#: In m and rad.
FROZEN_POSE_TOLERANCE = 1e-4


def _aligned(environment: Any, fixture: Any) -> None:
    """Refuse a fixture whose Python side is not at its frozen pose."""
    import numpy as np

    position, yaw = _frozen_body_pose(environment, fixture)
    euler = np.array(getattr(fixture, "euler", (0.0, 0.0, 0.0)), dtype=float)
    if (np.linalg.norm(np.array(fixture.pos, dtype=float) - position) > FROZEN_POSE_TOLERANCE
            or abs(np.angle(np.exp(1j * (euler[2] - yaw)))) > FROZEN_POSE_TOLERANCE):
        raise ScenePairingError(f"{fixture.name} is not where the frozen model has it; NavigateKitchen's target pose "
                                "is measured from it")


def _to_frozen_body(environment: Any, fixture: Any) -> None:
    """Give a fixture's Python side its frozen pose."""
    import numpy as np

    position, yaw = _frozen_body_pose(environment, fixture)
    fixture.set_pos(position)
    euler = np.array(fixture.euler, dtype=float)
    euler[2] = yaw
    fixture.set_euler(euler)


def _frozen_fixture_poses(environment: Any) -> None:
    """Take the fixtures' poses, and what tasks compute from them, from the frozen model."""
    for fixture in getattr(environment, "fixtures", {}).values():
        if getattr(fixture, "_placement", None) is None or getattr(fixture, "joint_specs", None):
            continue
        _to_frozen_body(environment, fixture)
        # Cached by the reset, from the pose it generated.
        if getattr(fixture, "lid_closed_pos", None) is not None:
            fixture.lid_closed_pos = None
    _frozen_navigation_target(environment)


def _frozen_navigation_target(environment: Any) -> None:
    """NavigateKitchen's target pose, computed again from the frozen poses."""
    target = getattr(environment, "target_fixture", None)
    if target is None or not hasattr(environment, "target_pos"):
        return
    from robocasa.models.fixtures import (Counter, FixtureType, Fridge, HousingCabinet, Stove, Stovetop,
                                          fixture_is_type)
    from robocasa.utils.env_utils import compute_robot_base_placement_pose
    import robocasa.utils.object_utils as OU

    _to_frozen_body(environment, target)
    # What the pose is measured from: what the target stands on, the rest of an island, and every stool.
    fixtures = list(environment.fixtures.values())
    if not fixture_is_type(target, FixtureType.DINING_COUNTER):
        ground = next((f for f in fixtures if isinstance(f, (Counter, Stove, Stovetop, HousingCabinet, Fridge))
                       and OU.point_in_fixture(point=target.pos, fixture=f, only_2d=True)), None)
        if ground is not None:
            _aligned(environment, ground)
            if fixture_is_type(ground, FixtureType.ISLAND):
                from robocasa.utils.env_utils import get_island_group_counter_names

                for name in get_island_group_counter_names(environment):
                    _aligned(environment, environment.fixtures[name])
    for stool in (f for f in fixtures if fixture_is_type(f, FixtureType.STOOL)):
        _aligned(environment, stool)
    environment.target_pos, environment.target_ori = compute_robot_base_placement_pose(environment, target)
