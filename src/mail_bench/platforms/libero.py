"""LIBERO's adapter. Every episode is the first reset of a fresh environment, because a reset depends on those before
it."""

from __future__ import annotations

import os
import re
from typing import Any, Mapping

from ..kernel.cellerrors import FatalRunError
from ..run.runtime import installed_version
from ..scenes.bank import SceneBank, SceneBankError, ScenePairingError, bytes_digest, state_digest
from ..scenes.suite import suite
from .adapter import FrozenSceneAdapter, flat_action, require_image_convention, require_versions

#: End-effector position and quaternion, and the gripper's two joints.
LIBERO_STATE_LAYOUT = (
    ("robot0_eef_pos", 3),
    ("robot0_eef_quat", 4),
    ("robot0_gripper_qpos", 2),
)
LIBERO_STATE_DIM = sum(width for _, width in LIBERO_STATE_LAYOUT)
#: Position and axis-angle deltas of the end effector, and the gripper.
LIBERO_ACTION_DIM = 7

#: How often a failed placement is retried.
RESET_ATTEMPTS = 100


class LiberoScene(FrozenSceneAdapter):
    PLATFORM = "libero"
    CAMERA_KEYS = {"agentview": "agentview_image", "robot0_eye_in_hand": "robot0_eye_in_hand_image"}
    STATE_LAYOUT = LIBERO_STATE_LAYOUT
    ACTION_DIM = LIBERO_ACTION_DIM
    LANGUAGE_KEY = "language"
    _used = False

    @classmethod
    def open(cls, bank: SceneBank, task: str, episode_index: int) -> "LiberoScene":
        scene = bank.read(task, episode_index)
        return cls(make_environment(scene[1]), *scene)

    @staticmethod
    def check_installed(fingerprint: Mapping[str, Any]) -> None:
        frozen, checkout = suite("libero"), fingerprint["simulation"]["libero_checkout"] or {}
        if checkout and not checkout["git_commit"]:
            raise FatalRunError(f"git names no commit for the LIBERO in {checkout['path']}: --official needs a clone "
                                "that git trusts (safe.directory)")
        if (checkout.get("git_commit"), checkout.get("git_worktree_dirty")) != (frozen["dataset"]["revision"], False):
            raise FatalRunError(f"--official needs LIBERO {frozen['dataset']['revision']} from a clean checkout; this "
                                f"process imports {checkout or 'none'}")
        require_versions(fingerprint, frozen)

    def _replay(self) -> tuple[Mapping[str, Any], str]:
        import numpy as np

        # A second reset may place the fixtures differently.
        if self._used:
            self.close()
            self.environment = make_environment(self.ep_meta)
        self._used, environment, episode, meta = True, self.environment, self.episode, self.ep_meta
        environment.seed(int(episode.episode_seed))
        hard_reset(environment)
        self._landed("fixture poses", fixture_pose_digest(environment), meta["fixture_pose_sha256"])
        # The model also holds cameras, textures, materials and lights, which no state shows.
        xml = normalised_model_xml(str(environment.sim.model.get_xml()), install_roots())
        self._landed("model", bytes_digest(xml.encode("utf-8")), episode.model_xml_sha256)
        environment.set_init_state(np.array(self.state0, copy=True))
        self._landed("initial state", state_digest(environment.sim.get_state().flatten()), episode.state0_sha256)
        # Step 0 comes after LIBERO's settling.
        for _ in range(int(meta["settle_steps"])):
            observation, _, _, _ = environment.step(list(meta["settle_action"]))
        settled = state_digest(environment.sim.get_state().flatten())
        self._landed("settled state", settled, meta["settled_state_sha256"])
        return observation, settled

    def _landed(self, part: str, found: str, frozen: str) -> None:
        if found != frozen:
            raise ScenePairingError(f"replay of {self.episode.task} #{self.episode.episode_index}: its {part} "
                                    f"({found[:12]}) are not the frozen scene's ({frozen[:12]}){other_versions()}")

    def _execute(self, action: Any) -> tuple[Mapping[str, Any], float, bool, bool]:
        import numpy as np

        observation, reward, done, _ = self.environment.step(
            flat_action(action, LIBERO_ACTION_DIM).astype(np.float64).tolist())
        # LIBERO reports its goal check as done.
        return observation, reward, done, done


def other_versions() -> str:
    """The versions that are not the frozen ones, for a message."""
    versions = {name: (suite("libero")[f"{name}_version"], installed_version(name)) for name in ("robosuite", "mujoco")}
    differing = [f"{name} {frozen}, not {installed}" for name, (frozen, installed) in versions.items()
                 if installed != frozen]
    return f": the scenes were frozen on {' and '.join(differing)}" if differing else ""


def make_environment(ep_meta: Mapping[str, Any]) -> Any:
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    require_image_convention()
    path, size = os.path.join(get_libero_path("bddl_files"), ep_meta["bddl_file"]), suite("libero")["camera_resolution"]
    with open(path, "rb") as handle:
        if bytes_digest(handle.read()) != ep_meta["bddl_sha256"]:
            raise ScenePairingError(f"the installed {ep_meta['bddl_file']} is not the frozen one")
    return OffScreenRenderEnv(bddl_file_name=path, camera_heights=size, camera_widths=size)


def hard_reset(environment: Any) -> None:
    """``ControlEnv.reset``, bounded: LIBERO's own loop retries for ever."""
    from robosuite.utils.errors import RandomizationError

    for attempt in range(1, RESET_ATTEMPTS + 1):
        try:
            environment.env.reset()
            return
        except RandomizationError:
            if attempt == RESET_ATTEMPTS:
                raise


def fixture_pose_digest(environment: Any) -> str:
    """The digest of the fixture placements, which ``set_init_state`` does not restore."""
    import numpy as np

    model = environment.sim.model
    return bytes_digest(b"".join(np.asarray(value, dtype=np.float64).tobytes(order="C")
                                 for value in (model.body_pos, model.body_quat)))


def install_roots() -> dict[str, str]:
    """Asset directories, by the names a frozen model gives them."""
    import libero.libero as package
    import robosuite

    return {"$ROBOSUITE": os.path.dirname(robosuite.__file__),
            "$LIBERO_ASSETS": os.path.join(os.path.dirname(package.__file__), "assets")}


def normalised_model_xml(xml: str, roots: Mapping[str, str]) -> str:
    """``xml`` with ``roots`` written by their names: the same wherever the simulator is installed."""
    forms = {form(root).rstrip("/"): name for name, root in roots.items()
             for form in (os.path.abspath, os.path.realpath)}
    for root in sorted(forms, key=len, reverse=True):
        xml = xml.replace(f'"{root}/', f'"{forms[root]}/')
    left = re.search(r'([A-Za-z_][\w:.-]*)="(/[^"]*)"', xml)
    if left:
        raise SceneBankError(f'the model keeps an absolute path in {left.group(1)}="{left.group(2)}", outside '
                             f"{sorted(roots.values())}")
    return xml
