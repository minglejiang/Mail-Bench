"""Stand-ins for gymnasium, robocasa, robosuite and libero, so that the commands run without a simulator:

    python tests/simulators.py scripts/run.py --platform robocasa365 ...

A scene is solved at the step its last state value names, by an action whose first value is above 0.5. Every frame is a
function of the state.

FAKE_SITE is the directory that ``bench.Bench`` prepared, FAKE_CALLS the log of the simulator calls. FAKE_FAIL_STEPS and
FAKE_FAIL_OPENS number the calls that raise, FAKE_STOP_STEPS those that are interrupted. FAKE_ABSENT names a simulator
that is not installed, FAKE_NO_GL stands for a missing graphics library.
"""

import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import runpy
import sys
import types


class _LateNumpy:
    """NumPy, imported when it is first used: a LIBERO run pins its arithmetic before anything imports it."""

    def __getattr__(self, name):
        import numpy

        return getattr(numpy, name)


np = _LateNumpy()
CONTROL_HZ = 20
COUNTS = {"step": 0, "open": 0}
#: The names of the modules :func:`install` has put in place, and the environments RoboCasa registers.
INSTALLED, REGISTERED = [], set()
#: Called with the name of every simulator call.
call = [lambda name: None]


def count(kind):
    """Number a step or an opening, and raise at those the environment names."""
    COUNTS[kind] += 1
    call[0](kind)
    if kind == "open":
        call[0](":".join(["on", *(str(os.environ.get(key)) for key in (
            "MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID"))]))
    if str(COUNTS[kind]) in os.environ.get(f"FAKE_STOP_{kind.upper()}S", "").split(","):
        raise KeyboardInterrupt
    if str(COUNTS[kind]) in os.environ.get(f"FAKE_FAIL_{kind.upper()}S", "").split(","):
        raise RuntimeError(f"the simulator failed at {kind} {COUNTS[kind]} in /some/directory/of/this/host")


#: Each camera's render buffer, written over by the next frame.
BUFFERS = {}


def frame(state, camera, t):
    """An 8 x 8 image, a function of the state, the camera and the step, never black."""
    seed = hashlib.sha256(f"{camera} {t}".encode() + np.asarray(state, dtype=np.float64).tobytes()).digest()
    buffer = BUFFERS.setdefault(camera, np.zeros((8, 8, 3), dtype=np.uint8))
    buffer[:] = np.frombuffer((seed * 6)[:192], dtype=np.uint8).reshape(8, 8, 3) | np.uint8(1)
    return buffer


def module(name, **contents):
    """Install a module of this name, on its parent too."""
    made = types.ModuleType(name)
    made.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    made.__path__ = made.__spec__.submodule_search_locations = contents.pop("directories", [])
    made.__dict__.update(contents)
    sys.modules[name] = made
    INSTALLED.append(name)
    parent, _, last = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], last, made)


class RandomizationError(Exception):
    """robosuite's failed placement."""


# ---------------------------------------------------------------------------- RoboCasa365
class Kitchen:
    """RoboCasa's robosuite environment, and the ``sim`` it holds. A reset draws a scene of its own."""

    control_freq, model_timestep = CONTROL_HZ, 0.002
    states = (("state.end_effector_position_relative", 3), ("state.end_effector_rotation_relative", 4),
              ("state.base_position", 3), ("state.base_rotation", 4), ("state.gripper_qpos", 2))

    def __init__(self):
        self.rng, self.state, self.ep_meta, self.t = np.random.default_rng(0), np.zeros(24), {}, 0
        self.sim, self.opt = self, types.SimpleNamespace(timestep=0.002)
        self.model = self
        self._observables = {"a": types.SimpleNamespace(reset=lambda: self.since_reset.add("observables"))}
        self._obs_cache = {}

    def set_ep_meta(self, meta):
        meta["edited"] = True                       # as RoboCasa does while it loads a model
        self.ep_meta = meta

    def edit_model_xml(self, xml):
        return xml.replace("<mujoco", '<mujoco model="edited"', 1)      # RoboCasa's: the assets' paths of this machine

    def reset(self):
        call[0]("reset")
        self.state, self.t, self.since_reset = self.rng.uniform(size=24), 0, set()

    def reset_from_xml_string(self, xml):
        assert 'model="edited"' in xml and 'inertiagrouprange="0 0"' in xml and 'autolimits="true"' in xml
        self.reset()

    def set_state_from_flattened(self, state):
        self.state = np.array(state)

    def forward(self):
        self.since_reset.add("forward")

    def get_state(self):
        return self

    def flatten(self):
        return self.state

    def _get_observations(self, force_update=False):
        assert self.since_reset == {"forward", "observables"}
        shown = {f"video.{camera}": frame(self.state, camera, self.t) for camera in (
            "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")}
        start = 0
        for key, width in self.states:
            shown[key], start = self.state[start:start + width], start + width
        return shown


class KitchenGym:
    """RoboCasa's gym wrapper."""

    def __init__(self, name, split, seed):
        count("open")
        assert name in REGISTERED and split == "a split"
        self.env, self.unwrapped, self.was_reset = Kitchen(), self, False

    def reset(self, seed=None):
        self.env.reset()
        self.was_reset = True

    def get_observation(self, raw):
        return raw

    def step(self, action):
        count("step")
        assert self.was_reset                       # gymnasium's OrderEnforcing
        kitchen, flat = self.env, np.concatenate([action[key] for key in sorted(action)])
        kitchen.t += 1
        kitchen.state[:12] += 1e-3 * flat
        solved = 0 < kitchen.state[-1] <= kitchen.t and bool(action["action.end_effector_position"][0] > 0.5)
        # RoboCasa's environment ignores its horizon and never says that an episode is over.
        return kitchen._get_observations(), float(solved), False, False, {"success": solved}

    def close(self):
        call[0]("close")


# ---------------------------------------------------------------------------- LIBERO
#: LIBERO's model, by where robosuite is installed.
LIBERO_XML = '<mujoco model="libero"><mesh file="{}/arm.stl"/><texture file="{}/wood.png"/></mujoco>'


class LiberoModel:
    """What of a MuJoCo model a scene's identity reads."""

    def get_xml(self):
        return LIBERO_XML.format(Path(sys.modules["robosuite"].__file__).parent, Path(
            sys.modules["libero.libero"].__file__).parent / "assets")


class LiberoEnv:
    """LIBERO's off-screen environment, and the robosuite environment, ``env``, and ``sim`` it holds. A reset places the
    fixtures by a draw from the seeded generator."""

    control_freq = CONTROL_HZ

    def __init__(self, bddl_file_name, camera_heights, camera_widths):
        count("open")
        assert (camera_heights, camera_widths) == (256, 256)
        self.env = self.sim = self
        self.model, self.state, self.rng, self.t = LiberoModel(), np.zeros(12), np.random.RandomState(0), 0

    def seed(self, seed):
        self.rng = np.random.RandomState(seed % 2 ** 32)

    def reset(self):
        call[0]("reset")
        self.model.body_pos, self.model.body_quat = self.rng.uniform(size=(3, 3)), self.rng.uniform(size=(3, 4))

    def get_state(self):
        return self

    def flatten(self):
        return self.state

    def set_init_state(self, state):
        self.state, self.t = state, 0

    def step(self, action):
        count("step")
        assert type(action) is list and len(action) == 7
        self.t += 1
        self.state[:7] += 1e-3 * np.array(action)
        # Ten settling steps come before the policy's first.
        solved = 0 < self.state[-1] <= self.t - 10 and action[0] > 0.5
        state = self.state
        return {"agentview_image": frame(state, "agentview", self.t), "robot0_eye_in_hand_image":
                frame(state, "wrist", self.t), "robot0_eef_pos": state[:3], "robot0_eef_quat": state[3:7],
                "robot0_gripper_qpos": state[7:9]}, float(solved), solved, {}

    def close(self):
        call[0]("close")


def install(site):
    """Put the stand-ins in the place of the simulators."""
    site = Path(site)
    INSTALLED.clear()
    for name in ("torch", "mujoco"):                # read for their versions alone
        sys.modules[name] = None
        INSTALLED.append(name)
    module("robosuite", __file__=str(site / "robosuite" / "__init__.py"))
    module("robosuite.macros", IMAGE_CONVENTION=os.environ.get("FAKE_IMAGE_CONVENTION", "opengl"),
           SIMULATION_TIMESTEP=0.002)
    module("robosuite.models", assets_root=str(site / "robosuite"))
    module("robosuite.utils")
    module("robosuite.utils.errors", RandomizationError=RandomizationError)
    horizons = json.loads((site / "horizons.json").read_text())
    module("gymnasium", make=KitchenGym)
    REGISTERED.update(f"robocasa/{task}" for task in horizons)
    module("robocasa")
    module("robocasa.utils")
    module("robocasa.utils.dataset_registry", TARGET_TASKS={"atomic_seen": list(horizons)})
    module("robocasa.utils.dataset_registry_utils", get_task_horizon=horizons.get)
    package = site / "LIBERO" / "libero"
    module("libero", directories=[str(package)])
    module("libero.libero", __file__=str(package / "libero" / "__init__.py"),
           get_libero_path=lambda what: str(package / "libero" / what))
    module("libero.libero.envs", OffScreenRenderEnv=LiberoEnv)
    for name in filter(None, [os.environ.get("FAKE_ABSENT")]):
        sys.modules[name] = None


class NoGraphics:
    """robosuite, where PyOpenGL finds no library."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "robosuite":
            raise AttributeError("'NoneType' object has no attribute 'glGetError'")


if __name__ == "__main__":
    os.fsync = lambda fd: None                      # a durability no test needs
    calls = open(os.environ["FAKE_CALLS"], "a")
    call[0] = lambda name: print(name, file=calls, flush=True)
    install(os.environ["FAKE_SITE"])
    if os.environ.get("FAKE_NO_GL"):
        del sys.modules["robosuite"]
        sys.meta_path.insert(0, NoGraphics)
    sys.path[0] = str(Path(os.environ["FAKE_SITE"]) / "versions")      # the simulators' versions
    del sys.argv[0]
    sys.path.insert(0, str(Path(sys.argv[0]).parent))
    runpy.run_path(sys.argv[0], run_name="__main__")
