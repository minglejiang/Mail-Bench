"""The frozen scenes: the archives, their suites, and what a replay restores and refuses."""

import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from mail_bench.kernel.cellerrors import FatalRunError
from mail_bench.kernel.manifest import semantic_sha256
from mail_bench.platforms import scene_adapter
from mail_bench.platforms.libero import LiberoScene, hard_reset, make_environment, normalised_model_xml
from mail_bench.platforms.robocasa import (RoboCasaScene, convert_action, observe_as_reset, require_robosuite_compiler,
                                           restore_episode, with_robosuite_compiler)
from mail_bench.scenes.bank import (FROZEN, FrozenEpisode, SceneBankError, ScenePairingError, bytes_digest,
                                    frozen_digest, published_identities, scene_key, state_digest)
from mail_bench.scenes.suite import horizons, libero_suites, ranked_form, suite, verify_against_platform

from bench import CAMERAS, ROOT
import simulators


# ---------------------------------------------------------------------------- what is frozen
def test_the_suites_and_grids_have_the_published_sizes():
    assert (len(horizons("robocasa365")), suite("robocasa365")["scenes_per_task"]) == (18, 50)
    assert (min(horizons("robocasa365").values()), max(horizons("robocasa365").values())) == (450, 1050)
    assert suite("libero")["scenes_per_task"] == 10
    steps = horizons("libero")
    assert {name: (len(tasks), {steps[task] for task in tasks}) for name, tasks in libero_suites().items()} == {
        "libero_spatial": (10, {220}), "libero_object": (10, {280}), "libero_goal": (10, {300}),
        "libero_10": (10, {520})}
    for track in (None, "blackout", "freeze", "stale", "burst"):
        form = ranked_form(track)
        assert len(form.onsets) * len(form.steps(20)) == 3
    assert list(ranked_form("stale").steps(20)) == list(ranked_form("burst").steps(20)) == [6, 10, 20]
    # Every value of the frozen files.
    assert {platform: frozen_digest(platform) for platform in FROZEN} == FROZEN


@pytest.mark.skipif(shutil.which("zstd") is None, reason="needs the zstd program")
def test_each_archive_holds_the_published_scenes_to_the_byte(platform):
    published, held = published_identities(platform), {}
    tasks = {task["id"]: task for task in suite(platform)["tasks"]}
    assert published.keys() == {scene_key(task, episode) for task in horizons(platform)
                                for episode in range(suite(platform)["scenes_per_task"])}
    archive = ROOT / "scene_bank" / f"{platform}.tar.zst"
    packed = subprocess.Popen(["zstd", "-dcq", str(archive)], stdout=subprocess.PIPE)
    with packed.stdout, tarfile.open(fileobj=packed.stdout, mode="r|") as unpacked:
        for member in unpacked:
            if member.isfile():
                *where, task, episode, name = member.name.split("/")
                assert where == ["official", platform]
                held.setdefault((task, int(episode)), {})[name] = unpacked.extractfile(member).read()
    assert packed.wait() == 0
    for (task, episode), files in held.items():
        record = json.loads(files["episode.json"])
        assert record.pop("identity") == FrozenEpisode(**record).identity == published.pop(scene_key(task, episode))
        assert (record["platform"], record["task"], record["episode_index"]) == (platform, task, episode)
        assert record["scene_bank_id"] == suite(platform)["scene_bank_id"]
        assert record["ep_meta_sha256"] == semantic_sha256(json.loads(files["ep_meta.json"]))
        assert record["model_xml_sha256"] == bytes_digest(files["model.xml"])
        assert record["state0_sha256"] == state_digest(np.load(io.BytesIO(files["state0.npy"])))
        if platform == "libero":
            assert not re.search(rb'="/', files["model.xml"])          # assets by name, whatever machine froze them
            assert json.loads(files["ep_meta.json"])["bddl_file"] == "{suite}/{name}.bddl".format(**tasks[task])
    assert not published


def test_an_installed_simulator_other_than_the_frozen_one_is_refused():
    frozen = horizons("robocasa365")
    verify_against_platform(frozen, frozen.get)
    with pytest.raises(FatalRunError, match=r"lacks \['CloseFridge'\] and adds \['New'\]"):
        verify_against_platform({*frozen, "New"} - {"CloseFridge"}, frozen.get)
    with pytest.raises(FatalRunError, match=r"horizons are not the frozen suite's: \{'CloseFridge': 7\}"):
        verify_against_platform(frozen, lambda task: 7 if task == "CloseFridge" else frozen[task])

    commit = suite("libero")["dataset"]["revision"]
    fingerprint = {"packages": {"robosuite": "1.4.1", "mujoco": "3.2.3"},
                   "simulation": {"libero_checkout": {"git_commit": commit, "git_worktree_dirty": False}}}
    LiberoScene.check_installed(fingerprint)
    for change, said in (({"packages": {"robosuite": "1.5.2", "mujoco": "3.2.3"}}, "needs robosuite 1.4.1"),
                         ({"packages": {"robosuite": "1.4.1", "mujoco": "3.3.1"}}, "needs mujoco 3.2.3"),
                         ({"simulation": {"libero_checkout": None}}, f"needs LIBERO {commit}"),
                         ({"simulation": {"libero_checkout": {"git_commit": commit, "git_worktree_dirty": True}}},
                          "from a clean checkout"),
                         ({"simulation": {"libero_checkout": {"path": "/there", "git_commit": None,
                                                              "git_worktree_dirty": None}}},
                          "git names no commit for the LIBERO in /there")):
        with pytest.raises(FatalRunError, match=re.escape(said)):
            LiberoScene.check_installed({**fingerprint, **change})
    commit = suite("robocasa365")["dataset"]["revision"]
    fingerprint = {"packages": {"robosuite": "1.5.2", "mujoco": "3.3.1"}, "simulation": {"robocasa_commit": commit}}
    for change, said in (({"packages": {"robosuite": "1.5.3", "mujoco": "3.3.1"}},
                          "needs robosuite 1.5.2; this process imports 1.5.3"),
                         ({"packages": {"robosuite": "1.5.2", "mujoco": None}}, "imports none"),
                         ({"simulation": {"robocasa_commit": "f" * 40}}, f"needs RoboCasa {commit}"),
                         ({"simulation": {"robocasa_commit": None}}, "one whose commit is not known, or that was")):
        with pytest.raises(FatalRunError, match=re.escape(said)):
            RoboCasaScene.check_installed({**fingerprint, **change})


def test_an_adapter_names_the_platforms_cameras_state_and_actions(platform):
    adapter = scene_adapter(platform)
    assert sorted(adapter.CAMERA_KEYS) == sorted(CAMERAS[platform])
    if platform == "libero":
        assert adapter.CAMERA_KEYS == {camera: f"{camera}_image" for camera in CAMERAS[platform]}
        assert adapter.STATE_LAYOUT == (("robot0_eef_pos", 3), ("robot0_eef_quat", 4), ("robot0_gripper_qpos", 2))
        return
    assert adapter.CAMERA_KEYS == {camera: f"video.{camera}" for camera in CAMERAS[platform]}
    assert adapter.STATE_LAYOUT == (
        ("state.end_effector_position_relative", 3), ("state.end_effector_rotation_relative", 4),
        ("state.base_position", 3), ("state.base_rotation", 4), ("state.gripper_qpos", 2))
    assert {name.partition(".")[2]: values.tolist() for name, values in convert_action(np.arange(12.0)).items()} == {
        "end_effector_position": [0, 1, 2], "end_effector_rotation": [3, 4, 5], "gripper_close": [6],
        "base_motion": [7, 8, 9, 10], "control_mode": [11]}


# ---------------------------------------------------------------------------- RoboCasa's replay
XML = '<mujoco><compiler angle="radian" inertiagrouprange="0 5"/></mujoco>'


@pytest.fixture
def kitchen():
    """A fake kitchen whose state is not the scene's, and a frozen scene to put into it."""
    state, meta = np.arange(24) / 7, {"lang": "open the drawer", "parts": [1]}
    episode = SimpleNamespace(task="OpenDrawer", episode_index=0, episode_seed=7, state0_sha256=state_digest(state))
    environment = simulators.Kitchen()
    environment.reset()
    return environment, (episode, meta, XML, state)


def test_a_replay_puts_the_frozen_scene_into_a_simulator_that_has_run_others(kitchen):
    environment, scene = kitchen
    drawn = []
    reset = environment.reset
    environment.reset = lambda: (reset(), drawn.append(environment.state))
    for _ in range(2):
        environment.rng.uniform(size=5)                       # whatever ran before
        assert restore_episode(environment, *scene) == scene[0].state0_sha256
    assert np.array_equal(environment.state, scene[3])
    # Each reset draws from the scene's seed, and the simulator edits a copy of the metadata.
    assert np.array_equal(drawn[0], drawn[len(drawn) // 2]) and np.array_equal(
        drawn[0], np.random.Generator(np.random.PCG64(7)).uniform(size=24))
    assert scene[1] == {"lang": "open the drawer", "parts": [1]} and environment.ep_meta["edited"]


def test_a_replay_that_is_not_the_frozen_scene_is_refused(kitchen):
    environment, scene = kitchen
    environment.model_timestep = 0.001
    with pytest.raises(FatalRunError, match="model_timestep 0.001 is not the frozen model's timestep 0.002"):
        restore_episode(environment, *scene)
    environment.model_timestep = 0.002
    environment.set_state_from_flattened = lambda state: None
    with pytest.raises(ScenePairingError, match="OpenDrawer #0 landed on state"):
        restore_episode(environment, *scene)


def test_the_frozen_model_is_compiled_under_robosuites_settings():
    settings = 'inertiagrouprange="0 0" autolimits="true"'
    for tag in ('<compiler angle="radian"/>', f'<compiler angle="radian" {settings}/>',
                '<compiler angle="radian" inertiagrouprange="0 5"/>'):
        assert with_robosuite_compiler(f"<mujoco>{tag}</mujoco>") == (
            f'<mujoco><compiler angle="radian" {settings}/></mujoco>')
    with pytest.raises(ScenePairingError, match="has 0 compiler elements"):
        with_robosuite_compiler("<mujoco/>")


class Fixture:
    """A kitchen fixture's Python side."""

    def __init__(self, name, x, yaw=0.0, *, placed=True, free=False):
        self.name, self._placement, self.joint_specs = name, {} if placed else None, [{}] if free else []
        self.pos, self.euler, self.lid_closed_pos = np.array([x, 0.0, 1.0]), np.array([0.0, 0.0, yaw]), "a position"

    def set_pos(self, pos):
        self.pos = np.array(pos)

    def set_euler(self, euler):
        self.euler = np.array(euler)


def freeze_bodies(environment, bodies):
    """Give the kitchen's model a body ``{name}_main`` at each (x, yaw)."""
    names = [f"{name}_main" for name in bodies]
    environment.nbody, environment.body_id2name, environment.body_name2id = len(names), names.__getitem__, names.index
    environment.data = SimpleNamespace(
        body_xpos=np.array([[x, 0.0, 1.0] for x, _ in bodies.values()]),
        body_xmat=np.array([[np.cos(yaw), -np.sin(yaw), 0, np.sin(yaw), np.cos(yaw), 0, 0, 0, 1]
                            for _, yaw in bodies.values()]))


def test_placed_fixtures_take_their_frozen_poses(kitchen):
    """RoboCasa's reset places them anew before the frozen model is loaded."""
    environment, scene = kitchen
    environment.fixtures = {"toaster": Fixture("toaster", 1.0), "lid": Fixture("lid", 1.0, free=True),
                            "counter": Fixture("counter", 1.0, placed=False)}
    freeze_bodies(environment, {"toaster": (3.0, np.pi / 2), "lid": (3.0, 0.5), "counter": (3.0, 0.5)})
    restore_episode(environment, *scene)
    toaster, lid, counter = environment.fixtures.values()
    assert (toaster.pos.tolist(), toaster.euler[2], toaster.lid_closed_pos) == ([3.0, 0.0, 1.0], np.pi / 2, None)
    # A free joint is simulated, and the layout is the metadata's.
    assert lid.pos[0] == counter.pos[0] == 1.0 and lid.lid_closed_pos == "a position"
    environment.fixtures["plant"] = Fixture("plant", 1.0)
    with pytest.raises(ScenePairingError, match="no body 'plant_main'"):
        restore_episode(environment, *scene)


def test_the_navigation_target_is_computed_from_the_frozen_poses(kitchen, monkeypatch):
    environment, scene = kitchen
    kinds = SimpleNamespace(DINING_COUNTER="dining", ISLAND="island", STOOL="stool")

    class Counter(Fixture):
        pass

    modules = {name: SimpleNamespace(__spec__=None) for name in (
        "robocasa", "robocasa.models", "robocasa.models.fixtures", "robocasa.utils", "robocasa.utils.env_utils",
        "robocasa.utils.object_utils")}
    modules["robocasa"].utils, modules["robocasa.utils"].object_utils = (
        modules["robocasa.utils"], modules["robocasa.utils.object_utils"])
    vars(modules["robocasa.models.fixtures"]).update(
        {name: type(name, (), {}) for name in ("Fridge", "HousingCabinet", "Stove", "Stovetop")}, Counter=Counter,
        FixtureType=kinds, fixture_is_type=lambda fixture, kind: kind in fixture.name)
    modules["robocasa.utils.object_utils"].point_in_fixture = lambda point, fixture, only_2d: "ground" in fixture.name
    vars(modules["robocasa.utils.env_utils"]).update(
        compute_robot_base_placement_pose=lambda env, target: (target.pos - 0.2, target.euler),
        get_island_group_counter_names=lambda env: ["ground_island"])
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    target = Fixture("stove_target", 1.0)
    environment.target_fixture, environment.target_pos, environment.target_ori = target, None, None
    environment.fixtures = {"ground_island": Counter("ground_island", 5.0, placed=False), "a_stool": Fixture(
        "a_stool", 6.0, placed=False)}
    frozen = {"stove_target": (3.0, 0.5), "ground_island": (5.0, 0.0), "a_stool": (6.0, 0.0)}
    freeze_bodies(environment, frozen)
    restore_episode(environment, *scene)
    assert environment.target_pos[0] == pytest.approx(2.8) and environment.target_ori[2] == pytest.approx(0.5)
    # What the pose is measured from has to stand where the frozen model has it.
    for name in ("ground_island", "a_stool"):
        freeze_bodies(environment, {**frozen, name: (4.0, 0.0)})
        with pytest.raises(ScenePairingError, match=f"{name} is not where the frozen model has it"):
            restore_episode(environment, *scene)


def test_an_episode_is_observed_as_the_platforms_own_reset_does():
    done = []
    inner = SimpleNamespace(
        _obs_cache={"old": 1}, _observables={"a": SimpleNamespace(reset=lambda: done.append("reset"))},
        _get_observations=lambda force_update: done.append((force_update, dict(inner._obs_cache))))
    observe_as_reset(inner)
    assert done == ["reset", (True, {})]


# ---------------------------------------------------------------------------- LIBERO's replay
@pytest.fixture
def libero(bench):
    """LIBERO's stand-in installed in this process, and a frozen scene of it."""
    before = dict(sys.modules)
    simulators.install(bench.site)
    try:
        directory = bench.bank / "official" / "libero" / "libero_spatial_00" / "0000"
        record = json.loads((directory / "episode.json").read_text())
        del record["identity"]
        yield (FrozenEpisode(**record), json.loads((directory / "ep_meta.json").read_text()),
               (directory / "model.xml").read_text(), np.load(directory / "state0.npy"))
    finally:
        for name in simulators.INSTALLED:
            sys.modules.pop(name)
        sys.modules.update({name: before[name] for name in simulators.INSTALLED if name in before})


@pytest.mark.parametrize("part, breaks", [
    ("fixture poses", lambda env: setattr(env, "seed", lambda seed: None)),
    ("model", lambda env: setattr(env.model, "get_xml", lambda: "<mujoco/>")),
    ("initial state", lambda env: setattr(env, "set_init_state", lambda state: setattr(env, "state", state + 1))),
    ("settled state", lambda env: setattr(env, "step", lambda action: (env.state.__iadd__(1), 0, 0, {}))),
])
def test_a_libero_replay_is_held_to_every_part_of_its_frozen_scene(libero, part, breaks):
    whole = LiberoScene(make_environment(libero[1]), *libero)
    first, again = whole.reset(1), whole.reset(1)               # a new simulator for every reset
    assert np.array_equal(first.cameras["agentview"], again.cameras["agentview"]) and first.step == 0
    environment = make_environment(libero[1])
    breaks(environment)
    with pytest.raises(ScenePairingError, match=f"its {part} "):
        LiberoScene(environment, *libero).reset(1)


def test_a_libero_replay_names_the_versions_that_differ(libero, monkeypatch):
    environment = make_environment(libero[1])
    environment.model.get_xml = lambda: "<mujoco/>"
    for mujoco, said in (("3.3.1", r"\): the scenes were frozen on mujoco 3\.2\.3, not 3\.3\.1$"), ("3.2.3", r"\)$")):
        monkeypatch.setattr("mail_bench.platforms.libero.installed_version",
                            {"robosuite": "1.4.1", "mujoco": mujoco}.get)
        with pytest.raises(ScenePairingError, match=said):
            LiberoScene(environment, *libero).reset(1)


def test_an_observation_is_what_the_simulator_shows_at_its_step(libero):
    environment, shown = make_environment(libero[1]), []
    step = environment.step
    environment.step = lambda action: shown.append(step(action)) or shown[-1]
    scene = LiberoScene(environment, *libero)
    for look in (lambda: scene.reset(1), lambda: scene.step(np.zeros(7)).observation):
        seen = look()
        raw, at = shown[-1][0], dict.fromkeys(CAMERAS["libero"], seen.step)
        assert all(np.array_equal(seen.cameras[camera], raw[key]) for camera, key in scene.CAMERA_KEYS.items())
        assert seen.robot_state.dtype == np.float32 and np.array_equal(
            seen.robot_state, np.concatenate([raw[key] for key, _ in scene.STATE_LAYOUT]).astype(np.float32))
        assert seen.language == libero[1]["language"] and seen.sequence_id == seen.source_step == at
        assert seen.capture_time_ms == seen.arrival_time_ms == {camera: 50.0 * step for camera, step in at.items()}


def test_an_installed_task_or_control_rate_other_than_the_frozen_one_is_refused(libero, monkeypatch):
    with pytest.raises(ScenePairingError, match="the installed .* is not the frozen one"):
        make_environment({**libero[1], "bddl_sha256": "0" * 64})
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="the simulator publishes a state of"):
        patch.setattr(LiberoScene, "STATE_LAYOUT", (("robot0_eef_pos", 3), ("robot0_eef_quat", 3)))
        LiberoScene(make_environment(libero[1]), *libero).reset(1)
    monkeypatch.setattr(simulators.LiberoEnv, "control_freq", 10)
    with pytest.raises(FatalRunError, match="controls at 10 Hz, the frozen suite at 20 Hz"):
        LiberoScene(make_environment(libero[1]), *libero)


def test_a_failed_placement_is_tried_again_and_any_other_error_is_not(monkeypatch):
    errors = SimpleNamespace(RandomizationError=type("RandomizationError", (Exception,), {}))
    for name in ("robosuite", "robosuite.utils"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robosuite.utils.errors", errors)
    left = [errors.RandomizationError()] * 99

    def reset():
        if left:
            raise left.pop()

    environment = SimpleNamespace(env=SimpleNamespace(reset=reset))
    hard_reset(environment)
    left += [errors.RandomizationError()] * 100
    with pytest.raises(errors.RandomizationError):
        hard_reset(environment)
    left[:] = [ValueError()] * 2
    with pytest.raises(ValueError):
        hard_reset(environment)
    assert len(left) == 1


def test_a_models_paths_are_named_by_what_is_installed_there(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    roots = {"$ROBOSUITE": str(tmp_path / "link"), "$LIBERO_ASSETS": str(tmp_path / "assets")}
    xml = f'<a file="{tmp_path}/link/x"/><a file="{tmp_path}/real/y"/><a file="{tmp_path}/assets/z"/>'
    assert normalised_model_xml(xml, roots) == (
        '<a file="$ROBOSUITE/x"/><a file="$ROBOSUITE/y"/><a file="$LIBERO_ASSETS/z"/>')
    with pytest.raises(SceneBankError, match='keeps an absolute path in file="/other/x"'):
        normalised_model_xml('<a file="/other/x"/>', roots)


def test_robosuites_own_settings_are_the_restores(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robosuite.models", SimpleNamespace(assets_root=str(tmp_path)))
    (tmp_path / "base.xml").write_text('<mujoco><compiler inertiagrouprange="0 0" autolimits="true"/></mujoco>')
    require_robosuite_compiler()
    (tmp_path / "base.xml").write_text('<mujoco><compiler inertiagrouprange="0 1" autolimits="true"/></mujoco>')
    with pytest.raises(FatalRunError, match="'inertiagrouprange': '0 1'"):
        require_robosuite_compiler()
