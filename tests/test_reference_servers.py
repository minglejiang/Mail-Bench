"""The four reference servers, with stand-ins for their model libraries."""

import dataclasses
import json
import math
import sys
from types import SimpleNamespace
import types

import numpy as np
import pytest

from mail_bench.platforms.robocasa import ROBOCASA_ACTION_SLOTS, ROBOCASA_STATE_LAYOUT, convert_action
import mail_bench.policy_api.template as template

from bench import CAMERAS, ROOT, WRIST, load_script

RC, LB = CAMERAS["robocasa365"], CAMERAS["libero"]
#: A quarter turn about z as (x, y, z, w), and as the LIBERO clients convert it.
TURN, AXIS_ANGLE = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)], [0.0, 0.0, math.pi / 2]
STATE = {"robocasa365": np.arange(16, dtype=np.float32) / 10,
         "libero": np.array([0.1, 0.2, 0.3, *TURN, 0.04, -0.04], dtype=np.float32)}
GROUPS = [(name.split(".", 1)[1], stop - start) for name, start, stop in ROBOCASA_ACTION_SLOTS]
LIBERO_KEYS = {"x": 1, "y": 1, "z": 1, "roll": 1, "pitch": 1, "yaw": 1, "gripper": 2}
#: Everything the stand-ins are told.
SEEN = {}


class Openpi:
    """openpi's policy: it draws from the key a reset installs."""

    def __init__(self, chunk, width):
        self._rng, self._model, self.width = None, SimpleNamespace(action_horizon=chunk), width

    def infer(self, element):
        SEEN["input"] = element
        draw = np.random.RandomState(self._rng[1]).uniform(size=(self._model.action_horizon, self.width))
        self._rng = "key", self._rng[1] + 1
        SEEN["output"] = draw
        return {"actions": draw}


def groot(prefix, groups):
    class Policy:
        """GR00T's policy: it draws from torch's global generator."""

        def __init__(self, **options):
            SEEN["options"] = options

        def get_action(self, batch):
            SEEN["input"] = batch
            draws = np.random.RandomState(SEEN["torch"][-1])
            SEEN["torch"].append(SEEN["torch"][-1] + 1)
            SEEN["output"] = {prefix + name: draws.uniform(size=(1, 16, width)) for name, width in groups}
            return SEEN["output"]

    return Policy


def modules(platform):
    """The libraries of the servers, by module name."""
    shown = {"resize_with_pad": lambda image, height, width: ("padded", height, width, image),
             "convert_to_uint8": lambda padded: padded}

    @dataclasses.dataclass(frozen=True)
    class Assets:
        assets_dir: str = None
        asset_id: str = None

    @dataclasses.dataclass(frozen=True)
    class Base:
        use_quantile_norm: bool = False

    @dataclasses.dataclass(frozen=True)
    class Data:
        repo_id: str = "a/repository"
        assets: Assets = Assets()
        base_config: Base = Base()

        def create(self, assets_dirs, model):
            return self.base_config

    @dataclasses.dataclass(frozen=True)
    class Train:
        name: str = "pi05_libero"
        data: Data = Data()
        model: object = dataclasses.field(default_factory=lambda: SimpleNamespace(model_type="PI05"))
        assets_dirs: str = ""

    def trained(config, path):
        SEEN["config"] = config
        return Openpi(*((50, 12) if platform == "robocasa365" else (10, 7)))

    torch = SimpleNamespace(
        manual_seed=lambda seed: SEEN.update(torch=[seed]), backends=SimpleNamespace(cudnn=SimpleNamespace()),
        cuda=SimpleNamespace(manual_seed_all=lambda seed: SEEN.update(cuda=seed), is_available=lambda: False,
                             device_count=lambda: 0), version=SimpleNamespace(cuda=None),
        use_deterministic_algorithms=lambda *a, **k: SEEN.update(deterministic=(a, k)),
        are_deterministic_algorithms_enabled=lambda: True, is_deterministic_algorithms_warn_only_enabled=lambda: True)
    robocasa_data = SimpleNamespace(
        video_keys=[f"video.{camera}" for camera in RC], action_keys=[f"action.{name}" for name, _ in GROUPS],
        action_indices=range(16), modality_config=lambda: "modality", transform=lambda: "transform")

    class LiberoDataConfig:
        video_keys, action_indices = ["video.image", "video.wrist_image"], range(16)
        action_keys = [f"action.{name}" for name in LIBERO_KEYS]
        modality_config = transform = lambda self: type(self).__name__

    policy = groot("", GROUPS) if platform == "robocasa365" else groot("action.", [(name, 1) for name in LIBERO_KEYS])
    return {
        "jax": {"random": SimpleNamespace(key=lambda seed: ("key", seed))}, "torch": vars(torch),
        "cv2": {"INTER_AREA": 3},
        "openpi": {}, "openpi.policies": {}, "openpi.models": {}, "openpi.training": {}, "openpi_client": {},
        "openpi.transforms": {"Group": dict}, "openpi.models.pi0_config": {"Pi0Config": dict},
        "openpi.policies.robocasa_policy": {"RobocasaInputs": dict, "RobocasaOutputs": dict},
        "openpi.models.model": {"ModelType": SimpleNamespace(PI0="PI0")}, "openpi_client.image_tools": shown,
        "openpi.policies.policy_config": {"create_trained_policy": trained},
        "openpi.training.config": {"DataConfig": dict, "DataConfigFactory": object, "ModelTransformFactory": dict,
                                   "TrainConfig": dict, "AssetsConfig": Assets, "get_config": lambda name: Train()},
        "robocasa": {}, "robocasa.utils": {}, "robocasa.utils.env_utils": {"convert_action": convert_action},
        "gr00t": {}, "gr00t.experiment": {}, "gr00t.model": {}, "examples": {}, "examples.Libero": {},
        "gr00t.experiment.data_config": {"DATA_CONFIG_MAP": {"panda_omron": robocasa_data}},
        "gr00t.model.policy": {"Gr00tPolicy": policy},
        "examples.Libero.custom_data_config": {"LiberoDataConfig": LiberoDataConfig, "LiberoDataConfigMeanStd": type(
            "LiberoDataConfigMeanStd", (LiberoDataConfig,), {})}}


def checkpoint_of(server, directory):
    """The files of a checkpoint that its server reads itself."""
    (directory / "assets" / "a" / "repository").mkdir(parents=True)
    (directory / "assets" / "a" / "repository" / "norm_stats.json").write_text("{}")
    if server.startswith("groot"):
        size = {"resolution": [256, 256]}
        if server == "groot15_robocasa":
            state = {key.split(".", 1)[1]: width for key, width in ROBOCASA_STATE_LAYOUT}
            video, action = RC, dict(GROUPS)
        else:
            state, video, action = LIBERO_KEYS, ["image", "wrist_image"], dict.fromkeys(LIBERO_KEYS, 1)
        (directory / "experiment_cfg").mkdir()
        (directory / "experiment_cfg" / "metadata.json").write_text(json.dumps({"new_embodiment": {
            "modalities": {"video": dict.fromkeys(video, size), "state": {k: {"shape": [w]} for k, w in state.items()},
                           "action": {k: {"shape": [w]} for k, w in action.items()}},
            "statistics": {"state": {k: {"mean": [0.0] * w} for k, w in state.items()}}}}))
    return directory


@pytest.fixture
def start(monkeypatch, tmp_path):
    """A server's main() up to its connections: what it answers with, and its checkpoint."""
    def start(server, *args):
        SEEN.clear()
        platform = "robocasa365" if server.endswith("robocasa") else "libero"
        for name, contents in modules(platform).items():
            module = types.ModuleType(name)
            module.__dict__.update(contents, __file__=str(tmp_path / "__init__.py"))
            monkeypatch.setitem(sys.modules, name, module)
            parent, _, last = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], last, module)
        for name in ("XLA_FLAGS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUBLAS_WORKSPACE_CONFIG"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
        monkeypatch.syspath_prepend(str(ROOT / "servers"))
        checkpoint = tmp_path / "checkpoint"
        if not checkpoint.exists():
            checkpoint_of(server, checkpoint)
        served = []
        monkeypatch.setattr(template, "answer_connections", lambda listener, answer: served.append(answer))
        root = ("--isaac-gr00t-root", str(tmp_path)) if server == "groot15_libero" else ()
        monkeypatch.setattr(sys, "argv", [
            server, "--checkpoint", str(checkpoint), "--model-revision", "r", "--port", "0", *root, *args])
        load_script(server, "servers").main()
        return served[0]

    return start


def act(platform, *missing, **changes):
    """An ``act`` request; its frames differ from one another, and when turned around."""
    frames = {camera: np.random.RandomState(i).randint(0, 255, (256, 256, 3), dtype=np.uint8)
              for i, camera in enumerate(CAMERAS[platform])}
    return {"type": "act", "step": 0, "cameras": {c: None if c in missing else f for c, f in frames.items()},
            "availability": {camera: camera not in missing for camera in frames}, "robot_state": STATE[platform],
            "language": "open the drawer", **changes}


SERVERS = {"pi05_robocasa": (50, 5, "clean_trained"), "pi05_libero": (10, 5, "clean_trained"),
           "groot15_robocasa": (16, 16, "clean_trained"), "groot15_libero": (16, 1, "clean_trained")}


@pytest.mark.parametrize("server", SERVERS)
def test_a_server_declares_its_policy_seeds_it_and_refuses_what_it_was_not_trained_on(start, server, capfd):
    platform = "robocasa365" if server.endswith("robocasa") else "libero"
    suite = ("--suite", "libero_10") if server == "groot15_libero" else ()
    own = start(server, *suite, "--model-id", "mine", "--training-regime", "with lost cameras")({"type": "identity"})[0]
    assert (own["model_id"], own["training_regime"]) == ("mine", "with lost cameras")
    with pytest.raises(SystemExit, match="model_id"):          # not under the reference's own
        start(server, *suite, "--model-id", "")
    answer = start(server, *suite)
    identity = answer({"type": "identity"})[0]
    assert (identity["predicted_action_chunk"], identity["native_execution_horizon"], identity["training_regime"]) == (
        SERVERS[server])
    assert identity["policy_visible_cameras"] == sorted(CAMERAS[platform])
    # Under this id the leaderboard knows the published result.
    assert identity["model_id"] in {name for name, _ in load_script("build_leaderboard").REFERENCES}
    assert identity["policy_sampling_seeded"] is identity["deterministic_across_processes"] is True
    assert identity["upstream"]["module"] == ("openpi" if server.startswith("pi05") else "gr00t")
    assert identity["availability_consumed_by_policy"] is identity["stateful_policy"] is False
    facts = identity["runtime_fingerprint"]
    if server.startswith("pi05"):
        assert facts["xla_flags"] == "--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"
    else:
        assert SEEN["deterministic"] == ((True,), {"warn_only": True}) and facts["cublas_workspace_config"] == ":4096:8"
        assert vars(sys.modules["torch"].backends.cudnn) == {"benchmark": False, "deterministic": True}

    def chunks(seed):
        assert answer({"type": "reset", "seed": seed})[0] == {"ok": True}
        return [answer(act(platform))[0]["actions"] for _ in range(2)]

    # A seed is 64 bits wide, the model's generator takes 32.
    first, again, wrapped, other = chunks(2 ** 63 + 5), chunks(2 ** 63 + 5), chunks(5), chunks(6)
    assert np.array_equal(first, again) and np.array_equal(first, wrapped) and not np.array_equal(first, other)
    assert first[0].shape == (SERVERS[server][0], 12 if platform == "robocasa365" else 7)
    assert first[0].dtype == np.float32
    if server.startswith("groot"):
        assert SEEN["cuda"] == 6
    for change, said in (({"robot_state": np.zeros(3)}, "the state must have shape"),
                         ({"cameras": {"another": None}}, "expected cameras"),
                         ({"cameras": dict.fromkeys(CAMERAS[platform])}, "is marked available but carries no frame")):
        reply, stays_open = answer(act(platform, **change))
        assert (reply["ok"], stays_open) == (False, True) and said in reply["error"]
    assert answer(act(platform))[0]["ok"]


def test_pi05_on_robocasa365_reads_its_three_views_as_they_come(start):
    answer = start("pi05_robocasa")
    answer({"type": "reset", "seed": 1})
    message = act("robocasa365", "robot0_agentview_right")
    actions, element = answer(message)[0]["actions"], SEEN["input"]
    assert element["prompt"] == "open the drawer" and np.array_equal(element["observation/state"], STATE["robocasa365"])
    for camera, key in (("robot0_agentview_left", "observation/image"), (WRIST, "observation/wrist_image")):
        assert element[key][:3] == ("padded", 224, 224) and np.array_equal(element[key][3], message["cameras"][camera])
    assert SEEN["config"]["model"] == {"pi05": True, "max_token_len": 200}
    absent = element["observation/right_image"]
    assert (absent.shape, absent.dtype, absent.any()) == ((224, 224, 3), np.uint8, False)
    assert np.array_equal(actions, SEEN["output"].astype(np.float32))


def test_pi05_on_libero_reads_what_openpis_client_sends(start, tmp_path):
    answer = start("pi05_libero")
    answer({"type": "reset", "seed": 1})
    message = act("libero", WRIST)
    actions, element = answer(message)[0]["actions"], SEEN["input"]
    assert np.array_equal(element["observation/image"][3], message["cameras"]["agentview"][::-1, ::-1])
    assert not element["observation/wrist_image"].any()
    assert element["observation/state"].dtype == np.float32
    assert element["observation/state"] == pytest.approx([0.1, 0.2, 0.3, *AXIS_ANGLE, 0.04, -0.04])
    assert np.array_equal(actions, SEEN["output"].astype(np.float32))
    # The statistics are the checkpoint's own, applied as quantiles.
    data = SEEN["config"].data
    assert (data.assets.assets_dir, data.assets.asset_id) == (str(tmp_path / "checkpoint" / "assets"), "a/repository")
    assert data.base_config.use_quantile_norm is True


def test_groot_on_robocasa365_reads_its_state_and_writes_its_actions_by_name(start):
    answer = start("groot15_robocasa")
    answer({"type": "reset", "seed": 1})
    message = act("robocasa365", WRIST)
    actions, batch = answer(message)[0]["actions"], SEEN["input"]
    for camera in RC[:2]:
        assert np.array_equal(batch[f"video.{camera}"], message["cameras"][camera][None])
    assert batch[f"video.{WRIST}"].shape == (1, 256, 256, 3) and not batch[f"video.{WRIST}"].any()
    start_at = 0
    for key, width in ROBOCASA_STATE_LAYOUT:
        assert np.array_equal(batch[key], STATE["robocasa365"][None, start_at:start_at + width])
        start_at += width
    assert batch["annotation.human.action.task_description"].shape == ()
    assert batch["annotation.human.action.task_description"].item() == "open the drawer"
    for name, first, last in ROBOCASA_ACTION_SLOTS:
        assert np.array_equal(actions[:, first:last], SEEN["output"][name.split(".", 1)[1]][0].astype(np.float32))
    assert SEEN["options"]["modality_config"] == "modality" and SEEN["options"]["embodiment_tag"] == "new_embodiment"


def test_groot_on_libero_reads_what_its_client_sends_and_serves_one_suite(start, capfd):
    answer = start("groot15_libero", "--suite", "libero_goal")
    assert SEEN["options"]["modality_config"] == "LiberoDataConfigMeanStd" and SEEN["options"]["denoising_steps"] == 8
    identity = answer({"type": "identity"})[0]
    assert (identity["model_id"], identity["libero_suite"]) == ("groot_n1_5_libero_goal", "libero_goal")
    answer({"type": "reset", "seed": 1, "task": "libero_goal_03"})
    assert "belongs to another suite" in answer({"type": "reset", "seed": 1, "task": "libero_10_03"})[0]["error"]
    message = act("libero", WRIST)
    actions, batch = answer(message)[0]["actions"], SEEN["input"]
    assert np.array_equal(batch["video.image"], message["cameras"]["agentview"][None, ::-1, ::-1])
    assert batch["video.wrist_image"].shape == (1, 256, 256, 3) and not batch["video.wrist_image"].any()
    state = [batch[f"state.{key}"].ravel() for key in LIBERO_KEYS]
    assert np.concatenate(state) == pytest.approx([0.1, 0.2, 0.3, *AXIS_ANGLE, 0.04, -0.04])
    assert batch["annotation.human.action.task_description"] == ["open the drawer"]
    for column, key in enumerate(LIBERO_KEYS):
        given = SEEN["output"][f"action.{key}"][0, :, 0]
        assert np.array_equal(actions[:, column], np.where(given < 0.5, 1, -1) if key == "gripper" else
                              given.astype(np.float32))
    assert "a frame arrived as (128, 256, 3)" in answer(act("libero", cameras={
        camera: np.zeros((128, 256, 3), np.uint8) for camera in LB}))[0]["error"]


@pytest.mark.parametrize("server, args, broken, said", [
    ("groot15_libero", ("--suite", "libero_goal", "--model-revision", "a24e7bc4497acbd00cad5404419729080eb25178"), None,
     "this is the published libero_spatial checkpoint"),
    ("groot15_libero", ("--suite", "libero_goal"), ("video", {"image": {"resolution": [256, 256]}}), "video keys are"),
    ("groot15_robocasa", (), ("state", {"gripper_qpos": {"shape": [2]}}), "state keys are"),
    ("groot15_robocasa", (), ("action", {**{k: {"shape": [w]} for k, w in GROUPS}, "gripper_close": {"shape": [2]}}),
     "records action.gripper_close with 2 values"),
])
def test_a_checkpoint_of_another_model_is_refused(start, tmp_path, server, args, broken, said):
    path = checkpoint_of(server, tmp_path / "checkpoint") / "experiment_cfg" / "metadata.json"
    metadata = json.loads(path.read_text())
    if broken:
        metadata["new_embodiment"]["modalities"][broken[0]] = broken[1]
    path.write_text(json.dumps(metadata))
    with pytest.raises(SystemExit, match=said):
        start(server, *args)


@pytest.mark.parametrize("server", SERVERS)
def test_a_directory_that_is_not_there_is_refused_before_the_models_libraries_load(monkeypatch, capsys, server):
    monkeypatch.syspath_prepend(str(ROOT / "servers"))
    for name in ("nowhere", ""):
        monkeypatch.setattr(sys, "argv", [server, "--checkpoint", name, "--model-revision", "r"])
        with pytest.raises(SystemExit):
            load_script(server, "servers").main()
        assert f"--checkpoint: there is no directory {name!r}" in capsys.readouterr().err


@pytest.mark.parametrize("suite", ["libero_spatial", "libero_object", "libero_goal", "libero_10"])
def test_groot_serves_each_libero_suite_with_the_normalisation_it_was_trained_with(start, suite):
    start("groot15_libero", "--suite", suite)
    assert SEEN["options"]["modality_config"] == "LiberoDataConfig" + ("MeanStd" if suite == "libero_goal" else "")


def test_a_quaternion_at_rest_is_no_rotation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "servers"))
    from reference import quat2axisangle

    # A float32 quaternion's w may lie a little beyond 1.
    assert quat2axisangle([0, 0, 0, 1]) == quat2axisangle(np.float32([0, 0, 0, 1.0000001])) == (0.0, 0.0, 0.0)


def test_an_environment_against_determinism_is_refused_and_one_for_it_changes_nothing(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "servers"))
    import reference

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    flags = reference.deterministic_xla()
    for inherited in (flags, flags.split()[1], " ".join(reversed(flags.split()))):
        monkeypatch.setenv("XLA_FLAGS", inherited)
        assert reference.deterministic_xla() == flags
    monkeypatch.setenv("XLA_FLAGS", f"--xla_other=1 {flags}")
    assert reference.deterministic_xla() == f"--xla_other=1 {flags}"
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
    with pytest.raises(SystemExit, match="against the determinism this server requires"):
        reference.deterministic_xla()
