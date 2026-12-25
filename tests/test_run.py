"""scripts/run.py from its command line to the cells it writes, on both platforms."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import re
import shutil
import signal

import numpy as np
import pytest

from mail_bench.kernel.seeds import fault_seed, policy_seed
from mail_bench.kernel.semantic_states import MISSING_STATES, state_cameras
from mail_bench.run import blas, runtime
from mail_bench.scenes.suite import suite

from bench import CAMERAS, HORIZONS, OFFICIAL, SCENES, PolicyServer, cells, committed, files

BENCHMARK = {"robocasa365": "robocasa", "libero": "libero"}
SOLVED = {platform: {scene: step for scene, step in scenes.items() if step} for platform, scenes in SCENES.items()}
ONSETS = (0.3, 0.45, 0.6)
#: The digests of the method's and the runner's configuration on the small copy.
CONFIGURATION = {"robocasa365": ("abb84517dbaaa90b", "5e13802607c8a0ba"),
                 "libero": ("25eaaf98e28e776f", "5e13802607c8a0ba")}


def cell_id(task, episode, mode="healthy", cameras=(), onset=0, length=""):
    return f"{task}|ep{episode}|{mode}|miss={'+'.join(sorted(cameras)) or 'none'}|onset={onset:g}|dur=end{length}"


def grid(platform, mode="hard_missing", onsets=ONSETS, lengths=("",)):
    """The ids of a grid's fault cells on every scene solved healthy."""
    return {cell_id(*scene, mode, state_cameras(platform, state), onset, length): (scene, state, onset, length)
            for scene in SOLVED[platform] for state in MISSING_STATES for onset in onsets for length in lengths}


def test_a_main_grid_is_every_healthy_cell_and_nine_fault_cells_per_solved_scene(main_grid, platform):
    assert main_grid.done.returncode == 0, main_grid.done.stderr
    held = cells(main_grid.root)
    assert held.keys() == {cell_id(*scene) for scene in SCENES[platform]} | grid(platform).keys()
    for scene, step in SCENES[platform].items():
        healthy = held[cell_id(*scene)]
        assert (healthy["success_or_valid"], healthy["action_execution_count"]) == (
            bool(step), step or HORIZONS[scene[0]])
    for name, (scene, state, onset, _) in grid(platform).items():
        result, wrist_lost = held[name], state != "agentview_missing"
        # Half up, of the scene's own completion step.
        assert result["onset_step"] == int(onset * SOLVED[platform][scene] + 0.5)
        # A camera announced as lost makes the policy be asked at once.
        at, steps = result["onset_step"], result["action_execution_count"]
        assert result["realized_onset_step"] == at
        asked, after = len(range(0, at, 3)), len(range(at, steps, 3))
        assert (result["policy_query_count"], result["post_onset_query_count"], result["mean_query_interval"]) == (
            asked + after, after, steps / (asked + after))
        assert result["fault_cell_valid"] is True and result["success_or_valid"] is not wrist_lost
        assert result["action_execution_count"] == (HORIZONS[scene[0]] if wrist_lost else SOLVED[platform][scene])
        assert result["failure_reason"] == ("horizon_exhausted" if wrist_lost else None)
        # The seeds derive from the scene, the fault's from its condition too.
        unit = (BENCHMARK[platform], *scene)
        assert result["policy_seed"] == held[cell_id(*scene)]["policy_seed"] == policy_seed(*unit)
        assert result["fault_seed"] == fault_seed(*unit, "hard_missing", state_cameras(platform, state), onset)


def test_numpys_avx512_paths_are_named_as_the_installed_version_names_them():
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__ as paths
    except ImportError:                                  # before NumPy 2
        from numpy.core._multiarray_umath import __cpu_dispatch__ as paths
    assert set(blas.pinned_environment()["NPY_DISABLE_CPU_FEATURES"].split()) == {
        name for name in paths if name.startswith(("AVX512", "X86_V4"))}


def test_a_cell_records_what_the_protocol_lists(main_grid, platform, bench):
    binding = json.loads((main_grid.root / "run_binding.json").read_text())["binding"]
    assert binding["kernel"]["checkout"] == {
        "git_commit": bench.commit(), "worktree_dirty": False, "diff_hash": None}
    assert binding["served_identity"]["model_id"] == "somebody/a-policy"
    assert {"served_identity", "server_fingerprint", "renderer_nvidia_driver"} <= binding.keys()
    assert binding["kernel"].keys() == {"checkout", "python_version", "python_implementation", "packages", "rendering",
                                       "simulation", "gpu_models"}
    assert binding["kernel"]["rendering"]["MUJOCO_GL"] == "egl" and "numpy" in binding["kernel"]["packages"]
    arithmetic = binding["kernel"]["simulation"]["numpy_arithmetic"]
    assert arithmetic["OPENBLAS_CORETYPE"] == ("Haswell" if platform == "libero" else None)
    assert bool(arithmetic["NPY_DISABLE_CPU_FEATURES"]) is (platform == "libero") and "openblas_core" in arithmetic
    identities = json.loads((bench.repo / "scene_bank" / f"{platform}_identities.json").read_text())
    starts = {}
    for name, result in cells(main_grid.root).items():
        task, episode = name.split("|")[0], int(name.split("|")[1][2:])
        metrics = result["official_metrics"]
        assert metrics["scene_identity"] == identities[f"{task}#{episode:04d}"]
        assert starts.setdefault((task, episode), metrics["start_state_sha256"]) == metrics["start_state_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", metrics["state0_sha256"])
        assert re.fullmatch("[0-9a-f]{64}", result["onset_reference_hash"])
        assert result["checkpoint_hash"] == "d" * 64
        # Part of every cell's key.
        assert (result["method_config_hash"][:16], result["runner_config_hash"][:16]) == CONFIGURATION[platform]
        assert (result["environment_seed"], result["error_type"]) == (metrics["requested_environment_seed"], None)


def test_the_fault_cells_of_a_scene_name_one_healthy_rollout(main_grid, platform):
    named = {}
    for name, result in cells(main_grid.root).items():
        task, episode = name.split("|")[:2]
        named.setdefault((task, episode, result["clean_or_fault"]), set()).add(result["onset_reference_hash"])
    assert all(len(hashes) == 1 for hashes in named.values())
    assert len(set.union(*named.values())) == len(named)


def test_a_fault_rollout_is_its_healthy_one_until_the_onset(main_grid, platform):
    """What the policy is sent, message by message."""
    healthy, faults = {}, 0
    for reset, *sent in main_grid.server.rollouts():
        asked = [message for message in sent if message["type"] == "act"]
        scene = (reset["task"], reset["episode_index"])
        horizon = HORIZONS[reset["task"]]
        assert (reset["official_horizon"], reset["instruction"]) == (horizon, asked[0]["language"])
        if scene not in healthy:
            healthy[scene] = reset, {message["step"]: message for message in asked}
            assert [message["step"] for message in asked] == list(range(0, SCENES[platform][scene] or horizon, 3))
            continue
        faults += 1
        assert reset == healthy[scene][0] and reset["seed"] == policy_seed(BENCHMARK[platform], *scene)
        onset = next(m["step"] for m in asked if not all(m["availability"].values()))
        for message in asked:
            step, clean = message["step"], healthy[scene][1].get(message["step"])
            lost = {camera for camera, there in message["availability"].items() if not there}
            assert (step >= onset) is bool(lost) and step in [*range(0, onset, 3), *range(onset, horizon, 3)]
            assert message["cameras"].keys() == message["availability"].keys() == set(CAMERAS[platform])
            for camera, frame in message["cameras"].items():
                assert (frame is None) is (camera in lost)
                assert message["source_age_steps"][camera] == (None if camera in lost else 0)
                if step < onset:
                    assert np.array_equal(frame, clean["cameras"][camera])
            if step < onset:
                assert np.array_equal(message["robot_state"], clean["robot_state"])
        dropped = [message["step"] for message in sent if message.get("reason") == "availability_change"]
        assert dropped == [onset]
    assert faults == len(grid(platform))


@pytest.mark.parametrize("platform, track", [
    ("robocasa365", "blackout"), ("libero", "freeze"), ("robocasa365", "stale"), ("libero", "burst")], indirect=[
    "platform"])
def test_a_track_runs_its_grid_on_the_main_grids_healthy_phase(bench, main_grid, platform, track, tmp_path):
    mode = {"stale": "stale_k", "burst": "burst_dropout"}.get(track, track)
    lengths = {"stale": [f"|stale={k}" for k in (6, 10, 20)], "burst": [f"|burst={k}" for k in (6, 10, 20)]}.get(track)
    root = tmp_path / track
    with PolicyServer(platform) as server:
        done = bench.run(platform, root, server, *OFFICIAL, "--track", track, "--healthy-from", main_grid.root)
    assert done.returncode == 0, done.stderr
    expected = grid(platform, mode, *(((0.5,), lengths) if lengths else ()))
    with PolicyServer(platform) as resumed:  # --healthy-from is not needed again
        done = bench.run(platform, root, resumed, *OFFICIAL, "--track", track)
    assert (done.returncode, resumed.acts, len(list(root.glob("certificate*")))) == (0, 0, 1), done.stderr
    held, main = cells(root), files(main_grid.root)
    assert held.keys() == {cell_id(*scene) for scene in SCENES[platform]} | expected.keys()
    # The healthy cells are the main grid's own files, and every rollout is a fault cell's.
    assert len(files(root).items() & main.items()) == len(SCENES[platform])
    rollouts = server.rollouts()
    assert len(rollouts) == len(expected)
    in_order = sorted((name for name in expected), key=lambda name: (
        list(SOLVED[platform]).index(expected[name][0]), lengths.index(expected[name][3]) if lengths else 0,
        MISSING_STATES.index(expected[name][1]), expected[name][2]))
    for name, (reset, *sent) in zip(in_order, rollouts):
        (task, episode), state, _, length = expected[name]
        assert (reset["task"], reset["episode_index"]) == (task, episode)
        result, lost = held[name], state_cameras(platform, state)
        k, onset = int(length.partition("=")[2] or 0), result["onset_step"]
        reads = [m for m in sent if m["type"] == "act" and m["step"] >= onset]
        assert result["realized_onset_step"] == next(
            m["step"] for m in reads if any(m["source_age_steps"][c] != 0 or not m["cameras"][c].any() for c in lost))
        for camera in lost if track == "freeze" else ():          # one frame, whatever the simulator renders since
            assert all(np.array_equal(message["cameras"][camera], reads[1]["cameras"][camera]) for message in reads[1:])
        for message in reads:
            step = message["step"]
            for camera in message["cameras"]:
                frame, age = message["cameras"][camera], message["source_age_steps"][camera]
                described = (message["availability"][camera], age, message["new_frame"][camera])
                if camera not in lost:
                    assert described == (True, 0, True) and frame.any()
                elif track == "blackout":
                    assert described == (True, 0, True) and not frame.any()
                elif track == "freeze":
                    assert described == (True, step - onset + 1, False) and frame.any()
                elif track == "stale":
                    assert described == ((True, k, False) if step >= k else (False, None, False))
                elif (step - onset) // k == 0 or not message["availability"][camera]:
                    assert described == (False, None, False) and frame is None
                else:
                    assert described == (True, 0, True) and frame.any()
                # Beside an earlier frame, or none, nothing says when it was captured.
                for name in ("capture_time_ms", "sequence_id"):
                    assert (message[name][camera] is None) is (age != 0)
                assert message["source_step"][camera] == (None if age is None else step - age)
                assert message["arrival_time_ms"][camera] == step * 50


def test_the_same_command_resumes_a_run(bench, main_grid, platform, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(main_grid.root, root)
    before = files(root)
    with PolicyServer(platform) as server:
        done = bench.run(platform, root, server, *OFFICIAL)
        assert (done.returncode, done.calls, server.acts) == (0, {}, 0), done.stderr
        assert files(root) == before
        assert "4 cells, 4 of them run already" in done.stdout and "27 cells, 27 of them run already" in done.stdout
        lost = sorted(before)[::7]
        for name in lost:
            (root / "cells" / name).unlink()
        done = bench.run(platform, root, server, *OFFICIAL)
    assert done.returncode == 0, done.stderr
    after, results = files(root), cells(root)
    assert {name for name in after if after[name] != before[name]} <= set(lost) and after.keys() == before.keys()
    assert len(server.rollouts()) == len(lost)
    for name, result in cells(main_grid.root).items():
        assert {**results[name], "runtime_ms": 0} == {**result, "runtime_ms": 0}


def test_workers_share_a_run(bench, main_grid, platform, tmp_path):
    root = tmp_path / "root"

    def share(index):
        with PolicyServer(platform) as server:
            done = bench.run(platform, root, server, *OFFICIAL, "--workers", 2, "--worker-index", index)
        assert done.returncode == 0, done.stderr
        assert f"worker {index} of 2: 2 of the run's 4 scenes\n" in done.stdout
        return {(reset["task"], reset["episode_index"]) for reset, *_ in server.rollouts()}

    with ThreadPoolExecutor(2) as both:                  # at the same time
        shares = list(both.map(share, range(2)))
    scenes = list(SCENES[platform])
    assert shares == [set(scenes[0::2]), set(scenes[1::2])]
    with PolicyServer(platform) as server:
        # A resume may use another count.
        assert bench.run(platform, root, server, *OFFICIAL).returncode == 0 and not server.acts
        done = bench.run(platform, tmp_path / "more", server, "--workers", 9, "--worker-index", 8)
        assert done.returncode == 0 and "no scene falls to this worker" in done.stdout
    single, several = cells(main_grid.root), cells(root)
    assert single.keys() == several.keys()
    actions = "action_or_prediction_hash"
    assert all(single[name][actions] == several[name][actions] for name in single)


def test_an_experiment_runs_the_part_and_the_setting_it_names(bench, tmp_path):
    with PolicyServer("robocasa365") as server:
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "OpenDrawer", "--episodes", 0, "--track",
                         "burst", "--onsets", 0, 0.123, "--length-ms", 100, 260, "--available-rate", 0.25)
    assert done.returncode == 0, done.stderr
    scene = ("OpenDrawer", 0)
    assert cells(tmp_path / "root").keys() == {cell_id(*scene)} | {
        cell_id(*scene, "burst_dropout", state_cameras("robocasa365", state), onset, f"|burst={steps}")
        for state in MISSING_STATES for onset in (0, 0.123) for steps in (2, 5)}
    run = json.loads((tmp_path / "root" / "run_binding.json").read_text())["binding"]["run"]
    assert (run["official"], run["evaluation_scenes_used"], run["available_rate"]) == (False, "undeclared", 0.25)
    certificate = json.loads(next((tmp_path / "root").glob("certificate*")).read_text())
    assert (certificate["leaderboard_eligible"], certificate["evaluation_scenes_used"]) == (False, "undeclared")


def test_every_cell_is_a_line_and_one_simulator_is_open_at_a_time(main_grid, platform):
    lines = main_grid.done.stdout.splitlines()
    of_cells = [line for line in lines if re.match(r"\[\d+/(4|27)\] .*: (solved|not solved), \d+ steps, \d+ s$", line)]
    assert len(of_cells) == 31
    assert f"fault phase: {len(grid(platform)) // 3} of {len(grid(platform))} cells solved" in lines
    calls = main_grid.done.calls
    # RoboCasa replays a scene in the simulator that holds it; every LIBERO rollout starts in a new one.
    opened = len(SCENES[platform]) + len(SOLVED[platform]) if platform == "robocasa365" else 31
    assert calls["open"] == calls["close"] == opened


def test_a_cell_that_raises_is_recorded_with_its_reason_and_run_again_on_request(bench, platform, tmp_path):
    root, task = tmp_path / "root", list(SCENES[platform])[0][0]
    episode = next(episode for (name, episode), step in SCENES[platform].items() if name == task and step)
    run = (platform, root)
    pick = ("--tasks", task, "--episodes", episode, "--onsets", 0.5)
    refusals = {"ok": False, "error": "KeyError: 'prompt'"}, {
        "ok": False, "error": "act returned NaN", "error_reason": "invalid_action_nonfinite"}
    # The healthy rollout asks seven times at most; each fault cell fails at its first query.
    with PolicyServer(platform) as probe:
        assert bench.run(platform, tmp_path / "probe", probe, *pick, "--phase", "healthy").returncode == 0
    first = probe.acts + 1
    for fault, reason, kept in (("nan", "invalid_action_nonfinite", True), ("narrow", "invalid_action_shape", False),
                                ("silent", "policy_timeout", False), (refusals[0], "protocol_error", False),
                                (refusals[1], "invalid_action_nonfinite", True)):
        shutil.rmtree(root, ignore_errors=True)
        with PolicyServer(platform, bad={first: fault}) as server:
            done = bench.run(*run, server, *pick, *(("--policy-timeout", 1) if fault == "silent" else ()))
        assert done.returncode == 0, done.stderr
        broken = {name: result for name, result in cells(root).items() if result["error_type"]}
        assert [result["invalid_reason"] for result in broken.values()] == [reason], fault
        assert ("; 1 raised: the same command with --retry-invalid runs them again" in done.stdout) is not kept
        (name, result), = broken.items()
        assert (result["success_or_valid"], result["fault_cell_valid"], result["failure_reason"]) == (
            False, False, "cell_error")
        with PolicyServer(platform) as server:
            again = bench.run(*run, server, *pick)
            assert ("1 raised and are kept" in again.stdout) is not kept and not server.acts
            again = bench.run(*run, server, *pick, "--retry-invalid")
        assert again.returncode == 0 and bool(server.rollouts()) is not kept
        assert cells(root)[name]["error_type"] == (result["error_type"] if kept else None)
        assert len(list(root.glob(".history/*/cells/*.json"))) == (0 if kept else 1)


def test_an_error_of_the_simulator_is_recorded_without_the_hosts_paths(bench, platform, tmp_path):
    task = list(SCENES[platform])[0][0]
    with PolicyServer(platform) as server:
        done = bench.run(platform, tmp_path / "root", server, "--tasks", task, "--phase", "healthy",
                         FAKE_FAIL_OPENS="1", FAKE_FAIL_STEPS="15")
    assert done.returncode == 0, done.stderr
    first, second = (cells(tmp_path / "root")[cell_id(task, episode)] for episode in (0, 1))
    assert (first["invalid_reason"], first["error_type"]) == ("simulator_exception", "RuntimeError")
    assert first["error_message"] == "the simulator failed at open 1 in <path>"
    assert first["official_metrics"] == {} and first["action_execution_count"] == 0
    assert second["error_message"] == "the simulator failed at step 15 in <path>"
    assert second["official_metrics"]["control_steps"] == second["action_execution_count"] > 0
    # Whoever runs it reads which file it was.
    assert "the simulator failed at open 1 in /some/directory/of/this/host)" in done.stdout


def test_the_order_in_which_a_server_names_its_cameras_is_no_other_server(bench, tmp_path):
    """A list made of a set comes out in another order at every start."""
    pick = ("--tasks", "CloseFridge", "--episodes", 0, "--phase", "healthy")
    for cameras in (CAMERAS["robocasa365"], CAMERAS["robocasa365"][::-1]):
        with PolicyServer("robocasa365", policy_visible_cameras=cameras) as server:
            done = bench.run("robocasa365", tmp_path / "root", server, *pick)
        assert done.returncode == 0, done.stderr
    assert "run binding: matched" in done.stdout


def test_a_run_that_is_stopped_says_that_it_goes_on(bench, tmp_path):
    with PolicyServer("robocasa365") as server:
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "CloseFridge", FAKE_STOP_STEPS="20")
        # Ended by the signal, so that a shell's loop ends with it.
        assert (done.returncode, done.stderr) == (-signal.SIGINT, "run.py: stopped; the same command goes on\n")
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "CloseFridge")
    assert done.returncode == 0 and "2 cells, 1 of them run already" in done.stdout


def test_the_simulator_renders_where_the_run_records_it(bench, tmp_path):
    """One device for robosuite's context and for MuJoCo's own, which names the renderer."""
    pick = ("--tasks", "CloseFridge", "--episodes", 0, "--phase", "healthy")
    with PolicyServer("robocasa365") as server:
        for i, (given, on) in enumerate((
                ({}, "egl:egl:None"), ({"CUDA_VISIBLE_DEVICES": "3,1"}, "egl:egl:3"),
                ({"CUDA_VISIBLE_DEVICES": "0,3", "MUJOCO_EGL_DEVICE_ID": "3"}, "egl:egl:3"),
                ({"CUDA_VISIBLE_DEVICES": "", "MUJOCO_EGL_DEVICE_ID": "2"}, "egl:egl:2"),
                ({"CUDA_VISIBLE_DEVICES": "GPU-1", "MUJOCO_GL": "osmesa"}, "osmesa:None:None"))):
            done = bench.run("robocasa365", tmp_path / str(i), server, *pick, **given)
            assert done.returncode == 0 and f"on:{on}" in done.calls, (done.stderr, done.calls)
        # robosuite makes a number of what it finds there.
        for visible in ("GPU-1", ""):
            done = bench.run("robocasa365", tmp_path / "refused", server, *pick, CUDA_VISIBLE_DEVICES=visible)
            assert done.returncode == 1 and f"which is {visible!r}: unset it" in done.stderr, done.stderr
            assert done.stderr.count("\n") == 1 and not (tmp_path / "refused").exists()


def test_the_arithmetic_on_record_is_numpys_own(monkeypatch):
    """OpenCV brings an OpenBLAS of its own."""
    class Library:
        def __init__(self, path):
            names = {"/site packages/numpy.libs/libopenblas64.so": ("openblas_get_corename64_", b"SkylakeX"),
                     "/opencv.libs/libopenblas.so": ("openblas_get_corename", b"Prescott")}
            name, core = names[path]
            setattr(self, name, lambda: core)

    maps = "7f-8f r-xp 00000000 08:02 123    /opencv.libs/libopenblas.so\n" \
           "9f-af r-xp 00000000 08:02 124    /site packages/numpy.libs/libopenblas64.so\n"
    monkeypatch.setattr(blas.Path, "exists", lambda path: True)
    monkeypatch.setattr(blas.Path, "read_text", lambda path: maps)
    monkeypatch.setattr("ctypes.CDLL", Library)
    assert blas.openblas_core() == "SkylakeX"


def test_the_commit_of_an_installed_simulator(bench, tmp_path, monkeypatch):
    commits = {"from_git": "c" * 40, "editable": bench.commit(), "from_pypi": None, "not_installed": None}
    for name, origin in (("from_git", {"url": "https://x", "vcs_info": {"vcs": "git", "commit_id": "c" * 40}}),
                         ("editable", {"url": bench.repo.as_uri(), "dir_info": {"editable": True}}),
                         ("from_pypi", None)):
        installed = tmp_path / f"{name}-1.dist-info"
        installed.mkdir()
        (installed / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1\n")
        if origin:
            (installed / "direct_url.json").write_text(json.dumps(origin))
    monkeypatch.syspath_prepend(tmp_path)
    assert {name: runtime._installed_commit(name) for name in commits} == commits
    # ``setup.py develop`` leaves the metadata in the checkout.
    developed = tmp_path / "developed"
    (developed / "developed.egg-info").mkdir(parents=True)
    (developed / "code.py").write_text("a = 1\n")
    (developed / ".gitignore").write_text("*.egg-info\n")
    commit = committed(developed)
    (developed / "developed.egg-info" / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: developed\nVersion: 1\n")
    monkeypatch.syspath_prepend(developed)
    assert runtime._installed_commit("developed") == commit
    (developed / "code.py").write_text("a = 2\n")
    assert runtime._installed_commit("developed") is None
    # Files beside an editable checkout's are no change; an edited line is.
    source = tmp_path / "source"
    source.mkdir()
    (source / "code.py").write_text("a = 1\n")
    commit = committed(source)
    (tmp_path / "editable-1.dist-info" / "direct_url.json").write_text(json.dumps(
        {"url": source.as_uri(), "dir_info": {"editable": True}}))
    (source / "assets").write_text("downloaded")
    assert runtime._installed_commit("editable") == commit
    (source / "code.py").write_text("a = 2\n")
    assert runtime._installed_commit("editable") is None


def test_a_run_names_its_own_repository_under_a_hooks_variables(bench, tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "file").write_text("x")
    other = committed(tmp_path / "other")
    with PolicyServer("robocasa365") as server:
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "CloseFridge", "--phase", "healthy",
                         GIT_DIR=str(tmp_path / "other" / ".git"), GIT_WORK_TREE=str(tmp_path / "other"))
    assert done.returncode == 0, done.stderr
    kernel = json.loads((tmp_path / "root" / "run_binding.json").read_text())["binding"]["kernel"]
    assert kernel["checkout"]["git_commit"] == bench.commit() != other
    assert kernel["simulation"]["robocasa_commit"] == suite("robocasa365")["dataset"]["revision"]


def test_a_worker_stops_after_errors_in_a_row(bench, tmp_path):
    with PolicyServer("robocasa365", bad={"every": "short"}) as server:
        done = bench.run("robocasa365", tmp_path / "root", server, "--max-consecutive-errors", 2)
        assert done.returncode == 1 and len(cells(tmp_path / "root")) == 2
        assert done.stderr.startswith("run.py: 2 cells in a row raised") and done.stderr.count("\n") == 1
    # Two errors with a whole rollout between them are not in a row.
    apart = dict.fromkeys((1, 2 + len(range(0, HORIZONS["CloseFridge"], 3))), "short")
    with PolicyServer("robocasa365", bad=apart) as server:
        done = bench.run("robocasa365", tmp_path / "apart", server, "--max-consecutive-errors", 2, "--phase", "healthy")
        assert done.returncode == 0 and sum(bool(r["error_type"]) for r in cells(tmp_path / "apart").values()) == 2
    # A policy's own failure is no such error.
    with PolicyServer("robocasa365", bad={"every": "nan"}) as server:
        assert bench.run("robocasa365", tmp_path / "nan", server, "--max-consecutive-errors", 2).returncode == 0
        assert len(cells(tmp_path / "nan")) == len(SCENES["robocasa365"])


def test_a_policy_is_told_of_dropped_actions_only_if_it_keeps_state(bench, tmp_path):
    with PolicyServer("robocasa365", stateful_policy=False, reset_semantics="stateless") as server:
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "CloseFridge", "--onsets", 0.5)
    assert done.returncode == 0, done.stderr
    assert "invalidate" not in {message["type"] for message in server.received}


def test_a_silent_fault_after_the_last_query_reaches_nobody_and_the_cell_says_so(bench, tmp_path):
    scene = ("--tasks", "CloseFridge", "--episodes", 0)
    with PolicyServer("robocasa365") as server:
        done = bench.run("robocasa365", tmp_path / "root", server, *scene, "--track", "blackout", "--onsets", 0.9)
    assert done.returncode == 0, done.stderr
    faults = [result for result in cells(tmp_path / "root").values() if result["clean_or_fault"] == "fault"]
    said = ("success_or_valid", "fault_cell_valid", "realized_onset_step", "error_type")
    assert [tuple(result[name] for name in said) for result in faults] == [(True, False, None, None)] * 3
    record = bench.score(tmp_path / "root", tmp_path / "out")[1]
    assert (record["S_U"], record["cells_without_fault_exposure"], record["completion_steps"]["pairs"]) == (1.0, 3, 0)
    with gzip.open(tmp_path / "out" / "cells.jsonl.gz", "rt") as lines:
        exported = [row for row in map(json.loads, lines) if row["fault_mode"] != "healthy"]
    assert len(exported) == 3 and {(row["realized_onset_step"], row["invalid_reason"]) for row in exported} == {
        (None, "no_fault_exposure")}


def test_retry_invalid_takes_a_workers_own_cells_of_its_phase(bench, tmp_path):
    root = tmp_path / "root"
    healthy = sum(len(range(0, step or HORIZONS[task], 3)) for (task, _), step in SCENES["robocasa365"].items())
    every_fault_cell = dict.fromkeys(range(healthy + 1, healthy + 28), "short")
    with PolicyServer("robocasa365", bad=every_fault_cell) as server:
        assert bench.run("robocasa365", root, server, "--max-consecutive-errors", 0).returncode == 0
    raised = shutil.copytree(root, tmp_path / "raised")
    with PolicyServer("robocasa365") as server:
        for args, moved in ((("--phase", "healthy"), 0), (("--workers", 2), 18)):
            done = bench.run("robocasa365", root, server, "--retry-invalid", *args)
            assert done.returncode == 0 and f"--retry-invalid: {moved} cell(s) to run again" in done.stdout, done.stderr
    assert sum(result["error_type"] is not None for result in cells(root).values()) == 27 - 18

    def again(index):
        with PolicyServer("robocasa365") as server:
            return bench.run("robocasa365", raised, server, "--retry-invalid", "--workers", 2, "--worker-index", index)

    with ThreadPoolExecutor(2) as both:                  # one moves cells away while the other reads them
        assert [(done.returncode, done.stderr) for done in both.map(again, range(2))] == [(0, "")] * 2
    assert not any(result["error_type"] for result in cells(raised).values()) and len(cells(raised)) == 4 + 27


def test_a_replay_that_raises_says_nothing_of_the_rollout_before_it(bench, tmp_path):
    scene = ("--tasks", "libero_spatial_00", "--episodes", 0)
    before = 10 + 20 + 10 + HORIZONS["libero_spatial_00"] + 10 + 20
    with PolicyServer("libero") as server:                # the last cell fails while it settles, after a solved one
        done = bench.run("libero", tmp_path / "root", server, *scene, "--onsets", 0.5, FAKE_FAIL_STEPS=str(before + 1))
    broken, = (result for result in cells(tmp_path / "root").values() if result["error_type"])
    metrics = broken["official_metrics"]
    assert (metrics["success"], metrics["control_steps"], metrics["start_state_sha256"]) == (
        False, 0, None), done.stdout
