"""What scripts/run.py refuses: in one line, before a rollout, with nothing written into the run root."""

import copy
import fcntl
import json
import os
import shutil

import pytest

from mail_bench.run.io import RootError, replace_atomically
from mail_bench.run.runbinding import audit_run_binding
from mail_bench.run.runlock import other_live_writers, writer_lock
from mail_bench.run.sharing import copy_healthy_phase

from bench import DIGEST, OFFICIAL, PolicyServer, cells, files, git

ONE_SCENE = ("--tasks", "CloseFridge", "--episodes", "0", "--onsets", "0.5")
ONE_LIBERO_SCENE = ("--tasks", "libero_10_00", *ONE_SCENE[2:])


def named(root):
    """The results of a run root's cells by file name."""
    return {path.name: json.loads(path.read_text())["result"] for path in (root / "cells").glob("*.json")}


def refused(done, *said):
    """The command ended in one line that says ``said``."""
    assert done.returncode == 1, (done.returncode, done.stdout, done.stderr)
    assert done.stderr.startswith("run.py: ") and done.stderr.count("\n") == 1, done.stderr
    assert all(text in done.stderr for text in said), done.stderr
    return True


@pytest.mark.parametrize("platform, args, said", [
    ("robocasa365", ("--suite", "libero_goal"), "--suite names a LIBERO suite; drop it"),
    ("robocasa365", ("--length-ms", 300), "--length-ms belongs to --track stale and --track burst"),
    ("robocasa365", ("--track", "stale", "--available-rate", 0.5), "--available-rate belongs to --track burst"),
    ("robocasa365", (*OFFICIAL, "--tasks", "OpenDrawer", "--onsets", 0.3), "drop --tasks, --onsets"),
    ("libero", (*OFFICIAL, "--track", "stale", "--length-ms", 300), "drop --length-ms"),
    ("robocasa365", ("--official", *OFFICIAL[3:]), "--official needs --evaluation-scenes-used"),
    ("robocasa365", (*OFFICIAL[:2], "tuning", *OFFICIAL[3:]), "only a policy built without the frozen scenes is"),
    ("libero", OFFICIAL[:-2], "--official needs --model-revision and --inventory-sha256"),
    ("libero", (*OFFICIAL, "--healthy-from", "."), "drop --healthy-from"),
    ("libero", (*OFFICIAL, "--track", "freeze"), "give --healthy-from"),
    ("robocasa365", ("--onsets", 1), "--onsets are fractions from 0 up to 1"),
    ("robocasa365", ("--onsets", 0.301, 0.304), "different to two decimals"),
    ("robocasa365", ("--track", "stale", "--length-ms", 300, 310), "different in control steps of 50 ms"),
    ("robocasa365", ("--track", "burst", "--length-ms", -5), "--length-ms are above 0"),
    ("robocasa365", ("--track", "burst", "--available-rate", 2), "--available-rate is a probability"),
    ("robocasa365", ("--tasks", "OpenDrawr"), "--tasks OpenDrawr: the tasks are CloseFridge, OpenDrawer"),
    ("libero", ("--suite", "libero_10", "--tasks", "libero_spatial_00"), "the tasks are libero_10_00"),
    ("libero", ("--episodes", 0, 2), "--episodes are 0 to 1"),
    ("libero", ("--workers", 2, "--worker-index", 2), "--worker-index 2 of --workers 2: it is 0 to --workers - 1"),
    ("libero", ("--workers", 0), "--workers 0: it is 1 or more"),
    ("libero", ("--track", "freeze", "--healthy-from", "nowhere"), "--healthy-from: there is no run root nowhere"),
    ("libero", ("--phase", "fault"), "libero_spatial_00 episode 0 has no healthy cell"),
    ("libero", ("--policy-timeout", 0), "--policy-timeout is a number of seconds above 0"),
    ("libero", ("--policy-timeout", 1e12), "the policy server: OverflowError"),
    ("libero", ("--scene-bank", "."), "holds no libero scenes (official/libero/): unpack scene_bank/libero.tar.zst"),
    ("robocasa365", ("--model-revision", "another"), "model_revision is 'a-commit', expected 'another'"),
    ("robocasa365", ("--checkpoint-sha256", DIGEST), "checkpoint_sha256 is None"),
], indirect=["platform"])
def test_a_command_line_that_cannot_be_run_as_asked(bench, platform, args, said, tmp_path):
    with PolicyServer(platform) as server:
        done = bench.run(platform, tmp_path / "root", server, *args)
    assert refused(done, said) and not (tmp_path / "root").exists() and not server.acts


def test_an_empty_path_is_not_the_current_directory(bench, tmp_path):
    """A variable that is not set."""
    for script, args in (("scripts/run.py", ("--platform", "libero", "--scene-bank", "x", "--run-root", "")),
                         ("scripts/score.py", ("--run-root", "x", "--out", "")),
                         ("servers/template.py", ("--checkpoint", "", "--model-revision", "r"))):
        done = bench.command(script, *args)
        option = args[args.index("") - 1]
        assert done.returncode == 2 and done.stderr.endswith(f"error: argument {option}: the path is empty\n")


def test_a_platform_that_is_not_installed(bench, platform, tmp_path):
    name = {"robocasa365": "robocasa", "libero": "libero"}[platform]
    with PolicyServer(platform) as server:
        done = bench.run(platform, tmp_path / "root", server, FAKE_ABSENT=name)
    assert refused(done, f"--platform {platform} needs {name}")


def test_a_server_that_is_absent_loading_or_replaced(bench, tmp_path):
    with PolicyServer("robocasa365") as closed:
        pass
    assert refused(bench.run("robocasa365", tmp_path / "root", closed), f"no server listens at 127.0.0.1:{closed.port}")
    with PolicyServer("robocasa365", ready=False) as server:
        assert refused(bench.run("robocasa365", tmp_path / "root", server), "not ready (status='loading')")
    # Each cell connects anew: the second finds a server started with another flag.
    with PolicyServer("robocasa365") as server:
        answer, asked = server.answer, []

        def other_after_the_first_cell(message):
            asked.append(message["type"])
            if asked.count("identity") == 2:
                server.identity = {**server.identity, "runtime_fingerprint": {"flags": "x"}}
            return answer(message)

        server.answer = other_after_the_first_cell
        done = bench.run("robocasa365", tmp_path / "root", server, "--tasks", "CloseFridge")
        assert refused(done, "reconnected as another server (flags differ")
    assert len(cells(tmp_path / "root")) == 1


def test_a_checkout_that_is_not_its_commit(bench, tmp_path):
    with PolicyServer("robocasa365") as server:
        for name, text, stopped in (("src/mail_bench/new.py", "", True), ("scripts/yaml.py", "", True),
                                    ("configs/failure_form_tracks.yaml", "\n", True), ("notes.txt", "", False)):
            path = bench.repo / name
            before = path.read_text() if path.exists() else None
            path.write_text((before or "") + text)
            try:
                done = bench.run("robocasa365", tmp_path / name, server, *ONE_SCENE, "--phase", "healthy")
            finally:
                path.unlink() if before is None else path.write_text(before)
            assert refused(done, "the benchmark's checkout has changes", name) if stopped else done.returncode == 0


def test_a_committed_change_of_the_frozen_files_is_no_official_run(bench, tmp_path):
    other = copy.copy(bench)
    other.repo = shutil.copytree(bench.repo, tmp_path / "repo")
    path = other.repo / "configs" / "failure_form_tracks.yaml"
    path.write_text(path.read_text().replace("available_rate: 0.5", "available_rate: 0.9"))
    git(other.repo, "commit", "-qam", "another rate")
    with PolicyServer("libero") as server:
        assert refused(other.run("libero", tmp_path / "root", server, *OFFICIAL), "is not this release's",
                       "drop --official")
        assert other.run("libero", tmp_path / "root", server, *ONE_LIBERO_SCENE).returncode == 0


def test_a_benchmark_inside_another_repository_runs_as_a_submodule_alone(bench, tmp_path, monkeypatch):
    """For a plain directory git names the outer repository's commit."""
    (tmp_path / "project" / "third_party").mkdir(parents=True)
    shutil.copytree(bench.repo, tmp_path / "project" / "third_party" / "copied", ignore=shutil.ignore_patterns(".git"))
    git(tmp_path / "project", "init", "-q")
    git(tmp_path / "project", "-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(bench.repo), "own")
    git(tmp_path / "project", "add", "-A")
    git(tmp_path / "project", "commit", "-qm", "all")
    with PolicyServer("robocasa365") as server:
        for name, runs in (("third_party/copied", False), ("own", True)):
            monkeypatch.setattr(bench, "repo", tmp_path / "project" / name)
            done = bench.run("robocasa365", tmp_path / "root", server, *ONE_SCENE, "--phase", "healthy")
            assert (done.returncode == 0) is runs is (tmp_path / "root").exists(), done.stderr
            assert runs or refused(done, "is a directory of another repository", "a clone of its own")


def test_a_run_root_that_cannot_hold_its_cells_or_its_lock(bench, tmp_path, monkeypatch):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "cells").symlink_to(tmp_path)
    with PolicyServer("robocasa365") as server:
        assert refused(bench.run("robocasa365", tmp_path / "root", server), "cells is a link; a run root holds its")

    def no_locks(*_):
        raise OSError(37, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    with pytest.raises(RootError, match="cannot be locked .*No locks available.*a file system that has file locks"):
        with writer_lock(tmp_path / "other", 0, 1):
            pass


def test_a_writer_is_told_by_its_lock_not_by_its_number(tmp_path):
    """Two containers may give their processes one pid."""
    with writer_lock(tmp_path, 0, 2):
        assert other_live_writers(tmp_path) == []
        with open(tmp_path / ".writer_worker1.lock", "w") as another:
            json.dump({"pid": os.getpid(), "workers": 2}, another)
            another.flush()
            fcntl.flock(another, fcntl.LOCK_EX)
            assert other_live_writers(tmp_path) == [os.getpid()]


def test_a_bank_that_does_not_hold_the_published_scenes(bench, platform, tmp_path):
    shutil.copytree(bench.bank, tmp_path / "bank")
    scene = next((tmp_path / "bank" / "official" / platform).glob("*/0001"))
    model = (scene / "model.xml").read_text()

    def run():
        return bench.run(platform, tmp_path / "root", server, "--scene-bank", tmp_path / "bank")

    with PolicyServer(platform) as server:
        for name, other in (("model.xml", model.encode() + b" "), ("ep_meta.json", b"{}"), (
                "state0.npy", (scene.parent / "0000" / "state0.npy").read_bytes())):
            held = (scene / name).read_bytes()
            (scene / name).write_bytes(other)
            assert refused(run(), "1 differ or cannot be read", "holds a file that is not the one its record names")
            (scene / name).write_bytes(held)
        record = json.loads((scene / "episode.json").read_text())
        (scene / "episode.json").write_text(json.dumps({**record, "episode_seed": 5}))
        assert refused(run(), "was edited, or is the record of another scene")
        # A scene that names itself, but is not the published one.
        from mail_bench.scenes.bank import FrozenEpisode

        other = {**record, "episode_seed": 5}
        other.pop("identity")
        (scene / "episode.json").write_text(json.dumps({**other, "identity": FrozenEpisode(**other).identity}))
        assert refused(run(), "(another scene)")
        (scene / "episode.json").write_text(json.dumps(record))
        state = (scene / "state0.npy").read_bytes()
        (scene / "state0.npy").write_bytes(b"")
        assert refused(run(), "EOFError", "again")
        (scene / "state0.npy").write_bytes(state)
        shutil.move(scene, tmp_path / "gone")
        assert refused(run(), "no frozen scene")
    assert not (tmp_path / "root").exists()


def test_a_simulator_that_is_not_the_frozen_one_or_computes_otherwise(bench, tmp_path):
    for platform, installed, other, said in (
            ("robocasa365", bench.site / "horizons.json", lambda text: text.replace("40", "41"),
             "horizons are not the frozen suite's"),
            ("libero", bench.site / "LIBERO" / "notes.txt", lambda text: "", "from a clean checkout")):
        before = installed.read_text() if installed.exists() else None
        installed.write_text(other(before))
        try:
            with PolicyServer(platform) as server:
                assert refused(bench.run(platform, tmp_path / "official", server, *OFFICIAL), said)
                assert not (tmp_path / "official").exists()
                task = {"robocasa365": "CloseFridge", "libero": "libero_10_00"}[platform]
                assert bench.run(platform, tmp_path / platform, server, "--tasks", task).returncode == 0
        finally:
            installed.unlink() if before is None else installed.write_text(before)
    for platform in ("robocasa365", "libero"):
        with PolicyServer(platform) as server:
            assert refused(bench.run(platform, tmp_path / "root", server, FAKE_IMAGE_CONVENTION="opencv"),
                           "robosuite's IMAGE_CONVENTION is 'opencv'")
            assert not (tmp_path / "root" / "cells").exists()
    compiler = bench.site / "robosuite" / "base.xml"
    before = compiler.read_text()
    compiler.write_text(before.replace("0 0", "0 5"))
    try:
        with PolicyServer("robocasa365") as server:
            assert refused(bench.run("robocasa365", tmp_path / "root", server), "robosuite compiles its models with")
    finally:
        compiler.write_text(before)
    # A root in which no cell was written yet is any run's.
    with PolicyServer("libero", model_id="somebody/else") as server:
        done = bench.run("libero", tmp_path / "root", server, "--tasks", "libero_10_00", "--phase", "healthy")
        assert done.returncode == 0 and "run binding: recorded" in done.stdout
        done = bench.run("libero", tmp_path / "other", server, OPENBLAS_NUM_THREADS="4")
    assert (done.returncode, done.stderr) == (
        1, "OPENBLAS_NUM_THREADS='4' is set; a LIBERO run pins OPENBLAS_NUM_THREADS='1': unset it\n")


def test_a_run_root_holds_one_run(bench, main_grid, platform, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(main_grid.root, root)
    before = files(root)
    with PolicyServer(platform) as server:
        for args, said in (
                ((), "run.official: True there, False here"),
                ((*OFFICIAL, "--track", "blackout", "--healthy-from", main_grid.root),
                 "run.fault_mode: 'hard_missing' there"),
                (("--evaluation-scenes-used", "tuning"), "run.evaluation_scenes_used: 'none' there, 'tuning' here"),
                (("--episodes", 0, "--onsets", 0.5), "run.episodes: [0, 1] there, [0] here; ")):
            assert refused(bench.run(platform, root, server, *args), "holds another run", said, "its own --run-root")
    with PolicyServer(platform, training_regime="with dropped cameras") as server:
        assert refused(bench.run(platform, root, server, *OFFICIAL), "run.training_regime: 'none' there")
    assert files(root) == before


def test_another_server_kernel_or_renderer_is_accepted_by_name_alone(bench, main_grid, platform, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(main_grid.root, root)
    other = {"flags": "x", "device": "cuda:1", "server_source_sha256": "e" * 64}
    with PolicyServer(platform, runtime_fingerprint=other) as server:
        done = bench.run(platform, root, server, *OFFICIAL)
        # The device, like every field of the placement, is no part of the binding.
        fields = ("server_fingerprint.flags", "server_fingerprint.server_source_sha256")
        assert refused(done, f"was produced under another server, kernel or renderer ({', '.join(fields)} differ)",
                       f"pass --accept-binding-change {' '.join(fields)} to resume as an experiment")
        done = bench.run(platform, root, server, *OFFICIAL, "--accept-binding-change", "served_identity")
        assert refused(done, "server_fingerprint.flags")
        done = bench.run(platform, root, server, *OFFICIAL, "--accept-binding-change", "server_fingerprint")
    assert done.returncode == 0 and "run binding: accepted_change" in done.stdout
    refusal, _ = bench.score(root, tmp_path / "out")
    assert "accepted binding changes: server_fingerprint.flags" in refusal.stderr
    # Each field of the kernel and its renderer is held, by its name.
    path = root / "run_binding.json"
    written = json.loads(path.read_text())
    kernel = written["binding"]["kernel"]
    written["binding"]["renderer_nvidia_driver"], kernel["python_version"], kernel["gpu_models"] = "1", "3.0", ["a GPU"]
    kernel["packages"]["mujoco"], kernel["rendering"]["MUJOCO_GL"] = "0.1", "osmesa"
    kernel["simulation"]["numpy_arithmetic"]["openblas_core"] = "another"
    path.write_text(json.dumps(written))
    with PolicyServer(platform) as server:
        assert refused(bench.run(platform, root, server, *OFFICIAL), "renderer_nvidia_driver", "kernel.python_version",
                       "kernel.gpu_models", "kernel.packages.mujoco", "kernel.rendering.MUJOCO_GL",
                       "kernel.simulation.numpy_arithmetic.openblas_core")


def test_a_run_whose_checkout_moved_on_names_the_commit_to_go_back_to(bench, tmp_path):
    with PolicyServer("robocasa365") as server:
        assert bench.run("robocasa365", tmp_path / "root", server, *ONE_SCENE, "--phase", "healthy").returncode == 0
        path = tmp_path / "root" / "run_binding.json"
        path.write_text(path.read_text().replace(bench.commit(), "c" * 40))
        assert refused(bench.run("robocasa365", tmp_path / "root", server, *ONE_SCENE),
                       "(kernel.checkout.git_commit differ): go back to the commit it was made at, " + "c" * 40)


def test_a_healthy_phase_that_cannot_be_shared(bench, tmp_path):
    source, scene = tmp_path / "source", ("--tasks", "CloseFridge", "--episodes", "0")

    def share(root, *args, server):
        return bench.run("robocasa365", tmp_path / root, server, "--track", "blackout", "--healthy-from", source, *args)

    with PolicyServer("robocasa365") as server:
        assert bench.run("robocasa365", source, server, *scene, "--phase", "healthy").returncode == 0
        # The kernel may be of a later commit.
        git(bench.repo, "commit", "-q", "--allow-empty", "-m", "later")
        try:
            assert share("later", *scene, server=server).returncode == 0
        finally:
            git(bench.repo, "reset", "-q", "--soft", "HEAD~1")
        assert refused(share("a", server=server), "3 of this run's 4 scenes have no healthy cell of this suite, method",
                       "CloseFridge episode 1 for one")
        # An undeclared run is no healthy phase for one that declares something.
        assert refused(share("b", *scene, "--evaluation-scenes-used", "none", server=server),
                       "its --evaluation-scenes-used is undeclared, this run's is none")
        certificate = next(source.glob("certificate*.json"))
        kept = certificate.read_text()
        certificate.unlink()
        assert refused(share("c", *scene, server=server),
                       "it holds no certificate of a healthy phase: let that run end, or run it with --phase healthy")
        certificate.write_text(kept)
        # A damaged file of the source is named, and where to make it again.
        for path, said in (
                (next((source / "cells").iterdir()), f"in {source}, move it aside, and a resume runs it again"),
                (certificate, f"the run command of {source} writes it again")):
            kept = path.read_text()
            path.write_text(kept[:-9])
            assert refused(share("damaged", *scene, server=server), f"{path} cannot be read (JSONDecodeError", said)
            path.write_text(kept)
    with PolicyServer("robocasa365", model_id="somebody/else") as server:
        assert refused(share("d", *scene, server=server), "1 of this run's 1 scenes have no healthy cell")
    with PolicyServer("robocasa365", runtime_fingerprint={"flags": "x"}) as server:
        assert refused(share("e", *scene, server=server),
                       "pass --accept-binding-change server_fingerprint.flags to share it as an experiment")
        assert not any((tmp_path / name).exists() for name in (*"abcde", "damaged"))
        accepted = ("--accept-binding-change", "server_fingerprint.flags")
        assert share("e", *scene, *accepted, server=server).returncode == 0
        assert share("e", *scene, server=server).returncode == 0            # what was accepted once stays so
        shared = next((source / "cells").iterdir())
        shared.write_text(shared.read_text() + "\n")
        assert refused(share("e", *scene, server=server), "exists with other content: a damaged copy is moved aside")
    # The policy's own failure is a healthy cell like another.
    with PolicyServer("robocasa365", bad={1: "nan"}) as server:
        source = tmp_path / "failed"
        assert bench.run("robocasa365", source, server, *scene, "--phase", "healthy").returncode == 0
        assert share("g", *scene, server=server).returncode == 0
    with PolicyServer("robocasa365", bad={"every": "short"}) as server:
        source = tmp_path / "raised"
        assert bench.run("robocasa365", source, server, *scene, "--phase", "healthy").returncode == 0
        assert refused(share("f", *scene, server=server), "1 of its healthy cells raised", "--retry-invalid")


def test_a_healthy_phase_of_two_bindings_or_shared_twice_is_refused_at_the_start(bench, main_grid, platform, tmp_path):
    source, track = shutil.copytree(main_grid.root, tmp_path / "source"), tmp_path / "track"
    with PolicyServer(platform, runtime_fingerprint={"flags": "x"}) as server:
        assert bench.run(platform, source, server, *OFFICIAL, "--accept-binding-change",
                         "server_fingerprint").returncode == 0
        assert refused(bench.run(platform, track, server, *OFFICIAL, "--track", "freeze", "--healthy-from", source),
                       "its certificate and its healthy cells are of two run bindings")
        assert not track.exists() and not server.acts
        # An experiment shares it, the difference accepted.
        assert bench.run(platform, tmp_path / "experiment", server, "--track", "freeze", "--healthy-from", source,
                         "--accept-binding-change", "server_fingerprint").returncode == 0
    assert not bench.score(tmp_path / "experiment", tmp_path / "out")[1]["official"]
    # Two workers start at once with two sources: the second looks again under the root's lock.
    name = next(iter(files(main_grid.root)))
    (track / "cells").mkdir(parents=True)
    (track / "cells" / name).write_text("{}")
    with pytest.raises(RootError, match="another healthy phase was shared into this root"):
        copy_healthy_phase(main_grid.root, track, {"cells": {name: b"other"}, "source_binding": {},
                                                   "accepted_binding_differences": []})


def test_a_ranked_track_shares_the_healthy_phase_of_a_ranked_main_grid_alone(bench, main_grid, platform, tmp_path):
    """An experiment's healthy cells do not say what it ran on."""
    declared, track = ("--evaluation-scenes-used", "none"), ("--track", "freeze", "--healthy-from")
    with PolicyServer(platform) as server:
        assert bench.run(platform, tmp_path / "source", server, *declared, "--phase", "healthy").returncode == 0
        asked = server.acts
        done = bench.run(platform, tmp_path / "ranked", server, *OFFICIAL, *track, tmp_path / "source")
        assert refused(done, "that run does not say that it is an --official main grid") and server.acts == asked
        assert bench.run(platform, tmp_path / "try", server, *declared, *track, tmp_path / "source").returncode == 0
        assert bench.run(platform, tmp_path / "ranked", server, *OFFICIAL, *track, main_grid.root).returncode == 0
    # The scorer holds a root to the same; an older one did not record it.
    path = tmp_path / "ranked" / "healthy_source.json"
    shared, said = json.loads(path.read_text()), "the shared healthy phase is not an --official main grid's"
    held = {name: result for name, result in named(tmp_path / "ranked").items()}
    assert said not in audit_run_binding(tmp_path / "ranked", held)["problems"]
    shared["source_binding"]["run"]["official"] = False
    path.write_text(json.dumps(shared))
    assert said in audit_run_binding(tmp_path / "ranked", held)["problems"]
    del shared["source_binding"]["run"]
    path.write_text(json.dumps(shared))
    assert said not in audit_run_binding(tmp_path / "ranked", held)["problems"]


def test_a_track_says_how_to_go_on_without_its_source_or_a_healthy_cell(bench, main_grid, platform, tmp_path):
    source, root = shutil.copytree(main_grid.root, tmp_path / "source"), tmp_path / "track"
    track = (*OFFICIAL, "--track", "blackout")
    with PolicyServer(platform) as server:
        assert bench.run(platform, root, server, *track, "--healthy-from", source).returncode == 0
        shared = json.loads((root / "healthy_source.json").read_text())["healthy_cells"][0]["file"]
        (root / shared).unlink()
        assert refused(bench.run(platform, root, server, *track), "has no healthy cell in", "give --healthy-from again")
        assert bench.run(platform, root, server, *track, "--healthy-from", source).returncode == 0
        source.rename(tmp_path / "moved")
        assert refused(bench.run(platform, root, server, *track, "--healthy-from", source),
                       "holds its healthy phase already: drop --healthy-from")
        assert bench.run(platform, root, server, *track).returncode == 0
    assert bench.score(root, tmp_path / "out")[1]["official"]


def test_a_machine_without_the_graphics_library_is_told_which(bench, platform, tmp_path):
    with PolicyServer(platform) as server:
        done = bench.run(platform, tmp_path / "root", server, FAKE_NO_GL="1", MUJOCO_GL="osmesa")
    assert refused(done, "robosuite does not load with MUJOCO_GL=osmesa (AttributeError: 'NoneType'", "OSMesa library")
    assert not (tmp_path / "root").exists()


def test_a_run_root_that_is_no_run_root(bench, main_grids, tmp_path):
    with PolicyServer("robocasa365") as server:
        (tmp_path / "file").write_text("")
        assert refused(bench.run("robocasa365", tmp_path / "file", server), "is a file; give a directory")
        for name, text, said in (("run_binding.json", "{", "run_binding.json cannot be read (JSONDecodeError"),
                                 ("run_binding.json", "{}", "run_binding.json names no binding"),
                                 ("run_binding.json", '{"binding": {"schema": 2}}', "the cells of an earlier MAIL"),
                                 ("cells", "[]", "is not a JSON object"),
                                 ("cells", '{"manifest_hash": "0"}', "is not the cell its name says"),
                                 ("cells", None, "is not the cell its name says")):
            root = tmp_path / f"root{len(list(tmp_path.iterdir()))}"
            shutil.copytree(main_grids["robocasa365"].root, root)
            path = sorted((root / "cells").iterdir())[0] if name == "cells" else root / name
            path.write_text(text or json.dumps({**json.loads(path.read_text()), "result": {}}))
            assert refused(bench.run("robocasa365", root, server, *OFFICIAL), said)
        assert not server.acts


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes everywhere")
def test_a_disk_that_takes_no_more_cells(bench, tmp_path):
    (tmp_path / "root" / "cells").mkdir(parents=True)
    (tmp_path / "root" / "cells").chmod(0o500)
    with PolicyServer("robocasa365") as server:
        assert refused(bench.run("robocasa365", tmp_path / "root", server, *ONE_SCENE), "Permission denied")
        (tmp_path / "root" / "cells").chmod(0o700)
        assert bench.run("robocasa365", tmp_path / "root", server, *ONE_SCENE).returncode == 0


def test_a_second_process_of_one_worker_or_of_another_count(bench, tmp_path):
    root = tmp_path / "root"
    with PolicyServer("robocasa365") as server, writer_lock(root, 0, 2):
        assert refused(bench.run("robocasa365", root, server, *ONE_SCENE, "--workers", 2),
                       "already runs --worker-index 0")
        assert refused(bench.run("robocasa365", root, server, *ONE_SCENE, "--workers", 3, "--worker-index", 1),
                       "writes it as one of 2 workers, this one as one of 3")
    assert not (root / "cells").exists()
    with PolicyServer("robocasa365") as server:           # the lock ends with its process
        assert bench.run("robocasa365", root, server, *ONE_SCENE).returncode == 0
    assert not list(tmp_path.glob("**/*.tmp"))


def test_a_file_is_replaced_whole_or_not_at_all(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    path.write_text("before")

    def full(fd):
        raise OSError("No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError):
        replace_atomically(path, "after")
    assert [(file.name, file.read_text()) for file in tmp_path.iterdir()] == [("a.json", "before")]
