"""scripts/score.py on run roots: both scores, what makes a run official, and the published export."""

import gzip
import json
import re
import shutil
from statistics import median

import pytest

from mail_bench import __version__
from mail_bench.kernel import cellerrors
from mail_bench.run import io as run_io
from mail_bench.run.io import read_record
from mail_bench.run.runbinding import binding_digest
from mail_bench.scoring import cells as scoring_cells
from mail_bench.scoring.cells import EXPOSURE
from mail_bench.scoring.score import ordered_sum, task_scores

from bench import DIGEST, OFFICIAL, ROOT, SCENES, PolicyServer, cells

#: The test policy solves its scenes healthy and with the agentview lost. It solves both scenes of one task and one of
#: the other's: per task (H + 3 H) / 10, and (H + 3) / 10 over the scenes solved healthy.
S_U, S_MAIL = (0.4 + 0.2) / 2, (0.4 + 0.35) / 2
CONDITIONS = [f"{state}@{onset}" for state in ("wrist_missing", "agentview_missing", "all_vision_missing")
              for onset in ("0.30", "0.45", "0.60")]


@pytest.fixture
def copied(main_grid, tmp_path):
    shutil.copytree(main_grid.root, tmp_path / "root")
    return tmp_path / "root"


def edit(root, cell_id, **changes):
    """Change the result of the cell whose id starts so; None deletes the cell."""
    (path, cell), = ((path, cell) for path in (root / "cells").glob("*.json")
                     if (cell := json.loads(path.read_text()))["result"]["cell_id"].startswith(cell_id))
    metrics = changes.pop("official_metrics", {})
    cell["result"].update(changes)
    cell["result"]["official_metrics"].update(metrics)
    path.write_text(json.dumps(cell))
    return path


def test_a_complete_official_run_is_scored_under_the_benchmarks_name(bench, main_grid, platform, tmp_path):
    done, record = bench.score(main_grid.root, tmp_path / "out")
    assert done.returncode == 0, done.stderr
    assert record["name"] == {"robocasa365": "MAIL-Bench score", "libero": "MAIL-Bench LIBERO score"}[platform]
    assert (record["official"], record["not_official_because"]) == (True, [])
    assert (record["S_U"], record["S_MAIL"]) == pytest.approx((S_U, S_MAIL), abs=1e-15)
    assert f"\n{record['name']}: S_U 0.3000, S_MAIL 0.3750\n" in done.stdout
    assert done.stdout.startswith({"robocasa365": "RoboCasa365", "libero": "LIBERO"}[platform] + ", main grid: ")
    assert re.search(r" 2/2 +0/0/0 +2/2/2 +0/0/0 +0\.400 +0\.400\n", done.stdout)
    assert re.search(r" 1/2 +0/0/0 +1/1/1 +0/0/0 +0\.200 +0\.350\n", done.stdout)
    whole, half = sorted(record["tasks"], key=lambda task: -task["healthy_successes"])
    for task, solved in ((whole, 2), (half, 1)):
        assert (task["scenes"], task["healthy_successes"]) == (2, solved)
        assert task["successes"] == {name: solved if name.startswith("agentview") else 0 for name in CONDITIONS}
    assert record["grid"] == {"fault_mode": "hard_missing", "onsets": [0.3, 0.45, 0.6], "lengths_ms": [],
                              "available_rate": None}
    assert (record["cells_that_raised"], record["cells_without_fault_exposure"]) == ({"healthy": {}, "fault": {}}, 0)
    # A solved fault rollout ends at its scene's healthy step.
    assert record["completion_steps"] == {"pairs": 9, "median_delay": 0.0, "median_relative_delay": 0.0}
    faults = [result for result in cells(main_grid.root).values() if result["clean_or_fault"] == "fault"]
    assert record["fault_exposure_medians"] == {field: median(result[field] for result in faults) for field in EXPOSURE}
    assert record["evaluation_scenes_used"] == "none" and record["one_checkpoint_per_suite"] is False
    assert record["benchmark_version"] == __version__
    if platform == "libero":
        assert {name: round(suite["S_U"], 12) for name, suite in record["suites"].items()} == {
            "libero_spatial": 0.4, "libero_10": 0.2}
    with gzip.open(tmp_path / "out" / "cells.jsonl.gz", "rt") as lines:
        rows = [json.loads(line) for line in lines]
    with gzip.open(ROOT / "results" / platform / "pi05" / "cells.jsonl.gz", "rt") as lines:
        assert rows[0].keys() == json.loads(next(lines)).keys()
    assert (tmp_path / "out" / "cells.jsonl.gz").read_bytes()[4:8] == bytes(4)            # no time of writing
    assert {row["cell_id"] for row in rows} == cells(main_grid.root).keys()
    for row in rows:
        result = cells(main_grid.root)[row["cell_id"]]
        assert row["success"] is result["success_or_valid"]
        assert all(row[name] == result[name] for name in ("onset_step", "realized_onset_step", *EXPOSURE))
    assert bench.command("scripts/verify_results.py", tmp_path / "out").returncode == 0


def test_the_scores_of_a_track_and_of_one_libero_suite(bench, main_grids, tmp_path):
    with PolicyServer("robocasa365") as server:
        assert bench.run("robocasa365", tmp_path / "burst", server, *OFFICIAL, "--track", "burst", "--healthy-from",
                         main_grids["robocasa365"].root).returncode == 0
    done, record = bench.score(tmp_path / "burst", tmp_path / "out")
    assert done.returncode == 0, done.stderr
    assert (record["name"], record["official"], record["track"]) == ("MAIL-Bench burst score", True, "burst")
    assert list(record["tasks"][0]["successes"])[:3] == [f"wrist_missing@{ms}ms" for ms in (300, 500, 1000)]
    seen = [1 - r["faulted_observations_consumed"] / r["post_onset_query_count"]
            for r in cells(tmp_path / "burst").values() if r["clean_or_fault"] == "fault"]
    assert record["query_visibility"] == pytest.approx(sum(seen) / len(seen)) and 0 < record["query_visibility"] < 1
    # Both scores, from the cells.
    assert bench.command("scripts/verify_results.py", tmp_path / "out").returncode == 0
    # The healthy phase stays the main grid's, byte for byte.
    shared = json.loads((tmp_path / "burst" / "healthy_source.json").read_text())["healthy_cells"][0]["file"]
    cell = json.loads((tmp_path / "burst" / shared).read_text())
    (tmp_path / "burst" / shared).write_text(json.dumps(cell))
    done, _ = bench.score(tmp_path / "burst", tmp_path / "out")
    assert f"{shared}: missing or changed since it was shared" in done.stderr

    with PolicyServer("libero", libero_suite="libero_10") as server:
        assert "give --suite libero_10" in bench.run("libero", tmp_path / "suite", server, *OFFICIAL).stderr
        assert bench.run("libero", tmp_path / "suite", server, *OFFICIAL, "--suite", "libero_10").returncode == 0
    done, record = bench.score(tmp_path / "suite", tmp_path / "out")
    assert (record["name"], record["suite"]) == ("MAIL-Bench LIBERO libero_10 score", "libero_10")
    assert (record["official"], record["one_checkpoint_per_suite"]) == (True, True)
    assert [task["task"] for task in record["tasks"]] == ["libero_10_00"]


def test_an_experiment_is_scored_on_the_grid_it_ran(bench, tmp_path):
    root = tmp_path / "root"
    with PolicyServer("robocasa365") as server:
        assert bench.run("robocasa365", root, server, "--tasks", "OpenDrawer", "--track", "stale", "--onsets", 0.6, 0.9,
                         "--length-ms", 100, 750).returncode == 0
    done, record = bench.score(root, tmp_path / "out", "--intervals")
    assert done.returncode == 0, done.stderr
    assert (record["name"], record["official"]) == ("experiment", False)
    assert "it was run without --official" in record["not_official_because"]
    task, = record["tasks"]
    assert list(task["successes"])[:4] == [f"wrist_missing@{at}" for at in (
        "0.60/100ms", "0.60/750ms", "0.90/100ms", "0.90/750ms")]
    # The policy fails only while 15 steps of history do not exist yet.
    assert task["healthy_successes"] == 2 and set(task["successes"].values()) == {2}
    assert (record["S_U"], record["S_MAIL"]) == (1.0, 1.0)
    assert record["intervals"]["S_U"] == [1.0, 1.0] and len(record["intervals"]["conditions"]) == 12
    assert "RoboCasa365, stale track: " in done.stdout and "failing at 0.60/100ms, 0.60/750ms, 0.90/1" in done.stdout
    assert "experiment: S_U 1.0000 [1.0000, 1.0000], S_MAIL 1.0000 [1.0000, 1.0000]\n" in done.stdout


@pytest.mark.parametrize("args, reasons", [(OFFICIAL, []), (
    ("--tasks", "libero_10_00", "--track", "burst", "--available-rate", 0.25, "--length-ms", 100),
    ["it was run without --official"])])
def test_a_run_of_an_earlier_release_is_scored_as_it_was_run(bench, args, reasons, tmp_path):
    root = tmp_path / "root"
    with PolicyServer("libero") as server:
        assert bench.run("libero", root, server, *args).returncode == 0
    now = bench.score(root, tmp_path / "now")[1]
    # Its binding did not say what the run was; its certificates did.
    written = json.loads((root / "run_binding.json").read_text())
    run = written["binding"].pop("run")
    written["binding"]["schema"] = 2
    digest = binding_digest(written["binding"])
    (root / "run_binding.json").write_text(json.dumps(written))
    for path in (root / "cells").glob("*.json"):
        cell = json.loads(path.read_text())
        cell["result"]["run_binding_sha256"] = digest
        path.write_text(json.dumps(cell))
    path = next(root.glob("certificate*"))
    certificate = json.loads(path.read_text())
    certificate["runtime"].update(run_binding_sha256=digest, track=None)
    certificate.update(fault_definition={"available_rate": run["available_rate"]}, cohort_specification={
        "suite": run["suite"], "tasks": run["tasks"], "episode_indices": run["episodes"]})
    path.write_text(json.dumps(certificate))
    done, record = bench.score(root, tmp_path / "earlier")
    assert done.returncode == 0, done.stderr
    assert record == now and record["not_official_because"] == reasons


def test_weights_in_one_file_are_pinned_by_their_own_digest(bench, tmp_path):
    args = [("--checkpoint-sha256" if arg == "--inventory-sha256" else arg) for arg in OFFICIAL]
    with PolicyServer("libero", inventory_sha256=None, checkpoint_sha256=DIGEST) as server:
        assert "checkpoint_sha256" not in bench.run("libero", tmp_path / "root", server, *args).stderr
    done, record = bench.score(tmp_path / "root", tmp_path / "out")
    assert done.returncode == 0 and record["official"] and record["measurement_identity"]["checkpoint_hash"] == DIGEST


def test_a_policy_that_solves_nothing_scores_zero_and_the_record_says_why(bench, platform, tmp_path):
    with PolicyServer(platform, blind=True) as server:
        assert bench.run(platform, tmp_path / "root", server).returncode == 0
    done, record = bench.score(tmp_path / "root", tmp_path / "out")
    assert done.returncode == 0, done.stderr
    assert (record["S_U"], record["S_MAIL"], record["name"]) == (0.0, 0.0, "experiment")
    assert any("solves no scene healthy" in reason for reason in record["not_official_because"])


def test_a_run_without_its_fault_phase_has_no_score_yet(bench, platform, tmp_path):
    task = list(SCENES[platform])[0][0]
    with PolicyServer(platform) as server:
        assert bench.run(platform, tmp_path / "root", server, "--tasks", task, "--phase", "healthy").returncode == 0
    done, _ = bench.score(tmp_path / "root", tmp_path / "out")
    solved = sum(bool(step) for (name, _), step in SCENES[platform].items() if name == task)
    assert done.returncode == 1 and done.stderr.count("\n") == 1
    assert f"no fault cell to score yet: 2 of 2 healthy cells are run, {solved} of them solved" in done.stderr


#: Without this cell, its condition is solved on one of two scenes.
WON = {"robocasa365": "OpenDrawer|ep0|hard_missing|miss=robot0_agentview_left+robot0_agentview_right|onset=0.3",
       "libero": "libero_spatial_00|ep0|hard_missing|miss=agentview|onset=0.3"}


def beside(root, cell_id, old, new):
    """Put a copy of a cell beside it, under an id in which ``old`` is ``new``."""
    path = edit(root, cell_id)
    (path.parent / "another.json").write_text(path.read_text().replace(old, new))


def certify(root, **changes):
    path = next(root.glob("certificate*"))
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def scene(platform, *, solved=True):
    return next(f"{task}|ep{episode}|" for (task, episode), step in SCENES[platform].items() if bool(step) is solved)


@pytest.mark.parametrize("change, said", [
    (lambda root, p: edit(root, scene(p) + "healthy").unlink(), "1 of 4 healthy cells are missing"),
    (lambda root, p: edit(root, WON[p]).unlink(), "1 of 27 fault cells are missing"),
    (lambda root, p: edit(root, scene(p) + "healthy", success_or_valid=False),
     "9 fault cells are of scenes that are not"),
    (lambda root, p: edit(root, scene(p) + "healthy", action_execution_count=39), "9 onsets are not the healthy"),
    (lambda root, p: edit(root, scene(p) + "healthy", policy_seed=1), "1 cells hold a seed that is not the scene's"),
    (lambda root, p: edit(root, scene(p) + "healthy", environment_seed=1),
     "1 cells hold a seed that is not the scene's"),
    (lambda root, p: (root / "healthy_source").mkdir(), "the healthy phase is shared from another run root"),
    (lambda root, p: edit(root, scene(p) + "healthy", official_metrics={"scene_identity": "0" * 64}),
     "1 cells hold a scene that is not the published one"),
    (lambda root, p: edit(root, scene(p) + "hard_missing|miss=robot0_eye_in_hand|onset=0.3", realized_onset_step=None),
     "1 cells hold a valid verdict without a faulted observation"),
    (lambda root, p: edit(root, scene(p) + "healthy", invalid_reason="protocol_error"),
     "1 cells hold an error's reason without the error"),
    (lambda root, p: edit(root, scene(p) + "healthy", run_binding_sha256="0" * 64), "carry another run binding"),
    (lambda root, p: edit(root, scene(p, solved=False) + "healthy", error_type="RuntimeError",
                          invalid_reason="simulator_exception"),
     "1 cells raised (run.py --retry-invalid runs them again)"),
    (lambda root, p: next(root.glob("certificate*")).unlink(), "no certificate of the fault phase"),
    (lambda root, p: edit(root, scene(p) + "hard_missing|miss=robot0_eye_in_hand|onset=0.3", fault_seed=1),
     "1 cells hold a seed that is not the scene's"),
    (lambda root, p: beside(root, scene(p) + "hard_missing|miss=robot0_eye_in_hand|onset=0.3", "onset=0.3|",
                            "onset=0.35|"), "1 cells are of another grid"),
    (lambda root, p: certify(root, protocol_version="another"), "is of another protocol"),
    (lambda root, p: certify(root, measurement_identity={}), "is of other weights, another method or configuration"),
    (lambda root, p: edit(root, scene(p) + "hard_missing|miss=robot0_eye_in_hand|onset=0.3", error_type="TimeoutError",
                          invalid_reason="policy_timeout", fault_cell_valid=False), "1 cells raised"),
])
def test_an_official_run_that_fails_a_check_is_named_and_scored_only_as_an_experiment(
        bench, platform, copied, change, said, tmp_path):
    change(copied, platform)
    done, _ = bench.score(copied, tmp_path / "out")
    assert done.returncode == 1 and done.stderr.count("\n") == 1 and not (tmp_path / "out").exists()
    assert "this --official run is not official: " in done.stderr and said in done.stderr
    done, record = bench.score(copied, tmp_path / "out", "--allow-experiment")
    assert done.returncode == 0, done.stderr
    assert (record["name"], record["official"]) == ("experiment", False)
    assert any(said in reason for reason in record["not_official_because"])
    # A missing, raised or foreign cell counts for nothing, in the second implementation too.
    assert bench.command("scripts/verify_results.py", tmp_path / "out").returncode == 0


def test_a_cell_that_raised_is_a_failure_and_one_the_fault_never_reached_counts_by_its_outcome(
        bench, main_grid, platform, copied, tmp_path):
    won = scene(platform) + "hard_missing|miss=" + ("robot0_agentview_left+robot0_agentview_right" if platform ==
                                                    "robocasa365" else "agentview") + "|onset="
    edit(copied, won + "0.3", error_type="NonFiniteAction", invalid_reason="invalid_action_nonfinite",
         fault_cell_valid=False)
    edit(copied, won + "0.45", fault_cell_valid=False, faulted_observations_consumed=0, realized_onset_step=None)
    done, record = bench.score(copied, tmp_path / "out")
    # Neither keeps a run from being official: the first is the policy's own failure.
    assert done.returncode == 0, done.stderr
    assert record["cells_that_raised"] == {"healthy": {}, "fault": {"invalid_action_nonfinite": 1}}
    assert "\n  1 fault cells raised: invalid_action_nonfinite\n" in done.stdout
    assert record["cells_without_fault_exposure"] == 1
    before = bench.score(main_grid.root, tmp_path / "before")[1]
    changed = [(then["task"], name) for then, now in zip(before["tasks"], record["tasks"])
               for name in CONDITIONS if then["successes"][name] != now["successes"][name]]
    assert changed == [(scene(platform).split("|")[0], "agentview_missing@0.30")]
    with gzip.open(tmp_path / "out" / "cells.jsonl.gz", "rt") as lines:
        reasons = {row["cell_id"]: row["invalid_reason"] for row in map(json.loads, lines) if row["invalid_reason"]}
    assert sorted(reasons.values()) == ["invalid_action_nonfinite", "no_fault_exposure"]


def test_the_declared_use_of_the_frozen_scenes_decides_on_robocasa365_alone(bench, copied, tmp_path, platform):
    args = [("tuning" if arg == "none" else arg) for arg in OFFICIAL]
    if platform == "libero":
        with PolicyServer("libero") as server:
            assert bench.run("libero", tmp_path / "tuned", server, *args).returncode == 0
        record = bench.score(tmp_path / "tuned", tmp_path / "out")[1]
        assert (record["official"], record["evaluation_scenes_used"]) == (True, "tuning")
        return
    # A stopped run has no certificate yet; the use it declared is on record.
    for certificate in copied.glob("certificate*.json"):
        certificate.unlink()
    assert "evaluation-scenes-used" not in bench.score(copied, tmp_path / "out")[0].stderr
    written = json.loads((copied / "run_binding.json").read_text())
    written["binding"]["run"]["evaluation_scenes_used"] = "tuning"          # run.py refuses to start such a run
    (copied / "run_binding.json").write_text(json.dumps(written))
    assert "on RoboCasa365 --evaluation-scenes-used has to be none, and is tuning" in bench.score(
        copied, tmp_path / "out")[0].stderr


def test_a_healthy_cell_that_raised_is_not_solved_whatever_it_says(bench, main_grid, platform, copied, tmp_path):
    edit(copied, scene(platform) + "healthy", error_type="RuntimeError", invalid_reason="simulator_exception")
    done, record = bench.score(copied, tmp_path / "out", "--allow-experiment")
    before = bench.score(main_grid.root, tmp_path / "before")[1]
    assert [sum(task["healthy_successes"] for task in of["tasks"]) for of in (before, record)] == [3, 2]
    assert bench.command("scripts/verify_results.py", tmp_path / "out").returncode == 0


def test_a_cell_outside_the_run_is_in_neither_the_record_nor_the_export(bench, tmp_path):
    root = tmp_path / "root"
    with PolicyServer("robocasa365") as server:
        for episodes in ((0,), (0, 1)):
            assert bench.run("robocasa365", tmp_path / str(len(episodes)), server, "--tasks", "OpenDrawer", "--onsets",
                             0.5, "--episodes", *episodes).returncode == 0
    shutil.copytree(tmp_path / "1", root)
    for path in (tmp_path / "2" / "cells").iterdir():
        if not (root / "cells" / path.name).exists():
            shutil.copy(path, root / "cells")
    done, record = bench.score(root, tmp_path / "out")
    assert "4 cells are of another grid" in record["not_official_because"] and record["tasks"][0]["scenes"] == 1
    assert bench.command("scripts/verify_results.py", tmp_path / "out").returncode == 0


def test_a_root_without_a_binding_lost_it_or_is_of_an_earlier_release(bench, copied, platform, tmp_path):
    (copied / "run_binding.json").unlink()
    said = bench.score(copied, tmp_path / "out")[0].stderr
    assert "no run_binding.json: copy it along with the cells, which name it" in said and "another run" not in said
    with PolicyServer(platform) as server:
        assert "holds cells without their run_binding.json: copy it along with them, or start a new run root" in (
            bench.run(platform, copied, server, *OFFICIAL).stderr)
    for path in (copied / "cells").glob("*.json"):
        cell = json.loads(path.read_text())
        del cell["result"]["run_binding_sha256"]
        path.write_text(json.dumps(cell))
    assert "no run_binding.json: the cells of MAIL-Bench 1.0.0, or of no one run" in bench.score(
        copied, tmp_path / "out")[0].stderr


def test_a_damaged_cell_or_certificate_is_made_again_as_it_says(bench, copied, platform, tmp_path):
    cell = edit(copied, scene(platform) + "hard_missing|miss=robot0_eye_in_hand|onset=0.3")
    certificate = next(copied.glob("certificate*.json"))
    for path, said in ((cell, "move it aside, and a resume runs it again; a healthy cell goes with the fault cells"),
                       (certificate, f"the run command of {copied} writes it again")):
        path.write_text(path.read_text()[:100])
        done, _ = bench.score(copied, tmp_path / "out")
        assert done.returncode == 1 and f"{path.name} cannot be read (JSONDecodeError" in done.stderr
        assert said in done.stderr and "new run root" not in done.stderr
        if path == cell:
            path.rename(tmp_path / "aside")
        with PolicyServer(platform) as server:
            assert bench.run(platform, copied, server, *OFFICIAL).returncode == 0
            assert len(server.rollouts()) == (path == cell)
        assert bench.score(copied, tmp_path / "out")[1]["official"]


def test_a_certificate_that_was_lost_is_written_again_as_it_says(bench, tmp_path):
    root = tmp_path / "root"
    with PolicyServer("libero") as server:
        for phase in ("healthy", "fault"):
            assert bench.run("libero", root, server, *OFFICIAL, "--phase", phase).returncode == 0
        (root / "certificate_healthy_worker0.json").unlink()
        assert "no certificate of the healthy phase: a worker has not finished it (the run command with --phase healt" in (
            bench.score(root, tmp_path / "out")[0].stderr)
        assert bench.run("libero", root, server, *OFFICIAL, "--phase", "healthy").returncode == 0
    assert bench.score(root, tmp_path / "out")[1]["official"]


def test_a_cell_that_is_moved_away_while_the_root_is_read_is_passed_over(copied, monkeypatch):
    gone = next((copied / "cells").glob("*.json"))
    monkeypatch.setattr(scoring_cells, "read_record", lambda path: None if path == gone else read_record(path))
    assert len(scoring_cells.read_cells(copied)) == len(list((copied / "cells").glob("*.json"))) - 1
    # --retry-invalid of two workers, too.
    monkeypatch.setattr(run_io, "read_record", lambda path: None if path == gone else read_record(path))
    assert cellerrors.retry_invalid(copied, SCENES["robocasa365"], "all")[0] == 0


def test_a_file_that_holds_another_kind_of_value_is_said_in_one_line(bench, copied, tmp_path):
    path = next(copied.glob("certificate*.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "runtime": "text"}))
    done, _ = bench.score(copied, tmp_path / "out")
    assert done.returncode == 1 and done.stderr.count("\n") == 1 and "(AttributeError: " in done.stderr


def test_a_root_that_holds_no_one_run(bench, main_grids, copied, platform, tmp_path):
    path = edit(copied, scene(platform) + "healthy")
    refusals = []
    for name, text in (("again.json", path.read_text()), ("torn.json", "{"), ("other.json", '{"result": {}}'),
                       ("method.json", path.read_text().replace("d" * 64, "e" * 64))):
        (copied / "cells" / name).write_text(text)
        done, _ = bench.score(copied, tmp_path / "out")
        assert done.returncode == 1 and done.stderr.count("\n") == 1
        refusals.append(done.stderr)
        (copied / "cells" / name).unlink()
    for refusal, said in zip(refusals, ("it holds two cells of", "cannot be read (JSONDecodeError",
                                        "is not a cell: move it", "its cells are of 2 measurements")):
        assert said in refusal
    (copied / "cells" / "link.json").symlink_to(path)
    assert "holds symbolic links" in bench.score(copied, tmp_path / "out")[0].stderr
    empty = bench.score(tmp_path, tmp_path / "out")[0]
    assert empty.stderr == f"score.py: {tmp_path}: no cells under {tmp_path / 'cells'}\n"


def test_the_completion_delay_is_the_median_over_the_pairs_that_both_succeed(bench, platform, copied, tmp_path):
    held, shares = cells(copied), []
    won = [name for name, result in held.items() if result["clean_or_fault"] == "fault" and result["success_or_valid"]]
    for later, name in enumerate(won, start=1):
        alone = held[name.split("|hard")[0] + "|healthy|miss=none|onset=0|dur=end"]["action_execution_count"]
        edit(copied, name, action_execution_count=alone + later)
        shares.append(later / alone)
    record = bench.score(copied, tmp_path / "out")[1]
    assert record["completion_steps"] == {"pairs": 9, "median_delay": 5.0, "median_relative_delay": median(shares)}


def test_the_arithmetic():
    # Of four scenes two are solved healthy: U = 1/4 and 2/4, M = 1/2 and 1.
    assert task_scores(4, 2, [1, 2]) == {"S_U": (0.5 + 0.25 + 0.5) / 3, "S_MAIL": (0.5 + 0.5 + 1.0) / 3}
    assert task_scores(4, 0, [0, 0]) == {"S_U": 0.0, "S_MAIL": 0.0}
    # Left to right, where Python 3.12's sum compensates.
    assert ordered_sum([1e16, 1.0, -1e16]) == 0.0
