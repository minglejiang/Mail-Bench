"""The published results, and the scripts that read results."""

import ast
from fractions import Fraction
import gzip
import json
import math
import re
import shutil

import pytest

from mail_bench.scenes.suite import TRACKS, libero_suites
from mail_bench.scoring.score import mean

from bench import ROOT, PolicyServer, load_script

RESULTS = ROOT / "results"
RUNS = sorted(path.parent for path in RESULTS.glob("*/*/score.json"))
leaderboard = load_script("build_leaderboard")
#: The paired 95 % intervals of two differences in S_U.
INTERVALS = {"robocasa365/groot15": [-0.0047777777777777974, 0.025555555555555554],
             "libero/groot15_libero_10": [-0.017000000000000015, 0.04702499999999973]}


def python(bench, script, *args):
    """A script of this checkout, as a process."""
    return bench.command(ROOT / "scripts" / script, *args)


@pytest.fixture
def result(tmp_path):
    """A copy of a published result to change."""
    shutil.copytree(RESULTS / "libero" / "pi05", tmp_path / "result")
    return tmp_path / "result"


def rewrite(directory, change):
    """Change a result's cells row by row; None leaves one out."""
    with gzip.open(directory / "cells.jsonl.gz", "rt") as lines:
        rows = [changed for row in map(json.loads, lines) if (changed := change(row)) is not None]
    with gzip.open(directory / "cells.jsonl.gz", "wt") as lines:
        lines.writelines(json.dumps(row) + "\n" for row in rows)


# ---------------------------------------------------------------------------- what is published
def test_every_published_score_is_computed_again_from_its_cells(bench):
    done = python(bench, "verify_results.py")
    assert done.returncode == 0, done.stdout
    assert len(RUNS) == 15 and [line[:5] for line in done.stdout.splitlines()[:-1]] == ["ok   "] * 15


def published_rows():
    """The rows of results/README.md's tables, from the records."""
    grids = {(grid["platform"], grid["track"]): grid for grid in leaderboard.build((run, None) for run in RUNS)}
    shown = leaderboard.shown

    def columns(tasks):
        """The success rate over the scenes solved healthy, for each state at its three onsets."""
        return [mean(task["successes"][name] / task["healthy_successes"] if task["healthy_successes"] else 0.0
                     for task in tasks) for name in tasks[0]["successes"]]

    def row(first, entry, rates):
        cells = " | ".join(" / ".join(shown(rate) for rate in rates[i:i + 3]) for i in (0, 3, 6))
        return (f"| {first}{entry['label']} | {shown(entry['H'])} | {cells} | {shown(entry['S_MAIL'])} | "
                f"**{shown(entry['S_U_exact'])}** |")

    for entry in grids["robocasa365", None]["rankings"]["atomic_seen"]:
        yield row("", entry, columns(entry["tasks"]))
    of_suites = {}
    for name, entries in grids["libero", None]["rankings"].items():
        for entry in entries:
            of_suites.setdefault(entry["label"], []).append(columns(entry["tasks"]))
            yield row(f"`{name}` | ", entry, columns(entry["tasks"]))
    for entry in grids["libero", None]["average"]:
        yield row("Average | ", entry, [mean(rates) for rates in zip(*of_suites[entry["label"]])])
    for track in TRACKS:
        libero = grids["libero", track]
        entries = [*(entries[0] for entries in grids["robocasa365", track]["rankings"].values()),
                   *(entries[0] for entries in libero["rankings"].values()), *libero["average"]]
        scores = " | ".join(f"{shown(entry['S_MAIL'])} / **{shown(entry['S_U_exact'])}**" for entry in entries)
        yield f"| `{track}` | {scores} |"


def test_the_tables_of_the_results_page_are_the_records():
    text = (RESULTS / "README.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if re.search(r"\d\.\d{3}", line)]
    assert rows == list(published_rows())


def test_the_per_task_page_and_the_digests_are_the_generators(bench, tmp_path):
    done = python(bench, "build_leaderboard.py", "--out", tmp_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "per_task.md").read_text() == (RESULTS / "per_task.md").read_text()
    listed = {line.split(maxsplit=1)[1] for line in (RESULTS / "SHA256SUMS").read_text().splitlines()}
    held = {path.relative_to(RESULTS).as_posix() for path in RESULTS.rglob("*") if path.is_file()}
    assert listed == held - {"SHA256SUMS"}


# ---------------------------------------------------------------------------- verify_results.py
@pytest.mark.parametrize("change", [
    lambda row: {**row, "success": not row["success"]} if row["cell_id"].startswith("libero_goal_00|ep3|hard") else row,
    lambda row: {**row, "error_type": "E"} if row["cell_id"].startswith("libero_goal_00|ep3|healthy") else row,
    lambda row: None if row["cell_id"].startswith("libero_goal_00|") else row])
def test_a_record_that_is_not_its_cells_is_found(bench, result, change):
    assert python(bench, "verify_results.py", result).returncode == 0
    rewrite(result, change)
    done = python(bench, "verify_results.py", result)
    assert done.returncode == 1 and done.stdout.startswith("WRONG") and "the record says" in done.stdout


@pytest.mark.parametrize("healthy", [True, False])
def test_an_official_result_that_lacks_cells_is_found(bench, result, healthy):
    """The scores alone do not show it: a missing cell counts as a failure."""
    left_out = []

    def without_one_failure(row):
        if not left_out and (row["fault_mode"] == "healthy") is healthy and not row["success"]:
            left_out.append(row)
            return None
        return row

    rewrite(result, without_one_failure)
    done = python(bench, "verify_results.py", result)
    assert done.returncode == 1 and done.stdout.splitlines()[1:] == [
        f"      an official result holds every cell; {healthy:d} healthy and {not healthy:d} fault cells are missing"]
    if healthy:
        return
    # An unfinished run is no lower score.
    done = python(bench, "compare_results.py", result, RESULTS / "libero" / "pi05")
    assert done.returncode == 1 and f"{result}: 1 fault cells of scenes solved healthy are missing" in done.stderr
    record = json.loads((result / "score.json").read_text())
    (result / "score.json").write_text(json.dumps({**record, "official": False}))
    assert python(bench, "verify_results.py", result).returncode == 0


def test_the_systems_python_reads_the_command_that_needs_no_install():
    ast.parse((ROOT / "scripts" / "verify_results.py").read_text(encoding="utf-8"), feature_version=(3, 7))


def test_a_score_that_differs_in_its_last_place_is_found(bench, result):
    record = json.loads((result / "score.json").read_text())
    record["S_U"] = math.nextafter(record["S_U"], 1)
    (result / "score.json").write_text(json.dumps(record))
    done = python(bench, "verify_results.py", result)
    assert done.returncode == 1 and "S_U: the record says" in done.stdout


def test_a_published_file_that_was_changed_or_lost_is_found(bench, tmp_path):
    for name in ("scripts/verify_results.py", "results/libero/pi05/score.json", "results/libero/pi05/cells.jsonl.gz",
                 "results/README.md", "results/per_task.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    listed = [line for line in (RESULTS / "SHA256SUMS").read_text().splitlines(keepends=True)
              if (tmp_path / "results" / line.split()[1]).is_file()]
    (tmp_path / "results" / "SHA256SUMS").write_text("".join(listed))
    assert len(listed) == 4 and bench.command(tmp_path / "scripts" / "verify_results.py").returncode == 0
    (tmp_path / "results" / "README.md").write_text("changed")
    (tmp_path / "results" / "per_task.md").unlink()
    done = bench.command(tmp_path / "scripts" / "verify_results.py")
    assert done.returncode == 1 and done.stderr == ""
    assert [line.split("/")[-1] for line in done.stdout.splitlines()[:2]] == [
        "README.md is not the published file", "per_task.md is not the published file"]


def test_what_is_no_result_is_said_in_one_line(bench, result):
    record = (result / "score.json").read_text()
    for text, said in (("{}", "KeyError"), ('{"tasks": []}', "Error"), ("[]", "TypeError"), ("{", "JSONDecodeError"),
                       (record, "BadGzipFile")):
        (result / "score.json").write_text(text)
        if text == record:
            (result / "cells.jsonl.gz").write_bytes(b"cut")
        for script, args in (("verify_results.py", (result,)), ("compare_results.py", (result, RUNS[0])),
                             ("build_leaderboard.py", ("--add", f"mine={result}", "--out", result))):
            if text != record or script != "build_leaderboard.py":              # which reads the record alone
                done = python(bench, script, *args)
                assert done.returncode == 1 and done.stderr.count("\n") == 1, done.stderr
                assert f"{result}: not a result (" in done.stderr and said in done.stderr
    (result / "cells.jsonl.gz").write_bytes(gzip.compress(b"")[:10] + b"\xff" * 20)
    for script, args in (("verify_results.py", (result,)), ("compare_results.py", (result, RUNS[0]))):
        done = python(bench, script, *args)
        assert done.stderr.count("\n") == 1 and f"{result}: not a result (error: " in done.stderr, done.stderr
    with gzip.open(result / "cells.jsonl.gz", "wt"):
        pass
    assert "not a result (ZeroDivisionError" in python(bench, "verify_results.py", result).stderr


def test_a_success_counts_on_a_scene_solved_healthy_by_a_rollout_that_did_not_raise():
    def cell(episode, state="healthy", success=True, error=None, duration="end"):
        return {"task": "t", "episode_index": episode, "fault_mode": "hard_missing" if state != "healthy" else state,
                "state": state, "onset_fraction": 0.3 if state != "healthy" else 0.0, "parameter": None,
                "duration": duration, "success": success, "error_type": error}

    found = load_script("verify_results").recompute([
        cell(0), cell(1, success=False), cell(2), cell(0, "wrist_missing"), cell(1, "wrist_missing"),
        cell(2, "wrist_missing", error="E"), cell(0, "agentview_missing", duration="0.5")],
        {"fault_mode": "hard_missing", "onsets": [0.3], "lengths_ms": []}, 4)
    task, = found["tasks"]
    assert task["healthy_successes"] == 2 and list(task["successes"].values()) == [1, 0, 0]
    assert (task["S_U"], task["S_MAIL"]) == ((0.5 + 0.25) / 4, (0.5 + 0.5) / 4)


def test_the_second_implementation_shares_no_code_with_the_first():
    text = (ROOT / "scripts" / "verify_results.py").read_text()
    imported = re.findall(r"^\s*(?:from|import) (\w+)", text, re.M)
    assert set(imported) == {"__future__", "argparse", "gzip", "hashlib", "json", "pathlib", "typing", "zlib"}


# ---------------------------------------------------------------------------- compare_results.py
def test_a_comparison_is_the_difference_of_the_records_with_paired_intervals(bench, tmp_path):
    for a, b in (("robocasa365/groot15", "robocasa365/pi05"), ("libero/groot15_libero_10", "libero/pi05")):
        done = python(bench, "compare_results.py", RESULTS / a, RESULTS / b, "--out", tmp_path / "c.json")
        assert done.returncode == 0, done.stderr
        found = json.loads((tmp_path / "c.json").read_text())
        records = [json.loads((RESULTS / name / "score.json").read_text()) for name in (a, b)]
        tasks = [{task["task"]: task for task in record["tasks"]} for record in records]
        assert found["tasks"].keys() == tasks[0].keys() & tasks[1].keys()
        for score in ("S_U", "S_MAIL"):
            sides = [mean(side[task][score] for task in found["tasks"]) for side in tasks]
            entry = found[score]
            assert re.search(rf"^{score} +A {sides[0]:.4f}  B {sides[1]:.4f}  A - B ", done.stdout, re.M)
            assert (entry["a"], entry["b"], entry["difference"]) == pytest.approx((*sides, sides[0] - sides[1]))
            assert entry["interval"][0] < entry["difference"] < entry["interval"][1]
        assert len(found["conditions"]) == 9
        for name, entry in found["conditions"].items():
            for kind, of in (("U", "scenes"), ("M", "healthy_successes")):
                shares = [mean(side[task]["successes"][name] / (side[task][of] or 1) for task in found["tasks"])
                          for side in tasks]
                assert (entry[kind]["a"], entry[kind]["b"]) == pytest.approx(shares)
            of_all, of_solved = (re.escape(f"{entry[kind]['difference']:+.3f} [") for kind in "UM")
            assert re.search(rf"^{name} +{of_all}.*\] +{of_solved}", done.stdout, re.M), (name, done.stdout)
        assert found["S_U"]["interval"] == pytest.approx(INTERVALS[a], abs=1e-12)
    # A track against itself: no difference at all.
    burst = RESULTS / "libero" / "pi05_burst"
    done = python(bench, "compare_results.py", burst, burst, "--out", tmp_path / "c.json")
    assert done.returncode == 0 and "wrist_missing@300ms" in done.stdout
    found, record = json.loads((tmp_path / "c.json").read_text()), json.loads((burst / "score.json").read_text())
    assert found["S_U"]["interval"] == [0.0, 0.0]
    # Two results on several of LIBERO's suites are compared on each.
    assert list(found["suites"]) == list(libero_suites()) and "\nsuites " in done.stdout
    for name, scores in record["suites"].items():
        assert {score: found["suites"][name][score]["a"] for score in scores} == pytest.approx(scores)


def test_results_in_part_are_compared_on_the_scenes_that_both_hold(bench, result, tmp_path):
    whole, parts = RESULTS / "libero" / "pi05", {}
    for name, scenes in (("two", (2, 3)), ("one", (3,)), ("others", (0, 1))):
        parts[name] = shutil.copytree(result, tmp_path / name)
        rewrite(parts[name], lambda row: row if row["episode_index"] in scenes and row["task"].startswith(
            "libero_goal_0") else None)

    def compared(a, b):
        done = python(bench, "compare_results.py", a, b, "--out", tmp_path / "c.json")
        assert done.returncode == 0, done.stderr
        return done.stdout, json.loads((tmp_path / "c.json").read_text())

    with gzip.open(whole / "cells.jsonl.gz", "rt") as lines:
        won = [row for row in map(json.loads, lines) if row["task"].startswith("libero_goal_0")
               and row["episode_index"] in (2, 3) and row["success"]]
    shown, found = compared(parts["two"], whole)
    assert "\n10 tasks, the 2 scenes that both hold\n" in shown and found["scenes"] == [2, 3]
    assert found["S_U"]["a"] == found["S_U"]["b"] == pytest.approx(len(won) / (10 * 2 * 10))
    shown, found = compared(parts["two"], parts["one"])
    assert "\n10 tasks, the 1 scenes that both hold\n" in shown and found["scenes"] == [3]
    shown, found = compared(parts["two"], parts["two"])
    assert "\n10 tasks of 2 scenes\n" in shown and "scenes" not in found
    done = python(bench, "compare_results.py", parts["two"], parts["others"])
    assert done.returncode == 1 and done.stderr == (
        "no scene is held by both results in every task: of libero_goal_00, A holds [2, 3] and B [0, 1]\n")


def test_an_experiment_on_a_later_scene_compares_as_its_record_says(bench, tmp_path):
    with PolicyServer("robocasa365") as server:
        assert bench.run("robocasa365", tmp_path / "root", server, "--tasks", "OpenDrawer", "--episodes",
                         1).returncode == 0
    done, record = bench.score(tmp_path / "root", tmp_path / "out")
    assert bench.command("scripts/compare_results.py", tmp_path / "out", tmp_path / "out", "--out",
                         tmp_path / "c.json").returncode == 0
    found = json.loads((tmp_path / "c.json").read_text())
    assert 0 < record["S_U"] == found["S_U"]["a"] == found["S_U"]["b"]


@pytest.mark.parametrize("a, b, said", [
    ("libero/pi05", "libero/pi05_stale", "the results are of two grids"),
    ("libero/groot15_libero_10", "libero/groot15_libero_goal", "the results share no task"),
    ("libero/pi05", "robocasa365/pi05", "the results share no task")])
def test_results_that_measure_different_things_are_not_compared(bench, a, b, said):
    done = python(bench, "compare_results.py", RESULTS / a, RESULTS / b)
    assert done.returncode == 1 and said in done.stderr and done.stderr.count("\n") == 1


# ---------------------------------------------------------------------------- build_leaderboard.py
def grid_of(grids, platform, track=None):
    return next(grid for grid in grids if (grid["platform"], grid["track"]) == (platform, track))


def test_a_policy_is_placed_among_the_references(bench, result, tmp_path):
    done = python(bench, "build_leaderboard.py", "--add", f"Mine & co={result}", "--out", tmp_path / "page")
    assert done.returncode == 0, done.stderr
    grids = json.loads((tmp_path / "page" / "leaderboard.json").read_text(encoding="utf-8"))
    grid = grid_of(grids, "libero")
    assert list(grid["rankings"]) == list(libero_suites())
    for entries in [*grid["rankings"].values(), grid["average"]]:
        ranks = {entry["label"]: entry["rank"] for entry in entries}
        # A copy of a reference shares its rank, and the next rank is skipped.
        assert ranks["Mine & co"] == ranks["π0.5"] and sorted(ranks.values()) in ([1, 1, 3], [1, 2, 2])
        assert [Fraction(entry["S_U_exact"]) for entry in entries] == sorted(
            (Fraction(entry["S_U_exact"]) for entry in entries), reverse=True)
    page = (tmp_path / "page" / "index.html").read_text()
    assert "Mine &amp; co" in page and "<script" not in page and "http" not in page

    def shown(*values):
        return "".join(f"<td class=number>{leaderboard.shown(value)}</td>" for value in values)

    for entry in grid_of(grids, "robocasa365")["rankings"]["atomic_seen"]:
        assert shown(entry["S_U_exact"], entry["S_MAIL"], entry["H"]) in page and all(
            shown(task["S_U"], task["S_MAIL"]) in page for task in entry["tasks"])
        # The chart is of a policy with three grids or more.
        drawn = f">Main grid {leaderboard.shown(entry['S_U_exact'])}</text>" in page
        assert drawn is (entry["label"] == "GR00T N1.5")
    assert page.count("<details>") == sum(len(grid["rankings"]) for grid in grids) == 1 + 4 + 4 + 4 * 4
    assert all(json.dumps(str(run.relative_to(ROOT)))[1:-1] in page for run in RUNS)


def test_a_reference_policys_name_is_for_its_published_weights(result):
    assert {entry["label"] for entry in leaderboard.entries_of(result)} == {"π0.5"}
    record = json.loads((result / "score.json").read_text())
    record["measurement_identity"]["checkpoint_hash"] = "a" * 64
    (result / "score.json").write_text(json.dumps(record))
    assert {entry["label"] for entry in leaderboard.entries_of(result)} == {"pi05_libero"}


def test_an_experiment_is_listed_with_its_reasons_and_never_ranked(result):
    record = json.loads((result / "score.json").read_text())
    record.update(official=False, not_official_because=["1 cells raised"], name="experiment", tasks=record["tasks"][:3])
    (result / "score.json").write_text(json.dumps(record))
    grids = leaderboard.build([(result, "mine"), (RESULTS / "libero" / "groot15_libero_10", None)])
    grid = grid_of(grids, "libero")
    assert {entry["label"] for entries in grid["rankings"].values() for entry in entries} == {"GR00T N1.5"}
    assert {entry["label"] for entry in grid["experiments"]} == {"mine"} and grid["average"] == []
    page = leaderboard.page(grids)
    assert "Not ranked, main grid" in page and "1 cells raised" in page
    assert "<td>3 tasks x 10 scenes, 0.30, 0.45, 0.60</td>" in page


@pytest.mark.parametrize("change, said", [
    (lambda record: record["tasks"][0].update(S_U=0.5), "are not those of its counts"),
    (lambda record: record["tasks"].pop(), "covers every task and scene of its suite"),
    (lambda record: record["grid"].update(onsets=[0.3, 0.45, 0.7]), "is on the frozen grid and dataset"),
    (lambda record: record["measurement_identity"].update(dataset_authorization_hash="0" * 64),
     "is on the frozen grid and dataset"),
    (lambda record: [task.update(scenes=20) for task in record["tasks"]], "are not those of its counts")])
def test_a_record_that_contradicts_itself_is_refused(result, change, said):
    record = json.loads((result / "score.json").read_text())
    change(record)
    (result / "score.json").write_text(json.dumps(record))
    with pytest.raises(leaderboard.LeaderboardError, match=said):
        leaderboard.build([(result, "mine")])


def test_the_page_lists_two_results_whose_directories_have_one_name(tmp_path):
    for who in ("alice", "bob"):
        shutil.copytree(RESULTS / "robocasa365" / "pi05", tmp_path / who / "main")
    page = leaderboard.page(leaderboard.build([(tmp_path / who / "main", who) for who in ("alice", "bob")]))
    assert re.findall(r"<tr><td>(\w+)</td><td>main</td>", page) == ["alice", "bob"]


@pytest.mark.parametrize("platform, two, suite", [
    ("robocasa365", ("pi05", "groot15_blackout"), "atomic_seen"),
    ("libero", ("groot15_libero_10", "pi05_blackout"), "libero_10")])
def test_one_name_is_one_policy_on_every_grid(platform, two, suite):
    with pytest.raises(leaderboard.LeaderboardError, match=f"'mine' has other weights on another grid of {suite}"):
        leaderboard.build([(RESULTS / platform / name, "mine") for name in two])


@pytest.mark.parametrize("suite", libero_suites())
def test_a_track_of_a_reference_joins_its_published_main_grid(tmp_path, suite):
    """The digest that docs/REFERENCE_ENVIRONMENT.md gives names the weights of the published record."""
    main = RESULTS / "libero" / f"groot15_{suite}"
    identity = json.loads((main / "score.json").read_text(encoding="utf-8"))["measurement_identity"]
    digests = [digest for name, digest in leaderboard.REFERENCES if name == identity["method_id"]]
    [documented] = [digest for digest in digests if digest != identity["checkpoint_hash"]]
    assert documented in (ROOT / "docs" / "REFERENCE_ENVIRONMENT.md").read_text(encoding="utf-8")
    record = json.loads((RESULTS / "libero" / "pi05_blackout" / "score.json").read_text(encoding="utf-8"))
    record.update(suite=suite, tasks=[task for task in record["tasks"] if task["task"] in libero_suites()[suite]],
                  measurement_identity={**identity, "checkpoint_hash": documented}, one_checkpoint_per_suite=True)
    (tmp_path / "score.json").write_text(json.dumps(record), encoding="utf-8")
    for label in ("GR00T N1.5", None):
        grids = leaderboard.build([(main, None), (tmp_path, label)])
        assert [entry["label"] for grid in grids for entry in grid["rankings"][suite]] == ["GR00T N1.5"] * 2
    record["measurement_identity"]["checkpoint_hash"] = "a" * 64
    (tmp_path / "score.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(leaderboard.LeaderboardError, match="'GR00T N1.5' has other weights on another grid"):
        leaderboard.build([(main, None), (tmp_path, "GR00T N1.5")])


def test_two_results_under_one_name_and_four_checkpoints_that_are_one_policy(result, tmp_path):
    with pytest.raises(leaderboard.LeaderboardError, match="two results of 'mine' on libero_spatial"):
        leaderboard.build([(result, "mine"), (result, "mine")])
    specialists = [RESULTS / "libero" / f"groot15_{name}" for name in libero_suites()]
    grid = grid_of(leaderboard.build([(path, "one") for path in specialists]), "libero")
    assert [entry["label"] for entry in grid["average"]] == ["one"]
    assert grid_of(leaderboard.build([(path, "one") for path in specialists[:3]]), "libero")["average"] == []
    # Whether or not the servers named their suites.
    unnamed = [tmp_path / path.name for path in specialists]
    for path, copy in zip(specialists, unnamed):
        copy.mkdir()
        record = json.loads((path / "score.json").read_text())
        (copy / "score.json").write_text(json.dumps({**record, "one_checkpoint_per_suite": False}))
    again = grid_of(leaderboard.build([(path, "one") for path in unnamed]), "libero")
    assert again["average"] == grid["average"]


def test_a_printed_score_rounds_half_up_on_its_exact_value():
    assert [leaderboard.shown(value) for value in ("1/2000", "3/2000", "1/3", "1")] == [
        "0.001", "0.002", "0.333", "1.000"]
