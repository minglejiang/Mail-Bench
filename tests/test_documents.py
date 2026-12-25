"""The documents say what the code, the configuration and the files are."""

import json
import os
import re
import subprocess
import sys

import pytest
import yaml

import mail_bench
from mail_bench.kernel.semantic_states import MISSING_STATES, state_cameras
from mail_bench.scenes.suite import TRACKS, horizons, libero_suites, ranked_form, suite

from bench import DIGEST, REVISION, ROOT, PolicyServer, load_script

DOCUMENTS = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), ROOT / "results" / "README.md",
                    ROOT / "scene_bank" / "README.md"])
PROTOCOL = (ROOT / "docs" / "MAIL_BENCH_PROTOCOL.md").read_text(encoding="utf-8")
ENVIRONMENT = (ROOT / "docs" / "REFERENCE_ENVIRONMENT.md").read_text(encoding="utf-8")


def table_rows(text, first):
    """The rows below the table header whose first cell is ``first``, as lists of cells."""
    lines = text[text.index(f"| {first} |"):].splitlines()[2:]
    rows = []
    for line in lines:
        if not line.startswith("|"):
            break
        rows.append([cell.strip().strip("`") for cell in line.strip("|").split(" | ")])
    return rows


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_every_link_leads_somewhere(document):
    text = document.read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?://)([^)\s]+)\)", text):
        path, _, anchor = target.partition("#")
        linked = (document.parent / path).resolve() if path else document
        assert linked.exists(), target
        if anchor:
            headings = re.findall(r"^#+ (.*)$", linked.read_text(encoding="utf-8"), re.M)
            anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
            assert anchor in anchors, target


@pytest.fixture(scope="module")
def flags():
    """The options each script takes, from its --help."""
    found = {}

    def of(script):
        if script not in found:
            done = subprocess.run([sys.executable, "-B", str(ROOT / script), "--help"], capture_output=True, text=True,
                                  env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "ascii"})
            assert done.returncode == 0, done.stderr              # on a terminal that shows no other character too
            found[script] = set(re.findall(r"--[a-z][a-z0-9-]*", done.stdout))
        return found[script]

    return of


def test_every_command_in_the_documents_takes_the_options_it_is_given(flags):
    checked = set()
    for document in DOCUMENTS:
        text = document.read_text(encoding="utf-8").replace("\\\n", " ")
        for script, arguments in re.findall(r"python (?:<repo>/)?((?:scripts|servers)/\w+\.py)([^\n`|#]*)", text):
            if script == "servers/my_policy.py":
                script = "servers/template.py"
            assert set(re.findall(r"--[a-z][a-z0-9-]*", arguments)) <= flags(script), (document.name, script, arguments)
            checked.add(script)
    assert checked >= {"scripts/run.py", "scripts/score.py", "scripts/check_server.py", "scripts/verify_results.py",
                       "scripts/compare_results.py", "servers/template.py", "servers/pi05_robocasa.py"}
    # An option named in the prose is one of some command's.
    known = set().union(*(flags(path.relative_to(ROOT).as_posix()) for name in ("scripts", "servers")
                          for path in (ROOT / name).glob("*.py") if path.stem not in ("reference", "my_policy")))
    # uv's and the Hugging Face client's.
    others = {"--no-sources", "--python", "--local-dir", "--include", "--exclude", "--revision"}
    for document in DOCUMENTS:
        if document.name != "CHANGELOG.md":
            named = set(re.findall(r"(?<![\w-])--(?!xla)[a-z][a-z0-9-]+", document.read_text(encoding="utf-8")))
            assert named - known <= others, (document.name, named - known - others)


def test_the_readmes_commands_run_in_their_order(bench, tmp_path):
    """Step 2 and steps 4 to 7 as they are written, on the small copy."""
    text = (ROOT / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")
    text = text[text.index("## Evaluating a policy"):text.index("LIBERO takes the same commands")]
    names = {"<bank>": bench.bank, "<revision>": REVISION, "<digest>": DIGEST, "runs/": f"{tmp_path}/runs/",
             "my_results/": f"{tmp_path}/my_results/"}
    commands = re.findall(r"^python (scripts/.*)$", text, re.M)
    with PolicyServer("robocasa365") as server:
        for line in commands:
            port = () if line.startswith("scripts/score.py") else ("--policy-port", server.port)
            done = bench.command(*re.sub("|".join(names), lambda name: str(names[name[0]]), line).split(), *port)
            assert done.returncode == 0, (line, done.stdout, done.stderr)
    records = [json.loads((tmp_path / "my_results" / name / "score.json").read_text()) for name in ("main", "blackout")]
    assert len(commands) == 6 and [(record["name"], record["official"]) for record in records] == [
        ("MAIL-Bench score", True), ("MAIL-Bench blackout score", True)]


def test_the_protocols_tables_are_the_configuration():
    sizes = {name: (len(tasks), suite("libero")["scenes_per_task"], horizons("libero")[tasks[0]])
             for name, tasks in libero_suites().items()}
    rows = {re.sub(r"[`]|LIBERO ", "", row[0]): row[1:] for row in table_rows(PROTOCOL, "Suite")}
    for name, (tasks, scenes, horizon) in sizes.items():
        assert rows[name] == [str(tasks), str(scenes), str(tasks * scenes), str(horizon)]
    atomic = horizons("robocasa365")
    assert rows["RoboCasa365 Atomic-Seen"] == ["18", "50", "900", f"{min(atomic.values())}-{max(atomic.values())}"]

    for row, state in zip(table_rows(PROTOCOL, "State"), MISSING_STATES):
        named = [set(re.findall(r"robot0_\w+|agentview", cell)) for cell in row[1:]]
        assert named == [set() if state == "all_vision_missing" else set(state_cameras(platform, state))
                         for platform in ("robocasa365", "libero")]

    for track, _, _, onset, lengths in table_rows(PROTOCOL, "Track"):
        form = ranked_form(track)
        assert [float(number) / 100 for number in re.findall(r"\d+", onset)] == list(form.onsets)
        assert [float(number) for number in re.findall(r"\d+", lengths)] == list(form.lengths_ms)
    assert [row[0] for row in table_rows(PROTOCOL, "Track")] == list(TRACKS)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(18 tasks x 50 frozen scenes)" in readme and "(40 tasks x 10)" in readme
    assert f"each later one delivered with probability {ranked_form('burst').available_rate} |" in PROTOCOL


def test_a_port_the_documents_give_is_the_servers():
    def said(script):
        done = subprocess.run([sys.executable, "-B", str(ROOT / script), "--help"], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "COLUMNS": "200"})
        return re.search(r"^  --port [A-Z_]+\s[^(]*\(default (\w+)", done.stdout, re.M)[1]

    ports = dict(re.findall(r"^python (servers/\w+\.py) .*# port (\d+)$", ENVIRONMENT.replace("\\\n", " "), re.M))
    assert ports == {name: said(name) for name in ports} and len(ports) == 4


def test_the_reference_checkpoints_are_named_alike_everywhere(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "servers"))
    listed = {row[0]: (row[1], row[2]) for row in table_rows(ENVIRONMENT, "Policy")}
    for name, revision in load_script("groot15_libero", "servers").PUBLISHED_REVISIONS.items():
        assert revision in listed[f"GR00T N1.5, `{name}"][0]
    # The published records were made from these weights.
    weights = {weights for _, weights in load_script("build_leaderboard").REFERENCES}
    assert {digest for name, (_, digest) in listed.items() if "libero_" not in name} <= weights


def test_every_script_can_be_executed_by_its_name():
    scripts = [path for path in (*(ROOT / "scripts").iterdir(), *(ROOT / "servers").iterdir()) if path.is_file()
               and path.stem != "my_policy" and path.read_bytes().startswith(b"#!")]
    assert len(scripts) >= 11 and all(os.access(path, os.X_OK) for path in scripts)


def test_the_versions_agree():
    assert yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["title"].startswith("MAIL-Bench: ")
    assert re.findall(r"^## ([\d.]+) \(\d{4}-\d\d-\d\d\)", (ROOT / "CHANGELOG.md").read_text(), re.M)[0] == (
        mail_bench.__version__)
    required = {name: (ROOT / "requirements" / f"{name}.txt").read_text() for name in ("robocasa365", "libero")}
    libero = suite("libero")
    assert f"robosuite=={libero['robosuite_version']}\n" in required["libero"]
    assert f"mujoco=={libero['mujoco_version']}\n" in required["libero"]
    assert f"checkout {libero['dataset']['revision']}\n" in ENVIRONMENT
    assert f"robocasa.git@{suite('robocasa365')['dataset']['revision']}\n" in required["robocasa365"]


def test_the_standard_training_set_is_a_hundred_demonstrations_of_every_task():
    tasks = json.loads((ROOT / "docs" / "robocasa365_training_demos.json").read_text())["tasks"]
    assert [task["task"] for task in tasks] == list(horizons("robocasa365"))
    assert all(len(set(task["episode_indices"])) == len(task["episode_indices"]) == 100 for task in tasks)


def test_nothing_is_left_to_fill_in():
    for path in (path for name in ("src", "scripts", "servers", "configs", "requirements", "docs", "results")
                 for path in [*(ROOT / name).rglob("*.*"), *ROOT.glob("*.*")]):
        if path.suffix in (".py", ".md", ".yaml", ".toml", ".cff", ".txt") and path.stem != "my_policy":
            assert not re.search(r"@@|\b(TODO|TBD|FIXME|XXX)\b", path.read_text(encoding="utf-8")), path
