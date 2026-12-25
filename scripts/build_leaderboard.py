#!/usr/bin/env python3
"""Build the leaderboard of the published results and of yours.

Each suite and failure form is ranked on its own by S_U; results that are not official are listed apart. Writes
``index.html``, ``leaderboard.json`` and ``per_task.md``.

    python scripts/build_leaderboard.py --add "My policy"=<dir> --out build/leaderboard
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import html
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mail_bench.run.io import given_path  # noqa: E402
from mail_bench.scenes.suite import (TRACKS, dataset_authorization_hash, horizons, libero_suites,  # noqa: E402
                                     ranked_form, suite)
from mail_bench.scoring.score import mean, task_scores  # noqa: E402

PLATFORMS = {"robocasa365": "RoboCasa365 Atomic-Seen", "libero": "LIBERO"}
#: The reference policies' names, by model id and weights. GR00T N1.5's on LIBERO have two digests of the same files:
#: that of the published records, and that of docs/REFERENCE_ENVIRONMENT.md.
REFERENCES = {
    ("pi05_robocasa", "dfa50a141384370021941c9a6b3fd651c72bf825e0dcb0afc9aad22df97ed878"): "π0.5",
    ("groot_n1_5_robocasa", "bfbedfff92a2aace210c3db34d192ba7a53997ad38abb82dfe8a3f110e78d25a"): "GR00T N1.5",
    ("pi05_libero", "b963f72ac1f5967455db2123ab006767b307f096d6e71a4bba5a7f40fbcbe5c5"): "π0.5",
    ("groot_n1_5_libero_spatial", "a338a3e97e99570f0284599834e40141888f30c1b5bedb24a547dedb59150335"): "GR00T N1.5",
    ("groot_n1_5_libero_object", "5a6067090fe03e0ff28b19f43e0b691d0e36b08779faeb94ab15e0c3fd92ff21"): "GR00T N1.5",
    ("groot_n1_5_libero_goal", "ee359b5426ae597afab4d35fb1bd3aea9f64626eec46dc9c5f6afa5c45dc3d63"): "GR00T N1.5",
    ("groot_n1_5_libero_10", "134a7e92a84d21e4fe70a774b2e2c27220501627a8c6c4f5dca204cfe2f49a42"): "GR00T N1.5",
    ("groot_n1_5_libero_spatial", "728f8a7b40eb84225eb7bf698268a04f41d5bfc80c95e64e7dd8ffa2cc9576b6"): "GR00T N1.5",
    ("groot_n1_5_libero_object", "0575d27f701a7d22b6fef5cd514771544469967f271ba7e8274593ae6894bf50"): "GR00T N1.5",
    ("groot_n1_5_libero_goal", "4d624504f06b6349390cee70dfc9b9319b4051b5afb100ed83a354526d52e377"): "GR00T N1.5",
    ("groot_n1_5_libero_10", "df3c2e6440f64013547feb420323b50db212b97c9a0a78b289291c35da43fdf7"): "GR00T N1.5",
}


class LeaderboardError(ValueError):
    ...


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------
def entries_of(directory: Path, label: Optional[str] = None) -> list[dict[str, Any]]:
    """One entry per suite of a result, its scores checked against its counts."""
    path = directory / "score.json"
    try:
        data = path.read_bytes()
        record = json.loads(data)
        tasks, identity = {task["task"]: task for task in record["tasks"]}, record["measurement_identity"]
        for task in tasks.values():
            counts = list(task["successes"].values())
            stated = {score: task[score] for score in ("S_U", "S_MAIL")}
            if task_scores(task["scenes"], task["healthy_successes"], counts) != stated:
                raise LeaderboardError(f"{path}: the scores of {task['task']} are not those of its counts")
        if record["official"]:
            frozen = libero_suites().get(record["suite"], tuple(horizons(record["platform"])))
            if set(tasks) != set(frozen) or {t["scenes"] for t in tasks.values()} != {
                    suite(record["platform"])["scenes_per_task"]}:
                raise LeaderboardError(f"{path}: an official result covers every task and scene of its suite")
            form = ranked_form(record["track"])
            grid = {"fault_mode": form.mode, "onsets": [*form.onsets], "lengths_ms": [*form.lengths_ms],
                    "available_rate": form.available_rate}
            if (record["grid"], identity["dataset_authorization_hash"]) != (
                    grid, dataset_authorization_hash(record["platform"])):
                raise LeaderboardError(f"{path}: an official result is on the frozen grid and dataset; a run on "
                                       "settings of its own is an experiment")
        name, weights = identity["method_id"], identity["checkpoint_hash"]
        label = label or REFERENCES.get((name, weights)) or (
            name.removesuffix(f"_{record['suite']}") if record["one_checkpoint_per_suite"] else name)
        suites = libero_suites() if record["platform"] == "libero" else {record["suite"]: tuple(tasks)}
        entries = []
        for of_suite, names in suites.items():
            held = [tasks[task] for task in names if task in tasks]
            if held:
                entries.append({
                    "label": label, "platform": record["platform"], "track": record["track"], "suite": of_suite,
                    "official": record["official"], "not_official_because": record["not_official_because"],
                    **{score: mean(task[score] for task in held) for score in ("S_U", "S_MAIL")},
                    "S_U_exact": str(mean_exact(held)),
                    "H": mean(task["healthy_successes"] / task["scenes"] for task in held), "tasks": held,
                    "one_checkpoint_per_suite": record["one_checkpoint_per_suite"], "weights": f"{name} {weights}",
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "result": (directory.resolve().relative_to(ROOT).as_posix()
                               if directory.resolve().is_relative_to(ROOT) else directory.name)})
        return entries
    except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as error:
        raise error if isinstance(error, LeaderboardError) else LeaderboardError(
            f"{directory}: not a result ({type(error).__name__}: {error})") from None


def mean_exact(tasks: Iterable[dict[str, Any]]) -> Fraction:
    """S_U as an exact fraction: ranks do not depend on rounding."""
    tasks = list(tasks)
    return sum((Fraction(task["healthy_successes"] + sum(task["successes"].values()),
                         task["scenes"] * (1 + len(task["successes"]))) for task in tasks), Fraction(0)) / len(tasks)


def ranked(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The entries by S_U; equal scores share a rank."""
    entries = sorted(entries, key=lambda entry: (-Fraction(entry["S_U_exact"]), entry["label"]))
    for entry in entries:
        entry["rank"] = 1 + sum(Fraction(other["S_U_exact"]) > Fraction(entry["S_U_exact"]) for other in entries)
    return entries


def average(rankings: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """LIBERO's average over its four suites, equally weighted."""
    by_label: dict[str, list[dict[str, Any]]] = {}
    for entries in rankings.values():
        for entry in entries:
            by_label.setdefault(entry["label"], []).append(entry)
    rows = []
    for label, entries in by_label.items():
        if len(entries) < len(libero_suites()):
            continue
        rows.append({"label": label, **{key: mean(entry[key] for entry in entries) for key in ("S_MAIL", "H")},
                     "S_U_exact": str(sum(Fraction(entry["S_U_exact"]) for entry in entries) / len(entries))})
        rows[-1]["S_U"] = float(Fraction(rows[-1]["S_U_exact"]))
    return ranked(rows)


def build(results: Iterable[tuple[Path, Optional[str]]]) -> list[dict[str, Any]]:
    """The rankings, averages and experiments of every grid."""
    entries = [entry for directory, label in results for entry in entries_of(directory, label)]
    weights: dict[tuple[str, ...], tuple[str, str]] = {}
    for entry in (entry for entry in entries if entry["official"]):
        policy, (name, digest) = (entry["platform"], entry["label"], entry["suite"]), entry["weights"].rsplit(" ", 1)
        held = name, REFERENCES.get((name, digest), digest)
        if weights.setdefault(policy, held) != held:
            raise LeaderboardError(f"{entry['label']!r} has other weights on another grid of {entry['suite']}: give "
                                   "each policy its own label with --add")
    grids = []
    for platform in PLATFORMS:
        for track in (None, *TRACKS):
            mine = [entry for entry in entries if (entry["platform"], entry["track"]) == (platform, track)]
            if not mine:
                continue
            rankings = {}
            for entry in mine:
                if entry["official"]:
                    others = rankings.setdefault(entry["suite"], [])
                    if entry["label"] in {other["label"] for other in others}:
                        raise LeaderboardError(f"two results of {entry['label']!r} on {entry['suite']} "
                                               f"({track or 'main grid'}): give each policy its own label with --add")
                    others.append(entry)
            rankings = {name: ranked(rankings[name]) for name in sorted(rankings, key=list(
                libero_suites() if platform == "libero" else rankings).index)}
            grids.append({"platform": platform, "track": track, "rankings": rankings,
                          "average": average(rankings) if platform == "libero" else [],
                          "experiments": [entry for entry in mine if not entry["official"]]})
    return grids


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
CSS = """
body { max-width: 70rem; margin: 0 auto; padding: 1rem; font-family: sans-serif; line-height: 1.5; }
table { border-collapse: collapse; margin: 0.5rem 0 1.5rem; }
th, td { padding: 0.25rem 0.7rem; border-bottom: 1px solid silver; text-align: left; }
.number { text-align: right; }
.scroll { overflow-x: auto; }
.charts { display: flex; flex-wrap: wrap; gap: 2rem; }
figure { margin: 0; }
svg { max-width: 100%; height: auto; }
svg text { font-size: 12px; }
"""


def shown(value: Any) -> str:
    """A score at three decimals; an exact fraction rounds half up."""
    if isinstance(value, str):
        return f"{math.floor(Fraction(value) * 1000 + Fraction(1, 2)) / 1000:.3f}"
    return f"{value:.3f}"


def table(head: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    """An HTML table; a tuple is a number, set to the right."""
    def cell(tag: str, value: Any) -> str:
        number = isinstance(value, tuple)
        text = html.escape(str(value[0] if number else value))
        return f'<{tag}{" class=number" if number else ""}>{text}</{tag}>'

    lines = "".join(f"<tr>{''.join(cell('td', value) for value in row)}</tr>\n" for row in rows)
    names = "".join(cell("th", name) for name in head)
    return f'<div class="scroll"><table><tr>{names}</tr>\n{lines}</table></div>\n'


def grid_name(track: Optional[str]) -> str:
    return "Main grid" if track is None else f"{track.capitalize()} track"


def grid_definition(track: Optional[str]) -> str:
    """A grid in words."""
    form = ranked_form(track)
    delivered = {None: "no frame, and the policy is told that the camera is missing",
                 "blackout": "a black frame, reported as available",
                 "freeze": "the last frame before the onset, held and reported as available",
                 "stale": "the frame from L earlier, reported as available",
                 "burst": f"blocks of L: the first missing, each later one delivered with probability "
                          f"{form.available_rate}"}[track]
    onsets = " / ".join(f"{100 * onset:g}" for onset in form.onsets)
    lengths = f", L = {' / '.join(f'{ms:g}' for ms in form.lengths_ms)} ms" if form.lengths_ms else ""
    return f"{delivered}; onset at {onsets} %{lengths}"


def run_on(entry: dict[str, Any]) -> str:
    """What an experiment ran."""
    columns = ", ".join(dict.fromkeys(name.partition("@")[2] for name in entry["tasks"][0]["successes"]))
    return f"{len(entry['tasks'])} tasks x {entry['tasks'][0]['scenes']} scenes, {columns or 'no condition'}"


def radar(label: str, axes: list[tuple[str, str]]) -> str:
    """A policy's S_U on each grid, as a chart."""
    def point(index: int, value: float) -> tuple[float, float]:
        angle = 2 * math.pi * index / len(axes) - math.pi / 2
        return 200 + 100 * value * math.cos(angle), 140 + 100 * value * math.sin(angle)

    def polygon(values: Iterable[float], style: str) -> str:
        corners = " ".join("{:.1f},{:.1f}".format(*point(i, value)) for i, value in enumerate(values))
        return f'<polygon points="{corners}" {style}/>'

    values = [float(Fraction(exact)) for _, exact in axes]
    parts = [polygon([ring] * len(axes), 'fill="none" stroke="silver"') for ring in (0.25, 0.5, 0.75, 1.0)]
    parts.append(polygon(values, 'fill="steelblue" fill-opacity="0.2" stroke="steelblue" stroke-width="2"'))
    for i, (name, exact) in enumerate(axes):
        x, y = point(i, 1.18)
        anchor = "middle" if abs(x - 200) < 20 else "start" if x > 200 else "end"
        parts.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}">{name} {shown(exact)}</text>')
    return (f'<figure><figcaption>{html.escape(label)}</figcaption><svg viewBox="0 0 430 270" width="430" role="img" '
            f'aria-label="S_U of {html.escape(label)} on each grid">{"".join(parts)}</svg></figure>')


def page(grids: list[dict[str, Any]]) -> str:
    forms = "".join(f"<li>{grid_name(track)}: {grid_definition(track)}</li>" for track in (None, *TRACKS))
    out = [f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAIL-Bench leaderboard</title>
<style>{CSS}</style>
<h1>MAIL-Bench leaderboard</h1>
<p>How a robot policy does when its cameras fail partway through a task. Each suite and each failure form is ranked on
its own.</p>
<ul>
<li>H is the share of scenes the policy solves with every camera.</li>
<li>S_U, which ranks, is the mean of H and of the policy's success under each condition, over all scenes.</li>
<li>S_MAIL counts each condition over the scenes the policy solves with every camera.</li>
</ul>
<p>A condition is what is lost (the wrist view, the agentview, all vision) at an onset, a share of the policy's own
healthy completion step, and for some forms a length L. From the onset on, a lost camera delivers:</p>
<ul>{forms}</ul>
"""]
    for platform, title in PLATFORMS.items():
        mine = [grid for grid in grids if grid["platform"] == platform]
        out.append(f"<h2>{title}</h2>\n" if mine else "")
        for grid in mine:
            rows = [(name, entry) for name, entries in grid["rankings"].items() for entry in entries]
            rows += [("average", entry) for entry in grid["average"]]
            named = ("Suite",) if platform == "libero" else ()
            out.append(f"<h3>{grid_name(grid['track'])}</h3>\n" + table(
                (*named, ("Rank",), "Policy", ("S_U",), ("S_MAIL",), ("H",)),
                [(*((name,) if named else ()), (entry["rank"],), entry["label"], (shown(entry["S_U_exact"]),),
                  (shown(entry["S_MAIL"]),), (shown(entry["H"]),)) for name, entry in rows]) if rows else "")
            if grid["experiments"]:
                out.append(f"<p>Not ranked, {grid_name(grid['track']).lower()}:</p>\n" + table(
                    ("Policy", "Suite", "Run on", ("S_U",), ("S_MAIL",), "Reason"),
                    [(entry["label"], entry["suite"], run_on(entry), (shown(entry["S_U"]),),
                      (shown(entry["S_MAIL"]),), "; ".join(entry["not_official_because"]))
                     for entry in grid["experiments"]]))
        if platform == "robocasa365":
            axes: dict[str, list[tuple[str, str]]] = {}
            for grid in mine:
                for entry in (entry for entries in grid["rankings"].values() for entry in entries):
                    axes.setdefault(entry["label"], []).append(
                        ((grid["track"] or "main grid").capitalize(), entry["S_U_exact"]))
            charts = [radar(label, points) for label, points in axes.items() if len(points) >= 3]
            out.append(f"<h3>S_U across the grids</h3>\n<div class=charts>{''.join(charts)}</div>\n" if charts else "")
    out.append("<h2>Per task</h2>\n")
    for grid in grids:
        for name, entries in grid["rankings"].items():
            of = name if grid["platform"] == "libero" else PLATFORMS[grid["platform"]]
            out.append(f"<details><summary>{of}, {grid_name(grid['track']).lower()}</summary>\n" + table(
                ("Task", *(head for entry in entries for head in ((f"{entry['label']}: H",), ("S_U",), ("S_MAIL",)))),
                [(tasks[0]["task"], *(cell for task in tasks for cell in (
                    (f"{task['healthy_successes']}/{task['scenes']}",), (shown(task["S_U"]),),
                    (shown(task["S_MAIL"]),))))
                 for tasks in zip(*(sorted(entry["tasks"], key=lambda task: task["task"]) for entry in entries))])
                + "</details>\n")
    results = {(entry["result"], entry["label"], entry["sha256"]) for grid in grids
               for entry in [*(e for entries in grid["rankings"].values() for e in entries), *grid["experiments"]]}
    out.append("<h2>Results</h2>\n" + table(("Policy", "Result", "sha256 of score.json"), [
        (label, name, digest) for name, label, digest in sorted(results)]) + "</html>\n")
    return "".join(out)


def per_task(grids: list[dict[str, Any]]) -> str:
    out = ["""# Per-task results

The main grid, task by task: successes out of the task's scenes with every camera (H), and out of the scenes solved
healthy with the wrist view (W), the agentview (A) or all vision (V) lost at 30, 45 or 60 %.
"""]
    for grid in (grid for grid in grids if grid["track"] is None):
        for name, entries in grid["rankings"].items():
            for entry in entries:
                of = name if grid["platform"] == "libero" else PLATFORMS[grid["platform"]]
                letter = {"wrist_missing": "W", "agentview_missing": "A", "all_vision_missing": "V"}
                columns = [f"{letter[state]} {column.lstrip('0')}" for state, _, column in (
                    key.partition("@") for key in entry["tasks"][0]["successes"])]
                out.append(f"\n## {entry['label']} on {of}\n\n| Task | H | {' | '.join(columns)} | S_MAIL | S_U |\n"
                           f"| --- |{' ---: |' * (3 + len(columns))}\n")
                for task in entry["tasks"]:
                    solved = task["healthy_successes"]
                    counts = " | ".join(f"{count}/{solved}" for count in task["successes"].values())
                    out.append(f"| {task['task']} | {solved}/{task['scenes']} | {counts} | {shown(task['S_MAIL'])} | "
                               f"{shown(str(mean_exact([task])))} |\n")
                out.append(f"| **Mean** | {shown(entry['H'])} |{' |' * len(columns)} {shown(entry['S_MAIL'])} | "
                           f"**{shown(entry['S_U_exact'])}** |\n")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", action="append", default=[], metavar="LABEL=DIR",
                        help="a result of your own (a directory of scripts/score.py) and the policy's name; "
                             "repeatable, one name for a policy's results on every grid and suite")
    parser.add_argument("--out", type=given_path, default=ROOT / "build" / "leaderboard",
                        help="default build/leaderboard")
    args = parser.parse_args()
    results: list[tuple[Path, Optional[str]]] = [
        (path.parent, None) for path in sorted((ROOT / "results").glob("*/*/score.json"))]
    for item in args.add:
        label, given, directory = item.partition("=")
        if not (label and given and directory):
            raise SystemExit(f"--add {item}: give LABEL=DIR")
        results.append((Path(directory), label))
    try:
        grids = build(results)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "index.html").write_text(page(grids), encoding="utf-8")
        (args.out / "leaderboard.json").write_text(json.dumps(grids, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
        (args.out / "per_task.md").write_text(per_task(grids), encoding="utf-8")
    except (LeaderboardError, OSError) as error:
        raise SystemExit(f"build_leaderboard.py: {error}")
    print(f"{len(results)} results: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
