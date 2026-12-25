#!/usr/bin/env python3
"""Compute the scores of results again, from their cells alone.

A second implementation of the scores, with nothing from ``mail_bench``; they must equal the recorded ones bit for bit.

    python scripts/verify_results.py                 # every published result, results/
    python scripts/verify_results.py <dir> ...       # results of your own
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
import zlib

RESULTS = Path(__file__).resolve().parents[1] / "results"
STATES = ("wrist_missing", "agentview_missing", "all_vision_missing")
#: Milliseconds per control step, on both platforms.
STEP_MS = 50


def add(values: Iterable[float]) -> float:
    """Left-to-right addition, the same on every Python (``sum`` compensates since 3.12)."""
    total = 0
    for value in values:
        total = total + value
    return total


def read_cells(directory: Path) -> list[dict[str, Any]]:
    with gzip.open(directory / "cells.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def conditions(grid: dict[str, Any]) -> dict[tuple[str, float, Any], str]:
    """(state, onset, length in control steps) -> name, in the order of the sums."""
    columns = {}
    for onset in grid["onsets"]:
        for ms in grid["lengths_ms"] or [None]:
            name = f"{onset:.2f}" if ms is None else f"{ms:g}ms"
            columns[onset, None if ms is None else max(1, int(ms / STEP_MS + 0.5))] = (
                name if ms is None or len(grid["onsets"]) == 1 else f"{onset:.2f}/{name}")
    return {(state, *column): f"{state}@{name}" for state in STATES for column, name in columns.items()}


def recompute(cells: list[dict[str, Any]], grid: dict[str, Any], scenes: int) -> dict[str, Any]:
    """A success counts where the scene is also solved healthy and the rollout did not raise."""
    named, solved, won = conditions(grid), {}, {}
    for cell in cells:
        if cell["fault_mode"] == "healthy":
            found = solved.setdefault(cell["task"], {})
            if cell["episode_index"] in found:
                raise ValueError(f"two healthy cells of {cell['task']} scene {cell['episode_index']}")
            found[cell["episode_index"]] = cell["success"] and cell["error_type"] is None
    for cell in cells:
        name = named.get((cell["state"], cell["onset_fraction"], cell["parameter"]))
        if cell["fault_mode"] == grid["fault_mode"] and cell["duration"] == "end" and name:
            key = (cell["task"], name, cell["episode_index"])
            if key in won:
                raise ValueError(f"two cells of {key}")
            won[key] = (cell["success"] and cell["error_type"] is None
                        and solved.get(cell["task"], {}).get(cell["episode_index"], False))
    tasks = []
    for task in sorted(solved):
        healthy = sum(solved[task].values())
        counts = {name: sum(won.get((task, name, scene), False) for scene in solved[task]) for name in named.values()}
        tasks.append({
            "task": task, "scenes": scenes, "healthy_successes": healthy, "successes": counts,
            "S_U": (healthy / scenes + add(count / scenes for count in counts.values())) / (1 + len(counts)),
            "S_MAIL": (healthy / scenes + add(count / healthy if healthy else 0.0 for count in counts.values()))
            / (1 + len(counts))})

    def mean(score: str, of: str = "") -> float:
        values = [task[score] for task in tasks if task["task"].startswith(of)]
        return add(values) / len(values)

    suites = sorted({task["task"].rpartition("_")[0] for task in tasks if task["task"].startswith("libero_")})
    return {"tasks": tasks, "S_U": mean("S_U"), "S_MAIL": mean("S_MAIL"),
            **({"suites": {suite: {score: mean(score, f"{suite}_") for score in ("S_U", "S_MAIL")} for suite in suites}}
               if suites else {})}


def missing(cells: list[dict[str, Any]], record: dict[str, Any]) -> tuple[int, int]:
    """How many healthy and fault cells of the whole grid are missing."""
    names, tasks = conditions(record["grid"]), record["tasks"]
    held = {(cell["task"], cell["episode_index"], cell["state"], cell["onset_fraction"], cell["parameter"])
            for cell in cells if cell["fault_mode"] != "healthy" and cell["duration"] == "end"}
    healthy = [cell for cell in cells if cell["fault_mode"] == "healthy"]
    solved = [cell for cell in healthy if cell["success"] and cell["error_type"] is None]
    return sum(task["scenes"] for task in tasks) - len(healthy), sum(
        (cell["task"], cell["episode_index"], *name) not in held for cell in solved for name in names)


def verify(directory: Path) -> tuple[str, list[str]]:
    """One line on a result, and what of its record the cells do not give."""
    record = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    scenes = record["tasks"][0]["scenes"]
    cells = read_cells(directory)
    computed = recompute(cells, record["grid"], scenes)
    wrong = [f"{key}: the record says {record.get(key)!r}, the cells give {value!r}"
             for key, value in computed.items() if key != "tasks" and record.get(key) != value]
    stated = {task["task"]: task for task in record["tasks"]}
    for task in computed["tasks"]:
        said = stated.get(task["task"], {})
        wrong += [f"{task['task']} {key}: the record says {said.get(key)!r}, the cells give {value!r}"
                  for key, value in task.items() if said.get(key) != value]
    lacking = missing(cells, record)
    if record["official"] and any(lacking):
        wrong.append("an official result holds every cell; {} healthy and {} fault cells are missing".format(*lacking))
    if len(stated) != len(computed["tasks"]):
        wrong.append(f"the record holds {len(stated)} tasks, the cells {len(computed['tasks'])}")
    count = sum(task["healthy_successes"] + sum(task["successes"].values()) for task in computed["tasks"])
    of = sum(scenes * (1 + len(task["successes"])) for task in computed["tasks"])
    return f"{record['name']}: S_U {count}/{of} = {computed['S_U']:.4f}, S_MAIL {computed['S_MAIL']:.4f}", wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", type=Path, nargs="*", metavar="dir",
                        help="results (default: the published ones)")
    given = parser.parse_args().directories
    failed = 0
    if not given:
        for line in (RESULTS / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            held = (RESULTS / name).read_bytes() if (RESULTS / name).is_file() else b""
            if hashlib.sha256(held).hexdigest() != digest:
                print(f"{RESULTS / name} is not the published file")
                failed += 1
    for directory in given or sorted(path.parent for path in RESULTS.glob("*/*/score.json")):
        try:
            line, wrong = verify(directory)
        except (OSError, EOFError, zlib.error, ValueError, LookupError, TypeError, ArithmeticError) as error:
            raise SystemExit(f"{directory}: not a result ({type(error).__name__}: {error})")
        print(f"{'WRONG' if wrong else 'ok':5s} {directory.parent.name}/{directory.name}  {line}")
        for reason in wrong:
            print(f"      {reason}")
        failed += bool(wrong)
    if failed:
        raise SystemExit(1)
    print("Every score equals the recomputed one, bit for bit.")


if __name__ == "__main__":
    main()
