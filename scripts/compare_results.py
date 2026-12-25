#!/usr/bin/env python3
"""Compare two policies on the same grid: A minus B, with paired 95% intervals.

A and B are directories of ``scripts/score.py``; those of the reference policies are in ``results/``. The scenes that
both hold are compared. With one scene per task the intervals have no width.

    python scripts/compare_results.py results/robocasa365/groot15 results/robocasa365/pi05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mail_bench.run.io import given_path  # noqa: E402
from mail_bench.scenes.suite import libero_suites  # noqa: E402
from mail_bench.scoring.intervals import paired_difference, scene_outcomes  # noqa: E402
from verify_results import conditions, missing, read_cells  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=given_path, help="result A")
    parser.add_argument("b", type=given_path, help="result B")
    parser.add_argument("--out", type=given_path, help="write the comparison to this file (JSON)")
    args = parser.parse_args()
    records, cells, held = [], [], []
    for directory in (args.a, args.b):
        try:
            record = json.loads((directory / "score.json").read_text(encoding="utf-8"))
            columns = {key[1:]: name.partition("@")[2] for key, name in conditions(record["grid"]).items()}
            cells.append((read_cells(directory), columns))
            scenes: dict[str, set[int]] = {task: set() for task in scene_outcomes(*cells[-1], ())}
            for row in cells[-1][0]:
                if row["fault_mode"] == "healthy":
                    scenes[row["task"]].add(row["episode_index"])
            held.append(scenes)
            lacking = missing(cells[-1][0], record)[1]
            if lacking:
                raise SystemExit(f"{directory}: {lacking} fault cells of scenes solved healthy are missing, and each "
                                 "would count as a failure: compare it when its run has ended")
        except (OSError, EOFError, zlib.error, ValueError, LookupError, TypeError) as error:
            raise SystemExit(f"{directory}: not a result ({type(error).__name__}: {error})")
        records.append(record)
    a, b = records
    if a["grid"] != b["grid"]:
        raise SystemExit(f"the results are of two grids: {a['name']} on {a['grid']}, {b['name']} on {b['grid']}")
    common = [task for task in held[0] if task in held[1]]
    if not common:
        raise SystemExit(f"the results share no task: {a['name']}, {b['name']}")
    shared = sorted(set.intersection(*(side[task] for side in held for task in common)))
    if not shared:
        raise SystemExit("no scene is held by both results in every task: of {}, A holds {} and B {}".format(
            common[0], *(sorted(side[common[0]]) for side in held)))
    whole = all(side[task] == set(shared) for side in held for task in common)
    sides = ({task: side[task] for task in common} for side in (scene_outcomes(*side, shared) for side in cells))
    suites = {name: [task for task in common if task in of] for name, of in libero_suites().items()}
    suites = {name: of for name, of in suites.items() if of}
    result = {**({} if whole else {"scenes": shared}), **paired_difference(*sides, suites if len(suites) > 1 else {})}

    def shown(entry) -> str:
        return "{difference:+.3f} [{0:+.3f}, {1:+.3f}]".format(*entry["interval"], **entry)

    print(f"A {args.a}: {a['name']}\nB {args.b}: {b['name']}\n{len(common)} tasks"
          + (f" of {len(shared)} scenes\n" if whole else f", the {len(shared)} scenes that both hold\n"))
    for score in ("S_U", "S_MAIL"):
        print(f"{score:28s} A {result[score]['a']:.4f}  B {result[score]['b']:.4f}  A - B {shown(result[score])}")
    for kind, names, scores in (("conditions", ("of all scenes", "of the scenes solved healthy"), ("U", "M")),
                                *([("suites", ("S_U", "S_MAIL"), ("S_U", "S_MAIL"))] if "suites" in result else []),
                                ("tasks", ("S_U", "S_MAIL"), ("S_U", "S_MAIL"))):
        print(f"\n{kind:28s} {names[0]:26s} {names[1]}")
        for name, entry in result[kind].items():
            print(f"{name:28s} {shown(entry[scores[0]]):26s} {shown(entry[scores[1]])}")
    if args.out:
        try:
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            raise SystemExit(f"--out: {error}")


if __name__ == "__main__":
    main()
