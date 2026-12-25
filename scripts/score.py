#!/usr/bin/env python3
"""Score a run root, and write what a published result consists of.

``score.json`` holds both scores, every task's counts and, for a run that is not official, why. ``cells.jsonl.gz`` holds
every cell.

    python scripts/score.py --run-root <root> --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mail_bench.run.io import RootError, given_path, replace_atomically, write_json  # noqa: E402
from mail_bench.scoring.cells import encode_export  # noqa: E402
from mail_bench.scoring.record import build_record  # noqa: E402

PLATFORMS = {"robocasa365": "RoboCasa365", "libero": "LIBERO"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=given_path, required=True, help="the --run-root of scripts/run.py")
    parser.add_argument("--out", type=given_path, required=True,
                        help="the directory that score.json and cells.jsonl.gz go into")
    parser.add_argument("--allow-experiment", action="store_true",
                        help="score a run made with --official that is not official, as an experiment")
    parser.add_argument("--intervals", action="store_true",
                        help="add 95%% bootstrap intervals to the record; one scene per task gives them no width "
                             "(needs NumPy)")
    args = parser.parse_args()
    try:
        record, rows = build_record(args.run_root, allow_experiment=args.allow_experiment, intervals=args.intervals)
        args.out.mkdir(parents=True, exist_ok=True)
        replace_atomically(args.out / "cells.jsonl.gz", encode_export(rows))
        write_json(record, args.out / "score.json")
    except (RootError, OSError) as error:
        raise SystemExit(f"score.py: {args.run_root}: {error}")
    except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as error:
        raise SystemExit(f"score.py: {args.run_root}: a file of it is not as scripts/run.py wrote it "
                         f"({type(error).__name__}: {error})")

    states: dict[str, list[str]] = {}
    for name in record["tasks"][0]["successes"]:
        states.setdefault(name.partition("@")[0], []).append(name)
    columns = ", ".join(name.partition("@")[2] for name in next(iter(states.values()), ()))
    form = f"{record['track']} track" if record["track"] else "main grid"
    print(f"{PLATFORMS[record['platform']]}, {form}: successes healthy, then with each view failing at {columns}\n"
          f"{'':28s} "
          + " ".join(f"{state:>18s}" for state in ("healthy", *states)) + "    S_U S_MAIL")
    for task in record["tasks"]:
        counts = [f"{task['healthy_successes']}/{task['scenes']}",
                  *("/".join(str(task["successes"][name]) for name in names) for names in states.values())]
        print(f"{task['task']:28s} " + " ".join(f"{count:>18s}" for count in counts)
              + f"  {task['S_U']:.3f}  {task['S_MAIL']:.3f}")
    scores = [f"{score} {record[score]:.4f}" for score in ("S_U", "S_MAIL")]
    if args.intervals:
        scores = [f"{text} [{{:.4f}}, {{:.4f}}]".format(*record["intervals"][text.split()[0]]) for text in scores]
    print(f"\n{record['name']}: {', '.join(scores)}")
    for phase, counts in record["cells_that_raised"].items():
        for reason, count in counts.items():
            print(f"  {count} {phase} cells raised: {reason}")
    for reason in record["not_official_because"]:
        print(f"  not official: {reason}")
    print(f"{args.out / 'score.json'}, {args.out / 'cells.jsonl.gz'}")


if __name__ == "__main__":
    main()
