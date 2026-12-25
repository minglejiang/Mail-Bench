"""The score arithmetic (docs/MAIL_BENCH_PROTOCOL.md, "Main grid")."""

from __future__ import annotations

from typing import Iterable, Sequence


def ordered_sum(values: Iterable[float]) -> float:
    """Left-to-right addition, the same on every Python (``sum`` compensates since 3.12)."""
    total = 0
    for value in values:
        total = total + value
    return total


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return ordered_sum(values) / len(values)


def task_scores(scenes: int, solved: int, successes: Sequence[int]) -> dict[str, float]:
    """A task's ``S_U`` and ``S_MAIL``; ``successes`` holds one count per condition."""
    healthy, components = solved / scenes, 1 + len(successes)
    return {"S_U": (healthy + ordered_sum(count / scenes for count in successes)) / components,
            "S_MAIL": (healthy + ordered_sum(count / solved if solved else 0.0 for count in successes)) / components}
