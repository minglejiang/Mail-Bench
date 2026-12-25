"""Bootstrap intervals of a record's scores, and paired differences between two results.

Scenes are resampled within each task, 10,000 times under a fixed seed, and every resample recomputes the scores. An
interval runs from the 2.5th to the 97.5th percentile.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from ..kernel.semantic_states import MISSING_STATES

RESAMPLES, SEED, PERCENTILES = 10_000, 7919, (2.5, 97.5)


def scene_outcomes(rows: Iterable[Mapping[str, Any]], columns: Mapping[tuple[float, Optional[int]], str],
                   episodes: Sequence[int]) -> dict[str, dict[str, list[bool]]]:
    """Per task and scene: solved healthy, and under each condition."""
    healthy: dict[tuple[str, int], bool] = {}
    won: set[tuple[str, int, str]] = set()
    for row in rows:
        key, column = (row["task"], row["episode_index"]), columns.get((row["onset_fraction"], row["parameter"]))
        success = row["success"] and row["error_type"] is None
        if row["fault_mode"] == "healthy":
            healthy[key] = success
        elif success and column is not None and row["duration"] == "end":
            won.add((*key, f"{row['state']}@{column}"))
    names = sorted(f"{state}@{column}" for state in MISSING_STATES for column in columns.values())
    outcomes = {}
    for task in sorted({task for task, _ in healthy}):
        solved = [healthy.get((task, episode), False) for episode in episodes]
        outcomes[task] = {"healthy": solved, **{
            name: [s and (task, episode, name) in won for episode, s in zip(episodes, solved)] for name in names}}
    return outcomes


def _arrays(outcomes: Mapping[str, Mapping[str, Sequence[bool]]], tasks: Sequence[str]):
    """Healthy outcomes (tasks x scenes) and fault outcomes (tasks x scenes x conditions)."""
    import numpy as np

    stacked = np.array([[outcomes[task][name] for name in outcomes[task]] for task in tasks], dtype=np.int8)
    return stacked[:, 0], stacked[:, 1:].transpose(0, 2, 1)


def _scores(healthy, faults, picked) -> dict[str, Any]:
    """The scores of each resample. ``U`` and ``M``: a condition's share of all scenes, and of those solved healthy."""
    import numpy as np

    task = np.arange(len(healthy))[None, :, None]
    solved, counts, scenes = healthy[task, picked].sum(-1), faults[task, picked].sum(-2), healthy.shape[1]
    M = np.where(solved[..., None] > 0, counts / np.maximum(solved[..., None], 1), 0.0)
    U, H, components = counts / scenes, solved / scenes, 1 + faults.shape[2]
    per_task = {"S_U": (H + U.sum(-1)) / components, "S_MAIL": (H + M.sum(-1)) / components}
    return {"tasks": per_task, "scores": {name: values.mean(-1) for name, values in per_task.items()}, "H": H.mean(-1),
            "conditions": {"U": U.mean(-2), "M": M.mean(-2)}}


def _picks(tasks: int, scenes: int):
    import numpy as np

    return np.random.default_rng(SEED).integers(0, scenes, size=(RESAMPLES, tasks, scenes))


def _interval(values) -> list[float]:
    import numpy as np

    return [float(value) for value in np.percentile(values, PERCENTILES)]


def record_intervals(outcomes: Mapping[str, Mapping[str, Sequence[bool]]]) -> dict[str, Any]:
    healthy, faults = _arrays(outcomes, list(outcomes))
    drawn = _scores(healthy, faults, _picks(*healthy.shape))
    names = [name for name in next(iter(outcomes.values())) if name != "healthy"]
    return {**{name: _interval(values) for name, values in drawn["scores"].items()}, "H": _interval(drawn["H"]),
            "conditions": {name: _interval(drawn["conditions"]["M"][:, i]) for i, name in enumerate(names)}}


def paired_difference(a: Mapping[str, Mapping[str, Sequence[bool]]], b: Mapping[str, Mapping[str, Sequence[bool]]],
                      suites: Mapping[str, Sequence[str]] = {}) -> dict[str, Any]:
    """A minus B with paired intervals: overall, per condition, per suite (``suites``: its tasks) and per task."""
    import numpy as np

    tasks, names = list(a), [name for name in next(iter(a.values())) if name != "healthy"]
    sides = [_arrays(side, tasks) for side in (a, b)]
    every = np.arange(sides[0][0].shape[1])[None, None].repeat(len(tasks), 1)
    point, drawn = ([_scores(*side, picked) for side in sides] for picked in (every, _picks(*sides[0][0].shape)))

    def difference(read) -> dict[str, Any]:
        a_value, b_value = (float(read(side)[0]) for side in point)
        return {"a": a_value, "b": b_value, "difference": a_value - b_value,
                "interval": _interval(read(drawn[0]) - read(drawn[1]))}

    return {
        **{score: difference(lambda side: side["scores"][score]) for score in ("S_U", "S_MAIL")},
        "conditions": {name: {kind: difference(lambda side: side["conditions"][kind][:, i]) for kind in ("U", "M")}
                       for i, name in enumerate(names)},
        **({"suites": {name: {score: difference(
            lambda side: side["tasks"][score][:, [tasks.index(task) for task in of]].mean(-1))
            for score in ("S_U", "S_MAIL")} for name, of in suites.items()}} if suites else {}),
        "tasks": {task: {score: difference(lambda side: side["tasks"][score][:, i]) for score in ("S_U", "S_MAIL")}
                  for i, task in enumerate(tasks)}}
