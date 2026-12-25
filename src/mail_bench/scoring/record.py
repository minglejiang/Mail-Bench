"""The record of a run root: what was run, both scores, and what keeps the run from being official."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Optional, Sequence

from .. import __version__
from ..kernel.cellerrors import RETRYABLE_REASONS, recorded_reason
from ..kernel.manifest import PROTOCOL_VERSION
from ..kernel.operators import onset_step
from ..kernel.semantic_states import MISSING_STATES, state_of
from ..run.io import PathLike, RootError, certificates
from ..run.runbinding import HEALTHY_SOURCE_DIR, HEALTHY_SOURCE_FILE, audit_run_binding, read_binding
from ..run.sharing import verify_healthy_source
from ..scenes.suite import TRACKS, Form, horizons, libero_suites, ranked_form, suite
from .cells import EXPOSURE, MEASUREMENT, Cell, cell_problems, export_rows, platform_of, read_cells
from .score import mean, task_scores

#: In place of a score's name, for an experiment.
EXPERIMENT = "experiment"

#: (onset, length in control steps) -> the condition's name.
Columns = Mapping[tuple[float, Optional[int]], str]


class NotOfficial(RootError):
    """An ``--official`` run that fails a check."""


def grid_of(cells: Sequence[Cell], platform: str, declared: Mapping[str, Any], ranked: bool,
            rates: Iterable[Optional[float]]) -> tuple[Form, Columns]:
    """The failure form and the grid's columns. An older root declares none: its cells and certificates (``rates``) give
    them."""
    modes = {cell.fault_mode for cell in cells if not cell.healthy} or {declared.get("fault_mode", Form().mode)}
    if len(modes) != 1:
        raise RootError(f"it holds fault cells of {' and '.join(sorted(modes))}; a run root holds one run")
    form = next(form for form in map(ranked_form, (None, *TRACKS)) if form.mode in modes)
    hz = suite(platform)["control_hz"]
    if declared and not ranked:
        form = replace(form, onsets=tuple(declared["onsets"]), lengths_ms=tuple(declared["lengths_ms"]),
                       available_rate=declared["available_rate"])
    elif not ranked:
        held, stated = [cell for cell in cells if not cell.healthy and cell.duration == "end"], set(rates) - {None}
        form = replace(form, onsets=tuple(sorted({cell.onset_fraction for cell in held})),
                       lengths_ms=tuple(sorted({1000 * cell.steps / hz for cell in held if cell.steps})),
                       available_rate=stated.pop() if len(stated) == 1 else None)

    def name(onset: float, ms: Optional[float]) -> str:
        return f"{onset:.2f}" if ms is None else f"{ms:g}ms" if len(form.onsets) == 1 else f"{onset:.2f}/{ms:g}ms"

    return form, {(onset, steps): name(onset, ms) for onset in form.onsets for steps, ms in form.steps(hz).items()}


def certified(root: PathLike, measurement: Mapping[str, str], track: Optional[str],
              ranked: bool) -> tuple[list[str], str]:
    """What is wrong with a root's certificates, and the use of the frozen scenes they declare."""
    own = certificates(root)
    shared = {f"{HEALTHY_SOURCE_DIR}/{name}": c for name, c in certificates(Path(root) / HEALTHY_SOURCE_DIR).items()}
    problems, phases = [], set()
    for name, certificate in {**own, **shared}.items():
        phase = certificate.get("phase")
        phases |= {"healthy"} if name in shared else {"healthy", "fault"} if phase == "all" else {phase}
        if certificate.get("protocol_version") != PROTOCOL_VERSION:
            problems.append(f"{name} is of another protocol")
        if {key: (certificate.get("measurement_identity") or {}).get(key) for key in MEASUREMENT} != measurement:
            problems.append(f"{name} is of other weights, another method or configuration than the cells")
        if not ranked or name in shared or phase == "healthy":
            continue
        if ((certificate.get("runtime") or {}).get("track") or {}).get("track") != track:
            problems.append(f"{name} is of another failure form than the cells")
        if not certificate.get("leaderboard_eligible"):
            problems.append(f"{name} is of a run without --official")
    problems += [f"no certificate of the {phase} phase: a worker has not finished it (the run command with --phase "
                 f"{phase} writes it)" for phase in ("healthy", "fault") if phase not in phases]
    declared = {c.get("evaluation_scenes_used", "not recorded") for c in own.values()}
    if declared != {"undeclared"}:
        declared |= {c["evaluation_scenes_used"] for c in shared.values() if "evaluation_scenes_used" in c}
    return problems, declared.pop() if len(declared) == 1 else "conflicting" if declared else "not recorded"


def medians(results: Iterable[Mapping[str, Any]]) -> dict[str, Optional[float]]:
    results, found = list(results), {}
    for field in EXPOSURE:
        values = [result[field] for result in results if result.get(field) is not None]
        found[field] = float(median(values)) if values else None
    return found


def query_visibility(faults: Mapping[tuple[str, int, str], Cell]) -> Optional[float]:
    """The mean share of a burst's queries, from the onset on, that saw a frame."""
    shares: dict[str, list[float]] = {}
    for (_, _, condition), cell in faults.items():
        if cell.result.get("fault_cell_valid") and cell.result.get("post_onset_query_count"):
            shares.setdefault(condition, []).append(
                1.0 - cell.result["faulted_observations_consumed"] / cell.result["post_onset_query_count"])
    return mean(share for held in shares.values() for share in held) if shares else None


def build_record(root: PathLike, *, allow_experiment: bool = False,
                 intervals: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The record of a run root, and its export's rows. An ``--official`` run that fails a check raises unless
    ``allow_experiment``."""
    root = Path(root)
    cells = read_cells(root)
    platform = platform_of(cells)
    frozen, certificate_of = suite(platform), certificates(root)
    measurements = {tuple(str(cell.result.get(field)) for field in MEASUREMENT) for cell in cells}
    if len(measurements) != 1:
        raise RootError(f"its cells are of {len(measurements)} measurements (weights, method or configuration); a run "
                        "is one")
    measurement = dict(zip(MEASUREMENT, measurements.pop()))
    declared = ((read_binding(root) or {}).get("binding") or {}).get("run") or {}
    ranked = declared["official"] if declared else any(c.get("leaderboard_eligible") for c in certificate_of.values())
    form, columns = grid_of(cells, platform, declared, ranked, (
        (c.get("fault_definition") or {}).get("available_rate") for c in certificate_of.values()))

    # An older root declares its tasks and scenes in its certificates.
    earlier = [c["cohort_specification"] for c in certificate_of.values() if "cohort_specification" in c]
    suites = {str(said.get("suite")).partition(":")[2] for said in (declared, *earlier)} - {""}
    of_suite = suites.pop() if suites else None
    specialist = any(((c.get("runtime") or {}).get("policy_server_identity") or {}).get("libero_suite")
                     for c in certificate_of.values())
    if ranked or not (declared or earlier):
        tasks = libero_suites()[of_suite] if of_suite else tuple(horizons(platform))
        episodes = tuple(range(frozen["scenes_per_task"]))
    else:
        tasks = tuple(declared.get("tasks") or {task: None for s in earlier for task in s["tasks"]})
        episodes = tuple(declared.get("episodes") or sorted({e for s in earlier for e in s["episode_indices"]}))

    healthy: dict[tuple[str, int], Cell] = {}
    faults: dict[tuple[str, int, str], Cell] = {}
    problems: Counter = Counter()
    outside = 0
    for cell in cells:
        state, key = state_of(platform, cell.cameras), (cell.task, cell.episode_index)
        column = columns.get((cell.onset_fraction, cell.steps)) if cell.duration == "end" else None
        if cell.task not in tasks or cell.episode_index not in episodes or not cell.healthy and (
                state not in MISSING_STATES or column is None):
            outside += 1
            continue
        held, name = (healthy, key) if cell.healthy else (faults, (*key, f"{state}@{column}"))
        if name in held:
            raise RootError(f"it holds two cells of {cell.result['cell_id']}")
        held[name] = cell
        problems.update(cell_problems(cell, platform))
    solved = {key: cell for key, cell in healthy.items()
              if cell.result.get("success_or_valid") and cell.result.get("error_type") is None}
    if solved and not faults:
        raise RootError(f"no fault cell to score yet: {len(healthy)} of {len(tasks) * len(episodes)} healthy cells are "
                        f"run, {len(solved)} of them solved. The run command without --phase healthy goes on")
    conditions = [f"{state}@{column}" for state in MISSING_STATES for column in columns.values()]

    # A cell the fault never reached counts by its outcome too; one that raised is a failure.
    won = {key for key, cell in faults.items()
           if cell.result.get("success_or_valid") and cell.result.get("error_type") is None}
    entries = []
    for task in sorted({task for task, _ in healthy}):
        mine = [episode for episode in episodes if (task, episode) in solved]
        successes = {name: sum((task, episode, name) in won for episode in mine) for name in conditions}
        entries.append({"task": task, "scenes": len(episodes), "healthy_successes": len(mine), "successes": successes,
                        **task_scores(len(episodes), len(mine), list(successes.values()))})

    raised = {phase: Counter(filter(None, (recorded_reason(cell.result) for cell in held.values())))
              for phase, held in (("healthy", healthy), ("fault", faults))}
    retryable = sum(counts[reason] for counts in raised.values() for reason in RETRYABLE_REASONS)
    owed = {(*key, name) for key in solved for name in conditions}
    misplaced = [cell for (task, episode, _), cell in faults.items() if (task, episode) in solved and cell.result.get(
        "onset_step") != onset_step(cell.onset_fraction, solved[task, episode].result["action_execution_count"],
                                    horizons(platform)[task])]
    binding = audit_run_binding(root, {cell.file: cell.result for cell in cells})
    certificate_problems, scenes_used = certified(root, measurement, form.track, ranked)
    scenes_used = declared.get("evaluation_scenes_used", scenes_used)
    is_shared = (root / HEALTHY_SOURCE_FILE).exists() or (root / HEALTHY_SOURCE_DIR).exists()
    failed = [reason for reason in (
        not ranked and "it was run without --official",
        len(healthy) < len(tasks) * len(episodes) and
        f"{len(tasks) * len(episodes) - len(healthy)} of {len(tasks) * len(episodes)} healthy cells are missing",
        not solved and "the policy solves no scene healthy, so there is no fault cell",
        owed - faults.keys() and f"{len(owed - faults.keys())} of {len(owed)} fault cells are missing",
        faults.keys() - owed and f"{len(faults.keys() - owed)} fault cells are of scenes that are not solved healthy",
        outside and f"{outside} cells are of another grid",
        retryable and f"{retryable} cells raised (run.py --retry-invalid runs them again)",
        *(f"{count} cells hold {what}" for what, count in sorted(problems.items())),
        misplaced and f"{len(misplaced)} onsets are not the healthy completion step's",
        *certificate_problems, *binding["problems"],
        binding["accepted_changes"] and f"accepted binding changes: {', '.join(binding['accepted_changes'])}",
        ranked and platform == "robocasa365" and scenes_used != "none" and
        f"on RoboCasa365 --evaluation-scenes-used has to be none, and is {scenes_used}",
        *(verify_healthy_source(root) if ranked and form.track else
          ["the healthy phase is shared from another run root"] if ranked and is_shared else []),
    ) if reason]
    if failed and ranked and not allow_experiment:
        unfinished = len(healthy) < len(tasks) * len(episodes) or owed - faults.keys() or retryable
        raise NotOfficial(f"this --official run is not official: {'; '.join(failed)}. "
                          + ("The run command, of every worker, goes on where it stopped. " if unfinished else "")
                          + "--allow-experiment scores what is there as an experiment")

    pairs = [(cell.result["action_execution_count"], solved[key[:2]].result["action_execution_count"])
             for key, cell in faults.items() if key[:2] in solved and cell.result.get("success_or_valid")
             and cell.result.get("fault_cell_valid")]
    record = {
        "name": EXPERIMENT if failed else " ".join(filter(None, (
            "MAIL-Bench", platform == "libero" and "LIBERO", of_suite, form.track, "score"))),
        "platform": platform,
        "suite": of_suite or (platform if platform == "libero" else frozen["suite_id"]),
        "track": form.track,
        "grid": {"fault_mode": form.mode, "onsets": list(form.onsets), "lengths_ms": list(form.lengths_ms),
                 "available_rate": form.available_rate},
        "official": not failed,
        "not_official_because": failed,
        "S_U": mean(entry["S_U"] for entry in entries),
        "S_MAIL": mean(entry["S_MAIL"] for entry in entries),
        "tasks": entries,
        "one_checkpoint_per_suite": specialist,
        "evaluation_scenes_used": scenes_used,
        "measurement_identity": measurement,
        "cells_that_raised": {phase: dict(sorted(counts.items())) for phase, counts in raised.items()},
        "cells_without_fault_exposure": sum(
            cell.result.get("fault_cell_valid") is False and cell.result.get("error_type") is None
            for cell in faults.values()),
        "fault_exposure_medians": medians(cell.result for cell in faults.values()),
        "completion_steps": {
            "pairs": len(pairs),
            "median_delay": float(median(faulted - alone for faulted, alone in pairs)) if pairs else None,
            "median_relative_delay": (float(median((faulted - alone) / alone for faulted, alone in pairs))
                                      if pairs else None)},
        "benchmark_version": __version__,
    }
    if platform == "libero":
        by_task = {entry["task"]: entry for entry in entries}
        record["suites"] = {name: {score: mean(by_task[task][score] for task in ids if task in by_task)
                                   for score in ("S_U", "S_MAIL")}
                            for name, ids in libero_suites().items() if by_task.keys() & set(ids)}
    if form.mode == "burst_dropout":
        record["query_visibility"] = query_visibility(faults)
    of_the_run = {cell.file for cell in (*healthy.values(), *faults.values())}
    rows = export_rows([cell for cell in cells if cell.file in of_the_run], platform)
    if intervals:
        from .intervals import record_intervals, scene_outcomes

        record["intervals"] = record_intervals(scene_outcomes(rows, columns, episodes))
    return record, rows
