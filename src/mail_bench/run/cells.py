"""The cells of a run: each scene's healthy cell, then its fault cells, each executed once."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from ..kernel.cellerrors import Attributed, FatalRunError, attributed, classify, first_line, is_retryable
from ..kernel.interfaces import EnvironmentAdapter, PolicyAdapter
from ..kernel.manifest import (HEALTHY_MODE, PROTOCOL_VERSION, FaultManifest, ResultRecord, canonical_json, plain,
                               semantic_sha256)
from ..kernel.operators import burst_hash, onset_step
from ..kernel.runner import RolloutAudit, RunnerConfig, cell_result, raised_verdict, roll_out, schedule_from_manifest
from ..kernel.seeds import episode_seed, fault_seed, policy_seed
from ..kernel.semantic_states import MISSING_STATES, platform_cameras, state_cameras
from ..scenes.suite import Form, suite
from .io import SET_ASIDE, RootError, read_record, replace_atomically


@dataclass(frozen=True)
class Grid:
    """What names a run's cells."""

    platform: str
    form: Form
    measurement: Mapping[str, str]
    split_of: Callable[[str, int], str]

    def healthy(self, task: str, episode: int) -> FaultManifest:
        frozen = suite(self.platform)
        benchmark = frozen["dataset"]["id"]
        unit = {"benchmark": benchmark, "task": task, "episode_index": episode}
        return FaultManifest(
            dataset_version=frozen["dataset"]["revision"], split=self.split_of(task, episode), scene_or_task=task,
            episode_or_sequence=episode, camera_ids=platform_cameras(self.platform),
            environment_seed=episode_seed(*unit.values()), policy_seed=policy_seed(*unit.values()),
            fault_seed=fault_seed(*unit.values(), HEALTHY_MODE, 0),
            official_horizon=next(entry["horizon"] for entry in frozen["tasks"] if entry["id"] == task),
            adapter_version=f"{benchmark}-adapter-v1",
            onset_reference_hash=semantic_sha256({"healthy_replicate": {
                **unit, "protocol_version": PROTOCOL_VERSION, "replicates": 1, "replicate_index": 0}}))

    def faults(self, healthy: FaultManifest, result: Mapping[str, Any], step_cap: int) -> Iterator[FaultManifest]:
        """A scene's fault cells; none when the policy did not solve it healthy."""
        if not result["success_or_valid"]:
            return
        completion, horizon = result["action_execution_count"], healthy.official_horizon
        benchmark, hz = suite(self.platform)["dataset"]["id"], suite(self.platform)["control_hz"]
        # Frozen: the digest that ties every fault cell to its healthy rollout.
        reference = semantic_sha256({
            "aggregation": "successful_completion_median_half_up", "threshold": 0.5, "official_horizon": step_cap,
            "success_probability": 1.0, "clean_solvable": True, "healthy_completion_step": completion,
            "replicates": [{"replicate_index": 0, "environment_seed": healthy.environment_seed,
                            "policy_seed": healthy.policy_seed, "success": True, "completion_step": completion,
                            "result_hash": result["action_or_prediction_hash"]}]})
        mode, rate = self.form.mode, self.form.available_rate
        for steps in self.form.steps(hz):
            for state in MISSING_STATES:
                cameras = state_cameras(self.platform, state)
                for onset in self.form.onsets:
                    at = onset_step(onset, completion, horizon)
                    seed = fault_seed(benchmark, healthy.scene_or_task, healthy.episode_or_sequence, mode, cameras,
                                      onset)
                    yield replace(
                        healthy, faulted_camera_ids=cameras, fault_mode=mode, onset_fraction=onset, onset_step=at,
                        fault_seed=seed, onset_reference_hash=reference,
                        nominal_control_hz=float(hz) if steps else None,
                        stale_k=steps if mode == "stale_k" else None,
                        burst_frames=steps if mode == "burst_dropout" else None, available_rate=rate,
                        burst_sequence_hash=(burst_hash(seed, horizon - at, steps, rate) if mode == "burst_dropout"
                                             else None))

    def file(self, manifest: FaultManifest) -> str:
        """A cell's file name, which is its key."""
        return semantic_sha256({"manifest_hash": manifest.semantic_hash(),
                                "schedule_hash": semantic_sha256(schedule_from_manifest(manifest)),
                                **self.measurement}) + ".json"

    def read(self, root: Path, manifest: FaultManifest) -> Optional[dict[str, Any]]:
        path = Path(root) / "cells" / self.file(manifest)
        cell = read_record(path)
        if cell is None:
            return None
        if cell.get("manifest_hash") != manifest.semantic_hash() or not cell.get("result") or not isinstance(
                cell["result"], dict):
            raise RootError(f"{path} is not the cell its name says: {SET_ASIDE}")
        return cell["result"]


class CellRunner:
    """Executes a run's cells, reading back those that are there."""

    def __init__(self, root: Path, grid: Grid, *, open_scene: Callable[[str, int], EnvironmentAdapter],
                 policy: PolicyAdapter, config: RunnerConfig, run_binding_sha256: str,
                 max_consecutive_errors: int) -> None:
        self.root, self.grid, self.policy, self.config = Path(root), grid, policy, config
        self.open_scene = attributed("environment", open_scene)
        self.run_binding_sha256 = run_binding_sha256
        self.max_consecutive_errors, self.consecutive_errors = max_consecutive_errors, 0
        self._scene: Optional[tuple[tuple[str, int], EnvironmentAdapter]] = None
        self._error = ""  # the last error, with its paths

    def run(self, units: Sequence[tuple[str, int]], phase: str) -> None:
        """Run the "healthy" phase of the ``units``, the "fault" phase, or "all"."""
        if not units:
            print("no scene falls to this worker: --workers is more than the run's scenes", flush=True)
            return
        healthy = [self.grid.healthy(*unit) for unit in units]
        if phase != "fault":
            self._phase("healthy", healthy)
        if phase != "healthy":
            self._phase("fault", [cell for scene in healthy for cell in self.grid.faults(
                scene, self.grid.read(self.root, scene), self.config.max_environment_steps)])

    def _phase(self, phase: str, cells: Sequence[FaultManifest]) -> None:
        if not cells:
            print(f"{phase} phase: no cells, since no scene is solved healthy", flush=True)
            return
        again = "--retry-invalid runs them again"
        held = {i: result for i, cell in enumerate(cells) if (result := self.grid.read(self.root, cell)) is not None}
        raised = sum(map(is_retryable, held.values()))
        print(f"{phase} phase: {len(cells)} cells, {len(held)} of them run already"
              + (f"; {raised} raised and are kept ({again})" if raised else ""), flush=True)
        for i, manifest in enumerate(cells):
            if i not in held:
                result = held[i] = self.cell(manifest)
                print(f"[{i + 1}/{len(cells)}] {manifest.cell_id}: "
                      + (f"{result['invalid_reason']} ({result['error_type']}: {self._error})" if result["error_type"]
                         else "solved" if result["success_or_valid"] else "not solved")
                      + f", {result['action_execution_count']} steps, {result['runtime_ms'] / 1000:.0f} s", flush=True)
                self._stop_after_errors(result)
        raised = sum(map(is_retryable, held.values()))
        print(f"{phase} phase: {sum(bool(r['success_or_valid']) for r in held.values())} of {len(cells)} cells solved"
              + (f"; {raised} raised: the same command with {again}" if raised else ""), flush=True)

    def cell(self, manifest: FaultManifest) -> dict[str, Any]:
        """Run a cell and write its record, also when it raised."""
        result = plain(self._roll_out(manifest))
        path = self.root / "cells" / self.grid.file(manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_atomically(path, canonical_json({"manifest_hash": manifest.semantic_hash(), "result": result}) + "\n")
        return result

    def _stop_after_errors(self, result: Mapping[str, Any]) -> None:
        """Stop after ``max_consecutive_errors`` cells in a row that raised (0: never)."""
        self.consecutive_errors = self.consecutive_errors + 1 if is_retryable(result) else 0
        if self.consecutive_errors and self.consecutive_errors == self.max_consecutive_errors:
            raise FatalRunError(f"{self.consecutive_errors} cells in a row raised; this worker stops. The cells are "
                                "written, and --retry-invalid runs them again; a changed server needs a new run root")

    def _environment(self, manifest: FaultManifest) -> EnvironmentAdapter:
        """The scene's simulator, kept open for its next cell."""
        unit = (manifest.scene_or_task, manifest.episode_or_sequence)
        if self._scene is None or self._scene[0] != unit:
            self.close()
            self._scene = unit, self.open_scene(*unit)
        return self._scene[1]

    def _roll_out(self, manifest: FaultManifest) -> ResultRecord:
        started, audit, environment = time.perf_counter(), RolloutAudit(), None
        try:
            environment = self._environment(manifest)
            verdict = roll_out(Attributed(environment, "environment"), Attributed(self.policy, "policy"), manifest,
                               self.config, audit)
        except Exception as error:
            reason = classify(error)
            if reason is None:
                raise
            metrics: dict[str, Any] = {}
            with contextlib.suppress(Exception):          # a simulator that raised may not answer
                metrics = dict(environment.official_metrics())
            verdict, self._error = raised_verdict(error, reason, metrics), first_line(error)
        finally:
            self.policy.close()                           # a connection per cell
        return cell_result(manifest, audit, verdict, measurement=self.grid.measurement, started=started,
                           run_binding_sha256=self.run_binding_sha256)

    def close(self) -> None:
        if self._scene is not None:
            self._scene[1].close()
        self._scene = None
