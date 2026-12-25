"""One rollout: the fault applied to each observation, and the policy queried when its action queue is empty."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Mapping, Optional

from .cellerrors import InvalidActionShape, NonFiniteAction, one_line
from .interfaces import EnvironmentAdapter, EpisodeContext, PolicyAdapter
from .manifest import FaultManifest, ResultRecord, semantic_sha256
from .operators import FaultInjector, FaultSchedule


def checked_actions(actions: Any) -> list[Any]:
    """A chunk's actions, held to finite integers or floats of one shape."""
    import numpy as np

    shapes = set()
    for action in actions:
        try:
            array = np.asarray(action)
        except ValueError as exc:
            raise InvalidActionShape(f"the policy returned a ragged action: {exc}") from None
        if array.dtype.kind not in "iuf" or array.dtype.itemsize > 8:
            raise InvalidActionShape(f"the policy returned an action of dtype {array.dtype}; an action is integers, or "
                                     "floats of at most 64 bits")
        if not np.all(np.isfinite(array)):
            raise NonFiniteAction("the policy returned an action with NaN or Inf")
        shapes.add(array.shape)
    if len(shapes) != 1:
        raise InvalidActionShape(f"the policy returned actions of {len(shapes)} shapes in one chunk: {sorted(shapes)}")
    return list(actions)


@dataclass(frozen=True)
class RunnerConfig:
    """The step cap and the actions executed per query. Queued actions are dropped when a camera is lost, kept when one
    returns."""

    max_environment_steps: int
    max_actions_per_query: int
    invalidate_chunk_on_availability_change: bool = field(default=True, init=False)
    invalidate_chunk_on_recovery: bool = field(default=False, init=False)
    reset_visual_memory_on_recovery: bool = field(default=False, init=False)


@dataclass
class RolloutAudit:
    """What a rollout has executed so far, kept when it raises."""

    actions: list[Any] = field(default_factory=list)
    query_steps: list[int] = field(default_factory=list)
    realized_onset_step: Optional[int] = None
    faulted_observations_consumed: int = 0
    post_fault_action_steps: int = 0
    max_actions_after_fault_query: int = 0
    native_action_chunk_length: int = 0


def schedule_from_manifest(manifest: FaultManifest) -> FaultSchedule:
    if manifest.is_healthy:
        return FaultSchedule(frozenset(), fault_seed=manifest.fault_seed)
    return FaultSchedule(
        frozenset(manifest.faulted_camera_ids), mode=manifest.fault_mode, onset_step=manifest.onset_step,
        stale_k=manifest.stale_k, burst_frames=manifest.burst_frames,
        available_rate=0.5 if manifest.available_rate is None else manifest.available_rate,
        fault_seed=manifest.fault_seed)


def roll_out(environment: EnvironmentAdapter, policy: PolicyAdapter, manifest: FaultManifest, config: RunnerConfig,
             audit: RolloutAudit) -> dict[str, Any]:
    """Run one rollout, counting into ``audit``; its verdict."""
    observation = environment.reset(manifest.environment_seed)
    policy.announce_episode(EpisodeContext(
        task=manifest.scene_or_task, episode_index=manifest.episode_or_sequence,
        official_horizon=manifest.official_horizon, instruction=observation.language or None))
    policy.reset(manifest.policy_seed)
    injector, queue = FaultInjector(schedule_from_manifest(manifest)), deque()
    availability: Optional[dict[str, bool]] = None
    since_query, faulted_query, ended = 0, False, False

    def drop_queue(reason: str) -> None:
        queue.clear()
        policy.invalidate_action_chunk(reason, observation.step)

    while len(audit.actions) < config.max_environment_steps and not ended:
        delivery = injector.apply(observation.step, observation.cameras)
        before, availability = availability, delivery.availability
        # A lost camera reaches the policy at once, one that returns at its next query.
        if before not in (None, availability) and not any(availability[c] and not before[c] for c in availability):
            drop_queue("availability_change")

        if not queue:
            chunk = checked_actions(policy.act(observation.delivered(delivery)).actions)
            queue.extend(chunk)
            if faulted_query:
                audit.max_actions_after_fault_query = max(audit.max_actions_after_fault_query, since_query)
            since_query, faulted_query = 0, delivery.faulted
            audit.query_steps.append(observation.step)
            audit.native_action_chunk_length = max(audit.native_action_chunk_length, len(chunk))
            if faulted_query:
                audit.faulted_observations_consumed += 1
                if audit.realized_onset_step is None:
                    audit.realized_onset_step = observation.step

        action = queue.popleft()
        result = environment.step(action)
        audit.actions.append(action)
        since_query += 1
        audit.post_fault_action_steps += not manifest.is_healthy and observation.step >= manifest.onset_step
        if queue and since_query == config.max_actions_per_query:
            drop_queue("matched_replanning_cap")
        observation, ended = result.observation, result.terminated

    if faulted_query:
        audit.max_actions_after_fault_query = max(audit.max_actions_after_fault_query, since_query)
    success, metrics = bool(environment.success()), dict(environment.official_metrics())
    return {"success_or_valid": success, "official_metrics": metrics, "failure_reason": (
        None if success else "horizon_exhausted" if metrics.get("horizon_exhausted") else
        "terminated_without_success" if ended else "max_environment_steps")}


def raised_verdict(error: BaseException, reason: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {"success_or_valid": False, "official_metrics": metrics, "failure_reason": "cell_error",
            "invalid_reason": reason, "error_type": type(error).__name__, "error_message": one_line(error)}


def cell_result(manifest: FaultManifest, audit: RolloutAudit, verdict: dict[str, Any], *,
                measurement: Mapping[str, str], started: float, run_binding_sha256: str) -> ResultRecord:
    executed, queries, raised = len(audit.actions), len(audit.query_steps), "error_type" in verdict
    valid = not raised and (manifest.is_healthy or audit.faulted_observations_consumed > 0)
    return ResultRecord(**{
        "cell_id": manifest.cell_id,
        "clean_or_fault": "clean" if manifest.is_healthy else "fault",
        **measurement,
        "environment_seed": manifest.environment_seed,
        "policy_seed": manifest.policy_seed,
        "fault_seed": manifest.fault_seed,
        "action_execution_count": executed,
        "policy_query_count": queries,
        "action_or_prediction_hash": None if raised else semantic_sha256(audit.actions),
        "onset_step": manifest.onset_step,
        "realized_onset_step": audit.realized_onset_step,
        "onset_reference_hash": manifest.onset_reference_hash,
        "faulted_observations_consumed": audit.faulted_observations_consumed,
        "post_fault_action_steps": audit.post_fault_action_steps,
        "post_onset_query_count": (None if manifest.is_healthy else
                                   sum(step >= manifest.onset_step for step in audit.query_steps)),
        "max_actions_after_fault_query": audit.max_actions_after_fault_query,
        "native_action_chunk_length": audit.native_action_chunk_length,
        "mean_query_interval": executed / queries if queries else None,
        "fault_cell_valid": valid,
        "invalid_reason": None if valid else "fault arm consumed zero faulted observations",
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "run_binding_sha256": run_binding_sha256,
        **verdict})
