"""The :class:`FaultManifest` that defines a cell, the :class:`ResultRecord` it leaves, and their digests."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Optional

from .operators import FAULT_MODES

HEALTHY_MODE = "healthy"
PROTOCOL_VERSION = "mail_bench_perturbation_v1"

#: The same in every cell's identity, and so part of every published key.
FROZEN_IDENTITY: dict[str, Any] = {
    "perturbation_family": "availability", "duration_fraction": 1.0, "end_step": None, "recovery_mode": "none",
    "onset_fallback": False,
    **dict.fromkeys((
        "severity", "distance_scale", "translation_norm", "azimuth_delta_deg", "elevation_delta_deg",
        "rotation_geodesic_deg", "fov_delta_deg", "corruption_operator", "corruption_parameters", "nominal_camera_fps",
        "capture_schedule_hash", "packet_trace_hash", "timestamp_visibility_mode", "lag_control_steps", "lag_ms",
        "fps_ratio", "jitter_profile", "clock_mapping_version", "reorder_profile")),
}


def plain(value: Any) -> Any:
    """``value`` as JSON data: dataclasses as objects, sets sorted, NumPy arrays as lists."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): plain(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(inner) for inner in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(inner) for inner in value), key=lambda inner: json.dumps(inner, sort_keys=True))
    if hasattr(value, "tolist"):          # a NumPy array or scalar, without importing NumPy
        return plain(value.tolist())
    raise TypeError(f"{type(value).__name__} is not JSON data")


def canonical_json(value: Any) -> str:
    """JSON with sorted keys and no whitespace; NaN and Inf are refused."""
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def semantic_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FaultManifest:
    """What defines one cell."""

    dataset_version: str
    split: str
    scene_or_task: str
    episode_or_sequence: int
    camera_ids: tuple[str, ...]
    environment_seed: int
    policy_seed: int
    fault_seed: int
    official_horizon: int
    adapter_version: str
    #: The digest of the healthy rollout that the onset was taken from.
    onset_reference_hash: str
    faulted_camera_ids: tuple[str, ...] = ()
    fault_mode: str = HEALTHY_MODE
    onset_fraction: float = 0.0
    #: In control steps; None for a healthy cell.
    onset_step: Optional[int] = None
    #: The length in control steps and the control rate; a burst's rate and the hash of its blocks.
    stale_k: Optional[int] = None
    burst_frames: Optional[int] = None
    nominal_control_hz: Optional[float] = None
    available_rate: Optional[float] = None
    burst_sequence_hash: Optional[str] = None
    protocol_version: str = field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        lost, length = self.faulted_camera_ids, {"stale_k": self.stale_k, "burst_dropout": self.burst_frames}
        if self.is_healthy:
            sound = not lost and self.onset_step is None
        else:
            sound = (self.fault_mode in FAULT_MODES and lost and set(lost) <= set(self.camera_ids)
                     and self.onset_step is not None and 0 <= self.onset_step < self.official_horizon
                     and length.get(self.fault_mode, 1))
        if not sound:
            raise ValueError(f"no cell of this kernel: {self}")

    @property
    def is_healthy(self) -> bool:
        return self.fault_mode == HEALTHY_MODE

    def semantic_hash(self) -> str:
        """The digest of the cell's definition, part of its key."""
        fault = not self.is_healthy
        return semantic_sha256({**FROZEN_IDENTITY, **dataclasses.asdict(self), "healthy_reference_success": fault,
                                "subset_ranking_eligible": fault,
                                "onset_basis": "healthy_reference" if fault else "not_applicable"})

    @property
    def cell_id(self) -> str:
        """The readable cell id (read back in mail_bench.scoring.cells)."""
        length = {"stale_k": f"|stale={self.stale_k}", "burst_dropout": f"|burst={self.burst_frames}"}
        onset = f"{self.onset_fraction:g}"
        if float(onset) != self.onset_fraction:  # more digits than ``g`` keeps
            onset = repr(float(self.onset_fraction))
        return (f"{self.scene_or_task}|ep{self.episode_or_sequence}|{self.fault_mode}|"
                f"miss={'+'.join(sorted(self.faulted_camera_ids)) or 'none'}|onset={onset}|dur=end"
                f"{length.get(self.fault_mode, '')}")


@dataclass
class ResultRecord:
    """What one rollout did, as its cell file holds it."""

    cell_id: str
    clean_or_fault: str
    # The measurement, part of the cell's key.
    method_id: str
    checkpoint_hash: str
    method_config_hash: str
    runner_config_hash: str
    dataset_authorization_hash: str
    environment_seed: int
    policy_seed: int
    fault_seed: int
    #: ``official_metrics`` also names the frozen scene and the state the rollout started from.
    success_or_valid: bool = False
    failure_reason: Optional[str] = None
    official_metrics: dict[str, Any] = field(default_factory=dict)
    action_execution_count: int = 0
    policy_query_count: int = 0
    #: None when the rollout raised.
    action_or_prediction_hash: Optional[str] = None
    #: The onset, and the step of the first query that read a faulted observation.
    onset_step: Optional[int] = None
    realized_onset_step: Optional[int] = None
    #: A healthy cell names its own scene here.
    onset_reference_hash: Optional[str] = None
    # The policy's exposure to the fault.
    faulted_observations_consumed: int = 0
    post_fault_action_steps: int = 0
    post_onset_query_count: Optional[int] = None
    max_actions_after_fault_query: int = 0
    native_action_chunk_length: int = 0
    mean_query_interval: Optional[float] = None
    #: False when the rollout raised or the fault never reached the policy.
    fault_cell_valid: bool = True
    invalid_reason: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    # Provenance, no part of the cell's identity.
    runtime_ms: Optional[float] = None
    run_binding_sha256: Optional[str] = None
