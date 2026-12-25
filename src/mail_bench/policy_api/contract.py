"""The declaration a policy makes to be evaluated."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Optional, Sequence

from ..kernel.manifest import semantic_sha256

PROTOCOL = "mcr-policy-v1"

REQUIRED_IDENTITY_FIELDS = (
    "protocol", "model_id", "policy_visible_cameras", "availability_consumed_by_policy", "predicted_action_chunk",
    "native_execution_horizon", "action_dimension", "stateful_policy", "reset_semantics", "training_regime")
#: Exactly one names the weights: the digest of a directory, or of one file.
WEIGHT_DIGEST_FIELDS = ("inventory_sha256", "checkpoint_sha256")
#: Optional, beside the free text of ``training_regime``.
TRAINING_REGIME_DISCLOSURE_FIELDS = (
    "training_data_scope", "adaptation_recipe", "fault_augmentation_used", "fault_types_seen_during_training")
#: A reset clears nothing, all state, or the recurrent state only.
RESET_SEMANTICS = ("stateless", "clears_all_state", "clears_policy_state_only")
SUITE_FIELDS = {"robocasa365": "suite", "libero": "libero_suite"}


class ContractError(ValueError):
    """An incomplete or contradictory declaration."""


@dataclass(frozen=True)
class PolicyDeclaration:
    model_id: str
    #: From the identity field ``weight_digest_field``.
    checkpoint_sha256: str
    weight_digest_field: str
    #: Every camera that may influence the output, sorted.
    policy_visible_cameras: tuple[str, ...]
    availability_consumed_by_policy: bool
    predicted_action_chunk: int
    native_execution_horizon: int
    action_dimension: int
    stateful_policy: bool
    reset_semantics: str
    training_regime: str
    training_disclosure: Mapping[str, Any] = field(default_factory=dict)
    #: "deterministic" (the seed cannot change the output), "stochastic" or None.
    policy_determinism: Optional[str] = None


def served_suite(identity: Mapping[str, Any], platform: str) -> Optional[str]:
    """The one suite a checkpoint serves, or None."""
    value = identity.get(SUITE_FIELDS[platform])
    return None if value is None else str(value)


def validate_declaration(identity: Mapping[str, Any], *,
                         environment_cameras: Optional[Sequence[str]] = None) -> PolicyDeclaration:
    """The declaration in a server's identity; refused when it is incomplete or contradictory."""
    def require(condition: Any, message: str) -> None:
        if not condition:
            raise ContractError(message)

    try:
        semantic_sha256(identity)               # as the run binding digests it
    except (TypeError, ValueError) as error:
        raise ContractError(f"a declaration is plain JSON data in UTF-8, without NaN or Infinity: {error}") from error
    missing = [name for name in REQUIRED_IDENTITY_FIELDS if identity.get(name) is None]
    require(not missing, f"the policy declaration lacks {missing}")
    for name in ("protocol", "model_id"):
        require(isinstance(identity[name], str) and identity[name].strip(),
                f"{name} must be a non-empty string, got {identity[name]!r}")
    for name in ("predicted_action_chunk", "native_execution_horizon", "action_dimension"):
        require(type(identity[name]) is int and identity[name] >= 1,
                f"{name} must be a positive integer, got {identity[name]!r}")
    for name in ("availability_consumed_by_policy", "stateful_policy"):
        require(isinstance(identity[name], bool), f"{name} must be true or false, got {identity[name]!r}")
    digests = [name for name in WEIGHT_DIGEST_FIELDS if identity.get(name) is not None]
    require(len(digests) == 1,
            f"a policy names its weights by exactly one of {list(WEIGHT_DIGEST_FIELDS)}, got {digests}")
    digest = identity[digests[0]]
    require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            f"{digests[0]} must be 64 hexadecimal characters in lower case, got {digest!r}")
    fingerprint = identity.get("runtime_fingerprint")
    require(fingerprint is None or isinstance(fingerprint, Mapping),
            f"runtime_fingerprint must be a mapping, got {fingerprint!r}")

    cameras = identity["policy_visible_cameras"]
    require(isinstance(cameras, (list, tuple)) and cameras and all(isinstance(camera, str) for camera in cameras)
            and len(set(cameras)) == len(cameras),
            f"policy_visible_cameras must be a list of one or more different camera ids, got {cameras!r}")
    unknown = set(cameras) - set(cameras if environment_cameras is None else environment_cameras)
    require(not unknown, f"the policy declares cameras the platform does not provide: {sorted(unknown)}")

    regime, reset = str(identity["training_regime"]).strip(), identity["reset_semantics"]
    require(regime, "training_regime must say how the policy was trained")
    require(reset in RESET_SEMANTICS, f"reset_semantics is one of {list(RESET_SEMANTICS)}, got {reset!r}")
    require(not (reset == "stateless" and identity["stateful_policy"]),
            "reset_semantics 'stateless' contradicts stateful_policy true")
    require(identity["native_execution_horizon"] <= identity["predicted_action_chunk"],
            "native_execution_horizon exceeds predicted_action_chunk: a policy cannot execute more actions than it "
            "predicted")
    determinism = identity.get("policy_determinism")
    require(determinism in (None, "deterministic", "stochastic"),
            f"policy_determinism is 'deterministic' or 'stochastic', got {determinism!r}")
    return PolicyDeclaration(
        model_id=identity["model_id"].strip(), checkpoint_sha256=digest, weight_digest_field=digests[0],
        policy_visible_cameras=tuple(sorted(cameras)), reset_semantics=reset, training_regime=regime,
        policy_determinism=determinism,
        **{name: identity[name] for name in ("availability_consumed_by_policy", "predicted_action_chunk",
                                             "native_execution_horizon", "action_dimension", "stateful_policy")},
        training_disclosure={name: identity[name] for name in TRAINING_REGIME_DISCLOSURE_FIELDS
                             if identity.get(name) is not None})
