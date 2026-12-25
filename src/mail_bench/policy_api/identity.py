"""What of a policy server's identity a run is bound to."""

from __future__ import annotations

from typing import Any, Mapping

#: Fields that may differ between two starts of one configuration.
VOLATILE_FINGERPRINT_KEYS = frozenset({
    "model_load_seconds", "cuda_visible_devices", "device", "fingerprint_hash", "python_executable",
    "host", "port", "pid", "hostname", "started_at", "rendering",
    "benchmark_git_commit", "benchmark_worktree_dirty", "benchmark_diff_hash", "platform",
})


def identity_parts(identity: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The served configuration, and the runtime fingerprint without its volatile keys."""
    served = {key: value for key, value in identity.items() if key != "runtime_fingerprint"}
    if isinstance(served.get("policy_visible_cameras"), list):
        # Sorted: a server may list a set, in another order at every start.
        served["policy_visible_cameras"] = sorted(map(str, served["policy_visible_cameras"]))
    fingerprint = {key: value for key, value in (identity.get("runtime_fingerprint") or {}).items()
                   if key not in VOLATILE_FINGERPRINT_KEYS}
    if isinstance(fingerprint.get("gpu_names"), list):
        # The models only: how many are visible follows CUDA_VISIBLE_DEVICES.
        fingerprint["gpu_names"] = sorted(set(map(str, fingerprint["gpu_names"])))
    return {"served_identity": served, "server_fingerprint": fingerprint}


def flat(value: Any, prefix: str = "") -> dict[str, Any]:
    """The leaves of a nested mapping by their dotted names."""
    if not isinstance(value, Mapping) or not value:
        return {prefix: value}
    out: dict[str, Any] = {}
    for key, inner in value.items():
        out.update(flat(inner, f"{prefix}.{key}" if prefix else str(key)))
    return out


def changed_keys(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    old, new = flat(identity_parts(before)), flat(identity_parts(after))
    return sorted(key.partition(".")[2] for key in old.keys() | new.keys() if old.get(key) != new.get(key))
