"""What the reference servers share."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Mapping, Sequence

from mail_bench.policy_api.contract import ContractError
from mail_bench.policy_api.template import ServedPolicy, serve
from mail_bench.run.runtime import inference_code


def directory(name: str) -> Path:
    """Checked before any slow import."""
    if not name or not Path(name).is_dir():
        raise argparse.ArgumentTypeError(f"there is no directory {name!r}")
    return Path(name)


def parser(description: str, model_id: str | None, port: int) -> argparse.ArgumentParser:
    if sys.stdout:  # for a terminal that cannot show a character
        sys.stdout.reconfigure(errors="backslashreplace")
    out = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("--checkpoint", type=directory, required=True, help="the checkpoint directory")
    out.add_argument("--model-id", default=model_id,
                     help="the name its results are published under" + (" (default %(default)s)" if model_id else ""))
    out.add_argument("--model-revision", required=True, help="the revision of the checkpoint")
    out.add_argument("--training-regime", default="clean_trained",
                     help="how it was trained, in your own words (default %(default)s)")
    out.add_argument("--host", default="127.0.0.1", help="the address it listens on (default %(default)s)")
    out.add_argument("--port", type=int, default=port, help="the port it listens on (default %(default)s)")
    return out


def deterministic_xla() -> str:
    """XLA flags for repeatable actions, set before jax is imported; an opposite setting is refused."""
    flags = ["--xla_gpu_autotune_level=0", "--xla_gpu_deterministic_ops=true"]
    inherited = os.environ.get("XLA_FLAGS", "")
    for flag in flags:
        if flag.split("=")[0] in inherited and flag not in inherited:
            raise SystemExit(f"XLA_FLAGS in the environment sets {flag.split('=')[0]} against the determinism this "
                             f"server requires: {inherited!r}")
    # One text, whether the environment has them already or not: it is part of the fingerprint.
    os.environ["XLA_FLAGS"] = " ".join([flag for flag in inherited.split() if flag not in flags] + flags)
    return os.environ["XLA_FLAGS"]


def deterministic_torch(device: str) -> dict[str, Any]:
    """Deterministic torch kernels, and no downloads; the facts to record."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return {"device": device, "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def check_robocasa_actions(required: bool = True) -> bool:
    """Refuse a RoboCasa with other action slots; False when it is neither installed nor ``required``."""
    import numpy as np

    from mail_bench.platforms.robocasa import ROBOCASA_ACTION_DIM, convert_action

    try:
        from robocasa.utils.env_utils import convert_action as upstream
    except ImportError:
        if required:
            raise
        return False
    probe = np.arange(ROBOCASA_ACTION_DIM, dtype=np.float32)
    ours, theirs = convert_action(probe), upstream(probe)
    if set(ours) != set(theirs) or any(not np.array_equal(ours[key], theirs[key]) for key in ours):
        raise SystemExit("the transcribed RoboCasa action interface disagrees with the installed robocasa: "
                         f"{sorted(ours)} vs {sorted(theirs)}")
    return True


def quat2axisangle(quat) -> tuple[float, float, float]:
    """robosuite's, for an (x, y, z, w) quaternion."""
    import math

    x, y, z, w = (float(value) for value in quat)
    w = min(max(w, -1.0), 1.0)
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.acos(w)
    return (x * angle / den, y * angle / den, z * angle / den)


class ReferencePolicy(ServedPolicy):
    """A reference model on a platform's cameras and state."""

    cameras: Mapping[str, str]
    state_dim: int
    resolution: int

    def __init__(self, checkpoint: Path, facts: Mapping[str, Any]) -> None:
        import numpy as np

        self.checkpoint, self.facts = Path(checkpoint).resolve(), dict(facts)
        self.absent = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)

    def runtime_facts(self) -> Mapping[str, Any]:
        return self.facts

    def inputs(self, observation, prepared: Callable[[Any], Any], dtype: str = "float32") -> tuple[dict[str, Any], Any]:
        """Each camera's ``prepared`` frame (a zero image for an absent one) and the state vector."""
        import numpy as np

        if set(observation.cameras) != set(self.cameras):
            raise ValueError(f"expected cameras {sorted(self.cameras)}, got {sorted(observation.cameras)}")
        state = np.asarray(observation.robot_state, dtype=dtype)
        if state.shape != (self.state_dim,):
            raise ValueError(f"the state must have shape ({self.state_dim},), got {state.shape}")
        frames = {}
        for camera, frame in observation.cameras.items():
            if frame is None and observation.availability[camera]:
                raise ValueError(f"{camera} is marked available but carries no frame")
            frames[camera] = self.absent if frame is None else prepared(frame)
        return frames, state

    # openpi samples from the policy's own JAX key.
    def check_openpi(self, chunk: int) -> None:
        if not hasattr(self.policy, "_rng"):
            raise SystemExit("the loaded openpi Policy has no _rng attribute to re-key on reset")
        if int(self.policy._model.action_horizon) != chunk:
            raise SystemExit(f"the model predicts {self.policy._model.action_horizon} actions, not {chunk}")

    def rekey_openpi(self, seed: int) -> None:
        import jax

        self.policy._rng = jax.random.key(seed % (1 << 32))

    # GR00T samples from torch's global generator.
    def reseed_torch(self, seed: int) -> None:
        import torch

        seed %= 1 << 32
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def serve_reference(policy: ReferencePolicy, args: argparse.Namespace, module: Any, packages: Sequence[str],
                    declared: Mapping[str, Any]) -> None:
    """Serve a policy that keeps no state and does not read availability."""
    try:
        serve(policy, {"model_id": args.model_id, "policy_visible_cameras": sorted(policy.cameras),
                       "policy_sampling_seeded": True, "deterministic_across_processes": True,
                       "training_regime": args.training_regime, "upstream": inference_code(module, packages),
                       **declared},
              checkpoint=policy.checkpoint, model_revision=args.model_revision, host=args.host, port=args.port)
    except ContractError as error:
        raise SystemExit(f"refused: {error}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    raise SystemExit("reference.py is what the four reference servers share; start one of them")
