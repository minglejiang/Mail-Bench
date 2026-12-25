#!/usr/bin/env python3
"""A policy server to fill in. Copy this file to ``servers/my_policy.py``, say what your policy is in ``DECLARATION``,
and put your model into ``load``, ``reset`` and ``act``.

    python servers/my_policy.py --checkpoint <dir> --model-revision <revision> --port 9000

As it is, it answers small seeded noise, for RoboCasa365. docs/MAIL_BENCH_PROTOCOL.md describes the protocol ("The
policy server").
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Not needed where mail-bench is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from mail_bench.policy_api.contract import ContractError  # noqa: E402
from mail_bench.policy_api.template import ServedPolicy, serve  # noqa: E402
from mail_bench.run.io import given_path  # noqa: E402

#: Actions per ``act``, how many of them are executed, and values per action (RoboCasa365: 12; LIBERO: 7).
CHUNK, HORIZON, ACTION_DIM = 16, 8, 12
DECLARATION = {
    # The name the results are published under.
    "model_id": "my_policy",
    # Every camera that may influence the output. LIBERO's are "agentview" and "robot0_eye_in_hand".
    "policy_visible_cameras": ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
    "predicted_action_chunk": CHUNK,
    "native_execution_horizon": HORIZON,
    "action_dimension": ACTION_DIM,
    # How it was trained, in your own words. training_data_scope, adaptation_recipe, fault_augmentation_used and
    # fault_types_seen_during_training may say more.
    "training_regime": "placeholder: seeded Gaussian noise",
    # Optional:
    # "policy_determinism": "deterministic"       the seed cannot change the output
    # "availability_consumed_by_policy": True     it reads observation.availability
    # "stateful_policy": True                     it keeps state between queries, and has invalidate(reason, step)
    # "reset_semantics": "clears_all_state"       what its reset then clears, or "clears_policy_state_only"
}


class MyPolicy(ServedPolicy):
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def load(self):
        # Read the weights from self.checkpoint.
        pass

    def reset(self, seed):
        # random, NumPy and torch are seeded already; seed a generator of the model's own here. self.episode names the
        # task, its scene, its horizon and its instruction.
        self.rng = np.random.default_rng(seed)

    def act(self, observation):
        # observation.cameras[camera]: an HxWx3 uint8 frame, or None for a missing camera
        # observation.availability[camera]: False for a missing camera
        # observation.robot_state: the state vector
        # observation.language: the instruction
        # observation.step: the control step
        # docs/REFERENCE_ENVIRONMENT.md describes them; §3 of the protocol has the rest.
        return (0.01 * self.rng.standard_normal((CHUNK, ACTION_DIM))).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=given_path, required=True,
                        help="the checkpoint directory or file; its digest is printed when the server is ready")
    parser.add_argument("--model-revision", required=True, help="the revision of the weights, e.g. a commit")
    parser.add_argument("--host", default="127.0.0.1", help="default %(default)s")
    parser.add_argument("--port", type=int, default=9000, help="default %(default)s; 0 takes a free port")
    args = parser.parse_args()
    try:
        serve(MyPolicy(args.checkpoint), DECLARATION, checkpoint=args.checkpoint, model_revision=args.model_revision,
              host=args.host, port=args.port)
    except ContractError as error:
        raise SystemExit(f"refused: {error}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
