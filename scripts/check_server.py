#!/usr/bin/env python3
"""Check a policy server before a run. No simulator is needed.

The server is held to what ``scripts/run.py`` holds it to. Then it answers short cells on a synthetic scene, under two
seeds and with cameras lost in every way. A check that fails would stop a run or fail its cells; a warning may cost the
policy its scores. Exit status: 0 when no check fails, 1 otherwise.

    python scripts/check_server.py --platform robocasa365 --policy-port 9000 --model-revision <revision> \\
        --inventory-sha256 <digest>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OK, FAIL, WARN, SKIPPED = "ok", "FAIL", "warn", "skipped"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", choices=("robocasa365", "libero"), required=True)
    parser.add_argument("--policy-host", default="127.0.0.1", help="default %(default)s")
    parser.add_argument("--policy-port", type=int, default=9000, help="default %(default)s")
    parser.add_argument("--policy-timeout", type=float, default=600.0,
                        help="how many seconds the server may send nothing while a reply is due (default %(default)g)")
    parser.add_argument("--second-port", type=int,
                        help="a second process of the same server, which must give the same actions")
    for pin in ("model-revision", "inventory-sha256", "checkpoint-sha256"):
        parser.add_argument(f"--{pin}", help="what an --official run will pin")
    args = parser.parse_args()
    if args.second_port == args.policy_port:
        parser.error("--second-port is the port of another process")
    if not 0 < args.policy_timeout < float("inf"):
        parser.error("--policy-timeout is a number of seconds above 0")
    return args


def synthetic_scene(adapter, task: str):
    """Noise frames through the platform's adapter, in a task that no action solves."""
    import numpy as np

    from mail_bench.platforms.adapter import flat_action
    from mail_bench.scenes.suite import suite

    noise = np.random.default_rng(0)
    raw = {key: noise.integers(0, 256, (256, 256, 3), dtype=np.uint8) for key in adapter.CAMERA_KEYS.values()}
    # A zero quaternion would give NaN in a server that converts rotations.
    raw.update({key: np.array([0.0, 0.0, 0.0, 1.0]) if width == 4 else np.zeros(width)
                for key, width in adapter.STATE_LAYOUT})

    class Scene(adapter):
        def _replay(self):
            return raw, ""

        def _execute(self, action):
            flat_action(action, adapter.ACTION_DIM)
            return raw, 0.0, False, False

    simulator = SimpleNamespace(control_freq=suite(adapter.PLATFORM)["control_hz"], close=lambda: None)
    scene = SimpleNamespace(task=task, episode_index=0, identity=None, state0_sha256=None)
    return Scene(simulator, scene, {adapter.LANGUAGE_KEY: "close the lid"}, "", None)


class Checker:
    def __init__(self, args) -> None:
        from mail_bench.kernel.semantic_states import platform_cameras
        from mail_bench.kernel.seeds import policy_seed
        from mail_bench.platforms import scene_adapter
        from mail_bench.scenes.suite import horizons, suite

        self.args, self.adapter, self.cameras = args, scene_adapter(args.platform), platform_cameras(args.platform)
        self.tasks, self.failed, self.warnings, self.unanswered = tuple(horizons(args.platform)), [], 0, False
        #: Whether the same seed gave the same actions.
        self.repeats = False
        # Above 2^63, as half of a run's seeds are.
        self.seed = next(seed for task in self.tasks for episode in range(suite(args.platform)["scenes_per_task"])
                         if (seed := policy_seed(suite(args.platform)["dataset"]["id"], task, episode)) >= 2 ** 63)

    def say(self, status: str, what: str, detail: str) -> None:
        print(f"[{status:^7s}] {what}: {detail}", flush=True)
        self.failed += [what] if status == FAIL else []
        self.warnings += status == WARN

    def connect(self, port: int):
        """A client that keeps the chunks it receives."""
        import numpy as np

        from mail_bench.policy_api import GenericSocketPolicyAdapter

        class Client(GenericSocketPolicyAdapter):
            chunks: list = []

            def act(self, observation):
                output = super().act(observation)
                self.chunks.append(np.asarray(output.actions))
                return output

        args = self.args
        pins = {key: getattr(args, key) for key in ("model_revision", "inventory_sha256", "checkpoint_sha256")}
        client = Client(host=args.policy_host, port=port, timeout_seconds=args.policy_timeout,
                        environment_cameras=self.cameras, expected_identity=pins)
        client.connect()
        return client

    def cell(self, what: str, client, seed: int, lost: Sequence[str] = (), mode: str = "hard_missing",
             in_a_chunk: bool = False) -> Optional[list[Any]]:
        """The chunks of one cell, its ``lost`` cameras failing from the second query on or inside the first chunk; None
        when the cell raised."""
        from mail_bench.kernel.cellerrors import Attributed, classify, first_line
        from mail_bench.kernel.manifest import HEALTHY_MODE, FaultManifest
        from mail_bench.kernel.runner import RolloutAudit, RunnerConfig, roll_out

        client.chunks = []
        # A checkpoint for one LIBERO suite answers that suite's tasks only.
        suite = client.server_identity.get("libero_suite")
        task = next((task for task in self.tasks if suite and task.startswith(f"{suite}_")), self.tasks[0])
        scene = synthetic_scene(self.adapter, task)
        # Leaves a second query even when one chunk covers the episode.
        horizon = min(client.declaration.native_execution_horizon, scene.official_horizon - 1)
        onset = (horizon + 1) // 2 if in_a_chunk else horizon
        # A burst has a third query, when its cameras are back.
        burst = mode == "burst_dropout"
        manifest = FaultManifest(
            dataset_version="", split="", scene_or_task=task, episode_or_sequence=0, camera_ids=self.cameras,
            environment_seed=0, policy_seed=seed, fault_seed=0, official_horizon=scene.official_horizon,
            adapter_version="", onset_reference_hash="", faulted_camera_ids=tuple(lost),
            fault_mode=mode if lost else HEALTHY_MODE, onset_step=onset if lost else None,
            burst_frames=1 if burst else None, available_rate=1.0 if burst else None)
        audit = RolloutAudit()
        try:
            roll_out(scene, Attributed(client, "policy"), manifest,
                     RunnerConfig((2 if burst else 1) * horizon + 1, horizon), audit)
        except Exception as error:  # noqa: BLE001
            reason, query = classify(error), len(audit.query_steps) + 1
            self.say(WARN if reason == "invalid_action_nonfinite" else FAIL, what,
                     f"query {query} raised {type(error).__name__}: {first_line(error)} "
                     + ("(the run would stop)" if reason is None else f"(a cell would fail with {reason})"))
            return None
        finally:
            started = time.monotonic()
            client.close()  # a connection per cell, as in a run
            self.unanswered |= time.monotonic() - started > 4
        return client.chunks

    def run(self) -> None:
        import numpy as np

        from mail_bench.kernel.semantic_states import MISSING_STATES, state_cameras
        from mail_bench.run.start import resolve_runtime_contract
        from mail_bench.scenes.suite import suite as frozen_suite

        args = self.args
        try:
            client = self.connect(args.policy_port)
            identity = client.server_identity
            suite = (identity.get("libero_suite") if args.platform == "libero" else
                     frozen_suite(args.platform)["suite_id"])
            declared = resolve_runtime_contract(identity, platform=args.platform, cameras=self.cameras,
                                                action_dimension=self.adapter.ACTION_DIM, suite=suite)
        except (OSError, RuntimeError, ValueError, OverflowError) as error:
            self.say(FAIL, "declaration", f"{type(error).__name__}: {error}")
            return
        if declared.model_id == "my_policy":
            self.say(WARN, "model_id", "still the template's, my_policy: every cell and every ranking carries it")
        self.say(OK, "declaration", f"{declared.model_id}, {declared.native_execution_horizon} of "
                                    f"{declared.predicted_action_chunk} actions executed per query"
                                    + (f"; run it with --suite {suite}" if args.platform == "libero" and suite else ""))
        pins = ("model_revision", declared.weight_digest_field)
        if not identity.get("model_revision"):
            self.say(FAIL, "weights", "the server names no model_revision, which an --official run pins")
        elif any(getattr(args, pin) is None for pin in pins):
            self.say(SKIPPED, "weights", "an --official run pins "
                     + " and ".join(f"{pin} {identity[pin]}" for pin in pins))
        else:
            self.say(OK, "weights", "as named here")

        healthy = self.cell("healthy cell", client, self.seed)
        if healthy is None and self.failed:
            return
        if healthy:
            self.say(OK, "healthy cell", f"two chunks of shape {healthy[0].shape}")
            self.seeds(client, declared, healthy)
        else:
            self.say(SKIPPED, "same seed, another seed", "the healthy cell gave no actions to compare")
        for state in MISSING_STATES:
            cameras = state_cameras(args.platform, state)
            lost = self.cell(state, client, self.seed, cameras)
            if not lost:
                continue
            declares = set(cameras) & set(declared.policy_visible_cameras)
            same = healthy and np.array_equal(healthy[1], lost[1])
            if same and declares and declared.availability_consumed_by_policy:
                self.say(WARN, state, "the healthy query's actions, although the server declares that it reads "
                                      "availability")
            elif self.repeats and not (same or declares or declared.stateful_policy):
                self.say(WARN, state, "other actions than the healthy query's, although the server does not declare "
                                      f"{', '.join(cameras)}")
            else:
                self.say(OK, state, "answered")
        if declared.native_execution_horizon > 1 and self.cell("vision lost within a chunk", client, self.seed,
                                                               self.cameras, in_a_chunk=True):
            self.say(OK, "vision lost within a chunk", "answered, between two scheduled queries")
        for what, mode, sent in (("freeze and stale tracks", "freeze", "a frame without a capture time"),
                                 ("blackout track", "blackout", "black frames"),
                                 ("burst track", "burst_dropout", "cameras that come back")):
            if self.cell(what, client, self.seed, self.cameras, mode):
                self.say(OK, what, f"{sent}: answered")
        if args.second_port is None:
            self.say(SKIPPED, "second process", "start the server once more and give its --second-port: a run may be "
                                                "served by several processes, which must agree")
        else:
            self.second(identity, healthy)
        if self.unanswered:
            self.say(WARN, "disconnect", "not answered: the kernel waits five seconds for it after every cell")

    def seeds(self, client, declared, healthy) -> None:
        """The same seed again, and another."""
        import numpy as np

        def same(chunks) -> bool:
            return all(map(np.array_equal, healthy, chunks))

        again = self.cell("same seed", client, self.seed)
        if again:
            self.repeats = same(again)
            self.say(*((OK, "same seed", "the same actions") if self.repeats else (
                WARN, "same seed", "other actions: let reset clear what the policy remembers and seed every source of "
                                   "randomness, so that a scene's fault cells share its healthy rollout's random "
                                   "stream")))
        other = self.cell("another seed", client, self.seed - 1)
        if other:
            deterministic = declared.policy_determinism == "deterministic"
            if same(other):
                self.say(*((OK, "another seed", "the same actions, as declared") if deterministic else (
                    WARN, "another seed", "the same actions: seed the model's sampler in reset, or declare "
                                          "policy_determinism: deterministic")))
            elif deterministic and self.repeats:
                self.say(WARN, "another seed", "other actions, although the server declares policy_determinism: "
                                               "deterministic")
            else:
                self.say(OK, "another seed", "other actions")

    def second(self, identity, healthy) -> None:
        """A second process of the server, compared with the first."""
        import numpy as np

        from mail_bench.policy_api.identity import changed_keys

        try:
            client = self.connect(self.args.second_port)
        except (OSError, OverflowError, RuntimeError, ValueError) as error:
            self.say(FAIL, "second process", f"{type(error).__name__}: {error}")
            return
        differing = changed_keys(identity, client.server_identity)
        if differing:
            self.say(FAIL, "second process", f"another identity ({', '.join(differing)} differ): a run is one server "
                                             "configuration")
        chunks = self.cell("second process", client, self.seed)
        if chunks and healthy:
            self.say(*((OK, "second process", "the same actions") if all(map(np.array_equal, healthy, chunks)) else (
                WARN, "second process", "other actions: the protocol asks two processes of a server to agree")))


def main() -> None:
    if sys.stdout:
        sys.stdout.reconfigure(errors="backslashreplace")
    checker = Checker(parse_args())
    checker.run()
    if checker.failed:
        raise SystemExit(f"\nFAILED: {', '.join(checker.failed)}")
    print("\nNo check failed" + (f"; {checker.warnings} warnings." if checker.warnings > 1 else
                                 "; 1 warning." if checker.warnings else "."))


if __name__ == "__main__":
    main()
