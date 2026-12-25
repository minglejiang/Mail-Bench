"""What a fault is: its onset, what the lost cameras deliver, the seeds, the cells' names, and one rollout."""

import gzip
import hashlib
import json

import numpy as np
import pytest

from mail_bench.kernel.cellerrors import (CELL_ERROR_REASONS, FatalRunError, InvalidActionShape, NonFiniteAction,
                                          attributed, classify, first_line, one_line, recorded_reason)
from mail_bench.kernel.interfaces import CanonicalObservation, EnvironmentStep, PolicyOutput
from mail_bench.kernel.manifest import FaultManifest, canonical_json, plain, semantic_sha256
from mail_bench.kernel.operators import (FaultInjector, FaultSchedule, burst_available, burst_hash, control_steps_for,
                                         onset_step)
from mail_bench.kernel.runner import RolloutAudit, RunnerConfig, checked_actions, roll_out
from mail_bench.kernel.seeds import episode_seed, fault_seed, policy_seed
from mail_bench.kernel.semantic_states import MISSING_STATES, state_cameras, state_of
from mail_bench.run.cells import Grid
from mail_bench.scenes.suite import TRACKS, dataset_authorization_hash, horizons, libero_suites, ranked_form, suite

from bench import ROOT


def test_an_onset_is_a_share_of_the_completion_step_rounded_half_up_within_the_horizon():
    assert [onset_step(f, 210, 400) for f in (0.3, 0.45, 0.6)] == [63, 95, 126]           # 94.5 is 95
    assert (onset_step(0.5, 7, 400), onset_step(0.0, 7, 400), onset_step(0.9, 10, 5)) == (4, 0, 4)
    assert [control_steps_for(ms, 20) for ms in (300, 500, 1000, 325, 324, 1)] == [6, 10, 20, 7, 6, 1]


def deliveries(schedule, steps):
    """The step each frame was captured at, of a lost camera "a" and a healthy one "b"."""
    injector, found = FaultInjector(schedule), []
    for step in range(steps):
        frames = {camera: np.full((2, 2, 3), 1 + step, np.uint8) for camera in "ab"}
        sent = injector.apply(step, frames)
        assert sent.cameras["b"] is frames["b"] and sent.source_step["b"] == step and sent.availability["b"]
        frame, at = sent.cameras["a"], sent.source_step["a"]
        assert sent.availability["a"] is (at is not None) is (frame is not None)
        assert sent.faulted is (at != step or not frame.any())
        found.append("black" if frame is not None and not frame.any() else at)
        assert found[-1] in ("black", None) or (frame == 1 + at).all()
    return found


def lost(mode, onset, **settings):
    return FaultSchedule(frozenset("a"), mode=mode, onset_step=onset, **settings)


def test_what_a_lost_camera_delivers():
    assert deliveries(lost("hard_missing", 2), 5) == [0, 1, None, None, None]
    assert deliveries(lost("blackout", 2), 5) == [0, 1, "black", "black", "black"]
    assert deliveries(lost("freeze", 2), 5) == [0, 1, 1, 1, 1]
    assert deliveries(lost("freeze", 0), 3) == [None] * 3                        # nothing to hold
    assert deliveries(lost("stale_k", 4, stale_k=2), 7) == [0, 1, 2, 3, 2, 3, 4]
    assert deliveries(lost("stale_k", 1, stale_k=3), 6) == [0, None, None, 0, 1, 2]
    burst = deliveries(lost("burst_dropout", 1, burst_frames=2, available_rate=0.5, fault_seed=5), 40)
    blocks = [burst[1 + 2 * block:3 + 2 * block] for block in range(19)]
    assert burst[0] == 0 and blocks[0] == [None, None]                            # the first block never delivers
    assert all(block in ([None, None], [1 + 2 * i, 2 + 2 * i]) for i, block in enumerate(blocks))
    assert 0 < sum(block != [None, None] for block in blocks) < 18
    assert [burst_available(5, step, 2, 0.5) for step in range(39)] == [at is not None for at in burst[1:]]
    assert deliveries(lost("burst_dropout", 0, burst_frames=2, available_rate=1.0), 5) == [None, None, 2, 3, 4]
    with pytest.raises(ValueError, match="strictly increasing"):
        injector = FaultInjector(lost("freeze", 0))
        injector.apply(1, {}), injector.apply(1, {})


def test_the_seeds_and_the_burst_draws_are_the_published_ones():
    def seed(namespace, *parts):
        text = json.dumps({"namespace": namespace, "parts": [*parts]}, separators=(",", ":"), sort_keys=True)
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")

    unit, version = ("robocasa", "OpenDrawer", 3), "mail_bench_perturbation_v1"
    assert episode_seed(*unit) == seed("mcr.env", *unit, version)
    assert policy_seed(*unit) == seed("mcr.policy", *unit, version)
    assert fault_seed(*unit, "freeze", ("a", "b"), 0.3) == seed("mcr.fault", *unit, version, "freeze", ["a", "b"], 0.3)
    draw = int.from_bytes(hashlib.sha256(b"mcr_bench.burst|9|4|avail").digest()[:8], "big") / 2 ** 64
    assert not burst_available(9, 4 * 6, 6, draw) and burst_available(9, 4 * 6, 6, draw + 1e-12)
    bits = "".join("01"[burst_available(9, step, 6, 0.5)] for step in range(50))
    assert burst_hash(9, 50, 6, 0.5) == hashlib.sha256(bits.encode()).hexdigest() and bits.startswith("000000")


MEASUREMENT = {"method_id": "m", "checkpoint_hash": "c", "method_config_hash": "f", "runner_config_hash": "r",
               "dataset_authorization_hash": "d"}
#: The digest of the names of one scene's fault cells on each grid. Under another name a published cell would run again.
NAMES = {
    ("robocasa365", None): "18599f93003ce5f7", ("robocasa365", "blackout"): "95e3d9e58a68f542",
    ("robocasa365", "freeze"): "343e1567e01ec1a2", ("robocasa365", "stale"): "1a46b7e60870ec5b",
    ("robocasa365", "burst"): "9189ef54ee1f681b", ("libero", None): "e162a920504f3053",
    ("libero", "blackout"): "7ae41acb8a0bd987", ("libero", "freeze"): "1e91098262ed2be9",
    ("libero", "stale"): "22405efee4d0a1c7", ("libero", "burst"): "04f38f6d194e829b",
}


@pytest.mark.parametrize("platform, track", NAMES)
def test_a_cells_file_is_named_as_the_published_cells_are(platform, track):
    grid = Grid(platform=platform, form=ranked_form(track), measurement=MEASUREMENT, split_of=lambda task, episode: "s")
    healthy = grid.healthy(next(iter(horizons(platform))), 0)
    result = {"success_or_valid": True, "action_execution_count": 101, "action_or_prediction_hash": "0" * 64}
    cells = list(grid.faults(healthy, result, max(horizons(platform).values())))
    assert len(cells) == len({grid.file(cell) for cell in cells}) == 9
    assert semantic_sha256([grid.file(cell) for cell in cells])[:16] == NAMES[platform, track]
    # A scene that is not solved healthy has no completion step to place an onset by.
    assert list(grid.faults(healthy, {**result, "success_or_valid": False}, 1050)) == []


def test_every_published_healthy_cell_has_the_name_this_kernel_gives_it():
    # RoboCasa365's scenes are of its target split; a LIBERO scene's split is its suite.
    splits = {task: name for name, tasks in libero_suites().items() for task in tasks}
    checked = expected = 0
    for path in sorted((ROOT / "results").glob("*/*/score.json")):
        record = json.loads(path.read_text())
        expected += sum(task["scenes"] for task in record["tasks"])
        # The kernel's part of the measurement: the dataset, and the policy's actions per query.
        held, cap = record["measurement_identity"], max(horizons(record["platform"]).values())
        assert held["dataset_authorization_hash"] == dataset_authorization_hash(record["platform"])
        assert held["runner_config_hash"] in {semantic_sha256(RunnerConfig(cap, executed)) for executed in (1, 5, 16)}
        grid = Grid(platform=record["platform"], form=ranked_form(record["track"]),
                    measurement=record["measurement_identity"],
                    split_of=lambda task, episode: splits.get(task, "target"))
        with gzip.open(path.parent / "cells.jsonl.gz", "rt") as lines:
            for row in map(json.loads, lines):
                if row["fault_mode"] == "healthy":
                    assert grid.file(grid.healthy(row["task"], row["episode_index"])) == row["semantic_key"] + ".json"
                    checked += 1
    assert checked == expected > 0


def test_a_manifest_that_no_cell_has_is_refused():
    fields = dict(dataset_version="", split="", scene_or_task="t", episode_or_sequence=0, camera_ids=("a", "b"),
                  environment_seed=0, policy_seed=0, fault_seed=0, official_horizon=10, adapter_version="",
                  onset_reference_hash="")
    fault = dict(faulted_camera_ids=("a",), fault_mode="hard_missing", onset_step=3)
    FaultManifest(**fields), FaultManifest(**fields, **fault)
    for change in ({"onset_step": 10}, {"onset_step": None}, {"faulted_camera_ids": ()}, {"faulted_camera_ids": ("c",)},
                   {"fault_mode": "stale_k"}, {"fault_mode": "burst_dropout"}, {"fault_mode": "flicker"},
                   {"fault_mode": "healthy"}):
        with pytest.raises(ValueError, match="no cell of this kernel"):
            FaultManifest(**fields, **{**fault, **change})
    # A cell's id keeps an onset that three digits would round.
    assert FaultManifest(**fields, **fault, onset_fraction=0.1234567).cell_id.endswith("|onset=0.1234567|dur=end")


def test_plain_json_is_the_same_whatever_held_it():
    held = {"b": np.float64(0.1), "a": (np.arange(2), {3, 1}), "c": None}
    assert canonical_json(held) == '{"a":[[0,1],[1,3]],"b":0.1,"c":null}' and plain(np.int64(3)) == 3
    for bad in (float("nan"), object()):
        with pytest.raises((ValueError, TypeError)):
            canonical_json(bad)


# ---------------------------------------------------------------------------- one rollout
class Corridor:
    """An environment of numbered frames that ends, solved, after ``length`` steps."""

    def __init__(self, length):
        self.length, self.done = length, []

    def observe(self):
        step = len(self.done)
        every = {name: dict.fromkeys("ab", step) for name in ("capture_time_ms", "arrival_time_ms", "sequence_id")}
        return CanonicalObservation(step=step, cameras={camera: np.full(3, step + 1) for camera in "ab"},
                                    availability=dict.fromkeys("ab", True), language="go", **every)

    def reset(self, environment_seed):
        return self.observe()

    def step(self, action):
        self.done.append(action)
        return EnvironmentStep(self.observe(), terminated=len(self.done) == self.length)

    def success(self):
        return len(self.done) == self.length

    def official_metrics(self):
        return {}


class Asked:
    """A policy that answers with chunks of five and keeps what it was told."""

    def __init__(self):
        self.asked, self.told = [], []

    def announce_episode(self, context):
        self.episode = context

    def reset(self, seed):
        self.seed = seed

    def act(self, observation):
        self.asked.append(observation)
        return PolicyOutput([np.array([observation.step, i]) for i in range(5)])

    def invalidate_action_chunk(self, reason, step):
        self.told.append((reason, step))


def rollout(length=12, cap=99, executed=3, **fault):
    environment, policy, audit = Corridor(length), Asked(), RolloutAudit()
    manifest = FaultManifest(
        dataset_version="", split="", scene_or_task="t", episode_or_sequence=0, camera_ids=("a", "b"),
        environment_seed=0, policy_seed=8, fault_seed=5, official_horizon=50, adapter_version="",
        onset_reference_hash="",
        **({"faulted_camera_ids": ("a",), **fault} if fault else {}))
    verdict = roll_out(environment, policy, manifest, RunnerConfig(cap, executed), audit)
    assert policy.seed == 8 and policy.episode.instruction == "go"
    return environment, policy, audit, verdict


def test_a_policy_is_asked_when_its_actions_run_out():
    environment, policy, audit, verdict = rollout()
    assert audit.query_steps == [0, 3, 6, 9] and policy.told == [
        ("matched_replanning_cap", 2), ("matched_replanning_cap", 5), ("matched_replanning_cap", 8), (
            "matched_replanning_cap", 11)]
    assert [action.tolist() for action in environment.done[:4]] == [[0, 0], [0, 1], [0, 2], [3, 0]]
    assert (verdict["success_or_valid"], verdict["failure_reason"], audit.native_action_chunk_length) == (True, None, 5)
    # The whole chunk, where the policy declares it.
    assert rollout(executed=5)[2].query_steps == [0, 5, 10] and rollout(executed=5)[1].told == []
    environment, _, _, verdict = rollout(length=30, cap=7)
    assert (len(environment.done), verdict["failure_reason"]) == (7, "max_environment_steps")


def test_a_camera_that_is_lost_reaches_the_policy_at_once_and_one_that_returns_with_the_next_query():
    _, policy, audit, _ = rollout(fault_mode="hard_missing", onset_step=4)
    assert audit.query_steps == [0, 3, 4, 7, 10] and ("availability_change", 4) in policy.told
    assert [sorted(c for c, there in seen.availability.items() if not there) for seen in policy.asked] == [
        [], [], ["a"], ["a"], ["a"]]
    assert (audit.realized_onset_step, audit.faulted_observations_consumed, audit.post_fault_action_steps,
            audit.max_actions_after_fault_query) == (4, 3, 8, 3)
    # Black, held or delayed frames are announced by nothing.
    _, policy, audit, _ = rollout(fault_mode="blackout", onset_step=4)
    assert audit.query_steps == [0, 3, 6, 9] and audit.realized_onset_step == 6
    # Lost at step 1 and back at step 3: the actions chosen at step 1 run on.
    _, policy, audit, _ = rollout(length=7, fault_mode="burst_dropout", onset_step=1, burst_frames=2,
                                  available_rate=1.0)
    assert audit.query_steps == [0, 1, 4] and policy.told[0] == ("availability_change", 1)
    assert [seen.availability["a"] for seen in policy.asked] == [True, False, True]


def test_an_action_no_simulator_takes_is_refused():
    for actions, error in (([[1.0], [np.inf]], NonFiniteAction), ([[1.0], [1.0, 2.0]], InvalidActionShape),
                           ([["1"]], InvalidActionShape), ([[True]], InvalidActionShape), ([[1j]], InvalidActionShape),
                           ([], InvalidActionShape)):
        with pytest.raises(error):
            checked_actions(actions)
    assert len(checked_actions(np.zeros((4, 7)))) == 4


def test_every_error_of_a_rollout_has_one_reason():
    def raised_by(origin, error):
        def call():
            raise error

        with pytest.raises(type(error)) as caught:
            attributed(origin, call)()
        return classify(caught.value)

    assert raised_by("policy", TimeoutError()) == "policy_timeout"
    assert raised_by("policy", ConnectionError()) == raised_by("policy", RuntimeError()) == "protocol_error"
    assert raised_by("environment", TimeoutError()) == "simulator_exception"
    assert (classify(ValueError()), classify(NonFiniteAction()), classify(InvalidActionShape())) == (
        "other", "invalid_action_nonfinite", "invalid_action_shape")
    assert classify(FatalRunError()) is None
    assert recorded_reason({"error_type": "X", "invalid_reason": "a new one"}) == "other"
    assert recorded_reason({"error_type": None, "invalid_reason": "other"}) is None
    assert set(CELL_ERROR_REASONS) >= {"other", "policy_timeout"}
    assert one_line(OSError("no /home/somebody/file.txt here\nmore")) == "no <path> here"
    for text, kept in (("in='/a/b.py'", "in='<path>'"), (r"at C:\a\b", "at <path>"), ("~/a/b", "~<path>"),
                       ("KeyError: 'observation/images/wrist'", "KeyError: 'observation/images/wrist'")):
        assert one_line(ValueError(text)) == kept
    assert len(one_line(ValueError("x" * 999))) == len(first_line(ValueError("x" * 999))) == 300
    # The terminal shows the path; a character that no file can hold is escaped in both.
    assert first_line(OSError("no /home/somebody/file.txt\udcff here")) == "no /home/somebody/file.txt\\udcff here"
    assert one_line(ValueError("\udcff")) == "\\udcff"


def test_the_missing_states_are_the_same_three_on_every_platform():
    assert [state_cameras("robocasa365", state) for state in MISSING_STATES] == [
        ("robot0_eye_in_hand",), ("robot0_agentview_left", "robot0_agentview_right"),
        ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")]
    assert [state_cameras("libero", state) for state in MISSING_STATES] == [
        ("robot0_eye_in_hand",), ("agentview",), ("agentview", "robot0_eye_in_hand")]
    assert state_of("robocasa365", ()) == "healthy" and state_of("robocasa365", ("robot0_agentview_left",)) is None
    assert set(TRACKS) == {track for _, track in NAMES if track} and suite("libero")["control_hz"] == 20
