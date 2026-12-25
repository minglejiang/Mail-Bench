"""The policy server's side: the declaration, the wire, the template, the weights' digest and
scripts/check_server.py."""

import contextlib
import hashlib
import json
import os
import random
import re
import resource
import socket
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mail_bench.kernel.cellerrors import FatalRunError, NonFiniteAction
from mail_bench.kernel.interfaces import CanonicalObservation
from mail_bench.kernel.semantic_states import roles_for
from mail_bench.policy_api import GenericSocketPolicyAdapter
from mail_bench.policy_api.contract import (SUITE_FIELDS, TRAINING_REGIME_DISCLOSURE_FIELDS, ContractError,
                                            validate_declaration)
from mail_bench.policy_api.identity import identity_parts
from mail_bench.policy_api.net import recv_message, send_message
import mail_bench.policy_api.template as template
from mail_bench.policy_api.template import (ChunkRefused, ServedPolicy, error_line, policy_answers, seed_everything,
                                            serve)
from mail_bench.run.inventory import checkpoint_digest, inventory_digest

from bench import CAMERAS, DIGEST, REVISION, ROOT, WRIST, PolicyServer, cells

DECLARATION = {
    "model_id": "a-policy", "policy_visible_cameras": ["agentview"], "predicted_action_chunk": 4,
    "native_execution_horizon": 2, "action_dimension": 3, "training_regime": "none"}
IDENTITY = {"ok": True, "protocol": "mcr-policy-v1", "inventory_sha256": "a" * 64, "stateful_policy": False,
            "availability_consumed_by_policy": False, "reset_semantics": "stateless", **DECLARATION}


# ---------------------------------------------------------------------------- the declaration and the wire
@pytest.mark.parametrize("change, said", [
    *(({name: None}, f"lacks ['{name}']") for name in DECLARATION),
    ({"predicted_action_chunk": True}, "predicted_action_chunk must be a positive integer"),
    ({"action_dimension": 0}, "action_dimension must be a positive integer"),
    ({"native_execution_horizon": 5}, "native_execution_horizon exceeds predicted_action_chunk"),
    ({"stateful_policy": "no"}, "stateful_policy must be true or false"),
    ({"stateful_policy": True}, "'stateless' contradicts stateful_policy true"),
    ({"reset_semantics": "some"}, "reset_semantics is one of"),
    ({"policy_determinism": "mostly"}, "policy_determinism is"),
    ({"training_regime": "  "}, "training_regime must say"),
    ({"policy_visible_cameras": []}, "one or more different camera ids"),
    ({"policy_visible_cameras": ["agentview", "agentview"]}, "one or more different camera ids"),
    ({"policy_visible_cameras": ["agentview", "lidar"]}, "does not provide: ['lidar']"),
    ({"inventory_sha256": None}, "exactly one of"),
    ({"checkpoint_sha256": "b" * 64}, "exactly one of"),
    ({"inventory_sha256": "A" * 64}, "64 hexadecimal characters in lower case"),
    ({"inventory_sha256": "a" * 64 + "\n"}, "64 hexadecimal characters in lower case"),
    ({"runtime_fingerprint": "x"}, "runtime_fingerprint must be a mapping"),
    ({"a key of its own": [float("inf")]}, "plain JSON data in UTF-8, without NaN or Infinity"),
    ({"a key of its own": float("nan")}, "plain JSON data in UTF-8, without NaN or Infinity"),
    ({"a key of its own": "\udcff"}, "plain JSON data in UTF-8"),
])
def test_a_declaration_that_is_incomplete_or_contradicts_itself_is_refused(change, said):
    with pytest.raises(ContractError, match=re.escape(said)):
        validate_declaration({**IDENTITY, **change}, environment_cameras=["agentview", "wrist"])


def test_a_declaration_is_read_whatever_the_policy_is():
    disclosed = {"fault_augmentation_used": True, "fault_types_seen_during_training": ["hard_missing"]}
    declared = validate_declaration({
        **IDENTITY, **disclosed, "a key of its own": {"x": 1}, "training_regime": " mine ",
        "policy_visible_cameras": ["wrist", "agentview"]})
    assert declared.policy_visible_cameras == ("agentview", "wrist")           # one policy, whatever the order
    assert (declared.model_id, declared.training_regime, declared.training_disclosure) == (
        "a-policy", "mine", disclosed)
    assert (declared.checkpoint_sha256, declared.weight_digest_field) == ("a" * 64, "inventory_sha256")


def exchange(send):
    """What ``recv_message`` makes of the bytes that ``send`` puts on a socket."""
    left, right = socket.socketpair()

    def sending():
        with left, contextlib.suppress(OSError):          # the reader may be gone
            send(left)

    thread = threading.Thread(target=sending, daemon=True)
    thread.start()
    with right:
        try:
            return recv_message(right)
        finally:
            thread.join(10)


def test_the_wire_keeps_every_array_and_refuses_what_is_no_message():
    sent = {"frames": {"a": np.arange(24, dtype=np.uint8).reshape(2, 4, 3)[:, ::-1], "b": None},
            "n": [1, 2.5, "ü", True], "state": np.float32([1.5, -2]), "scalar": np.int64(7), "seed": 2 ** 64 - 1}
    received = exchange(lambda end: send_message(end, sent))
    assert np.array_equal(received["frames"]["a"], sent["frames"]["a"]) and received["frames"]["a"].dtype == np.uint8
    assert received["state"].dtype == np.float32 and received["state"].tolist() == [1.5, -2.0]
    assert (received["frames"]["b"], received["n"], received["scalar"], received["seed"]) == (
        None, [1, 2.5, "ü", True], 7, 2 ** 64 - 1)
    # As docs/MAIL_BENCH_PROTOCOL.md writes it, for a server in another language.
    header = b'{"x":{"__ndarray__":0,"dtype":"<i2","shape":[2],"nbytes":4}}'
    message = struct.pack("<I", len(header)) + header + b"\1\0\2\0"
    assert exchange(lambda end: end.sendall(message))["x"].tolist() == [1, 2]
    for bad in (b'{"x":{"__ndarray__":0}}', b'{"x":{"__ndarray__":1,"dtype":"<i2","shape":[0],"nbytes":0}}',
                b'{"x":{"__ndarray__":0,"dtype":"<i2","shape":[3],"nbytes":0}}', b"{"):
        with pytest.raises(ValueError):
            exchange(lambda end: end.sendall(struct.pack("<I", len(bad)) + bad))
    bad = b'{"x":{"__ndarray__":0}}'
    with pytest.raises(ValueError, match=r"an array it does not specify \(KeyError: 'nbytes'\)"):
        exchange(lambda end: end.sendall(struct.pack("<I", len(bad)) + bad))
    # A length in the other byte order, and a name that torch gives a type.
    with pytest.raises(ValueError, match="safety limit: its length, 4 bytes little-endian, says 1006632960"):
        exchange(lambda end: end.sendall(struct.pack(">I", 60)))
    header = b'{"x":{"__ndarray__":0,"dtype":"torch.float32","shape":[1],"nbytes":4}}'
    with pytest.raises(ValueError, match="data type 'torch.float32' not understood"):
        exchange(lambda end: end.sendall(struct.pack("<I", len(header)) + header + b"\0\0\0\0"))
    with pytest.raises(ConnectionError, match="in the middle of a message"):
        exchange(lambda end: end.sendall(b"\x05\0\0\0{"))


def test_a_reply_that_comes_before_its_request_ends_the_connection():
    """It would hand one query's actions to another."""
    class Twice(PolicyServer):
        def answer(self, message):
            if message["type"] == "reset":
                send_message(self.open[1], {"ok": True})
            return super().answer(message)

    with Twice("libero") as server:
        client = GenericSocketPolicyAdapter(port=server.port, timeout_seconds=10)
        client.reset(1)
        time.sleep(0.2)
        with pytest.raises(RuntimeError, match="sent a reply before the request was sent"):
            client.reset(2)
        client.reset(3)
        client.close()
        with pytest.raises(FatalRunError, match="model_id is 'somebody/a-policy', expected 'another'"):
            GenericSocketPolicyAdapter(port=server.port, expected_identity={"model_id": "another"}).connect()


@pytest.mark.parametrize("reply, error, said", [
    ({"ok": False, "error": "Traceback (most recent call last):\n  File x\nRuntimeError: CUDA out of memory\n"},
     RuntimeError, "policy server error on reset: RuntimeError: CUDA out of memory"),
    ({"actions": []}, RuntimeError, "the reply to reset from 127.0.0.1:{port} has neither ok: true nor an error"),
    ([1], RuntimeError, "the reply to reset from 127.0.0.1:{port} is not an object"),
    ("garbage", ValueError, "the reply to reset from 127.0.0.1:{port} cannot be read: Expecting"),
    ("silence", TimeoutError, "no reply to reset from 127.0.0.1:{port} in time: it is still loading"),
    ("the end", ConnectionError, "127.0.0.1:{port} closed the connection before it had answered reset"),
])
def test_an_exchange_that_fails_names_the_request_the_address_and_the_reason(reply, error, said):
    class Failing(PolicyServer):
        def answer(self, message):
            if message["type"] == "reset" and reply == "silence":
                time.sleep(4)
            if message["type"] == "reset" and reply == "the end":
                self.open[1].shutdown(socket.SHUT_RDWR)
            if message["type"] == "reset" and reply == "garbage":
                self.open[1].sendall(b"\x02\0\0\0{x")
            return reply if message["type"] == "reset" and not isinstance(reply, str) else super().answer(message)

    with Failing("libero") as server:
        with pytest.raises(error, match=re.escape(said.format(port=server.port))):
            GenericSocketPolicyAdapter(port=server.port, timeout_seconds=2).reset(1)


def test_an_error_is_what_stands_after_a_tracebacks_last_frame():
    """Not its last line: a message may have several, and a library may add a note."""
    text = ("Traceback (most recent call last):\n  File \"a.py\", line 1, in f\n    g(x)\n    ^^^^\n"
            "  File \"b.py\", line 2, in g\n{}")
    for error, said in (
            ("ValueError: x\n\n", "ValueError: x"),
            ("    raise RuntimeError\nRuntimeError: Out of memory\nFor simplicity, JAX has removed its frames.\n",
             "RuntimeError: Out of memory For simplicity, JAX has removed its frames."),
            ("RuntimeError: device-side assert triggered\nCompile with `TORCH_USE_CUDA_DSA`.",
             "RuntimeError: device-side assert triggered Compile with `TORCH_USE_CUDA_DSA`.")):
        assert error_line(text.format(error)) == said
    assert error_line("KeyError: 'x'\n") == "KeyError: 'x'" and error_line("") == ""


def test_an_address_that_cannot_be_reached_is_named():
    with pytest.raises(OSError, match="no.such.host.invalid:9000 cannot be reached: "):
        GenericSocketPolicyAdapter(host="no.such.host.invalid", port=9000).connect()


# ---------------------------------------------------------------------------- the template
class Policy(ServedPolicy):
    """Noise from the global generators, or what ``answers`` holds: an array, or an exception to raise."""

    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    def load(self):
        pass

    def reset(self, seed):
        self.seen.append((seed, self.episode))

    def act(self, observation):
        self.seen.append(observation)
        answer = self.answers.pop(0) if self.answers else np.random.uniform(size=(4, 3)) + random.random()
        if isinstance(answer, Exception):
            raise answer
        return answer


ACT = {"type": "act", "step": 3, "cameras": {"agentview": np.ones((2, 2, 3), np.uint8), "wrist": None},
       "availability": {"agentview": True, "wrist": False}, "robot_state": np.zeros(9), "language": "open the drawer"}


def test_the_template_answers_a_request_with_the_policys_call(capfd):
    policy = Policy()
    answer = policy_answers(policy, IDENTITY)
    assert answer({"type": "health"}) == ({"ok": True, "ready": True, "status": "ready"}, True)
    assert answer({"type": "identity"}) == (IDENTITY, True)
    chunks = []
    for seed in (2 ** 63 + 5, 2 ** 63 + 5, 6):
        assert answer({"type": "reset", "seed": seed, "task": "OpenDrawer", "episode_index": 4, "official_horizon": 750,
                       "instruction": "open the drawer"}) == ({"ok": True}, True)
        chunks.append(answer(ACT)[0]["actions"])
    # A seed repeats its actions, another does not.
    assert np.array_equal(chunks[0], chunks[1]) and not np.array_equal(chunks[0], chunks[2])
    seed, episode = policy.seen[0]
    assert (seed, episode.task, episode.episode_index, episode.official_horizon, episode.instruction) == (
        2 ** 63 + 5, "OpenDrawer", 4, 750, "open the drawer")
    seen = policy.seen[1]
    assert (seen.step, seen.language, seen.cameras["wrist"], seen.availability["wrist"]) == (
        3, "open the drawer", None, False)
    assert answer({"type": "invalidate", "reason": "x", "step": 1})[0]["ok"] is False
    assert answer({"type": "x"}) == ({"ok": False, "error": "unknown type 'x'"}, True)
    assert answer({"type": ["act"]})[0]["ok"] is False
    assert answer({"type": "disconnect"}) == ({"ok": True}, False)


@pytest.mark.parametrize("answer, reason, said", [
    (np.full((4, 3), np.nan), "invalid_action_nonfinite", "NaN or Inf"),
    (np.zeros((4, 2)), "invalid_action_shape", "a chunk of shape (4, 2), the declaration says (4, 3)"),
    ([[0.0], [0.0, 1.0]], "invalid_action_shape", "ragged"),
    (np.array([["a"] * 3] * 4), "invalid_action_shape", "dtype"),
    pytest.param(np.zeros((4, 3), np.longdouble), "invalid_action_shape", "floats of at most 64 bits", marks=(
        pytest.mark.skipif(np.longdouble().itemsize == 8, reason="its long double has 64 bits"))),
    (KeyError("prompt"), None, "KeyError: 'prompt'"),
    (TimeoutError("the model's own"), None, "TimeoutError: the model's own"),
    (RuntimeError("CUDA error\nCompile with x"), None, "RuntimeError: CUDA error Compile with x"),
])
def test_a_call_that_fails_is_answered_with_its_error_and_the_server_goes_on(answer, reason, said, capfd):
    answers = policy_answers(Policy(answer), IDENTITY)
    reply, stays_open = answers(ACT)
    assert (reply["ok"], reply.get("error_reason"), stays_open) == (False, reason, True) and said in reply["error"]
    assert "Traceback" in capfd.readouterr().err and answers(ACT)[0]["ok"] is True


@contextlib.contextmanager
def serving(policy, checkpoint, **declared):
    """``policy`` behind serve(), in a thread; its port."""
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    thread = threading.Thread(target=serve, args=(policy, {**DECLARATION, **declared}), daemon=True, kwargs={
        "port": port, "model_revision": "r", "checkpoint": checkpoint})
    thread.start()
    while True:
        with contextlib.suppress(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=10).close()
            break
        assert thread.is_alive()
        time.sleep(0.02)
    try:
        yield port
    finally:
        with socket.create_connection(("127.0.0.1", port), timeout=60) as connection:
            send_message(connection, {"type": "shutdown"})
            assert recv_message(connection) == {"ok": True}
        thread.join(10)
        assert not thread.is_alive()


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "checkpoint" / "shards").mkdir(parents=True)
    (tmp_path / "checkpoint" / "config.json").write_text("{}")
    (tmp_path / "checkpoint" / "shards" / "a.bin").write_bytes(bytes(range(256)))
    return tmp_path / "checkpoint"


def test_a_served_policy_keeps_its_connection_and_its_state_through_a_failed_call(checkpoint, capfd):
    class Stateful(Policy):
        dropped = ()

        def invalidate(self, reason, step):
            self.dropped = *self.dropped, (reason, step)

        def runtime_facts(self):
            return {"a_flag": "on"}

    policy, digest = Stateful(TimeoutError("the model's own")), inventory_digest(checkpoint)
    with serving(policy, checkpoint, stateful_policy=True, reset_semantics="clears_all_state") as port:
        for garbled in (b"\x02\0\0\0[]", b"\x02\0\0\0{x"):
            with socket.create_connection(("127.0.0.1", port), timeout=60) as stray:
                stray.sendall(garbled)
                assert stray.recv(1) == b""                 # its connection ends, the server does not
        with contextlib.closing(GenericSocketPolicyAdapter(port=port, timeout_seconds=60, expected_identity={
                "inventory_sha256": digest, "model_revision": "r"})) as client:
            client.connect()
            client.reset(7)
            observation = CanonicalObservation(**{key: value for key, value in ACT.items() if key != "type"})
            with pytest.raises(RuntimeError, match="TimeoutError: the model's own"):
                client.act(observation)
            assert np.shape(client.act(observation).actions) == (4, 3)
            client.invalidate_action_chunk("availability_change", 5)
            facts = client.server_identity["runtime_fingerprint"]
    assert policy.dropped == (("availability_change", 5),)
    # The server's own code is this file.
    assert facts["a_flag"] == "on" and facts["server_source_sha256"] == checkpoint_digest(__file__)["checkpoint_sha256"]
    assert f"127.0.0.1:{port}: ready, inventory_sha256={digest}\n" in capfd.readouterr().out


@pytest.mark.parametrize("given, said", [
    ({"declaration": {"inventory_sha256": "a" * 64}}, "sets ['inventory_sha256'], which serve() fills in"),
    ({"declaration": {"upstream": object()}}, "plain JSON data"),
    ({"declaration": {"training_regime": None}}, "lacks ['training_regime']"),
    ({"declaration": {"stateful_policy": True, "reset_semantics": "clears_all_state"}}, "this one has none"),
    ({"model_revision": " "}, "model_revision names the revision"),
    ({"checkpoint": None}, "a checkpoint or a digest, one of the two"),
    ({"checkpoint": "nowhere"}, "there is no checkpoint nowhere"),
    ({"inventory_sha256": "a" * 64}, "a checkpoint or a digest, one of the two"),
    ({"port": 70000}, "cannot listen on 127.0.0.1:70000"),
])
def test_a_server_that_could_not_serve_is_refused_before_it_loads(given, said, checkpoint):
    policy = Policy()
    policy.load = lambda: pytest.fail("it loaded")
    arguments = {"port": 0, "model_revision": "r", "checkpoint": checkpoint, **given}
    with pytest.raises(ContractError, match=re.escape(said)):
        serve(policy, {**DECLARATION, **arguments.pop("declaration", {})}, **arguments)


def test_a_policy_may_change_the_working_directory_while_it_loads(checkpoint, monkeypatch):
    monkeypatch.chdir(checkpoint.parent)
    policy, digest = Policy(), inventory_digest(checkpoint)
    policy.load = lambda: os.chdir("/")
    with serving(policy, checkpoint.name) as port, contextlib.closing(
            GenericSocketPolicyAdapter(port=port, expected_identity={"inventory_sha256": digest})) as client:
        client.connect()


def test_a_server_around_another_policy_answers_for_it(checkpoint):
    with PolicyServer("libero", bad={2: "nan"}, stateful_policy=False, reset_semantics="stateless",
                      training_data_scope="ours") as base:
        inner = GenericSocketPolicyAdapter(port=base.port)
        identity = inner.connect()

        class Around(ServedPolicy):
            def load(self):
                pass

            def reset(self, seed):
                inner.announce_episode(self.episode)
                inner.reset(seed)

            def act(self, observation):
                chunk = np.asarray(inner.act(observation).actions)
                if not np.isfinite(chunk).all():
                    raise ChunkRefused("the inner policy's NaN", NonFiniteAction.reason)
                return chunk

        assert identity_parts(identity)["served_identity"]["model_id"] == "somebody/a-policy"
        assert roles_for("libero") == {"wrist": (WRIST,), "third_person": ("agentview",)}
        assert SUITE_FIELDS == {"robocasa365": "suite", "libero": "libero_suite"}
        said = {key: identity[key] for key in (*DECLARATION, *TRAINING_REGIME_DISCLOSURE_FIELDS) if key in identity}
        with serving(Around(), checkpoint, **said) as port, contextlib.closing(
                GenericSocketPolicyAdapter(port=port)) as client:
            client.reset(3)
            observation = CanonicalObservation(**{
                **{key: value for key, value in ACT.items() if key != "type"},
                "cameras": {camera: np.ones((2, 2, 3), np.uint8) for camera in CAMERAS["libero"]},
                "availability": dict.fromkeys(CAMERAS["libero"], True)})
            assert np.shape(client.act(observation).actions) == (base.chunk, 7)
            assert client.server_identity["training_data_scope"] == "ours"
            with pytest.raises(NonFiniteAction, match="the inner policy's NaN"):
                client.act(observation)
        inner.close()


def test_a_client_works_in_a_process_with_many_open_files():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 1200:
        pytest.skip("no process may open that many files here")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1200), hard))
    held = [os.open(os.devnull, os.O_RDONLY)]
    try:
        while held[-1] < 1030:
            held.append(os.dup(held[0]))
        with PolicyServer("libero") as server:
            client = GenericSocketPolicyAdapter(port=server.port)
            client.reset(1)
            client.close()
    finally:
        for descriptor in held:
            os.close(descriptor)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_a_policy_that_changes_its_checkpoint_while_it_loads_is_refused(checkpoint, monkeypatch):
    monkeypatch.setattr(template, "answer_connections", lambda *_: pytest.fail("it serves"))
    policy = Policy()
    policy.load = lambda: (checkpoint / "config.json").write_text("other")
    with pytest.raises(ContractError, match="loading the policy changed the checkpoint"):
        serve(policy, DECLARATION, port=0, model_revision="r", checkpoint=checkpoint)


def test_seeding_reaches_every_global_generator_with_seeds_past_32_bits(monkeypatch):
    drawn, torch = [], []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=torch.append))
    for seed in (2 ** 63 + 5, 2 ** 63 + 5, 5):
        seed_everything(seed)
        drawn.append((random.random(), np.random.uniform()))
    assert drawn[0] == drawn[1] and drawn[0][0] != drawn[2][0] and torch == [2 ** 63 + 5, 2 ** 63 + 5, 5]


# ---------------------------------------------------------------------------- the weights' digest
def test_a_checkpoints_digest_is_of_its_files_names_sizes_and_bytes(checkpoint, tmp_path):
    listed = [{"relative_path": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
              for name, data in (("config.json", b"{}"), ("shards/a.bin", bytes(range(256))))]
    expected = hashlib.sha256(json.dumps({"files": listed, "schema_version": 1}, sort_keys=True, separators=(
        ",", ":")).encode()).hexdigest()
    assert inventory_digest(checkpoint) == expected
    # What a download keeps beside its files does not count.
    (checkpoint / ".cache" / "huggingface").mkdir(parents=True)
    (checkpoint / ".cache" / "huggingface" / "state").write_text("x")
    assert inventory_digest(checkpoint) == expected
    # The Hugging Face cache holds a snapshot as links to its files.
    snapshot = tmp_path / "snapshot"
    (snapshot / "shards").mkdir(parents=True)
    for name in ("config.json", "shards/a.bin"):
        (snapshot / name).symlink_to(checkpoint / name)
    assert inventory_digest(snapshot) == expected
    (snapshot / "more").symlink_to(checkpoint / "shards")
    with pytest.raises(ValueError, match="is a link to a directory"):
        inventory_digest(snapshot)
    # One file is named by its own sha256.
    assert checkpoint_digest(snapshot / "config.json") == {"checkpoint_sha256": hashlib.sha256(b"{}").hexdigest()}
    assert checkpoint_digest(checkpoint) == {"inventory_sha256": expected}
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="holds no files"):
        inventory_digest(tmp_path / "empty")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every directory")
def test_a_directory_that_cannot_be_read_is_no_digest(checkpoint):
    (checkpoint / "shards").chmod(0)
    try:
        with pytest.raises(PermissionError):
            inventory_digest(checkpoint)
    finally:
        (checkpoint / "shards").chmod(0o755)


# ---------------------------------------------------------------------------- scripts/check_server.py
#: The check's cells with a lost camera.
STATES_AND_TRACKS = ("wrist_missing", "agentview_missing", "all_vision_missing", "vision lost within a chunk",
                     "freeze and stale tracks", "blackout track", "burst track")


class NeedsEveryFrame(PolicyServer):
    """A model without an answer to a camera that is missing."""

    def act(self, message):
        missing = [camera for camera, frame in message["cameras"].items() if frame is None]
        return {"ok": False, "error": f"KeyError: {missing[0]!r}"} if missing else super().act(message)


class PlansAnEpisode(PolicyServer):
    """One query is enough for a whole episode."""

    chunk = executed = 900


class ReadsCaptureTimes(PolicyServer):
    """A model of the frames' ages, which a frozen frame does not say."""

    def act(self, message):
        untimed = [c for c, there in message["availability"].items() if there and message["capture_time_ms"][c] is None]
        return {"ok": False, "error": f"TypeError: {untimed[0]!r}"} if untimed else super().act(message)


class KeepsItsRhythm(PolicyServer):
    """It answers at its scheduled queries alone."""

    def act(self, message):
        scheduled = message["step"] % self.executed == 0
        return super().act(message) if scheduled else {"ok": False, "error": "KeyError: 'step'"}


class TakesNoCameraBack(PolicyServer):
    """A camera it has lost is gone."""

    def act(self, message):
        there = {camera for camera, available in message["availability"].items() if available}
        back, self.there = message["step"] > 0 and there - self.there, there
        return {"ok": False, "error": "ValueError: a camera came back"} if back else super().act(message)


class DividesByASpread(PolicyServer):
    """An image normalised by its own standard deviation."""

    def act(self, message):
        reply = super().act(message)
        flat = any(frame is not None and frame.std() == 0 for frame in message["cameras"].values())
        return {**reply, "actions": reply["actions"] * np.nan} if flat else reply


class ReadsTheWristAlone(PolicyServer):
    def act(self, message):
        return super().act({**message, "cameras": {WRIST: message["cameras"][WRIST]}})


class SaysNoGoodbye(PolicyServer):
    """It leaves the first ``disconnect`` without an answer."""

    def answer(self, message):
        if message["type"] == "disconnect" and [m["type"] for m in self.received].count("disconnect") == 1:
            time.sleep(6)
        return super().answer(message)


@pytest.mark.parametrize("platform, make, says, run", [
    ("robocasa365", {}, None, "runs"),
    ("libero", {}, None, "runs"),
    ("libero", {"bad": {"every": "list"}}, None, "runs"),
    ("robocasa365", {"ready": False}, "declaration", "stops"),
    ("robocasa365", {"protocol": "mcr-policy-v2"}, "declaration", "stops"),
    ("robocasa365", {"model_revision": "another"}, "declaration", "stops"),
    ("robocasa365", {"inventory_sha256": "e" * 64}, "declaration", "stops"),
    ("robocasa365", {"training_regime": None}, "declaration", "stops"),
    ("robocasa365", {"action_dimension": 7}, "declaration", "stops"),
    ("robocasa365", {"suite": "atomic_unseen"}, "declaration", "stops"),
    ("robocasa365", {"action_clip": float("inf")}, "declaration", "stops"),
    ("robocasa365", {"runtime_fingerprint": {"gpu_names": [{"name": "x"}, {"name": "y"}]}}, None, "runs"),
    ("robocasa365", {"guidance_scale": np.asarray(1.5), "runtime_fingerprint": {"steps": np.arange(2)}}, None, "runs"),
    ("libero", {"guidance_scale": np.asarray([1.5]), "runtime_fingerprint": {"steps": np.arange(2)}}, None, "runs"),
    ("robocasa365", PlansAnEpisode, None, "runs"),
    ("libero", PlansAnEpisode, None, "runs"),
    ("libero", {"policy_visible_cameras": CAMERAS["robocasa365"]}, "declaration", "stops"),
    ("libero", {"libero_suite": "libero_11"}, "declaration", "stops"),
    ("robocasa365", {"bad": {"every": "narrow"}}, "healthy cell", "fails cells"),
    ("libero", {"bad": {"every": "ragged"}}, "healthy cell", "fails cells"),
    ("libero", {"bad": {"every": "text"}}, "healthy cell", "fails cells"),
    ("libero", {"bad": {"every": "flat"}}, "healthy cell", "fails cells"),
    ("robocasa365", {"bad": {"every": {"ok": False, "error": "KeyError: 'state'"}}}, "healthy cell", "fails cells"),
    ("robocasa365", NeedsEveryFrame, "wrist_missing", "fails cells"),
    ("robocasa365", KeepsItsRhythm, "vision lost within a chunk", "fails cells"),
    ("libero", KeepsItsRhythm, "vision lost within a chunk", "fails cells"),
    ("robocasa365", {"bad": {"every": "nan"}}, "", "is failed by the policy"),
])
def test_a_check_fails_exactly_where_a_run_would_stop_or_fail_cells(bench, tmp_path, platform, make, says, run):
    serving = make(platform) if isinstance(make, type) else PolicyServer(platform, **make)
    with serving as server:
        checked = bench.command("scripts/check_server.py", "--platform", platform, "--policy-port", server.port,
                                "--model-revision", REVISION, "--inventory-sha256", DIGEST)
        task = {"robocasa365": "CloseFridge", "libero": "libero_10_00"}[platform]
        done = bench.run(platform, tmp_path / "root", server, "--model-revision", REVISION, "--inventory-sha256",
                         DIGEST, "--tasks", task, "--episodes", 0, "--onsets", 0.45)
    reasons = {result["invalid_reason"] for result in cells(tmp_path / "root").values() if result["error_type"]}
    assert {"runs": done.returncode == 0 and not reasons, "stops": done.returncode == 1 and not reasons,
            "fails cells": bool(reasons - {"invalid_action_nonfinite"}),
            "is failed by the policy": reasons == {"invalid_action_nonfinite"}}[run], (done, reasons)
    assert (checked.returncode == 1) is (run in ("stops", "fails cells")), checked.stdout
    assert "Traceback" not in checked.stderr and "Traceback" not in done.stderr
    if run == "fails cells":
        assert all(f"(a cell would fail with {reason})" in checked.stdout for reason in reasons), checked.stdout
    if says:
        assert f"[ FAIL  ] {says}: " in checked.stdout and f"FAILED: {says}" in checked.stderr
    elif says == "":
        # It goes on with what can still be found out.
        for name in ("healthy cell", *STATES_AND_TRACKS):
            assert f"[ warn  ] {name}: query 1 raised NonFiniteAction" in checked.stdout, checked.stdout


@pytest.mark.parametrize("make, says, track, reason", [
    (ReadsCaptureTimes, "[ FAIL  ] freeze and stale tracks: query 2 raised", "freeze", "protocol_error"),
    (TakesNoCameraBack, "[ FAIL  ] burst track: query 3 raised", "burst", "protocol_error"),
    (DividesByASpread, "[ warn  ] blackout track: query 2 raised", "blackout", "invalid_action_nonfinite")])
def test_a_check_finds_what_one_track_alone_would_fail_on(bench, tmp_path, make, says, track, reason):
    raised = {}
    with make("libero", policy_determinism="deterministic") as server:
        checked = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
        for grid, args in (("main", ()), (track, ("--track", track))):
            assert bench.run("libero", tmp_path / grid, server, "--tasks", "libero_10_00", "--episodes", 0,
                             "--max-consecutive-errors", 0, *args).returncode == 0
            raised[grid] = {result["invalid_reason"] for result in cells(tmp_path / grid).values()
                            if result["error_type"]}
    assert raised == {"main": set(), track: {reason}}
    assert says in checked.stdout and len(re.findall(r"^\[ (?:FAIL|warn)  \]", checked.stdout, re.M)) == 1, checked.stdout
    assert checked.returncode == ("FAIL" in says)


def test_a_goodbye_that_is_left_out_is_said(bench):
    with SaysNoGoodbye("libero") as server:
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
    assert "[ warn  ] disconnect: not answered" in done.stdout and done.returncode == 0, done.stdout


def test_a_missing_camera_has_to_matter_to_a_policy_that_declares_what_it_reads(bench):
    unread = {}
    for cameras in ([WRIST], CAMERAS["libero"]):
        with ReadsTheWristAlone("libero", policy_visible_cameras=cameras) as server:
            done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
        assert done.returncode == 0, done.stdout
        unread[len(cameras)] = re.findall(r"^\[ warn  \] (\w+): the healthy query's actions", done.stdout, re.M)
    assert unread == {1: [], 2: ["agentview_missing"]}


def test_a_declaration_that_the_actions_contradict_is_pointed_out(bench):
    class Draws(PolicyServer):
        def act(self, message):
            seed = next(m["seed"] for m in reversed(self.received) if m["type"] == "reset")
            return {"ok": True, "actions": np.full((self.chunk, self.width), seed % 97 / 97)}

    for make, declared, said in (
            (PolicyServer, {"policy_visible_cameras": [WRIST], "stateful_policy": False, "reset_semantics": "stateless",
                            "policy_determinism": "deterministic"},
             ["agentview_missing: other actions than the healthy query's, although the server does not declare "
              "agentview"]),
            (Draws, {"policy_determinism": "deterministic", "availability_consumed_by_policy": False},
             ["another seed: other actions, although the server declares policy_determinism: deterministic"])):
        with make("libero", **declared) as server:
            done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
        assert done.returncode == 0 and re.findall(r"^\[ warn  \] (.*)$", done.stdout, re.M) == said, done.stdout


@pytest.mark.parametrize("other, said", [
    ({"runtime_fingerprint": {"flags": "x"}}, "[ FAIL  ] second process: another identity (flags differ)"),
    ({"blind": True}, "[ warn  ] second process: other actions"),
    ({"model_revision": "another"}, "[ FAIL  ] second process: FatalRunError: the policy server's model_revision is")])
def test_a_second_process_that_is_another_server_is_found(bench, other, said):
    with PolicyServer("robocasa365") as first, PolicyServer("robocasa365", **other) as second:
        done = bench.command("scripts/check_server.py", "--platform", "robocasa365", "--policy-port", first.port,
                             "--second-port", second.port, "--model-revision", REVISION, "--inventory-sha256", DIGEST)
    assert said in done.stdout and (done.returncode == 1) is ("FAIL" in said), done.stdout


def test_a_second_port_that_is_no_port_fails_the_check(bench):
    with PolicyServer("libero") as server:
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port,
                             "--second-port", 70000)
    assert done.returncode == 1 and "[ FAIL  ] second process: " in done.stdout and "Traceback" not in done.stderr


@pytest.mark.parametrize("draw, said", [
    (np.zeros, {"[ warn  ] another seed: the same actions": 1,
                "although the server declares that it reads availability": 3}),
    (lambda shape: np.random.uniform(size=shape), {"[ warn  ] same seed: other actions": 1})])
def test_a_server_that_reads_neither_its_seed_nor_the_availability_is_pointed_out(bench, draw, said):
    class Deaf(PolicyServer):
        def act(self, message):
            return {"ok": True, "actions": draw((self.chunk, self.width))}

    with Deaf("libero") as server:
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
    assert done.returncode == 0 and {text: done.stdout.count(text) for text in said} == said, done.stdout


def test_a_server_that_names_no_revision_fails_the_check(bench):
    with PolicyServer("libero", model_revision=None) as server:
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
    assert done.returncode == 1 and "FAILED: weights" in done.stderr


def test_a_specialist_that_turns_quaternions_passes_the_check_of_its_suite(bench):
    class Specialist(PolicyServer):
        def answer(self, message):
            if message["type"] == "reset" and not message["task"].startswith("libero_10_"):
                return {"ok": False, "error": "another suite's task"}
            return super().answer(message)

        def act(self, message):
            reply, turn = super().act(message), message["robot_state"][3:7]
            with np.errstate(invalid="ignore"):
                return {**reply, "actions": reply["actions"] + 0 * np.sum(turn / np.linalg.norm(turn))}

    with Specialist("libero", libero_suite="libero_10", policy_determinism="deterministic") as server:
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", server.port)
    assert done.returncode == 0 and "warn" not in done.stdout, done.stdout
    assert "run it with --suite libero_10" in done.stdout


def test_the_template_passes_every_check_as_it_is(tmp_path, bench):
    """With two processes, as step 2 of the README does."""
    checkpoint, servers = tmp_path / "checkpoint", []
    checkpoint.mkdir()
    (checkpoint / "weights").write_text("w")
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        for _ in range(2):
            servers.append(subprocess.Popen(
                [sys.executable, str(ROOT / "servers" / "template.py"), "--checkpoint", str(checkpoint),
                 "--model-revision", "r", "--port", "0"], stdout=subprocess.PIPE, text=True, env=environment))
        ports = []
        for server in servers:
            assert re.search(r"loading$", server.stdout.readline())
            ready = re.search(r":(\d+): ready, inventory_sha256=(\w+)$", server.stdout.readline().strip())
            ports.append(ready[1])
            digest = ready[2]
        done = bench.command("scripts/check_server.py", "--platform", "robocasa365", "--policy-port", ports[0],
                             "--second-port", ports[1], "--model-revision", "r", "--inventory-sha256", digest)
        assert done.returncode == 0 and "\nNo check failed; 1 warning.\n" in done.stdout, done.stdout + done.stderr
        # Its own name is the one thing it warns of.
        assert re.findall(r"^\[(.*?)\] ([\w ]+):", done.stdout, re.M) == [(" warn  ", "model_id")] + [
            ("  ok   ", name) for name in ("declaration", "weights", "healthy cell", "same seed", "another seed",
                                           *STATES_AND_TRACKS, "second process")]
        # Its cameras and actions are RoboCasa365's.
        done = bench.command("scripts/check_server.py", "--platform", "libero", "--policy-port", ports[0])
        assert done.returncode == 1 and "cameras the platform does not provide" in done.stdout
    finally:
        for server in servers:
            server.kill()
            server.wait(10)
            server.stdout.close()
