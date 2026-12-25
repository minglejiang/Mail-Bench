"""The policy server behind ``servers/template.py``."""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
import importlib.util
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Optional, Union

from .._paths import ROOT
from ..kernel.cellerrors import CellError
from ..kernel.interfaces import CanonicalObservation, EpisodeContext
from ..kernel.manifest import plain, semantic_sha256
from ..kernel.runner import checked_actions
from .contract import PROTOCOL, ContractError, validate_declaration
from .net import error_line, recv_message, send_message

#: What a declaration may leave out.
DECLARATION_DEFAULTS = {"availability_consumed_by_policy": False, "stateful_policy": False,
                        "reset_semantics": "stateless"}
#: What :func:`serve` adds to the declaration.
MEASURED = ("ok", "protocol", "model_revision", "runtime_fingerprint", "inventory_sha256", "checkpoint_sha256")


class ServedPolicy(ABC):
    """What a submission fills in. A stateful policy also has ``invalidate(reason, step)``: its queued actions were
    dropped."""

    #: The task, scene, horizon and instruction, set before every ``reset``.
    episode: EpisodeContext = EpisodeContext()

    @abstractmethod
    def load(self) -> None:
        """Load the weights; called once, before the first request."""

    @abstractmethod
    def reset(self, seed: int) -> None:
        """Start an episode: clear the declared state and seed the model's own generators. ``random``, NumPy and torch
        are seeded already; a JAX key takes ``seed % 2**32``."""

    @abstractmethod
    def act(self, observation: CanonicalObservation) -> Any:
        """One chunk: a finite ``(predicted_action_chunk, action_dimension)`` array, on the CPU."""

    def announce_episode(self, episode: EpisodeContext) -> None:
        self.episode = episode

    def runtime_facts(self) -> Mapping[str, Any]:
        """What else decides a fresh process's actions: deterministic kernels, compiler flags."""
        return {}


class ChunkRefused(CellError):
    """A chunk that the server refuses to send."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def seed_everything(seed: int) -> None:
    """Seed ``random``, NumPy and torch."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    if "torch" in sys.modules or importlib.util.find_spec("torch"):
        import torch

        torch.manual_seed(seed)


#: One request -> (reply, whether the connection stays open).
Answer = Callable[[Mapping[str, Any]], tuple[Mapping[str, Any], bool]]


def converse(connection: socket.socket, answer: Answer) -> bool:
    """Answer one connection until it ends; True on ``shutdown``, an operator's clean stop."""
    while True:
        try:
            message = recv_message(connection)
            shutdown = message.get("type") == "shutdown"
        except Exception:  # noqa: BLE001 - closed or garbled
            return False
        reply, more = ({"ok": True}, False) if shutdown else answer(message)
        try:
            send_message(connection, reply)
        except (OSError, ValueError, TypeError):
            traceback.print_exc()
            return False
        if shutdown or not more:
            return shutdown


def answer_connections(listener: socket.socket, answer: Answer) -> None:
    """Answer one connection at a time until ``shutdown``."""
    while True:
        connection, _ = listener.accept()
        with connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if converse(connection, answer):
                return


def policy_answers(policy: ServedPolicy, identity: Mapping[str, Any]) -> Answer:
    """``policy``'s replies. A call that raises is answered with the error: it fails the cell, not the server."""
    import numpy as np

    declared = validate_declaration(identity)
    sent = [field.name for field in dataclasses.fields(CanonicalObservation)]
    known = [field.name for field in dataclasses.fields(EpisodeContext)]

    def reset(message: Mapping[str, Any]) -> dict[str, Any]:
        policy.announce_episode(EpisodeContext(**{name: message.get(name) for name in known}))
        seed_everything(int(message["seed"]))
        policy.reset(int(message["seed"]))
        return {}

    def act(message: Mapping[str, Any]) -> dict[str, Any]:
        observation = CanonicalObservation(**{name: message[name] for name in sent if message.get(name) is not None})
        actions = policy.act(observation)
        try:
            chunk = np.asarray(actions)
        except ValueError as error:
            raise ChunkRefused(f"act returned a ragged chunk ({error})", "invalid_action_shape") from None
        shape = (declared.predicted_action_chunk, declared.action_dimension)
        if chunk.shape != shape:
            raise ChunkRefused(f"act returned a chunk of shape {chunk.shape}, the declaration says {shape} "
                               "(predicted_action_chunk, action_dimension)", "invalid_action_shape")
        checked_actions(chunk)
        return {"actions": np.ascontiguousarray(chunk)}

    def invalidate(message: Mapping[str, Any]) -> dict[str, Any]:
        if not declared.stateful_policy:
            raise ValueError("invalidate is sent only to a server that declares stateful_policy: true")
        policy.invalidate(str(message["reason"]), int(message["step"]))
        return {}

    calls = {"health": lambda message: {"ready": True, "status": "ready"}, "identity": lambda message: identity,
             "disconnect": lambda message: {}, "reset": reset, "act": act, "invalidate": invalidate}

    def answer(message: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        kind = str(message.get("type"))
        if kind not in calls:
            return {"ok": False, "error": f"unknown type {kind!r}"}, True
        try:
            return {"ok": True, **calls[kind](message)}, kind != "disconnect"
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            reason = {"error_reason": error.reason} if isinstance(error, CellError) else {}
            return {"ok": False, "error": error_line(traceback.format_exc()), **reason}, True

    return answer


def serve(policy: ServedPolicy, declaration: Mapping[str, Any], *, port: int, model_revision: str,
          host: str = "127.0.0.1", checkpoint: Optional[Union[str, Path]] = None,
          inventory_sha256: Optional[str] = None, checkpoint_sha256: Optional[str] = None) -> None:
    """Serve ``policy`` until a ``shutdown`` message or an interrupt.

    The declaration is checked first, then the port is taken (0: a free one), the ``checkpoint`` hashed and the policy
    loaded. A server without weights of its own gives a digest instead of a ``checkpoint``.
    """
    from ..run.inventory import checkpoint_digest
    from ..run.runtime import collect_runtime_fingerprint, source_sha256

    try:
        declared = {key: value for key, value in plain(dict(declaration)).items() if value is not None}
    except TypeError as error:
        raise ContractError(f"a declaration is plain JSON data: {error}") from error
    measured = sorted(set(declared) & set(MEASURED))
    if measured:
        raise ContractError(f"the declaration sets {measured}, which serve() fills in")
    identity = {"ok": True, "protocol": PROTOCOL, "model_revision": model_revision, **DECLARATION_DEFAULTS, **declared}
    given = {name: digest for name, digest in (("inventory_sha256", inventory_sha256),
                                               ("checkpoint_sha256", checkpoint_sha256)) if digest}
    if checkpoint is not None and not Path(checkpoint).exists():
        raise ContractError(f"there is no checkpoint {checkpoint}")
    if (checkpoint is None) != bool(given):
        raise ContractError(f"serve() takes a checkpoint or a digest, one of the two: got {checkpoint} and {given}")
    checkpoint = checkpoint and Path(checkpoint).absolute()        # load() may change the working directory
    validated = validate_declaration({**identity, **(given or {"checkpoint_sha256": "0" * 64})})
    if not str(model_revision or "").strip():
        raise ContractError("model_revision names the revision of the weights")
    if validated.stateful_policy and not hasattr(policy, "invalidate"):
        raise ContractError("a policy that declares stateful_policy: true is sent invalidate, and this one has none")

    def weights() -> dict[str, str]:
        try:
            return given or checkpoint_digest(checkpoint)
        except (OSError, ValueError, RuntimeError) as error:
            raise ContractError(f"the checkpoint cannot be read: {error}") from error

    try:
        listener = socket.create_server((host, int(port)), backlog=4)
    except (OSError, OverflowError) as error:
        raise ContractError(f"cannot listen on {host}:{port}: {error}") from error
    with listener:
        where = "{}:{}".format(*listener.getsockname()[:2])
        print(f"{PROTOCOL} server for {validated.model_id} on {where}: loading", flush=True)
        digest, started = weights(), time.perf_counter()
        policy.load()
        facts = {**plain(dict(policy.runtime_facts())), "model_load_seconds": time.perf_counter() - started,
                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 # A run does not resume across a change of the policy's code.
                 "server_source_sha256": source_sha256(*dict.fromkeys(
                     file for kind in type(policy).__mro__
                     if kind.__module__.partition(".")[0] not in ("mail_bench", "abc", "builtins")
                     and (file := getattr(sys.modules.get(kind.__module__), "__file__", None))))}
        if weights() != digest:
            raise ContractError(f"loading the policy changed the checkpoint {checkpoint}")
        fingerprint = {**facts, **collect_runtime_fingerprint(ROOT)}
        fingerprint["fingerprint_hash"] = semantic_sha256(
            {key: value for key, value in fingerprint.items() if key != "fingerprint_hash"})
        answer = policy_answers(policy, {**identity, **digest, "runtime_fingerprint": fingerprint})
        (field, value), = digest.items()
        print(f"{PROTOCOL} server for {validated.model_id} on {where}: ready, {field}={value}", flush=True)
        answer_connections(listener, answer)
