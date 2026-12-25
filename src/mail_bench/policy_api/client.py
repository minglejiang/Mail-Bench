"""The kernel's client for a policy server. Every reconnect is held to the first identity."""

from __future__ import annotations

import select
import socket
from typing import Any, Mapping, Optional, Sequence

from ..kernel.cellerrors import FatalRunError, InvalidActionShape, NonFiniteAction
from ..kernel.interfaces import CanonicalObservation, EpisodeContext, PolicyAdapter, PolicyOutput
from ..kernel.manifest import plain
from .contract import PROTOCOL, PolicyDeclaration, validate_declaration
from .identity import changed_keys
from .net import error_line, recv_message, send_message

#: ``error_reason`` -> the error it is recorded as; any other is a ``protocol_error``.
ERROR_REASONS = {"invalid_action_shape": InvalidActionShape, "invalid_action_nonfinite": NonFiniteAction}


class GenericSocketPolicyAdapter(PolicyAdapter):
    """One server, connected anew for every cell."""

    def __init__(self, *, port: int, host: str = "127.0.0.1", timeout_seconds: float = 600.0,
                 expected_identity: Optional[Mapping[str, Any]] = None,
                 environment_cameras: Optional[Sequence[str]] = None) -> None:
        self.address, self.timeout_seconds = (host, int(port)), float(timeout_seconds)
        self.expected_identity = {k: v for k, v in (expected_identity or {}).items() if v is not None}
        self.environment_cameras = environment_cameras
        self.declaration: Optional[PolicyDeclaration] = None
        self.server_identity: dict[str, Any] = {}
        self._socket: Optional[socket.socket] = None
        self._episode = EpisodeContext()

    # -- the connection ------------------------------------------------------
    def connect(self) -> dict[str, Any]:
        """The server's verified identity."""
        if self._socket is None:
            try:
                self._socket = socket.create_connection(self.address, timeout=self.timeout_seconds)
            except ConnectionRefusedError:
                raise ConnectionRefusedError("no server listens at {}:{}".format(*self.address)) from None
            except OSError as error:
                raise type(error)("{}:{} cannot be reached: {}".format(*self.address, error)) from None
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                status = self._request({"type": "health"})
                if not status.get("ready"):
                    raise RuntimeError(f"policy server is not ready (status={status.get('status')!r})")
                self.verify_identity(plain(self._request({"type": "identity"})))        # an array as its list
            except Exception:
                self._drop()
                raise
        return dict(self.server_identity)

    def verify_identity(self, identity: Mapping[str, Any]) -> None:
        """Hold a server to the protocol, the pins, its declaration and the run's first identity."""
        for key, expected in {"protocol": PROTOCOL, **self.expected_identity}.items():
            if identity.get(key) != expected:
                raise FatalRunError(f"the policy server's {key} is {identity.get(key)!r}, expected {expected!r}")
        self.declaration = validate_declaration(identity, environment_cameras=self.environment_cameras)
        differing = changed_keys(self.server_identity or identity, identity)
        if differing:
            raise FatalRunError(f"the policy server reconnected as another server ({', '.join(differing)} differ from "
                                "the identity this run started with): a run is one server configuration")
        self.server_identity = self.server_identity or dict(identity)

    def _drop(self) -> None:
        if self._socket is not None:
            self._socket.close()
        self._socket = None

    def _request(self, message: Mapping[str, Any]) -> dict[str, Any]:
        kind, where = message["type"], "{}:{}".format(*self.address)
        try:
            if self._reply_waiting():
                # Taken for this request's, it would shift every later reply.
                self._drop()
                raise RuntimeError("the policy server sent a reply before the request was sent")
            send_message(self._socket, dict(message))
            try:
                response = recv_message(self._socket)
            except ValueError as error:
                raise ValueError(f"the reply to {kind} from {where} cannot be read: {error}") from error
        except TimeoutError:
            raise TimeoutError(f"no reply to {kind} from {where} in time: it is still loading, serves another "
                               "connection, or does not answer") from None
        except ConnectionError as error:
            raise ConnectionError(f"{where} closed the connection before it had answered {kind}") from error
        if not isinstance(response, dict):
            raise RuntimeError(f"the reply to {kind} from {where} is not an object")
        if not response.get("ok"):
            error = ERROR_REASONS.get(str(response.get("error_reason")), RuntimeError)
            said = error_line(response.get("error") or "")
            raise error(f"policy server error on {kind}: {said}" if said else
                        f"the reply to {kind} from {where} has neither ok: true nor an error")
        return response

    def _reply_waiting(self) -> bool:
        waiting = select.poll()                     # select() takes no descriptor past 1,023
        waiting.register(self._socket, select.POLLIN)
        if not waiting.poll(0):
            return False
        try:
            return bool(self._socket.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT))
        except (BlockingIOError, InterruptedError, TimeoutError):
            return False

    def close(self) -> None:
        """Say goodbye; an error here is not the rollout's."""
        if self._socket is not None:
            try:
                self._socket.settimeout(5.0)
                self._request({"type": "disconnect"})
            except Exception:  # noqa: BLE001
                pass
            self._drop()

    # -- an episode ----------------------------------------------------------
    def announce_episode(self, context: EpisodeContext) -> None:
        self._episode = context

    def reset(self, policy_seed: int) -> None:
        self.connect()
        self._request({"type": "reset", "seed": int(policy_seed), **self._episode.as_message_fields()})

    def act(self, observation: CanonicalObservation) -> PolicyOutput:
        self.connect()
        reply = self._request({
            "type": "act", "step": observation.step, "robot_state": observation.robot_state,
            "language": observation.language,
            **{name: dict(getattr(observation, name)) for name in (
                "cameras", "availability", "capture_time_ms", "arrival_time_ms", "sequence_id", "new_frame",
                "source_step", "source_age_steps")}})
        return PolicyOutput(self._declared_chunk(reply.get("actions")))

    def _declared_chunk(self, actions: Any) -> tuple[Any, ...]:
        """The reply's actions, held to the declared shape."""
        import numpy as np

        try:
            chunk = np.asarray(actions)
        except ValueError as error:
            raise InvalidActionShape(f"the policy server returned a ragged action chunk ({error})") from None
        declared = (self.declaration.predicted_action_chunk, self.declaration.action_dimension)
        if chunk.shape != declared:
            raise InvalidActionShape(f"the policy server returned a chunk of shape {chunk.shape}, its declaration says "
                                     f"{declared} (predicted_action_chunk, action_dimension)")
        return tuple(chunk)

    def invalidate_action_chunk(self, reason: str, step: int) -> None:
        """Sent to a stateful server only."""
        if self.declaration.stateful_policy:
            self.connect()
            self._request({"type": "invalidate", "reason": reason, "step": int(step)})
