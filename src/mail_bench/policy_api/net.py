"""Length-prefixed JSON and NumPy-array messages for policy servers."""

from __future__ import annotations

import json
import struct
from typing import Any


MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_ARRAY_BYTES = 512 * 1024 * 1024


def _encode(value: Any, arrays: list[Any]) -> Any:
    import numpy as np

    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        arrays.append(array)
        return {
            "__ndarray__": len(arrays) - 1,
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "nbytes": int(array.nbytes),
        }
    if isinstance(value, dict):
        return {str(key): _encode(item, arrays) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item, arrays) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _decode(value: Any, buffers: list[bytes]) -> Any:
    import numpy as np

    if isinstance(value, dict):
        if "__ndarray__" in value:
            array = np.frombuffer(
                buffers[int(value["__ndarray__"])], dtype=np.dtype(value["dtype"])
            )
            return array.reshape(value["shape"]).copy()
        return {key: _decode(item, buffers) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item, buffers) for item in value]
    return value


def error_line(text: Any) -> str:
    """The exception at the end of a traceback, or any other text, in one line."""
    lines = [line for line in str(text).splitlines() if line.strip()]
    frames = [i for i, line in enumerate(lines) if line.startswith("  File")]
    if frames:
        lines = lines[frames[-1] + 1:]
        while lines and lines[0][0].isspace():          # the frame's source
            lines.pop(0)
    return " ".join(line.strip() for line in lines)[:4000]


def _recv_exact(sock: Any, length: int) -> bytes:
    chunks = []
    remaining = length
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("socket closed in the middle of a message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock: Any, value: Any) -> None:
    arrays: list[Any] = []
    header = json.dumps(_encode(value, arrays), separators=(",", ":")).encode()
    if len(header) > MAX_HEADER_BYTES:
        raise ValueError("policy message header exceeds the safety limit")
    if sum(array.nbytes for array in arrays) > MAX_ARRAY_BYTES:
        raise ValueError("policy message arrays exceed the safety limit")
    # One write: a message split over several waits on Nagle and delayed ACKs.
    sock.sendall(b"".join([struct.pack("<I", len(header)), header, *(array.tobytes() for array in arrays)]))


def recv_message(sock: Any) -> Any:
    (header_length,) = struct.unpack("<I", _recv_exact(sock, 4))
    if header_length > MAX_HEADER_BYTES:
        raise ValueError("policy message header exceeds the safety limit: its length, 4 bytes little-endian, says "
                         f"{header_length}")
    header = json.loads(_recv_exact(sock, header_length).decode())
    metadata: list[dict[str, Any]] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if "__ndarray__" in value:
                metadata.append(value)
            else:
                for item in value.values():
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(header)
    try:
        metadata.sort(key=lambda item: int(item["__ndarray__"]))
        indices = [int(item["__ndarray__"]) for item in metadata]
        sizes = [int(item["nbytes"]) for item in metadata]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"policy message describes an array it does not specify ({type(exc).__name__}: {exc})"
                         ) from exc
    if indices != list(range(len(metadata))):
        raise ValueError("policy message contains invalid array indices")
    if any(size < 0 for size in sizes) or sum(sizes) > MAX_ARRAY_BYTES:
        raise ValueError("policy message arrays exceed the safety limit")
    buffers = [_recv_exact(sock, size) for size in sizes]
    try:
        return _decode(header, buffers)
    except (KeyError, TypeError, OverflowError, IndexError) as exc:
        raise ValueError(f"policy message describes an array that NumPy cannot read ({type(exc).__name__}: {exc})"
                         ) from exc
