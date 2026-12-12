"""Canonical serialization and atomic JSON publication for batch runs."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .checkpoint_validation import restore_random


def canonical_json(value: Any) -> bytes:
    """Return the stable byte encoding used for identities and checksums."""
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def digest(value: Any) -> str:
    return sha256(canonical_json(value)).hexdigest()


def jsonable(value: Any) -> Any:
    """Convert dataclasses, tuples and mappings to JSON-native values."""
    if is_dataclass(value) and not isinstance(value, type):
        return {key: jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


def rng_to_json(random_state: tuple[Any, ...]) -> list[Any]:
    version, internal, gaussian = random_state
    return [int(version), [int(x) for x in internal], gaussian]


def rng_from_json(value: list[Any]):
    return restore_random(value)


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent,
            prefix="." + destination.name + ".",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json_envelope(path: str | Path, body: Any) -> None:
    body_json = jsonable(body)
    envelope = {"body": body_json, "checksum": digest(body_json)}
    atomic_write_bytes(path, canonical_json(envelope))


def read_json_envelope(path: str | Path) -> Any:
    envelope = json.loads(Path(path).read_bytes())
    if not isinstance(envelope, dict) or set(envelope) != {"body", "checksum"}:
        raise ValueError(f"invalid JSON envelope: {path}")
    body = envelope["body"]
    if not isinstance(envelope["checksum"], str) or digest(body) != envelope["checksum"]:
        raise ValueError(f"checksum mismatch: {path}")
    return body


def write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json(jsonable(value)))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_bytes())
