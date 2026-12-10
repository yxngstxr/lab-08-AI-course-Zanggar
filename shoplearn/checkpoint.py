"""Writing a training state to a file and reading it back, exactly.

Format (version 1): a UTF-8 JSON document

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "payload": {...}}

where ``sha256`` is the hash of the payload serialised with ``sort_keys=True``. The hash
catches a damaged file even when the damage still leaves valid JSON. Arrays are stored as
base64 of their little-endian float64 bytes, so every bit (and ``-inf``) survives the round
trip. Random generator states are the plain dicts numpy gives (``bit_generator.state``).

Files are written atomically: to a temporary file in the same folder, then renamed over the
target. If anything fails on the way, the target is left as it was.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import tempfile
from typing import Any

import numpy as np

from lab08_core import InventoryEnv
from shoplearn.errors import CheckpointError
from shoplearn.training import Settings, TrainState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


def _encode_array(a: np.ndarray) -> dict[str, Any]:
    data = np.ascontiguousarray(a, dtype="<f8")
    return {"shape": list(data.shape), "f8_base64": base64.b64encode(data.tobytes()).decode()}


def _decode_array(d: Any, shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(d, dict) or tuple(d.get("shape", ())) != shape:
        raise ValueError(f"array of shape {shape} expected")
    raw = base64.b64decode(d["f8_base64"], validate=True)
    return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float64)


def _encode_float(x: float) -> str:
    """Floats as ``float.hex`` strings: exact, and ``inf`` stays valid JSON."""
    return float(x).hex()


def _payload_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_payload(ts: TrainState) -> dict[str, Any]:
    """The training state as plain JSON values."""
    s = ts.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": _encode_float(s.alpha),
                     "half_life": _encode_float(s.half_life),
                     "epsilon": _encode_float(s.epsilon)},
        "days_trained": ts.days_trained,
        "state": ts.state,
        "q": _encode_array(ts.q),
        "visits": _encode_array(ts.visits),
        "env": ts.env.get_state(),
        "agent_rng": ts.agent_rng.bit_generator.state,
    }


def from_payload(p: dict[str, Any]) -> TrainState:
    """Rebuild a training state; raises ValueError/KeyError/TypeError on anything malformed."""
    raw = p["settings"]
    settings = Settings(fee=raw["fee"], seed=raw["seed"], alpha=float.fromhex(raw["alpha"]),
                        half_life=float.fromhex(raw["half_life"]),
                        epsilon=float.fromhex(raw["epsilon"]))
    params = settings.params
    shape = (params.n_states, params.n_actions)
    q = _decode_array(p["q"], shape)
    visits = _decode_array(p["visits"], shape)
    env = InventoryEnv(params)
    env.set_state(p["env"])
    if env.get_state()["rng"] is None or env.get_state()["stock"] is None:
        raise ValueError("saved shop was never reset")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = p["agent_rng"]
    state, days = p["state"], p["days_trained"]
    if not isinstance(state, int) or not 0 <= state <= params.capacity:
        raise ValueError(f"bad stock {state!r}")
    if state != env.get_state()["stock"]:
        raise ValueError("agent state and shop stock disagree")
    if not isinstance(days, int) or days < 0:
        raise ValueError(f"bad days_trained {days!r}")
    if np.isnan(q).any() or np.isnan(visits).any() or (visits < 0).any():
        raise ValueError("table holds invalid numbers")
    return TrainState(settings, q, visits, env, agent_rng, state, days)


def save(ts: TrainState, path: str) -> None:
    """Write ``ts`` to ``path`` atomically (see the module docstring)."""
    payload = to_payload(ts)
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
                "sha256": _payload_hash(payload), "payload": payload}
    text = json.dumps(document, indent=1, sort_keys=True, allow_nan=False)
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".shoplearn-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load(path: str) -> TrainState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged (including truncated) or
            of a format version this program does not read.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged or truncated (not valid JSON)") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT_NAME:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {version!r}; this program reads version "
            f"{FORMAT_VERSION}")
    payload = document.get("payload")
    if not isinstance(payload, dict) or document.get("sha256") != _payload_hash(payload):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return from_payload(payload)
    except (KeyError, TypeError, ValueError, OverflowError, binascii.Error) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from None