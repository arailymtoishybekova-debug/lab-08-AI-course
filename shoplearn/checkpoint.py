"""Write and read a ``TrainingState`` as a JSON checkpoint.

File layout (one JSON object)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hex of the canonical JSON of payload>",
     "payload": {"settings": {...}, "days_trained": n, "q": [[...]], "visits": [[...]],
                 "env_state": {...}, "agent_rng_state": {...}}}

* ``q`` holds ``null`` where an order does not fit (JSON has no ``-inf``); every other entry
  is a float written with Python's shortest round-tripping repr, so reading gives the same bits.
* ``half_life`` is written as the string ``"inf"`` when infinite.
* The checksum catches a file that parses but was damaged or edited by hand.
* Saving writes a temporary file in the same folder and renames it over the target, so a crash
  never leaves a half-written checkpoint, and ``--out`` may equal ``--resume``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint is missing, damaged, of an unknown version, or does not fit the shop."""


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _encode(state: TrainingState) -> dict[str, Any]:
    s = state.settings
    q = [[float(x) if m else None for x, m in zip(row, mrow)]
         for row, mrow in zip(state.q, state.mask)]
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
                     "epsilon": s.epsilon},
        "days_trained": state.days_trained,
        "q": q,
        "visits": [[int(x) for x in row] for row in state.visits],
        "env_state": state.env_state,
        "agent_rng_state": state.agent_rng_state,
    }


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``state`` to ``path`` atomically."""
    payload = _encode(state)
    body = _canonical(payload)
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
                "sha256": hashlib.sha256(body).hexdigest(), "payload": payload}
    target = Path(path)
    folder = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(document, fh, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointError(f"{what} must be an integer")
    return value


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(f"{what} must be a number")
    return float(value)


def _decode(payload: Any) -> TrainingState:
    if not isinstance(payload, dict):
        raise CheckpointError("payload is not an object")
    try:
        raw = payload["settings"]
        half_life = raw["half_life"]
        settings = Settings(
            fee=_as_int(raw["fee"], "fee"), seed=_as_int(raw["seed"], "seed"),
            alpha=_as_float(raw["alpha"], "alpha"),
            half_life=math.inf if half_life == "inf" else _as_float(half_life, "half_life"),
            epsilon=_as_float(raw["epsilon"], "epsilon"))
        days = _as_int(payload["days_trained"], "days_trained")
        q_raw, visits_raw = payload["q"], payload["visits"]
        env_state, rng_state = payload["env_state"], payload["agent_rng_state"]
    except KeyError as exc:
        raise CheckpointError(f"missing field {exc}") from None
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"bad settings: {exc}") from None
    if days < 0:
        raise CheckpointError("days_trained is negative")

    params = settings.params
    mask = legal_mask(params)
    n = params.n_states
    if (not isinstance(q_raw, list) or len(q_raw) != n
            or any(not isinstance(r, list) or len(r) != n for r in q_raw)):
        raise CheckpointError(f"q must be a {n} x {n} table")
    q = np.full(mask.shape, -np.inf)
    for s in range(n):
        for a in range(n):
            cell = q_raw[s][a]
            if mask[s, a]:
                value = _as_float(cell, f"q[{s}][{a}]")
                if not math.isfinite(value):
                    raise CheckpointError(f"q[{s}][{a}] is not finite")
                q[s, a] = value
            elif cell is not None:
                raise CheckpointError(f"q[{s}][{a}] is an order that does not fit; must be null")
    if (not isinstance(visits_raw, list) or len(visits_raw) != n
            or any(not isinstance(r, list) or len(r) != n for r in visits_raw)):
        raise CheckpointError(f"visits must be a {n} x {n} table")
    visits = np.array([[_as_int(x, "visits") for x in row] for row in visits_raw], dtype=float)
    if (visits < 0).any() or visits[~mask].any():
        raise CheckpointError("visits has negative counts or counts on illegal orders")
    if visits.sum() != days:
        raise CheckpointError("visits do not add up to days_trained")

    env = InventoryEnv(params)
    try:
        env.set_state(env_state)
    except ValueError as exc:
        raise CheckpointError(f"bad shop state: {exc}") from None
    if env_state.get("stock") is None or env_state.get("rng") is None:
        raise CheckpointError("shop state was saved before reset")
    try:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = rng_state
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise CheckpointError(f"bad agent generator state: {exc!r}") from None
    return TrainingState(settings, days, q, visits, env.get_state(), rng.bit_generator.state)


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: With a one-line reason, for any file that is not a valid checkpoint.
    """
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {target} does not exist") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint {target} is a directory") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {target}: {exc}") from None
    try:
        document = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        raise CheckpointError(f"checkpoint {target} is damaged (not valid JSON; truncated?)") \
            from None
    if not isinstance(document, dict) or document.get("format") != FORMAT_NAME:
        raise CheckpointError(f"{target} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {target} has format version {version!r}; this program reads "
            f"version {FORMAT_VERSION}")
    payload = document.get("payload")
    try:
        body = _canonical(payload)
    except (TypeError, ValueError):
        raise CheckpointError(f"checkpoint {target} is damaged (bad payload)") from None
    if hashlib.sha256(body).hexdigest() != document.get("sha256"):
        raise CheckpointError(f"checkpoint {target} is damaged (checksum mismatch)")
    try:
        return _decode(payload)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {target} is damaged ({exc})") from None
