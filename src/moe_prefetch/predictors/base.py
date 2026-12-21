import json
import operator
from pathlib import Path
from typing import Protocol

import numpy as np
from safetensors.numpy import load_file, save_file

EPS = 1e-6


class Predictor(Protocol):
    lookaheads: tuple[int, ...]

    def scores(self, layer: int, hidden: np.ndarray) -> dict[int, np.ndarray]: ...


def targets(layer: int, lookaheads: tuple[int, ...], layers: int) -> list[int]:
    return [layer + d for d in lookaheads if 0 <= layer + d < layers]


def strict_int(value, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        out = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return out


def validate_lookaheads(lookaheads) -> tuple[int, ...]:
    if isinstance(lookaheads, (str, bytes)):
        raise ValueError("lookaheads must be a sequence of integers")
    try:
        items = list(lookaheads)
    except TypeError:
        raise ValueError("lookaheads must be a sequence of integers") from None
    values = []
    for d in items:
        if isinstance(d, bool):
            raise ValueError("lookaheads must contain only integers")
        try:
            values.append(operator.index(d))
        except TypeError:
            raise ValueError("lookaheads must contain only integers") from None
    lookaheads = tuple(values)
    if not lookaheads:
        raise ValueError("lookaheads must not be empty")
    if any(d < 1 for d in lookaheads):
        raise ValueError("lookaheads must be positive")
    if len(set(lookaheads)) != len(lookaheads):
        raise ValueError("lookaheads must be unique")
    return lookaheads


def prepare(hidden: np.ndarray, norm: bool) -> np.ndarray:
    x = np.asarray(hidden, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
    if norm:
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return x


def save_artifact(path: Path, meta: dict, tensors: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    save_file(tensors, str(path / "weights.safetensors"))
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def read_artifact(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    path = Path(path)
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"no predictor at {path}")
    meta = json.loads(meta_path.read_text())
    weights = path / "weights.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"predictor weights missing at {path}")
    return meta, load_file(str(weights))
