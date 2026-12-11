from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from colibri_runtime.generation import generate_tokens
from colibri_runtime.model import StreamedSparseMoeBlock

FORMAT = 1
PREFILL, DECODE = 0, 1
F16_MAX = float(np.finfo(np.float16).max)
ARRAYS = ("routes", "weights", "hidden", "phase", "tokens")

_active: Capture | None = None


class Capture:
    def __init__(self, model) -> None:
        text = model.args.text
        self.layers = text.num_hidden_layers
        self.experts = text.num_experts
        self.top_k = text.num_experts_per_tok
        self.hidden_dim = text.hidden_size
        self.blocks = {id(layer.mlp) for layer in model.layers}
        self.phase = PREFILL
        self.absmax = 0.0
        self._pending: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._chunks: list[tuple[np.ndarray, ...]] = []

    @property
    def tokens(self) -> int:
        return sum(chunk[3].shape[0] for chunk in self._chunks)

    def observe(self, block: StreamedSparseMoeBlock, x: mx.array) -> None:
        logits = block.gate(x.astype(mx.float32))
        k = block.top_k
        idx = mx.argpartition(-logits, k - 1, -1)[..., :k]
        top = mx.take_along_axis(logits, idx, -1)
        order = mx.argsort(-top, -1)
        idx = mx.take_along_axis(idx, order, -1)
        weights = mx.softmax(mx.take_along_axis(top, order, -1), -1, precise=True)
        absmax = mx.abs(x).max()
        hidden = mx.clip(x, -F16_MAX, F16_MAX).astype(mx.float16)
        self._pending[block.layer_idx] = (idx, weights, hidden, absmax)
        if block.layer_idx == self.layers - 1:
            self._flush()

    def _flush(self) -> None:
        if len(self._pending) != self.layers:
            missing = sorted(set(range(self.layers)) - set(self._pending))
            raise RuntimeError(f"forward pass skipped layers {missing}")
        parts = [self._pending[layer] for layer in range(self.layers)]
        self._pending.clear()
        mx.eval(*[value for part in parts for value in part])
        k = self.top_k
        dim = self.hidden_dim
        for part in parts:
            self.absmax = max(self.absmax, float(part[3].item()))
        converted = [
            (
                np.array(part[0], copy=True).reshape(-1, k).astype(np.int16),
                np.array(part[1], copy=True).reshape(-1, k).astype(np.float16),
                np.array(part[2], copy=True).reshape(-1, dim),
            )
            for part in parts
        ]
        routes, weights, hidden = (np.stack([p[i] for p in converted], 1) for i in range(3))
        phase = np.full(routes.shape[0], self.phase, dtype=np.uint8)
        self._chunks.append((routes, weights, hidden, phase))

    def arrays(self) -> dict[str, np.ndarray]:
        if self._pending:
            raise RuntimeError("capture ended in the middle of a forward pass")
        if not self._chunks:
            raise RuntimeError("nothing was captured")
        names = ("routes", "weights", "hidden", "phase")
        return {
            name: np.concatenate([chunk[i] for chunk in self._chunks])
            for i, name in enumerate(names)
        }


@contextmanager
def capture(model) -> Iterator[Capture]:
    global _active
    if _active is not None:
        raise RuntimeError("a capture is already running")
    cap = Capture(model)
    original = StreamedSparseMoeBlock.__call__

    def traced(block, x):
        if id(block) in cap.blocks:
            cap.observe(block, x)
        return original(block, x)

    StreamedSparseMoeBlock.__call__ = traced
    _active = cap
    try:
        yield cap
    finally:
        StreamedSparseMoeBlock.__call__ = original
        _active = None


def record(
    model,
    input_ids: list[int],
    max_tokens: int,
    eos_token_id: int | Iterable[int] | None = None,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple[list[int], dict[str, np.ndarray], dict[str, Any]]:
    with capture(model) as cap:

        def on_token(_token: int) -> None:
            cap.phase = DECODE

        generated, timing = generate_tokens(
            model, input_ids, max_tokens, temperature, 1.0, eos_token_id, seed, on_token
        )
    arrays = cap.arrays()
    arrays["tokens"] = np.asarray(list(input_ids) + generated[:-1], dtype=np.int32)
    if arrays["tokens"].shape[0] != arrays["phase"].shape[0]:
        raise RuntimeError("token count does not match captured positions")
    info = {
        "timing": timing,
        "hidden_absmax": cap.absmax,
        "layers": cap.layers,
        "experts": cap.experts,
        "top_k": cap.top_k,
        "hidden_dim": cap.hidden_dim,
    }
    return generated, arrays, info


def engine_git_sha() -> str | None:
    import colibri_runtime

    root = Path(colibri_runtime.__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def build_meta(run_id: str, arrays: dict[str, np.ndarray], info: dict[str, Any], **extra) -> dict:
    phase = arrays["phase"]
    meta = {
        "format": FORMAT,
        "run_id": run_id,
        "n_prefill": int((phase == PREFILL).sum()),
        "n_decode": int((phase == DECODE).sum()),
        "layers": info["layers"],
        "experts": info["experts"],
        "top_k": info["top_k"],
        "hidden_dim": info["hidden_dim"],
        "hidden_dtype": "float16",
        "hidden_absmax": info["hidden_absmax"],
        "engine_git_sha": engine_git_sha(),
    }
    meta.update(extra)
    return meta


def _validate_arrays(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    missing = [name for name in ARRAYS if name not in arrays]
    if missing:
        raise ValueError(f"trace arrays missing: {missing}")
    routes = np.asarray(arrays["routes"])
    if routes.ndim != 3 or routes.shape[0] < 1:
        raise ValueError(f"routes must be 3D with at least one token, got {routes.shape}")
    tokens = routes.shape[0]
    if np.shape(arrays["weights"]) != routes.shape:
        raise ValueError("weights shape must match routes shape")
    hidden = np.shape(arrays["hidden"])
    if len(hidden) != 3 or hidden[:2] != routes.shape[:2]:
        raise ValueError(f"hidden shape {hidden} does not match routes {routes.shape}")
    if np.shape(arrays["phase"]) != (tokens,) or np.shape(arrays["tokens"]) != (tokens,):
        raise ValueError("phase and tokens shapes must match the token count")
    if not set(np.unique(np.asarray(arrays["phase"])).tolist()) <= {0, 1}:
        raise ValueError("phase values must be 0 or 1")
    counts = [meta.get("n_prefill"), meta.get("n_decode")]
    if all(isinstance(c, int) and not isinstance(c, bool) for c in counts):
        if min(counts) < 0 or sum(counts) != tokens:
            raise ValueError(f"meta token counts {counts} do not sum to {tokens}")
        phase = np.asarray(arrays["phase"])
        actual = [int((phase == code).sum()) for code in (PREFILL, DECODE)]
        if actual != counts:
            raise ValueError(f"meta token counts {counts} do not match phase array {actual}")
    experts = meta.get("experts")
    if (
        isinstance(experts, int)
        and not isinstance(experts, bool)
        and routes.size
        and (routes.min() < 0 or routes.max() >= experts)
    ):
        raise ValueError(f"routes out of range for {experts} experts")
    layers = meta.get("layers")
    if (
        isinstance(layers, int)
        and not isinstance(layers, bool)
        and (routes.shape[1] != layers or hidden[1] != layers)
    ):
        raise ValueError(f"array layers do not match meta layers {layers}")
    hidden_dim = meta.get("hidden_dim")
    if (
        isinstance(hidden_dim, int)
        and not isinstance(hidden_dim, bool)
        and hidden[2] != hidden_dim
    ):
        raise ValueError(f"hidden dim {hidden[2]} does not match meta {hidden_dim}")


def write_trace(path: str | Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"trace already exists: {path}")
    _validate_arrays(arrays, meta)
    tmp = path.with_name(path.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name in ARRAYS:
        np.save(tmp / f"{name}.npy", arrays[name])
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp.rename(path)
    return path


STAGING_SUFFIXES = (".partial", ".new", ".old")


def is_staging(name: str) -> bool:
    return name.endswith(STAGING_SUFFIXES)


def replace_trace(path: str | Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    backup = path.with_name(path.name + ".old")
    if backup.exists():
        if path.exists():
            shutil.rmtree(backup)
        else:
            backup.rename(path)
    staging = path.with_name(path.name + ".new")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        write_trace(staging, meta, arrays)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not path.exists():
        staging.rename(path)
        return path
    if backup.exists():
        shutil.rmtree(backup)
    path.rename(backup)
    try:
        staging.rename(path)
    except BaseException:
        backup.rename(path)
        raise
    shutil.rmtree(backup)
    return path


def load_trace(path: str | Path, mmap: bool = True) -> dict[str, Any]:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported trace format in {path}: {meta.get('format')}")
    out: dict[str, Any] = {"meta": meta}
    for name in ARRAYS:
        file = path / f"{name}.npy"
        if not file.exists():
            raise ValueError(f"trace array missing in {path}: {name}")
        out[name] = np.load(file, mmap_mode="r" if mmap else None)
    _validate_arrays(out, meta)
    return out


def list_traces(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p.parent for p in root.glob("*/meta.json") if not is_staging(p.parent.name))


def trace_bytes(root: str | Path) -> int:
    root = Path(root)
    total = 0
    for entry in root.iterdir() if root.is_dir() else []:
        if entry.is_dir() and is_staging(entry.name):
            continue
        if entry.is_file():
            total += entry.stat().st_size
        elif entry.is_dir():
            total += sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
    return total
