import hashlib
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path.home() / "qwen3.8next/models/pipenetwork-Qwen3.8-Flash-Next-MLX-4bit"
CACHE_PATH = ROOT / "artifacts" / "gates.safetensors"
GATE_NAME = "language_model.model.layers.{}.mlp.gate"


def _num_layers(model_path: Path) -> int:
    config = json.loads((model_path / "config.json").read_text())
    return int(config.get("text_config", config)["num_hidden_layers"])


def _read(model_path: Path, weight_map: dict, name: str):
    path = model_path / weight_map[name]
    try:
        with safe_open(str(path), framework="np") as f:
            return f.get_tensor(name)
    except Exception:
        pass
    import torch

    with safe_open(str(path), framework="pt") as f:
        tensor = f.get_tensor(name)
    return (tensor.to(torch.float32) if tensor.is_floating_point() else tensor).numpy()


def _dequantize(weight, scales, biases, bits: int, group_size: int) -> np.ndarray:
    import mlx.core as mx

    out = mx.dequantize(
        mx.array(weight.astype(np.uint32)),
        mx.array(scales),
        mx.array(biases),
        group_size=group_size,
        bits=bits,
    )
    return np.asarray(out.astype(mx.float32))


def read_gates(model_path: Path = MODEL_PATH) -> np.ndarray:
    model_path = Path(model_path)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    config = json.loads((model_path / "config.json").read_text())
    quant = config.get("quantization") or {}
    text_config = config.get("text_config", config)
    want_experts = text_config.get("num_experts")
    want_hidden = text_config.get("hidden_size")
    gates = []
    for layer in range(_num_layers(model_path)):
        base = GATE_NAME.format(layer)
        if f"{base}.weight" not in weight_map:
            raise KeyError(f"gate weight missing for layer {layer}")
        weight = _read(model_path, weight_map, f"{base}.weight")
        if f"{base}.scales" in weight_map:
            if f"{base}.biases" not in weight_map:
                raise ValueError(f"gate biases missing for layer {layer}")
            spec = quant.get(base.removeprefix("language_model."), quant.get(base, {}))
            bits = spec.get("bits", quant.get("bits"))
            group_size = spec.get("group_size", quant.get("group_size"))
            if bits is None or group_size is None:
                raise ValueError(f"quantization spec missing bits/group_size for layer {layer}")
            weight = _dequantize(
                weight,
                _read(model_path, weight_map, f"{base}.scales"),
                _read(model_path, weight_map, f"{base}.biases"),
                int(bits),
                int(group_size),
            )
        weight = weight.astype(np.float32)
        if gates and weight.shape != gates[0].shape:
            raise ValueError(
                f"gate shape mismatch at layer {layer}: {weight.shape} vs {gates[0].shape}"
            )
        if weight.ndim != 2 or (
            (isinstance(want_experts, int) and weight.shape[0] != want_experts)
            or (isinstance(want_hidden, int) and weight.shape[1] != want_hidden)
        ):
            raise ValueError(f"gate shape mismatch at layer {layer}: {weight.shape}")
        gates.append(weight)
    return np.stack(gates)


def _fingerprint(model_path: Path) -> str:
    digest = hashlib.sha256()
    index_bytes = (model_path / "model.safetensors.index.json").read_bytes()
    digest.update(index_bytes)
    config_path = model_path / "config.json"
    if config_path.exists():
        digest.update(config_path.read_bytes())
    for shard in sorted(set(json.loads(index_bytes)["weight_map"].values())):
        path = model_path / shard
        try:
            st = path.stat()
            digest.update(f"{shard}:{st.st_size}:{st.st_mtime_ns}\n".encode())
            digest.update(_sample_bytes(path, st.st_size))
        except OSError:
            digest.update(f"{shard}:missing\n".encode())
    return digest.hexdigest()


def _sample_bytes(path: Path, size: int) -> bytes:
    block = 65536
    with path.open("rb") as f:
        head = f.read(block)
        if size <= block:
            return head
        f.seek(size - block)
        return head + f.read(block)


def load_gates(model_path: Path = MODEL_PATH, cache: Path | None = CACHE_PATH) -> np.ndarray:
    model_path = Path(model_path)
    cache = Path(cache) if cache is not None else None
    try:
        fingerprint = _fingerprint(model_path)
    except (OSError, ValueError, KeyError):
        fingerprint = None
    if cache is not None and cache.exists():
        meta: dict = {}
        cached = None
        try:
            with safe_open(str(cache), framework="np") as f:
                meta = f.metadata() or {}
            cached = load_file(str(cache))["gates"]
        except Exception:
            cached = None
        if cached is not None:
            if fingerprint is None:
                return cached
            if (
                meta.get("model_path") == str(model_path.resolve())
                and meta.get("fingerprint") == fingerprint
            ):
                return cached
    gates = read_gates(model_path)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"model_path": str(model_path.resolve())}
        if fingerprint is not None:
            metadata["fingerprint"] = fingerprint
        tmp = cache.with_name(cache.name + ".tmp")
        save_file({"gates": gates}, str(tmp), metadata=metadata)
        os.replace(tmp, cache)
    return gates
