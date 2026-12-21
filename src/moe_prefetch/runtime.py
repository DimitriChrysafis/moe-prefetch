from __future__ import annotations

import contextlib
from typing import Any

import mlx.core as mx
import numpy as np
from colibri_runtime.model import StreamedSparseMoeBlock

from .predictors.base import Predictor, strict_int, validate_lookaheads

_ACTIVE: dict[int, _Handle] = {}


def top_experts(scores: np.ndarray, k: int, min_prob: float = 0.0) -> list[int]:
    rows = np.atleast_2d(np.asarray(scores, dtype=np.float32))
    take = min(max(int(k), 0), rows.shape[1])
    if take == 0:
        return []
    if rows.shape[0] == 1:
        row = rows[0]
        if take >= row.size:
            picks = np.arange(row.size, dtype=np.int64)
        else:
            picks = np.argpartition(-row, take - 1)[:take]
        order = np.lexsort((picks, -row[picks]))
        selected = picks[order]
        if min_prob > 0.0:
            shifted = row - float(row.max())
            exp = np.exp(shifted)
            probs = exp / float(exp.sum())
            selected = selected[probs[selected] >= min_prob]
        return selected.tolist()
    picks = np.argpartition(-rows, take - 1, axis=1)[:, :take]
    flat = picks.ravel()
    votes = np.bincount(flat, minlength=rows.shape[1])
    totals = np.bincount(
        flat,
        weights=np.take_along_axis(rows, picks, axis=1).ravel().astype(np.float64),
        minlength=rows.shape[1],
    )
    candidates = np.nonzero(votes)[0]
    order = np.lexsort((candidates, -totals[candidates], -votes[candidates]))
    return candidates[order][:take].tolist()


def enable_predictive_prefetch(
    model,
    predictor: Predictor,
    k: int = 8,
    lookaheads: tuple[int, ...] | None = None,
    heuristic: bool = False,
    protect: bool = False,
    chunk: int = 1,
    parallel_demand: bool = False,
    early: bool = True,
    decode_only: bool = True,
    min_prob: float = 0.0,
) -> _Handle:
    k = strict_int(k, "k", 0)
    chunk = strict_int(chunk, "chunk", 1)
    if lookaheads is not None:
        lookaheads = validate_lookaheads(lookaheads)
        if not set(lookaheads) <= set(getattr(predictor, "lookaheads", ())):
            raise ValueError("lookaheads must be a subset of predictor lookaheads")
    if id(model) in _ACTIVE:
        raise RuntimeError("predictive prefetch is already enabled for this model")
    if _ACTIVE:
        # The block __call__ patch is class-wide, so hooks would stack.
        raise RuntimeError(
            "predictive prefetch is already enabled for another model; disable it first"
        )
    if min_prob < 0.0 or min_prob > 1.0:
        raise ValueError("min_prob must be in [0, 1]")
    handle = _Handle(model, predictor)
    _ACTIVE[id(model)] = handle
    try:
        handle.install(
            k, lookaheads, heuristic, protect, chunk, parallel_demand, early, decode_only, min_prob
        )
    except BaseException:
        _ACTIVE.pop(id(model), None)
        handle.disable()
        raise
    return handle


def disable_predictive_prefetch(model) -> None:
    handle = _ACTIVE.pop(id(model), None)
    if handle is not None:
        handle.disable()


class _Handle:
    def __init__(self, model, predictor: Predictor) -> None:
        self.model = model
        self.predictor = predictor
        self.calls = 0
        self.requested = 0
        self.pinned: set[tuple[int, int]] = set()
        self._restore: list[tuple[Any, str, Any, bool, Any]] = []
        self._state: dict[str, Any] = {}

    def _patch(self, obj, name: str, value) -> None:
        had = name in getattr(obj, "__dict__", {})
        self._restore.append((obj, name, getattr(obj, name), had, value))
        setattr(obj, name, value)

    def reset(self) -> None:
        if getattr(self.predictor, "stateful", False):
            self.predictor.reset()
        self._state["phase"] = None

    def install(
        self,
        k: int,
        lookaheads: tuple[int, ...] | None,
        heuristic: bool,
        protect: bool,
        chunk: int,
        parallel_demand: bool,
        early: bool = True,
        decode_only: bool = True,
        min_prob: float = 0.0,
    ) -> None:
        store = self.model.expert_store
        predictor = self.predictor
        predictor_layers = getattr(predictor, "layers", None)
        if predictor_layers is not None and predictor_layers != store.num_layers:
            raise ValueError(
                f"predictor layers {predictor_layers} != model layers {store.num_layers}"
            )
        predictor_experts = getattr(predictor, "experts", None)
        store_experts = getattr(store, "num_experts", None)
        if (
            predictor_experts is not None
            and store_experts is not None
            and predictor_experts != store_experts
        ):
            raise ValueError(
                f"predictor experts {predictor_experts} != model experts {store_experts}"
            )
        want = tuple(lookaheads) if lookaheads else tuple(predictor.lookaheads)
        stateful = getattr(predictor, "stateful", False)
        state: dict[str, Any] = {"phase": None}
        self._state = state

        original_call = StreamedSparseMoeBlock.__call__
        original_predictions = store.prefetch_predictions
        original_route = store.record_route
        original_put = store.cache.put
        original_get = store.get

        def missing(layer: int, expert: int) -> bool:
            key = (layer, expert)
            return store.cache.peek(key) is None and key not in store._futures

        def release(key: tuple[int, int]) -> None:
            if key in self.pinned:
                self.pinned.discard(key)
                store.cache.unpin(key)

        def call(block, x):
            if x.ndim < 2:
                raise ValueError("expected at least 2D hidden states")
            if stateful and block.layer_idx == 0:
                if x.shape[1] > 1:
                    if state.get("phase") != "prefill":
                        with contextlib.suppress(Exception):
                            predictor.reset()
                    state["phase"] = "prefill"
                else:
                    state["phase"] = "decode"
            state["x"] = x
            try:
                out = original_call(block, x)
            except BaseException:
                for key in list(self.pinned):
                    release(key)
                raise
            for key in [key for key in self.pinned if key[0] == block.layer_idx]:
                release(key)
            return out

        def record_route(layer: int, experts) -> None:
            state["routes"] = np.asarray(list(experts), dtype=np.int64).reshape(-1)
            original_route(layer, experts)

        def submit_for_layer(layer: int, x: mx.array) -> None:
            if decode_only and x.shape[1] > 1:
                return
            self.calls += 1
            try:
                hidden = np.asarray(x.astype(mx.float32)).reshape(-1, x.shape[-1])
                scores = predictor.scores(layer, hidden)
                items = sorted(scores.items())
                if stateful:
                    routes = state.pop("routes", None)
                    if routes is not None:
                        predictor.update(layer, routes)
            except Exception:
                return
            for target, score in items:
                if target - layer not in want or not 0 <= target < store.num_layers:
                    continue
                try:
                    arr = np.asarray(score)
                    if arr.size and np.all(arr == arr.flat[0]):
                        continue
                    picks = top_experts(arr, k, min_prob=min_prob)
                    for start in range(0, len(picks), chunk):
                        experts = [
                            expert
                            for expert in picks[start : start + chunk]
                            if missing(target, expert)
                        ]
                        if not experts:
                            continue
                        submitted = store.request_many(target, experts, prefetch=True)
                        self.requested += len(submitted)
                        if protect:
                            self.pinned.update(submitted)
                except Exception:
                    continue

        def on_block_enter(layer: int, x: mx.array) -> None:
            if not early or stateful:
                return
            stored = state.pop("x", None)
            if stored is not None:
                submit_for_layer(layer, stored)

        def prefetch_predictions(layer: int, selected) -> None:
            if heuristic:
                original_predictions(layer, selected)
            x = state.pop("x", None)
            if x is None:
                return
            submit_for_layer(layer, x)

        def put(key, value, nbytes=None, pin: bool = False, hot: bool = False) -> bool:
            return original_put(key, value, nbytes, pin or key in self.pinned, hot)

        def get(layer: int, expert: int):
            value = original_get(layer, expert)
            release((layer, expert))
            return value

        def prepare(layer: int, experts) -> None:
            store._ensure_open()
            layer = store._validate_key(layer, 0)[0]
            store._harvest_prefetches()
            unique = list(dict.fromkeys(store._validate_key(layer, e)[1] for e in experts))
            if decode_only and len(unique) > 16:
                workers = getattr(store.index.executor, "_max_workers", 1)
                step = max(1, min(32, (len(unique) + workers - 1) // workers))
                for start in range(0, len(unique), step):
                    store.request_many(layer, unique[start : start + step])
                return
            for expert in unique:
                store.request_many(layer, [expert])

        self._patch(StreamedSparseMoeBlock, "__call__", call)
        if stateful:
            self._patch(store, "record_route", record_route)
        if early and not stateful and hasattr(store, "on_block_enter"):
            self._patch(store, "on_block_enter", on_block_enter)
        self._patch(store, "prefetch_predictions", prefetch_predictions)
        if protect:
            self._patch(store.cache, "put", put)
            self._patch(store, "get", get)
        if parallel_demand:
            self._patch(store, "prepare", prepare)

    def disable(self) -> None:
        for obj, name, value, had, wrapper in reversed(self._restore):
            if getattr(obj, name, None) is not wrapper:
                continue
            if had:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self._restore.clear()
        self._state = {}
        cache = self.model.expert_store.cache
        for key in self.pinned:
            cache.unpin(key)
        self.pinned.clear()

    def __enter__(self) -> _Handle:
        return self

    def __exit__(self, *_: object) -> None:
        disable_predictive_prefetch(self.model)
