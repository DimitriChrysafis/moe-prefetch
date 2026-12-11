import time

import numpy as np

from .data import Run

PHASES = ("prefill", "decode")


class Tally:
    def __init__(self, keys, ks, layers: int):
        self.ks = tuple(ks)
        self.layers = layers
        self.sums = {(p, d): np.zeros((len(self.ks), layers)) for p in PHASES for d in keys}
        self.counts = {(p, d): np.zeros(layers) for p in PHASES for d in keys}

    def add(self, key, target: int, scores: np.ndarray, truth: np.ndarray, phase: np.ndarray):
        if np.ndim(scores) > 2 or np.ndim(truth) > 2:
            raise ValueError("scores and truth must be at most 2D")
        scores = np.atleast_2d(np.asarray(scores))
        truth = np.atleast_2d(np.asarray(truth, dtype=np.int64))
        n, experts = scores.shape
        if truth.shape[0] != n:
            raise ValueError("scores and truth row counts differ")
        if truth.shape[1] == 0:
            raise ValueError("truth rows must be nonempty")
        if truth.min() < 0 or truth.max() >= experts:
            raise ValueError("truth expert out of range")
        rows = np.arange(n)[:, None]
        mask = np.zeros((n, experts), dtype=bool)
        mask[rows, truth] = True
        denom = mask.sum(-1)
        order = np.argsort(-scores, axis=1, kind="stable")
        hits = np.cumsum(mask[rows, order], axis=1)
        for i, k in enumerate(self.ks):
            take = min(max(int(k), 0), experts)
            r = hits[:, take - 1] / denom if take else np.zeros(n)
            for code, name in enumerate(PHASES):
                sel = phase == code
                if sel.any():
                    self.sums[(name, key)][i, target] += r[sel].sum()
        for code, name in enumerate(PHASES):
            self.counts[(name, key)][target] += int((phase == code).sum())

    def report(self) -> tuple[dict, dict]:
        summary, curves = {}, {}
        for (phase, key), sums in self.sums.items():
            counts = self.counts[(phase, key)]
            valid = counts > 0
            curve = np.full(sums.shape, np.nan)
            curve[:, valid] = sums[:, valid] / counts[valid]
            if not valid.any():
                continue
            summary.setdefault(phase, {})[str(key)] = {
                str(k): float(np.nanmean(curve[i])) for i, k in enumerate(self.ks)
            }
            curves.setdefault(phase, {})[str(key)] = {
                str(k): [None if np.isnan(v) else round(float(v), 5) for v in curve[i]]
                for i, k in enumerate(self.ks)
            }
        return summary, curves


def _stateless(predictor, run: Run, tally: Tally, lookaheads):
    routes, phase = run.routes, run.phase
    layers = routes.shape[1]
    for layer in range(layers):
        out = predictor.scores(layer, run.hidden(layer))
        for target, scores in out.items():
            d = target - layer
            if d in lookaheads:
                tally.add(d, target, scores, routes[:, target], phase)


def _stateful(predictor, run: Run, tally: Tally, lookaheads):
    routes, phase = run.routes, run.phase
    hidden = run.array("hidden")
    tokens, layers = routes.shape[:2]
    predictor.reset()
    next_token = hasattr(predictor, "next_token")
    pending = [None] * layers
    for tok in range(tokens):
        x = np.asarray(hidden[tok], dtype=np.float32)
        ph = phase[tok : tok + 1]
        for layer in range(layers):
            if pending[layer] is not None:
                tally.add("next", layer, pending[layer], routes[tok : tok + 1, layer], ph)
            for target, scores in predictor.scores(layer, x[layer]).items():
                d = target - layer
                if d in lookaheads:
                    tally.add(d, target, scores, routes[tok : tok + 1, target], ph)
            predictor.update(layer, routes[tok, layer])
            if next_token:
                pending[layer] = predictor.next_token(layer, np.unique(routes[tok, layer]))[None]


def evaluate(predictor, runs: list[Run], ks=(10, 16, 24, 32), lookaheads=(1, 2, 3)) -> dict:
    if not runs:
        raise ValueError("no traces to evaluate")
    layers = runs[0].routes.shape[1]
    hidden_dim = runs[0].array("hidden").shape[2]
    for run in runs[1:]:
        if run.routes.shape[1] != layers or run.array("hidden").shape[2] != hidden_dim:
            raise ValueError(
                f"run {run.run_id} layers/hidden_dim differ from {runs[0].run_id}"
            )
    lookaheads = tuple(d for d in lookaheads if d in predictor.lookaheads)
    if not lookaheads:
        raise ValueError("no lookaheads in common with predictor")
    stateful = getattr(predictor, "stateful", False)
    keys = lookaheads + (("next",) if stateful and hasattr(predictor, "next_token") else ())
    tally = Tally(keys, ks, layers)
    for run in runs:
        (_stateful if stateful else _stateless)(predictor, run, tally, lookaheads)
    summary, curves = tally.report()
    phases = np.concatenate([r.phase for r in runs])
    return {
        "runs": [r.run_id for r in runs],
        "tokens": {p: int((phases == i).sum()) for i, p in enumerate(PHASES)},
        "summary": summary,
        "per_layer": curves,
    }


def latency(predictor, hidden_dim: int, layers: int, repeats: int = 20, seed: int = 0) -> dict:
    if not predictor.lookaheads:
        raise ValueError("predictor has no lookaheads")
    if repeats < 1 or hidden_dim < 1 or layers < 1:
        raise ValueError("repeats, hidden_dim and layers must be positive")
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, hidden_dim)).astype(np.float32)
    active = range(max(1, layers - min(predictor.lookaheads)))
    for layer in active:
        predictor.scores(layer, x)
    times = []
    for _ in range(repeats):
        for layer in active:
            t0 = time.perf_counter()
            predictor.scores(layer, x)
            times.append(time.perf_counter() - t0)
    us = np.array(times) * 1e6
    return {"median_us": float(np.median(us)), "p90_us": float(np.percentile(us, 90))}
