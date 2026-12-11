import numpy as np


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores)
    if k < 0:
        raise ValueError("k must be nonnegative")
    k = min(k, scores.shape[-1])
    if k == 0:
        return np.empty(scores.shape[:-1] + (0,), dtype=np.int64)
    if k == scores.shape[-1]:
        return np.broadcast_to(np.arange(k), scores.shape[:-1] + (k,))
    return np.argpartition(-scores, k - 1, axis=-1)[..., :k]


def recall_at_k(scores: np.ndarray, truth: np.ndarray, k: int) -> np.ndarray:
    if np.ndim(scores) > 2 or np.ndim(truth) > 2:
        raise ValueError("scores and truth must be at most 2D")
    scores = np.atleast_2d(scores)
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
    hits = mask[rows, top_k(scores, k)].sum(-1)
    return hits / mask.sum(-1)
