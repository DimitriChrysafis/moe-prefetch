import json
from pathlib import Path

import numpy as np
import pytest

from moe_prefetch.gates import load_gates
from moe_prefetch.predictors import (
    FutureGatePredictor,
    HeuristicPredictor,
    LinearPredictor,
    load_predictor,
)
from moe_prefetch.predictors.data import list_runs, split_runs
from moe_prefetch.predictors.evaluate import evaluate, latency
from moe_prefetch.predictors.metrics import recall_at_k
from moe_prefetch.predictors.synthetic import random_gates, write_trace
from moe_prefetch.predictors.train import Config, fit_linear

LAYERS, EXPERTS, DIM, TOP_K = 6, 32, 16, 4


@pytest.fixture
def gates():
    return random_gates(LAYERS, EXPERTS, DIM, seed=1)


@pytest.fixture
def traces(tmp_path, gates):
    root = tmp_path / "traces"
    for i in range(8):
        write_trace(root, f"run{i}", gates, n_prefill=20, n_decode=10, top_k=TOP_K, seed=i)
    return root


def linear(gates, rank=2, seed=0):
    rng = np.random.default_rng(seed)
    n = 3
    return LinearPredictor(
        gates,
        rng.uniform(0.5, 1.5, (LAYERS, n, EXPERTS)),
        rng.standard_normal((LAYERS, n, EXPERTS)),
        rng.standard_normal((LAYERS, n, DIM, rank)),
        rng.standard_normal((LAYERS, n, rank, EXPERTS)),
    )


def test_recall_hand_made():
    scores = np.array([[5.0, 4, 3, 2, 1, 0]])
    assert recall_at_k(scores, [[0, 2]], 1)[0] == 0.5
    assert recall_at_k(scores, [[0, 2]], 2)[0] == 0.5
    assert recall_at_k(scores, [[0, 2]], 3)[0] == 1.0
    assert recall_at_k(scores, [[5, 4]], 4)[0] == 0.0
    assert recall_at_k(scores, [[0, 0, 5]], 1)[0] == 0.5
    assert recall_at_k(scores, [[5, 4]], 99)[0] == 1.0


def test_recall_rejects_bad_truth():
    scores = np.array([[3.0, 2, 1], [1.0, 2, 3]])
    with pytest.raises(ValueError, match="row counts"):
        recall_at_k(scores, [[0]], 1)
    with pytest.raises(ValueError, match="nonempty"):
        recall_at_k(scores, np.empty((2, 0), dtype=int), 1)
    with pytest.raises(ValueError, match="out of range"):
        recall_at_k(scores, [[-1], [0]], 1)
    with pytest.raises(ValueError, match="out of range"):
        recall_at_k(scores, [[3], [0]], 1)
    with pytest.raises(ValueError, match="2D"):
        recall_at_k(np.zeros((2, 2, 3)), [[0], [1]], 1)


def test_tally_matches_recall_at_k():
    from moe_prefetch.predictors.evaluate import Tally

    rng = np.random.default_rng(7)
    scores = rng.standard_normal((9, EXPERTS))
    truth = rng.integers(0, EXPERTS, size=(9, TOP_K))
    truth[0, 1] = truth[0, 0]
    phase = np.array([0] * 4 + [1] * 5)
    ks = (1, 4, 99)
    tally = Tally((1,), ks, layers=3)
    tally.add(1, 2, scores, truth, phase)
    for i, k in enumerate(ks):
        r = recall_at_k(scores, truth, k)
        np.testing.assert_allclose(tally.sums[("prefill", 1)][i, 2], r[phase == 0].sum())
        np.testing.assert_allclose(tally.sums[("decode", 1)][i, 2], r[phase == 1].sum())
    assert tally.counts[("prefill", 1)][2] == 4
    tied = rng.integers(0, 3, size=(9, EXPERTS)).astype(np.float32)
    tally = Tally((1,), ks, layers=3)
    tally.add(1, 2, tied, truth, phase)
    for i, k in enumerate(ks):
        r = recall_at_k(tied, truth, k)
        np.testing.assert_allclose(tally.sums[("prefill", 1)][i, 2], r[phase == 0].sum())
        np.testing.assert_allclose(tally.sums[("decode", 1)][i, 2], r[phase == 1].sum())


def test_open_run_rejects_bad_phase_and_routes(traces, tmp_path):
    import shutil

    from moe_prefetch.predictors.data import list_runs as _list_runs

    def mutated(name, fn):
        root = tmp_path / name
        root.mkdir()
        dst = root / "bad"
        shutil.copytree(traces / "run0", dst)
        fn(dst)
        return _list_runs(root)

    def bad_phase(dst):
        phase = np.load(dst / "phase.npy")
        phase[0] = 2
        np.save(dst / "phase.npy", phase)

    def bad_route(dst):
        routes = np.load(dst / "routes.npy")
        routes[0, 0, 0] = -1
        np.save(dst / "routes.npy", routes)

    def high_route(dst):
        routes = np.load(dst / "routes.npy")
        routes[0, 0, 0] = EXPERTS
        np.save(dst / "routes.npy", routes)

    assert mutated("p", bad_phase) == []
    assert mutated("r", bad_route) == []
    assert mutated("h", high_route) == []


def test_evaluate_rejects_heterogeneous_runs(tmp_path):
    from moe_prefetch.predictors.synthetic import random_gates, write_trace

    root = tmp_path / "traces"
    write_trace(root, "a", random_gates(2, 8, 4, seed=0), n_prefill=3, n_decode=2, top_k=2)
    write_trace(root, "b", random_gates(3, 8, 4, seed=0), n_prefill=3, n_decode=2, top_k=2)
    runs = list_runs(root)
    with pytest.raises(ValueError, match="b differs|a.*differ|differ"):
        evaluate(HeuristicPredictor((1,), layers=2, experts=8), runs, ks=(2,))


def test_latency_rejects_bad_repeats(gates):
    with pytest.raises(ValueError, match="positive"):
        latency(FutureGatePredictor(gates), DIM, LAYERS, repeats=0)


def test_top_k_rejects_negative():
    from moe_prefetch.predictors.metrics import top_k

    with pytest.raises(ValueError, match="k must be"):
        top_k(np.array([[1.0, 2, 3]]), -1)
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(np.array([[1.0, 2, 3]]), [[0]], -1)
    assert top_k(np.array([[1.0, 2, 3]]), 0).shape == (1, 0)


def test_evaluate_rejects_disjoint_lookaheads(traces, gates):
    runs = list_runs(traces)
    with pytest.raises(ValueError, match="lookahead"):
        evaluate(FutureGatePredictor(gates), runs, ks=(4,), lookaheads=(5,))


def test_latency_rejects_empty_lookaheads():
    class Stub:
        lookaheads = ()

        def scores(self, layer, hidden):
            raise AssertionError("unreachable")

    with pytest.raises(ValueError, match="lookahead"):
        latency(Stub(), DIM, LAYERS)


def test_recall_rows_independent():
    scores = np.array([[0.0, 1, 2, 3], [3, 2, 1, 0]])
    np.testing.assert_allclose(recall_at_k(scores, [[3, 2], [3, 2]], 2), [1.0, 0.0])


def test_trace_listing_and_split(traces):
    (traces / "partial").mkdir()
    np.save(traces / "partial" / "routes.npy", np.zeros((3, LAYERS, TOP_K), np.int16))
    runs = list_runs(traces)
    assert len(runs) == 8
    split = split_runs(runs)
    assert {r.run_id for r in split["train"]} | {r.run_id for r in split["eval"]} == {
        r.run_id for r in runs
    }
    assert not {r.prompt_id for r in split["train"]} & {r.prompt_id for r in split["eval"]}
    assert runs[0].routes.shape == (30, LAYERS, TOP_K)
    assert runs[0].hidden(2).shape == (30, DIM)
    assert runs[0].hidden_mm is runs[0].hidden_mm


@pytest.mark.parametrize("kind", ["heuristic", "future_gate", "linear"])
def test_scores_shapes(kind, gates):
    predictor = {
        "heuristic": lambda: HeuristicPredictor((1, 2, 3), LAYERS, EXPERTS),
        "future_gate": lambda: FutureGatePredictor(gates),
        "linear": lambda: linear(gates),
    }[kind]()
    for layer in range(LAYERS):
        out = predictor.scores(layer, np.ones((5, DIM), np.float32))
        assert sorted(out) == [layer + d for d in (1, 2, 3) if layer + d < LAYERS]
        for s in out.values():
            assert s.shape == (5, EXPERTS)
            assert s.dtype == np.float32
    assert predictor.scores(0, np.ones(DIM))[1].shape == (1, EXPERTS)


@pytest.mark.parametrize("kind", ["heuristic", "future_gate", "linear"])
def test_save_load_roundtrip(kind, gates, tmp_path):
    predictor = {
        "heuristic": lambda: HeuristicPredictor((1, 2), LAYERS, EXPERTS),
        "future_gate": lambda: FutureGatePredictor(gates, norm=False),
        "linear": lambda: linear(gates),
    }[kind]()
    predictor.save(tmp_path / kind)
    assert json.loads((tmp_path / kind / "meta.json").read_text())["kind"] == kind
    loaded = load_predictor(tmp_path / kind)
    assert type(loaded) is type(predictor)
    assert loaded.lookaheads == predictor.lookaheads
    x = np.random.default_rng(0).standard_normal((3, DIM)).astype(np.float32)
    a, b = predictor.scores(1, x), loaded.scores(1, x)
    assert a.keys() == b.keys()
    for t in a:
        np.testing.assert_allclose(a[t], b[t], rtol=1e-2, atol=1e-2)


def test_load_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "nope")


def test_future_gate_matches_router(gates):
    x = np.random.default_rng(0).standard_normal((4, DIM)).astype(np.float32)
    out = FutureGatePredictor(gates, norm=False).scores(0, x)
    np.testing.assert_allclose(out[2], x @ gates[2].T, rtol=1e-5, atol=1e-5)
    normed = FutureGatePredictor(gates, norm=True).scores(0, x)
    assert (np.argsort(out[2]) == np.argsort(normed[2])).all()


def test_linear_identity_is_future_gate(gates):
    n = 3
    ones, zeros = np.ones((LAYERS, n, EXPERTS)), np.zeros((LAYERS, n, EXPERTS))
    lp = LinearPredictor(gates, ones, zeros)
    fg = FutureGatePredictor(gates)
    x = np.random.default_rng(1).standard_normal((2, DIM))
    for t, s in lp.scores(1, x).items():
        np.testing.assert_allclose(s, fg.scores(1, x)[t], rtol=1e-5, atol=1e-5)


def test_heuristic_rejects_bad_routes():
    h = HeuristicPredictor((1,), layers=3, experts=8)
    with pytest.raises(ValueError, match="route out of range"):
        h.update(0, np.array([-1]))
    with pytest.raises(ValueError, match="route out of range"):
        h.update(0, np.array([8]))
    with pytest.raises(ValueError, match="layer out of range"):
        h.next_token(-1, np.array([0]))
    with pytest.raises(ValueError, match="layer out of range"):
        h.next_token(3, np.array([0]))
    with pytest.raises(ValueError, match="route out of range"):
        h.next_token(0, np.array([-1]))
    with pytest.raises(ValueError, match="route out of range"):
        h.next_token(0, np.array([99]))


def test_heuristic_scores_snapshot_is_detached():
    h = HeuristicPredictor((1,), layers=3, experts=8)
    h.update(1, np.array([2, 2, 3]))
    snap = h.scores(0, np.zeros((2, 4)))[1]
    assert snap.flags.writeable
    h.update(1, np.array([2]))
    assert snap[0, 2] == 2
    snap[0, 2] = 99
    assert h.freq[1, 2] == 3


def test_heuristic_tracks_frequency():
    h = HeuristicPredictor((1,), 3, 8)
    h.update(1, np.array([3, 5]))
    h.update(1, np.array([5, 6]))
    s = h.scores(0, np.zeros(4))[1][0]
    assert s.argmax() == 5
    assert s[3] == s[6] == 1
    nxt = h.next_token(1, np.array([3, 5]))
    assert set(np.flatnonzero(nxt)) == {5, 6}
    h.reset()
    assert not h.scores(0, np.zeros(4))[1].any()


def test_evaluate_synthetic(traces, gates):
    runs = list_runs(traces)
    fg = evaluate(FutureGatePredictor(gates), runs, ks=(4, 8))
    heur = evaluate(HeuristicPredictor((1, 2, 3), LAYERS, EXPERTS), runs, ks=(4, 8))
    assert fg["tokens"] == {"prefill": 160, "decode": 80}
    assert set(heur["summary"]["decode"]) == {"1", "2", "3", "next"}
    for phase in ("prefill", "decode"):
        row = fg["summary"][phase]
        assert row["1"]["8"] >= row["1"]["4"]
        assert row["1"]["4"] > heur["summary"][phase]["1"]["4"]
        curve = fg["per_layer"][phase]["1"]["4"]
        assert len(curve) == LAYERS and curve[0] is None and curve[1] is not None
    assert latency(FutureGatePredictor(gates), DIM, LAYERS, repeats=2)["median_us"] > 0


def test_fit_linear_deterministic(traces, gates, tmp_path):
    runs = split_runs(list_runs(traces))["train"]
    cfg = Config(rank=2, epochs=3, batch=64, threads=1)
    a = fit_linear(runs, gates, cfg)
    b = fit_linear(runs, gates, cfg)
    for t, s in a.scores(0, np.ones(DIM)).items():
        np.testing.assert_array_equal(s, b.scores(0, np.ones(DIM))[t])
    a.save(tmp_path / "lin")
    assert load_predictor(tmp_path / "lin").rank == 2


def test_split_val_always_leaves_train_and_val():
    from moe_prefetch.predictors.data import Run
    from moe_prefetch.predictors.train import split_val

    def runs(n):
        return [Run(Path(f"p{i}"), {"prompt_id": f"p{i}"}) for i in range(n)]

    train, val = split_val(runs(30), 0.05)
    assert train and val
    train, val = split_val(runs(30), 0.9)
    assert train and val
    train, val = split_val(runs(2), 0.5)
    assert len(train) == len(val) == 1
    train, val = split_val(runs(1), 0.5)
    assert len(train) == 1 and not val
    train, val = split_val(runs(5), 0.0)
    assert len(train) == 5 and not val


def test_sample_rows_respects_global_budget(traces):
    from moe_prefetch.predictors.train import sample_rows

    runs = list_runs(traces)
    rng = np.random.default_rng(0)
    rows = sample_rows(runs, 10, rng)
    assert sum(len(r) for r in rows) == 10
    for run, row in zip(runs, rows, strict=True):
        assert row.min(initial=0) >= 0 and row.max(initial=0) < run.tokens
    rows = sample_rows(runs, 10_000, rng)
    assert sum(len(r) for r in rows) == sum(r.tokens for r in runs)
    rows = sample_rows(runs, 0, rng)
    assert all(len(r) == 0 for r in rows)


def test_fit_linear_guards_and_variants(traces, gates):
    runs = split_runs(list_runs(traces))["train"]
    bad = np.zeros((LAYERS, EXPERTS + 1, DIM), np.float32)
    with pytest.raises(ValueError, match="experts"):
        fit_linear(runs, bad, Config(epochs=1, batch=64))
    pred = fit_linear(runs, gates, Config(epochs=1, batch=64, eval_k=9999, threads=1))
    assert all(np.isfinite(s).all() for s in pred.scores(0, np.ones(DIM)).values())
    pred = fit_linear(runs, gates, Config(loss="bce", val_fraction=0.0, epochs=1, batch=64))
    assert all(np.isfinite(s).all() for s in pred.scores(0, np.ones(DIM)).values())


def test_fit_linear_distill_temperature(traces, gates):
    runs = split_runs(list_runs(traces))["train"]
    cfg = Config(rank=0, epochs=1, batch=64, threads=1, distill=1.0, temperature=4.0)
    pred = fit_linear(runs, gates, cfg)
    assert all(np.isfinite(s).all() for s in pred.scores(0, np.ones(DIM)).values())
    again = fit_linear(runs, gates, cfg)
    for t, s in pred.scores(0, np.ones(DIM)).items():
        np.testing.assert_allclose(s, again.scores(0, np.ones(DIM))[t])
    warm = fit_linear(
        runs, gates, Config(rank=0, epochs=1, batch=64, threads=1, distill=1.0, temperature=1.0)
    )
    assert not np.allclose(pred.bias, warm.bias, atol=1e-7)


def test_load_gates_from_shards(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))
    weights = {
        f"language_model.model.layers.{i}.mlp.gate.weight": torch.randn(4, 8).to(torch.bfloat16)
        for i in range(2)
    }
    save_file(weights, str(model / "model-00001.safetensors"))
    index = {"weight_map": dict.fromkeys(weights, "model-00001.safetensors")}
    (model / "model.safetensors.index.json").write_text(json.dumps(index))
    cache = tmp_path / "gates.safetensors"
    gates = load_gates(model, cache)
    assert gates.shape == (2, 4, 8) and gates.dtype == np.float32
    expected = weights["language_model.model.layers.1.mlp.gate.weight"].float().numpy()
    np.testing.assert_array_equal(gates[1], expected)
    assert cache.exists()
    # Same model again serves from cache without re-reading the shards.
    from moe_prefetch import gates as gates_module

    def boom(_path):
        raise AssertionError("read_gates called despite cache hit")

    monkeypatch.setattr(gates_module, "read_gates", boom)
    np.testing.assert_array_equal(load_gates(model, cache), gates)
    monkeypatch.undo()
    # Rewriting a shard in place changes the fingerprint and rebuilds.
    save_file(
        {k: torch.ones_like(v) for k, v in weights.items()}, str(model / "model-00001.safetensors")
    )
    rebuilt_inplace = load_gates(model, cache)
    np.testing.assert_array_equal(rebuilt_inplace[1], np.ones((4, 8), np.float32))
    # Same size and mtime but different content still rebuilds.
    import os

    shard = model / "model-00001.safetensors"
    st = shard.stat()
    save_file({k: torch.full_like(v, 2) for k, v in weights.items()}, str(shard))
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
    rebuilt_twos = load_gates(model, cache)
    np.testing.assert_array_equal(rebuilt_twos[1], np.full((4, 8), 2.0, np.float32))
    # A corrupt cache rebuilds instead of failing.
    cache.write_bytes(b"not a safetensors file")
    np.testing.assert_array_equal(load_gates(model, cache), rebuilt_twos)
    # A different model must not inherit the cached gates.
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))
    other_weights = {
        f"language_model.model.layers.{i}.mlp.gate.weight": torch.ones(4, 8) for i in range(2)
    }
    save_file(other_weights, str(other / "model-00001.safetensors"))
    (other / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(other_weights, "model-00001.safetensors")})
    )
    rebuilt = load_gates(other, cache)
    np.testing.assert_array_equal(rebuilt[0], np.ones((4, 8), np.float32))
    # With the model index gone, the cache still serves.
    (other / "model.safetensors.index.json").unlink()
    np.testing.assert_array_equal(load_gates(other, cache), rebuilt)


def _fake_gates_model(tmp_path, weights, n_layers, text_extra=None, quantization=None):
    pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    text_config = {"num_hidden_layers": n_layers, **(text_extra or {})}
    config = {"text_config": text_config}
    if quantization is not None:
        config["quantization"] = quantization
    (model / "config.json").write_text(json.dumps(config))
    save_file(weights, str(model / "model-00001.safetensors"))
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model-00001.safetensors")})
    )
    return model


def test_read_gates_rejects_ragged_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    from moe_prefetch.gates import read_gates

    weights = {
        "language_model.model.layers.0.mlp.gate.weight": torch.randn(4, 8),
        "language_model.model.layers.1.mlp.gate.weight": torch.randn(4, 16),
    }
    model = _fake_gates_model(tmp_path, weights, 2)
    with pytest.raises(ValueError, match="shape mismatch"):
        read_gates(model)


def test_read_gates_rejects_config_mismatch(tmp_path):
    torch = pytest.importorskip("torch")
    from moe_prefetch.gates import read_gates

    weights = {
        f"language_model.model.layers.{i}.mlp.gate.weight": torch.randn(4, 8) for i in range(2)
    }
    model = _fake_gates_model(tmp_path, weights, 2, text_extra={"num_experts": 99})
    with pytest.raises(ValueError, match="shape mismatch"):
        read_gates(model)


def test_read_gates_rejects_missing_biases_and_spec(tmp_path):
    torch = pytest.importorskip("torch")
    from moe_prefetch.gates import read_gates

    base = "language_model.model.layers.0.mlp.gate"
    weights = {
        f"{base}.weight": torch.zeros(2, 2, dtype=torch.int32),
        f"{base}.scales": torch.ones(1, 1),
    }
    model = _fake_gates_model(tmp_path, weights, 1, quantization={"bits": 4, "group_size": 64})
    with pytest.raises(ValueError, match="biases"):
        read_gates(model)
    weights[f"{base}.biases"] = torch.zeros(1, 1)
    model = _fake_gates_model(tmp_path, weights, 1, quantization={})
    with pytest.raises(ValueError, match="spec"):
        read_gates(model)


def test_read_gates_float16_numpy_path(tmp_path):
    torch = pytest.importorskip("torch")
    from moe_prefetch.gates import read_gates

    weights = {
        f"language_model.model.layers.{i}.mlp.gate.weight": torch.randn(4, 8).to(torch.float16)
        for i in range(2)
    }
    model = _fake_gates_model(tmp_path, weights, 2)
    gates = read_gates(model)
    np.testing.assert_array_equal(
        gates[1], weights["language_model.model.layers.1.mlp.gate.weight"].float().numpy()
    )


def test_dequantize_roundtrip():
    mx = pytest.importorskip("mlx.core")
    from moe_prefetch.gates import _dequantize

    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 128)).astype(np.float32)
    packed, scales, biases = mx.quantize(mx.array(x), group_size=64, bits=4)
    out = _dequantize(
        np.array(packed),
        np.array(scales.astype(mx.float32)),
        np.array(biases.astype(mx.float32)),
        4,
        64,
    )
    direct = np.asarray(
        mx.dequantize(packed, scales, biases, group_size=64, bits=4).astype(mx.float32)
    )
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, direct, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("lookaheads", [(), (0,), (-1,), (1, 1), (2, 2)])
def test_lookaheads_validated(gates, lookaheads):
    scale = np.ones((LAYERS, max(len(lookaheads), 1), EXPERTS))
    bias = np.zeros_like(scale)
    with pytest.raises(ValueError, match="lookahead"):
        HeuristicPredictor(lookaheads, LAYERS, EXPERTS)
    with pytest.raises(ValueError, match="lookahead"):
        FutureGatePredictor(gates, lookaheads)
    with pytest.raises(ValueError, match="lookahead"):
        LinearPredictor(gates, scale, bias, lookaheads=lookaheads)


@pytest.mark.parametrize("lookaheads", ["12", (1.5,), (1.0,), (True,), (1, "2"), 3])
def test_lookaheads_reject_non_ints(lookaheads):
    from moe_prefetch.predictors.base import validate_lookaheads

    with pytest.raises(ValueError, match="lookahead"):
        validate_lookaheads(lookaheads)


@pytest.mark.parametrize(
    "over",
    [
        {"lookaheads": (0,)},
        {"lookaheads": (1, 1)},
        {"rank": -1},
        {"loss": "bogus"},
        {"temperature": 0},
        {"batch": 0},
        {"lr": 0},
        {"epochs": -1},
        {"val_fraction": 1.5},
        {"patience": 0},
        {"max_tokens": 0},
        {"decode_weight": 0},
        {"distill": -1},
        {"threads": 0},
    ],
)
def test_train_config_validated(over):
    with pytest.raises(ValueError):
        Config(**over)


def test_read_artifact_requires_weights(tmp_path):
    from moe_prefetch.predictors.base import read_artifact

    path = tmp_path / "broken"
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"kind": "future_gate"}))
    with pytest.raises(FileNotFoundError, match="weights"):
        read_artifact(path)


def test_linear_down_up_pairing(gates):
    n = 3
    scale = np.ones((LAYERS, n, EXPERTS))
    bias = np.zeros((LAYERS, n, EXPERTS))
    down = np.zeros((LAYERS, n, DIM, 2))
    up = np.zeros((LAYERS, n, 2, EXPERTS))
    with pytest.raises(ValueError, match="together"):
        LinearPredictor(gates, scale, bias, down=down, up=None, lookaheads=(1, 2, 3))
    with pytest.raises(ValueError, match="together"):
        LinearPredictor(gates, scale, bias, down=None, up=up, lookaheads=(1, 2, 3))
    with pytest.raises(ValueError, match="required"):
        LinearPredictor(gates, None, bias, lookaheads=(1, 2, 3))


def test_scores_layer_bounds(gates):
    x = np.ones((2, DIM), np.float32)
    for predictor in (
        HeuristicPredictor((1,), LAYERS, EXPERTS),
        FutureGatePredictor(gates),
        linear(gates),
    ):
        with pytest.raises(ValueError, match="layer"):
            predictor.scores(LAYERS, x)
        with pytest.raises(ValueError, match="layer"):
            predictor.scores(-1, x)


def test_rank0_linear_save_load_roundtrip(gates, tmp_path):
    n = 3
    predictor = LinearPredictor(
        gates, np.ones((LAYERS, n, EXPERTS)), np.zeros((LAYERS, n, EXPERTS))
    )
    predictor.save(tmp_path / "rank0")
    loaded = load_predictor(tmp_path / "rank0")
    assert loaded.rank == 0
    x = np.random.default_rng(0).standard_normal((2, DIM)).astype(np.float32)
    for t, s in predictor.scores(0, x).items():
        np.testing.assert_allclose(s, loaded.scores(0, x)[t], rtol=1e-2, atol=1e-2)


def test_from_artifact_meta_defaults(gates):
    fg = FutureGatePredictor.from_artifact({"kind": "future_gate"}, {"gates": gates})
    assert fg.lookaheads == (1, 2, 3) and fg.norm is True
    n = 3
    lp = LinearPredictor.from_artifact(
        {"kind": "linear"},
        {
            "gates": gates,
            "scale": np.ones((LAYERS, n, EXPERTS), np.float32),
            "bias": np.zeros((LAYERS, n, EXPERTS), np.float32),
        },
    )
    assert lp.lookaheads == (1, 2, 3) and lp.norm is True
    heur = HeuristicPredictor.from_artifact({}, {})
    assert heur.lookaheads == (1, 2, 3) and heur.layers == 48 and heur.experts == 512


def test_failed_save_leaves_no_meta(tmp_path, monkeypatch):
    from moe_prefetch.predictors import base

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(base, "save_file", boom)
    path = tmp_path / "x"
    with pytest.raises(OSError):
        base.save_artifact(path, {"kind": "heuristic"}, {"w": np.ones(2)})
    assert not (path / "meta.json").exists()


def test_list_runs_skips_partial_and_corrupt(traces):
    import shutil

    shutil.copytree(traces / "run0", traces / "run0.partial")
    corrupt = traces / "corrupt"
    corrupt.mkdir()
    (corrupt / "meta.json").write_text(json.dumps({"run_id": "corrupt"}))
    for name in ("routes", "weights", "hidden", "phase"):
        np.save(corrupt / f"{name}.npy", np.array(3))
    runs = list_runs(traces)
    assert [r.run_id for r in runs] == [f"run{i}" for i in range(8)]
