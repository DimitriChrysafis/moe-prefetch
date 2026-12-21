from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from colibri_runtime.generation import generate_tokens
from colibri_runtime.load import load_model
from colibri_runtime.model import StreamedSparseMoeBlock

from moe_prefetch import runtime
from moe_prefetch.predictors import FutureGatePredictor, HeuristicPredictor

pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_trace import PROMPT, build_checkpoint  # noqa: E402

STEPS = 6


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-runtime")
    build_checkpoint(path)
    return path


def fresh(path):
    model, _ = load_model(
        path,
        expert_budget_bytes=1 << 20,
        ple_budget_bytes=1 << 20,
        io_workers=2,
        prefetch_experts=1,
        prefetch_ple=1,
    )
    return model


def gates_of(model):
    return np.stack([np.array(layer.mlp.gate.weight.astype(mx.float32)) for layer in model.layers])


def run(model):
    generated, _ = generate_tokens(model, PROMPT, STEPS)
    logits = model(mx.array([PROMPT]))
    mx.eval(logits)
    return generated, np.array(logits.astype(mx.float32))


def test_prefetch_keeps_outputs_identical(checkpoint):
    base_model = fresh(checkpoint)
    try:
        expected_tokens, expected_logits = run(base_model)
    finally:
        base_model.close()
    model = fresh(checkpoint)
    original = StreamedSparseMoeBlock.__call__
    try:
        predictor = FutureGatePredictor(gates_of(model), lookaheads=(1,))
        prefetcher = runtime.enable_predictive_prefetch(model, predictor, k=2, heuristic=False)
        tokens, logits = run(model)
        assert prefetcher.calls > 0
        assert prefetcher.requested > 0
        assert model.expert_store.stats.prefetch_submitted >= prefetcher.requested
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()
    assert tokens == expected_tokens
    np.testing.assert_array_equal(logits, expected_logits)
    assert StreamedSparseMoeBlock.__call__ is original
    assert "prepare" not in model.expert_store.__dict__
    assert "prefetch_predictions" not in model.expert_store.__dict__


def test_protect_and_parallel_keep_outputs_identical(checkpoint):
    base_model = fresh(checkpoint)
    try:
        expected_tokens, expected_logits = run(base_model)
    finally:
        base_model.close()
    model = fresh(checkpoint)
    try:
        predictor = FutureGatePredictor(gates_of(model), lookaheads=(1,))
        runtime.enable_predictive_prefetch(
            model, predictor, k=2, protect=True, parallel_demand=True
        )
        tokens, logits = run(model)
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()
    assert tokens == expected_tokens
    np.testing.assert_array_equal(logits, expected_logits)
    assert "get" not in model.expert_store.__dict__
    assert "put" not in model.expert_store.cache.__dict__
    assert "prepare" not in model.expert_store.__dict__


def test_stateful_heuristic_keeps_outputs_identical(checkpoint):
    base_model = fresh(checkpoint)
    try:
        expected_tokens, expected_logits = run(base_model)
    finally:
        base_model.close()
    model = fresh(checkpoint)
    try:
        predictor = HeuristicPredictor((1,), layers=2, experts=4)
        prefetcher = runtime.enable_predictive_prefetch(model, predictor, k=2)
        tokens, logits = run(model)
        assert prefetcher.calls > 0
        assert predictor.freq.sum() > 0
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()
    assert tokens == expected_tokens
    np.testing.assert_array_equal(logits, expected_logits)
    assert "record_route" not in model.expert_store.__dict__


def test_second_model_rejected_while_active(checkpoint):
    first = fresh(checkpoint)
    second = fresh(checkpoint)
    try:
        runtime.enable_predictive_prefetch(
            first, FutureGatePredictor(gates_of(first), lookaheads=(1,)), k=2
        )
        with pytest.raises(RuntimeError, match="another model"):
            runtime.enable_predictive_prefetch(
                second, FutureGatePredictor(gates_of(second), lookaheads=(1,)), k=2
            )
        runtime.disable_predictive_prefetch(first)
        runtime.enable_predictive_prefetch(
            second, FutureGatePredictor(gates_of(second), lookaheads=(1,)), k=2
        )
    finally:
        runtime.disable_predictive_prefetch(first)
        runtime.disable_predictive_prefetch(second)
        first.close()
        second.close()


def test_double_enable_rejected(checkpoint):
    model = fresh(checkpoint)
    try:
        predictor = FutureGatePredictor(gates_of(model), lookaheads=(1,))
        runtime.enable_predictive_prefetch(model, predictor)
        with pytest.raises(RuntimeError):
            runtime.enable_predictive_prefetch(model, predictor)
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()


def test_enable_validates_args_without_model():
    stub = FutureGatePredictor(np.zeros((2, 4, 3), np.float32), lookaheads=(1,))
    with pytest.raises(ValueError, match="k must be"):
        runtime.enable_predictive_prefetch(object(), stub, k=-1)
    with pytest.raises(ValueError, match="lookahead"):
        runtime.enable_predictive_prefetch(object(), stub, lookaheads=(0,))
    with pytest.raises(ValueError, match="lookahead"):
        runtime.enable_predictive_prefetch(object(), stub, lookaheads=(1, 1))


def test_enable_rejects_sloppy_ints_and_lookaheads():
    stub = FutureGatePredictor(np.zeros((2, 4, 3), np.float32), lookaheads=(1, 2))
    bad = ({"k": True}, {"k": 8.0}, {"k": "8"}, {"chunk": 0}, {"chunk": 2.0}, {"lookaheads": ()})
    for kwargs in bad:
        with pytest.raises(ValueError):
            runtime.enable_predictive_prefetch(object(), stub, **kwargs)
    with pytest.raises(ValueError, match="subset"):
        runtime.enable_predictive_prefetch(object(), stub, lookaheads=(3,))


def test_enable_rejects_mismatched_predictor(checkpoint):
    model = fresh(checkpoint)
    try:
        wrong = FutureGatePredictor(np.zeros((3, 4, 3), np.float32), lookaheads=(1,))
        with pytest.raises(ValueError, match="predictor layers"):
            runtime.enable_predictive_prefetch(model, wrong, k=2)
        assert "prefetch_predictions" not in model.expert_store.__dict__
    finally:
        model.close()


def test_predictor_failure_fails_open(checkpoint):
    base = fresh(checkpoint)
    try:
        expected = run(base)
    finally:
        base.close()
    model = fresh(checkpoint)
    try:
        class Boom:
            stateful = False
            lookaheads = (1,)

            def scores(self, layer, hidden):
                raise RuntimeError("boom")

        handle = runtime.enable_predictive_prefetch(model, Boom(), k=2)
        result = run(model)
        assert handle.calls > 0 and handle.requested == 0
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()
    assert result[0] == expected[0]
    np.testing.assert_array_equal(result[1], expected[1])


def test_constant_scores_submit_nothing(checkpoint):
    model = fresh(checkpoint)
    try:
        class Flat:
            stateful = False
            lookaheads = (1,)

            def scores(self, layer, hidden):
                if layer + 1 < 2:
                    return {layer + 1: np.ones((len(hidden), 4), np.float32)}
                return {}

        handle = runtime.enable_predictive_prefetch(model, Flat(), k=2)
        run(model)
        assert handle.calls > 0 and handle.requested == 0
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()


def test_stateful_resets_each_generation(checkpoint):
    model = fresh(checkpoint)
    try:
        class Counting(HeuristicPredictor):
            resets = 0

            def reset(self):
                self.resets += 1
                super().reset()

        predictor = Counting((1,), layers=2, experts=4)
        assert predictor.resets == 1
        handle = runtime.enable_predictive_prefetch(model, predictor, k=2)
        # run() ends with a prefill-shaped logits pass, which starts a new
        # generation for reset purposes, so each run() resets twice.
        run(model)
        assert predictor.resets == 3
        assert predictor.freq.sum() > 0
        run(model)
        assert predictor.resets == 4
        assert predictor.freq.sum() > 0
        handle.reset()
        assert predictor.resets == 5
        assert predictor.freq.sum() == 0
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()


def test_bad_predictor_outputs_fail_open(checkpoint):
    base = fresh(checkpoint)
    try:
        expected = run(base)
    finally:
        base.close()
    for mode in ("none", "reset-boom"):
        model = fresh(checkpoint)
        try:
            if mode == "none":

                class NoneScores:
                    stateful = False
                    lookaheads = (1,)

                    def scores(self, layer, hidden):
                        return None

                predictor = NoneScores()
            else:

                class ResetBoom(HeuristicPredictor):
                    armed = False

                    def reset(self):
                        if self.armed:
                            raise RuntimeError("reset boom")
                        super().reset()

                predictor = ResetBoom((1,), layers=2, experts=4)
                predictor.armed = True
            handle = runtime.enable_predictive_prefetch(model, predictor, k=2)
            result = run(model)
            assert result[0] == expected[0]
            np.testing.assert_array_equal(result[1], expected[1])
            if mode == "none":
                assert handle.requested == 0
        finally:
            runtime.disable_predictive_prefetch(model)
            model.close()


def test_prefetch_predictions_consumes_block_state(checkpoint):
    model = fresh(checkpoint)
    try:
        handle = runtime.enable_predictive_prefetch(
            model, FutureGatePredictor(gates_of(model), lookaheads=(1,)), k=2
        )
        run(model)
        calls = handle.calls
        model.expert_store.prefetch_predictions(0, [0])
        assert handle.calls == calls
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()


def test_block_exception_releases_all_pins(checkpoint):
    model = fresh(checkpoint)
    try:
        handle = runtime.enable_predictive_prefetch(
            model,
            FutureGatePredictor(gates_of(model), lookaheads=(1,)),
            k=2,
            protect=True,
        )
        run(model)
        handle.pinned.add((0, 0))
        model.expert_store.cache.put((0, 0), 1, 4, pin=True)
        block = model.layers[0].mlp
        assert isinstance(block, StreamedSparseMoeBlock)
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            block(mx.ones((1, 1, 7)))
        assert (0, 0) not in handle.pinned
    finally:
        runtime.disable_predictive_prefetch(model)
        model.close()


def test_top_experts_votes_across_tokens():
    scores = np.array([[0.0, 5.0, 4.0, 0.0], [0.0, 5.0, 0.0, 4.0], [3.0, 5.0, 0.0, 0.0]])
    assert runtime.top_experts(scores, 1) == [1]
    assert runtime.top_experts(scores[:1], 2) == [1, 2]
    assert runtime.top_experts(np.array([1.0, 3.0, 2.0]), 5) == [1, 2, 0]
    assert runtime.top_experts(np.array([0.0, 10.0, 0.0, 0.0]), 4, min_prob=0.5) == [1]
