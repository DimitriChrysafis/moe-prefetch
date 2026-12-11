import argparse
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_script("bench")


def test_parse_opt():
    assert bench.parse_opt("k=8") == ("k", 8)
    assert bench.parse_opt("protect=true") == ("protect", True)
    assert bench.parse_opt("lookaheads=[1,2]") == ("lookaheads", [1, 2])
    assert bench.parse_opt("label=run-a") == ("label", "run-a")
    with pytest.raises(argparse.ArgumentTypeError):
        bench.parse_opt("noequals")


def test_validate_opts():
    assert bench.validate_opts([]) is None
    assert bench.validate_opts([("k", 8), ("protect", True)]) is None
    assert bench.validate_opts([("lookaheads", [1, 2])]) is None
    assert "bogus" in bench.validate_opts([("bogus", 1)])
    assert bench.validate_opts([("k", -1)]) is not None
    assert bench.validate_opts([("k", True)]) is not None
    assert bench.validate_opts([("lookaheads", [0])]) is not None
    assert bench.validate_opts([("lookaheads", [1, 1])]) is not None


def test_compare_detects_divergence():
    results = [
        {"prompt_id": "p", "mode": "baseline", "runs": [{"generated_ids": [1, 2, 3]}]},
        {"prompt_id": "p", "mode": "predictor", "runs": [{"generated_ids": [1, 9, 3]}]},
    ]
    assert bench.compare(results)["p"] == {
        "modes": ["baseline", "predictor"],
        "identical": False,
        "first_divergence": 1,
    }
    same = [
        results[0],
        {"prompt_id": "p", "mode": "predictor", "runs": [{"generated_ids": [1, 2, 3]}]},
    ]
    assert bench.compare(same)["p"]["identical"] is True


def test_summarize_median():
    run = {key: float(i) for i, key in enumerate(bench.MEDIAN_KEYS)}
    later = {key: value + 2 for key, value in run.items()}
    median = bench.summarize([run, later])
    assert median["ttft_s"] == run["ttft_s"] + 1
    assert bench.summarize([{"error": "x"}]) == {}
