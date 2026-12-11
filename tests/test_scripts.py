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
    assert bench.validate_opts([("chunk", 2)]) is None
    assert bench.validate_opts([("chunk", 0)]) is not None
    assert bench.validate_opts([("chunk", 1.5)]) is not None
    assert bench.validate_opts([("chunk", True)]) is not None
    assert bench.validate_opts([("k", 8.0)]) is not None
    assert bench.validate_opts([("lookaheads", [1.5])]) is not None
    assert bench.validate_opts([("lookaheads", "12")]) is not None


def test_bench_counters_tolerate_missing_groups():
    class Index:
        def snapshot(self):
            return {"bytes_read": 5, "label": "x"}

    class Store:
        index = Index()

        def snapshot(self):
            return {"loads": 3, "flag": True}

    class Model:
        expert_store = Store()

    got = bench.counters(Model())
    assert got == {
        "expert": {"loads": 3},
        "cache": {"hits": 0, "misses": 0, "evictions": 0},
        "disk": {"bytes_read": 5},
    }
    assert bench.delta(got, {}) == got
    assert bench.delta(got, got)["expert"] == {"loads": 0}


def test_eval_predictors_names_and_table():
    ev = load_script("eval_predictors")
    assert ev.spec_name("heuristic") == "heuristic"
    assert ev.spec_name("future_gate_norm") == "future_gate_norm"
    assert ev.spec_name("artifacts/predictors/lin1") == "lin1"
    results = {
        "p": {
            "latency": {"median_us": 12.0},
            "summary": {"prefill": {"1": {"4": 0.5}}},
        }
    }
    text = ev.table(results, [4, 8], ("prefill", "decode"))
    assert "0.500" in text and "-n/a-" in text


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


simulate_mod = load_script("simulate")


def _phase(**over):
    base = {
        "tokens": 10,
        "seconds": 2.0,
        "stall_seconds": 0.5,
        "gets": 100,
        "hits": 60,
        "loads": 40,
        "loaded_bytes": 1 << 30,
        "prefetch_submitted": 20,
        "prefetch_hits": 10,
        "prefetch_inflight_hits": 4,
        "prefetch_wasted": 6,
        "evictions": 3,
    }
    base.update(over)
    return base


def test_aggregate_matches_stats_report():
    reports = [
        {"prefill": _phase(), "decode": _phase()},
        {"prefill": _phase(tokens=5, gets=50, hits=10), "decode": _phase(tokens=5)},
    ]
    agg = simulate_mod.aggregate(reports)
    dec = agg["decode"]
    assert dec["tokens"] == 15 and dec["gets"] == 200
    assert dec["miss_coverage"] == pytest.approx(20 / (200 - 120 + 20 - 8))
    assert dec["tok_s"] == pytest.approx(15 / 4.0)


def test_simulate_missing_model_hint(tmp_path, monkeypatch, capsys):
    from moe_prefetch.predictors.synthetic import random_gates, write_trace

    root = tmp_path / "traces"
    write_trace(root, "r0", random_gates(2, 8, 4, seed=0), n_prefill=4, n_decode=2, top_k=2)

    def boom(_path):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(simulate_mod.sim, "checkpoint_expert_bytes", boom)
    rc = simulate_mod.main(
        [
            "--traces",
            str(root),
            "--split",
            "all",
            "--policy",
            "none",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    assert "--expert-bytes" in capsys.readouterr().err


def test_model_path_single_source():
    from moe_prefetch.gates import MODEL_PATH

    assert bench.MODEL == MODEL_PATH
    assert simulate_mod.MODEL == MODEL_PATH
    assert load_script("record_traces").MODEL == MODEL_PATH


@pytest.mark.parametrize("script", ["train_predictors.py", "eval_predictors.py"])
def test_scripts_accept_model_flag(script):
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0
    assert "--model" in proc.stdout


def test_pyproject_metadata():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = data["project"]
    assert project["description"]
    mlx = [d for d in project["dependencies"] if d.startswith("mlx")]
    assert mlx and mlx[0].startswith("mlx>=")


def test_simulate_args_validation():
    assert simulate_mod.parse_args([]).kmax == 32
    with pytest.raises(SystemExit):
        simulate_mod.parse_args(["--kmax", "0"])
    with pytest.raises(SystemExit):
        simulate_mod.parse_args(["--max-runs", "0"])
    with pytest.raises(SystemExit):
        simulate_mod.parse_args(["--k", "-1"])
    out = simulate_mod.table({"p": {"decode": _phase()}})
    assert "prefill" in out and "0.00" in out


def test_summarize_median():
    run = {key: float(i) for i, key in enumerate(bench.MEDIAN_KEYS)}
    later = {key: value + 2 for key, value in run.items()}
    median = bench.summarize([run, later])
    assert median["ttft_s"] == run["ttft_s"] + 1
    assert bench.summarize([{"error": "x"}]) == {}
