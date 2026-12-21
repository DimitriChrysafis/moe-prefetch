# moe-prefetch

predicts which experts the next layers of 104 GB 4-bit Qwen3.8-Flash-Next (via [qwen3.8-flash-next](https://github.com/DimitriChrysafis/qwen3.8-flash-next)) will need, and reads them off the ssd early. it patches the engine at runtime, so the engine repo is unchanged.

## why

each of the 48 moe layers picks 10 of 512 experts per token. the engine only learns which ones after that layer's router runs, so every read waits on the ssd. a small predictor looks at the hidden state entering layer L and starts reads for layers L+1 to L+3 while L is still computing.

## results

![per prompt results](images/results.png)

8 prompts the predictor never trained on, 128 greedy decode tokens each, one run per prompt on 104 GB 4-bit Qwen3.8-Flash-Next (apple m3 max, 36 gb unified memory, macos 27.2, mlx `0.32.2`, `8 GiB` expert cache, `1 GiB` PLE cache, `1 GiB` MLX cache, `6` GIL-free C POSIX `pread` workers). each prompt/mode ran in a fresh subprocess; OS filesystem page cache was not purged between runs. raw data in `artifacts/bench/20261006-125327.json`.

- total expert-read wait (prefill + decode, `wait_s`) drops 53 to 68% on every prompt. median goes from `37.92 s` to `13.25 s` (-65.1%).
- 45 to 62% of prefetched experts get used. without the predictor, under 1.1%.
- decode goes up on 5 prompts and down on 3. median goes from `1.334` to `1.370 tok/s` (+2.7%).
- output equivalence: `1,024 / 1,024` generated tokens across all 8 held-out prompts are bit-identical (`identical: true`, `first_divergence: null`).

saving wait time barely moved decode speed. `agent-fix-test` dropped from `0.958` to `0.687 tok/s`.

### where did the 65% I/O wait reduction go?

![Paired 8-prompt decode time breakdown and per-token latency anatomy](artifacts/plots/moe_bottleneck_breakdown.png)

learned top-8 linear predictor (`lookaheads=[1, 2]`, `protect=True`, `parallel_demand=True`) vs. original frequency heuristic baseline. source artifact: `artifacts/bench/20261006-125327.json`.

| Prompt (`prompt_tok`) | Baseline Decode (tok/s) | Predictor Decode (tok/s) | Decode Delta | Decode Wait (s) | Decode Non-Wait (s) | Non-Wait Delta (s) | Prefetch Hit Rate | Total Disk Read (GiB) | TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code-py-explain-gen` (86) | 1.369 | 1.418 | +3.6% | 29.11 -> 10.17 | 63.67 -> 79.40 | +15.73 | 0.51% -> 62.43% | 107.12 -> 108.53 | 16.69 -> 18.15 |
| `code-ts-explain-types` (82) | 1.396 | 1.427 | +2.2% | 26.24 -> 9.50 | 64.77 -> 79.53 | +14.76 | 0.29% -> 56.96% | 102.79 -> 111.28 | 14.32 -> 15.91 |
| `prose-ironman` (56) | 1.338 | 1.323 | -1.2% | 31.62 -> 11.61 | 63.27 -> 84.41 | +21.14 | 0.20% -> 52.08% | 96.16 -> 109.23 | 15.48 -> 13.07 |
| `prose-story` (39) | 1.330 | 1.260 | -5.3% | 33.73 -> 10.09 | 61.73 -> 90.68 | +28.95 | 0.45% -> 44.60% | 82.97 -> 110.93 | 12.82 -> 12.14 |
| `math-series` (40) | 1.423 | 1.552 | +9.1% | 32.12 -> 10.88 | 57.13 -> 70.93 | +13.80 | 0.22% -> 59.82% | 77.95 -> 82.28 | 14.28 -> 11.77 |
| `math-linalg` (58) | 1.277 | 1.517 | +18.8% | 33.61 -> 9.99 | 65.87 -> 73.75 | +7.88 | 0.17% -> 49.09% | 80.03 -> 89.10 | 14.93 -> 14.15 |
| `agent-fix-test` (854) | 0.958 | 0.687 | -28.3% | 41.83 -> 15.75 | 90.73 -> 169.14 | +78.41 | 1.05% -> 54.53% | 132.51 -> 129.71 | 47.40 -> 80.41 |
| `agent-refactor` (724) | 0.496 | 0.679 | +36.8% | 58.57 -> 17.05 | 197.32 -> 170.01 | -27.31 | 0.96% -> 55.02% | 143.00 -> 144.94 | 72.13 -> 76.59 |
| **Median (8 prompts)** | **1.334** | **1.370** | **+2.7%** | **32.86 -> 10.53 (-68.0%)** | **64.22 -> 81.97** | **+17.75 (+27.6%)** | **0.37% -> 54.77%** | **99.47 -> 110.08 (+10.7%)** | **15.20 -> 15.03** |

*decode-only disk traffic rose +14.6% at the median (`77.56 -> 88.88 GiB`), and 7 of 8 prompts read more total bytes.*

#### measured root causes vs. remaining hypotheses

cutting median decode expert-read wait by **22.34 s** (`32.86 -> 10.53 s`) only yielded **+2.7%** median decode speedup (`1.334 -> 1.370 tok/s`) because **decode non-wait time rose by +17.75 s** (`64.22 -> 81.97 s`), absorbing ~80% of the I/O savings.

1. **measured: O(N) cache eviction scan on every insert (`165 ms/token`).** in `qwen3.8-flash-next/src/colibri_runtime/expert_cache.py`, every `put()` on a full 8 GiB cache copied the entire dictionary and linearly scanned all ~3,106 entries on the main thread (~260x/token). because 38-55% of speculative prefetches went unused, predictor mode triggered more inserts/evictions and amplified this loop directly.
2. **measured: prefill I/O fragmentation from `parallel_demand=True`.** in `src/moe_prefetch/runtime.py`, splitting demand loads into single-expert worker requests ran during prefill as well as decode, breaking 32-expert contiguous `pread` batches on long prompts (`agent-fix-test` TTFT jumped `47.40 -> 80.41 s`, cumulative I/O thread-seconds jumped `4.2x` from `109.2 -> 458.8 s`). `runtime.py` now defaults to `decode_only=True`.
3. **measured and disproved: NumPy-to-MLX wrapping (`17 ms/token`).** materializing `mx.array` buffers on the main thread was initially suspected as the main secondary bottleneck, but isolated timing measured only `17 ms/token`.
4. **still unprofiled (~253 ms/token residual, hypotheses only).** on `code-py-explain-gen` (`730 ms/token` baseline), measured components account for `66 ms` MLX compute + `229 ms` wait + `165 ms` eviction + `17 ms` MLX wrap = `477 ms`. the remaining `~253 ms/token` is not yet isolated with a sampling profiler; top hypotheses are Python GIL contention across the 6 I/O threads, `self._lock` contention in `streaming.py`, Python dispatch overhead, and NVMe queue contention from speculative reads.

## offline recall

on the held-out traces, mean recall of the routed experts in the top 10 predicted experts is 67% one layer ahead (d=1), averaged over layers. the engine's frequency heuristic gets 22% and the untrained router (future gate) gets 63% on the same measure.

## what didn't work

- without pinning, the cache evicts prefetched experts before they're used. hit rate falls to 8%, and decode drops to 1.06 tok/s against 1.35 without prefetch (six non-agent prompts).
- less waiting didn't mean faster decode. bytes read went up on 7 of 8 prompts because wrong guesses add reads, and O(N) cache eviction plus unprofiled main-thread overhead absorbed ~80% of the wait reduction.
- the simulator was too optimistic. it predicted 1.54 to 3.68 tok/s from split reads. on the real model the median decode speed barely moved, 1.33 to 1.37 tok/s across the 8 prompts above. the simulator doesn't model python or mlx overhead.
- parallel demand reads fragmented long prefills. `agent-fix-test` TTFT jumped from `47.40 s` to `80.41 s` when demand loads were split into single-expert requests during prefill.

## layout

- `scripts/record_traces.py`: routed experts for 30 prompts
- `scripts/train_predictors.py`: one head per layer and lookahead
- `scripts/eval_predictors.py`: recall on held-out prompts
- `scripts/simulate.py`: replays traces without loading the model
- `scripts/bench.py`: baseline vs predictor, fresh process per run
- `src/moe_prefetch/sim.py`: offline cache and IO simulator
- `src/moe_prefetch/trace.py`, `gates.py`, `prompts.py`: trace capture, gate weights, prompts and the train/eval split
- `src/moe_prefetch/predictors/`: heuristic, future gate and linear predictors, training and recall eval
- `src/moe_prefetch/runtime.py`: the hook that submits the reads
- `artifacts/bench/`, `artifacts/eval/`, `artifacts/sim/`: recorded benchmark, recall eval, and simulator JSON outputs
- `artifacts/plots/moe_bottleneck_breakdown.png`: paired 8-prompt breakdown and per-token latency anatomy plot

## run it

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ../qwen3.8-flash-next
pip install -e '.[dev]'
pytest
```

scripts default to `~/qwen3.8next/models/pipenetwork-Qwen3.8-Flash-Next-MLX-4bit`. use `--model` to change it. run one model process at a time, or the ssd contention ruins the timings. when a prompt is truncated to fit the trace budget, `encode` keeps the last tokens and drops the head.

`scripts/simulate.py` can run without the model files with `--expert-bytes`. it still needs recorded traces.

```sh
python scripts/record_traces.py
python scripts/train_predictors.py --name linear
python scripts/eval_predictors.py heuristic future_gate linear
python scripts/bench.py --mode baseline predictor --predictor artifacts/predictors/linear \
  --opt k=8 --opt 'lookaheads=[1,2]' --opt protect=true --opt parallel_demand=true \
  --split eval --max-tokens 128 --compare
```

## tests

118 tests (10 require `torch` and `transformers`). the runtime hook must produce identical tokens and logits with prefetch on and off.
