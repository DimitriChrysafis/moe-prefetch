# moe-prefetch

predicts which experts the next layers of [qwen3.8-flash-next](https://github.com/DimitriChrysafis/qwen3.8-flash-next) will need, and reads them off the ssd early. it patches the engine at runtime, so the engine repo is unchanged.

## why

each of the 48 moe layers picks 10 of 512 experts per token. the engine only learns which ones after that layer's router runs, so every read waits on the ssd. a small predictor looks at the hidden state entering layer L and starts reads for layers L+1 to L+3 while L is still computing.

## results

![per prompt results](images/results.png)

8 prompts the predictor never trained on, 128 tokens each, one run per prompt. m3 max, 36 gb, 8 gib expert cache. raw data in `artifacts/bench/20261006-125327.json`.

- read wait drops 53 to 68% on every prompt. the median goes from 37.9 s to 13.3 s.
- 45 to 62% of prefetched experts get used. without the predictor, under 1.1%.
- decode goes up on 5 prompts and down on 3. the median goes from 1.33 to 1.37 tok/s.
- on these 8 prompts, every prompt produces the same tokens with and without the predictor.

saving wait time didn't make decode faster. agent-fix-test dropped from 0.96 to 0.69 tok/s.

## offline recall

on the held-out traces, mean recall of the routed experts in the top 10 predicted experts is 67% one layer ahead (d=1), averaged over layers. the engine's frequency heuristic gets 22% and the untrained router (future gate) gets 63% on the same measure.

## what didn't work

- without pinning, the cache evicts prefetched experts before they're used. hit rate falls to 8%, and decode drops to 1.06 tok/s against 1.35 without prefetch (six non-agent prompts).
- less waiting didn't mean faster decode. bytes read went up on 7 of 8 prompts, because wrong guesses add reads. I suspect building mlx arrays on the main thread takes the rest.
- the simulator was too optimistic. it predicted 1.54 to 3.68 tok/s from split reads. on the real model the median decode speed barely moved, 1.33 to 1.37 tok/s across the 8 prompts above. the simulator doesn't model python or mlx overhead.
- long prefills got slower. agent-fix-test's time to first token went from 47 s to 80 s. I suspect parallel reads on long prefills. next step is limiting them to decode.

## layout

- `scripts/record_traces.py`: routed experts for 30 prompts
- `scripts/train_predictors.py`: one head per layer and lookahead
- `scripts/eval_predictors.py`: recall on held-out prompts
- `scripts/simulate.py`: replays traces without loading the model
- `scripts/bench.py`: baseline vs predictor, fresh process per run
- `src/moe_prefetch/sim.py`: offline cache and IO simulator
- `src/moe_prefetch/trace.py`, `gates.py`, `prompts.py`: trace capture, gate weights, prompts and the train/eval split
- `src/moe_prefetch/predictors/`: heuristic, future gate and linear predictors, training and recall eval
- `moe_prefetch.runtime`: the hook that submits the reads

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

86 tests. the runtime hook must produce identical tokens and logits with prefetch on and off.
