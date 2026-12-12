# MangaZero four-panel Fast–Slow experiments

Run from the repository root. Fast proposes an order for all four MangaZero
panels. Slow can ask local precedence questions and rescore all 24 possible
orders using the acquired evidence. The adaptive budget is 0, 1, or 2
queries. This experiment uses the
[chapter-context v2 dataset](../../Data/README_chapter_context.md#mangazero-v2).
Use the single-GPU Qwen2.5-VL environment with PyTorch, Transformers, PEFT,
Accelerate, bitsandbytes, and Pillow. The default uses NF4 QLoRA and a budget
of 128 visual tokens per panel. See the
[four-image Pairwise baseline](../README.md#mangazero-pairwise-order-and-adjacency)
for the asset preparation command and baseline training.

## Train the two models

Run the preparation command once if the v2 individual crops and OCR sidecar are missing. All commands below use the v2 dataset by default.

~~~bash
python -m Solver.prepare_qwen_vl_pairwise_data
R=Solver/checkpoints/fast_slow_v1
python -m Solver.fast_slow sft --out "$R/sft"
A="$R/sft/adapter"
python -m Solver.fast_slow cache --adapter "$A" --split train --role policy --out "$R/policy.jsonl"
python -m Solver.fast_slow cache --adapter "$A" --split train --role calibrate --out "$R/calibrate.jsonl"
python -m Solver.fast_slow train-policy --cache "$R/policy.jsonl" --calibration "$R/calibrate.jsonl" --out "$R/mlp.pt"
~~~

For an offline base model, supply `--model-name /path/to/Qwen2.5-VL-7B-Instruct --local-files-only` to SFT. Supply the same settings to all live VLM commands. Use separate output names for distinct model or data configurations. For a pilot, use `--epochs 1 --limit 16` for SFT and `--limit 8` for each cache. A cache computes one Fast order, 18 local responses and one complete review per puzzle. Rerunning the same interrupted cache command resumes from its `.partial` file. On completion the cache is moved to `--out`. Run one writer per cache path.

The 94 original training chapters are shuffled with seed 42 and divided into 67 SFT, 18 policy and 9 calibration chapters. The validation and test splits are unchanged. Each SFT puzzle supplies one full order, one sampled pair and one sampled pair with a third panel. X/Y presentation is randomly swapped at sample construction. The adapter learns assistant answers with answer-only cross entropy. The policy sees predictions made on chapters held out from SFT. A separate calibration cache fits two temperatures and the relative median cost of a three-panel query. No cache embeds the reference order.

The policy training target is the actual reduction in the fraction of six incorrectly ordered pairs minus the measured query cost times `--cost-weight` (default 0.04). STOP has zero gain. The gain MLP sees the initial state and sampled one-query states. Optional `--graph` uses two rounds of message passing; `--ppo-epochs N` adds masked PPO after gain regression. Use the same caches and costs for these comparisons.

## Validate the scheduler

~~~bash
python -m Solver.fast_slow cache --adapter "$A" --split validation --out "$R/val.jsonl"
python -m Solver.fast_slow oracle --cache "$R/val.jsonl" --policy "$R/mlp.pt" --out "$R/val_oracle.json"
for mode in fast random fixed heuristic policy-fixed policy six review; do
  python -m Solver.fast_slow infer --cache "$R/val.jsonl" --policy "$R/mlp.pt" --mode "$mode" --budget 2 --out "$R/val_$mode.jsonl"
  python -m Solver.fast_slow score --split validation --predictions "$R/val_$mode.jsonl" --out "$R/val_$mode.metrics.json"
done
~~~

For a pilot cache add `--allow-subset` to `score`. By default scoring requires exactly the complete reference ID set. Replay uses the VLM and prompt settings in the selected cache. A policy checkpoint restores the same temperatures, Fast prior and cost penalty for all modes.

| Comparison | Interpretation |
|---|---|
| `fast`, `review` | Direct output vs one further whole-group review. Invalid Fast JSON falls back to display order. Invalid review keeps the initial result. Report the Fast valid rate. |
| `fixed` vs `heuristic` | Choose both questions upfront or reconsider the next question after an observation, with the same deterministic ranking rule. |
| `policy-fixed` vs `policy` | Use the same trained policy, with the next query precommitted or selected after seeing the first answer. Both feed all purchased evidence into the final decoder. Repeat at budgets 1 and 2. Budget 0 gives the Fast output. |
| `six` | Query all six two-image pairs and use the same Fast prior. Also run the four-image text-SFT pairwise solver with its own trained adapter via `python -m Solver.infer_qwen_vl_pairwise` to compare complete systems. |
| `oracle` | Validation-only mean best net gain over STOP, up to one or two actual queries. This uses GT to select a trajectory and measures headroom. |
| Local evidence and cost | Repeat with `--no-context` when constructing all caches for an inference-time synopsis ablation. Recalibrate and fit a separate policy. Repeat SFT with `--no-context` only for a separate training ablation. |
| Graph and RL | If the oracle and adaptive baselines show two-step headroom, retrain with `--graph` alone, then with `--graph --ppo-epochs 3`. Keep the MLP, query table and cost grid fixed for comparison. |

Select model, budget and penalty on validation. Compare curves at similar observed cost, since two three-panel queries can cost more than two plain pairs. Score files report exact match, pairwise accuracy, position accuracy, directed adjacency F1, correction and damage counts, mean queries, token count, early stopping, mean and P95 seconds, by chapter and same/cross-page window. Replay times sum the selected cached VLM durations and scheduler overhead. Measure final latency with live inference on the same device.

## Blind online test

~~~bash
python -m Solver.fast_slow infer --split test --adapter "$A" --policy "$R/mlp.pt" --mode policy --budget 2 --out "$R/test.jsonl"
python -m Solver.fast_slow score --split test --predictions "$R/test.jsonl" --out "$R/test.metrics.json"
~~~

With a local model path, append the same model settings used at cache creation. Online inference requires the public split manifest, panel crops and OCR sidecar. Scoring reads the local answer key and provenance afterwards. Each prediction includes Fast's raw result, queried IDs and reference panel, scores, before/after orders and resource counts. Repeated views of a pair contribute a single averaged directional probability. The decoder re-evaluates all 24 permutations after every purchased observation.

Run the focused regression tests with `python -m unittest Solver.fast_slow.test_system`.
