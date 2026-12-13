# MangaZero four-panel Fast–Slow experiments

Run from the repository root. Fast proposes an order for all four MangaZero
panels. Slow can ask local precedence questions and rescore all 24 possible
orders using the acquired evidence. The adaptive budget is 0, 1, or 2
queries. This experiment uses the
[chapter-context v2 dataset](../../Data/README_chapter_context.md#mangazero-v2).
Use the single-GPU Qwen2.5-VL environment with PyTorch, Transformers, PEFT,
Accelerate, bitsandbytes, and Pillow. The default uses NF4 QLoRA and a limit
of 512 visual tokens per image. See the
[four-image Pairwise baseline](../README.md#mangazero-pairwise-order-and-adjacency)
for the asset preparation command and baseline training.

## Fast scoring and policy inputs (v2)

The default `--fast-input composite-crops` uses the Scheme A composite (including
its printed synopsis and OCR), four numbered crops and the dataset prompt.
`--fast-input crops` keeps the earlier four images plus textual synopsis and OCR.
Use the latter with `--no-context` to avoid exposing the printed synopsis.
Slow always sees just the two targets and optionally one reference plus their
OCR and, by default, the synopsis. For a full-context binary classifier see the
[separate pilot](../README.md#binary-pairwise-pilot-with-the-five-scheme-a-images).

Fast scores the four ID tokens in each of the 24 valid JSON continuations.
Scores sum full-vocabulary log probabilities conditioned on the preceding
labels and punctuation. Punctuation and EOS have no score. A single image
prefill supplies the vision embeddings and KV cache. The three following
decoder batches have 4, 12 and 24 distinct prefixes. Token counts include
all processed prefixes. The MAP order is valid by construction, so
`fast_valid_rate` does not measure free-generation compliance.

Each Fast record includes `order_scores` in lexicographic permutation order and
a 4×4 cosine similarity matrix from mean-pooled frozen vision tower outputs
for individual crops. The 25 policy features include target and reference
similarities, their minimum and absolute difference, initial and current
directional marginals and binary entropies. The posterior normalizes all
24 scores after temperature scaling, Fast weighting and local evidence updates.
`fast_pair_probs` and `final_pair_probs` follow pairs 12, 13, 14, 23, 24, 34.
These visual features measure similarity and do not identify particular characters.
Regenerate old caches and policies. Their features and signatures are incompatible.

## Train the two models

Run the preparation command once if the v2 individual crops and OCR sidecar are missing. All commands below use the v2 dataset by default.

~~~bash
python -m Solver.prepare_qwen_vl_pairwise_data
R=Solver/checkpoints/fast_slow_v2
python -m Solver.fast_slow sft --out "$R/sft"
A="$R/sft/adapter"
python -m Solver.fast_slow cache --adapter "$A" --split train --role policy --out "$R/policy.jsonl"
python -m Solver.fast_slow cache --adapter "$A" --split train --role calibrate --out "$R/calibrate.jsonl"
python -m Solver.fast_slow train-policy --cache "$R/policy.jsonl" --calibration "$R/calibrate.jsonl" --out "$R/mlp.pt"
~~~

For an offline base model, supply `--model-name /path/to/Qwen2.5-VL-7B-Instruct --local-files-only` to SFT. Supply the same settings to all live VLM commands. Use separate output names for distinct model or data configurations. For a pilot, use `--epochs 1 --limit 16` for SFT and `--limit 8` for each cache. A cache computes one Fast order, 18 local responses and one complete review per puzzle. Rerunning the same interrupted cache command resumes from its `.partial` file. On completion the cache is moved to `--out`. Run one writer per cache path.

The 94 training chapters are shuffled with seed 42 and divided into 67 SFT
(2170 puzzles), 18 policy (588) and 9 calibration (242) chapters. Validation
and test are unchanged. Each joint SFT puzzle supplies one full order and
two local questions (plain and with a third panel). Query actions rotate
without replacement across epochs, with randomized X/Y assignment. Only
assistant answers and EOS are supervised. The policy sees out-of-SFT
predictions. No cache embeds a reference order.

For independent LoRAs run `sft --tasks fast` and `sft --tasks slow` into
separate directories, then supply `--adapter FAST/adapter --slow-adapter SLOW/adapter`
to cache and live infer. Both use the same base model and Fast processor.
Keep the same input options throughout. `--bidirectional` on cache/live infer
swaps X/Y and averages signed log odds. It doubles local VLM calls per action.
Use identical settings for all caches. The processor saved alongside the
adapter controls image resizing, so set the image budget at training time.

Calibration fits one Fast temperature and separate two/three-panel temperatures,
relative median query costs and inverse Brier weights for combining views of
the same pair. It selects beta by mean post-query risk on calibration chapters.
Use `train-policy --fast-temperature T --beta B` to fix either value manually.
Without a policy file inference defaults to unit temperatures and beta.

The policy target is the reduction in risk minus measured query cost times
`--cost-weight` (default 0.04). `--objective pairwise` uses the fraction of
inverted pairs. `exact` uses whole-order error and `mixed` equally weights
inversions, whole-order error and directed adjacency error. STOP has zero
gain. The MLP sees initial and sampled one-query states. Optional `--graph`
uses two message-passing rounds. `--ppo-epochs N` adds masked PPO after gain
regression. Use the same caches and costs for comparisons.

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
| `fast`, `review` | Constrained MAP vs one further whole-group review using the same scoring procedure. The extra review instruction has no dedicated SFT examples. |
| `fixed` vs `heuristic` | Choose both questions upfront or reconsider the next question after an observation, with the same deterministic ranking rule. |
| `policy-fixed` vs `policy` | Use the same trained policy, with the next query precommitted or selected after seeing the first answer. Both feed all purchased evidence into the final decoder. Repeat at budgets 1 and 2. Budget 0 gives the Fast output. |
| `six` | Query all six two-image pairs and use the same Fast prior. Also run the four-image text-SFT pairwise solver with its own trained adapter via `python -m Solver.infer_qwen_vl_pairwise` to compare complete systems. |
| `oracle` | Validation-only best net gain over STOP with one or two questions. The random sign control preserves confidence magnitudes and costs while randomizing directions (`--random-trials 3`). Both select trajectories with GT and measure upper bounds. |
| Local evidence and cost | Repeat with `--no-context` when constructing all caches for an inference-time synopsis ablation. Recalibrate and fit a separate policy. Repeat SFT with `--no-context` only for a separate training ablation. |
| Graph and RL | If the oracle and adaptive baselines show two-step headroom, retrain with `--graph` alone, then with `--graph --ppo-epochs 3`. Keep the MLP, query table and cost grid fixed for comparison. |

Select model, budget and penalty on validation. Compare curves at similar observed cost, since two three-panel queries can cost more than two plain pairs. Score files report exact match, pairwise accuracy, position accuracy, directed adjacency F1, correction and damage counts, mean queries, token count, early stopping, mean and P95 seconds, by chapter and same/cross-page window. Replay times sum the selected cached VLM durations and scheduler overhead. Measure final latency with live inference on the same device.

## Blind online test

~~~bash
python -m Solver.fast_slow infer --split test --adapter "$A" --policy "$R/mlp.pt" --mode policy --budget 2 --out "$R/test.jsonl"
python -m Solver.fast_slow score --split test --predictions "$R/test.jsonl" --out "$R/test.metrics.json"
~~~

With a local model path, append the same model settings used at cache creation. Online inference requires the public split manifest, panel crops and OCR sidecar. Scoring reads the local answer key and provenance afterwards. Each prediction includes Fast's raw result, queried IDs and reference panel, scores, before/after orders and resource counts. Repeated views of a pair contribute a single averaged directional probability. The decoder re-evaluates all 24 permutations after every purchased observation.

Run the focused regression tests with `python -m unittest Solver.fast_slow.test_system Solver.fast_slow.test_v2`.
