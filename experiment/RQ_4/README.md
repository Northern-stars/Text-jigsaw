# RQ4 · Full-order prompting

Compare four prompts on the same puzzles with greedy decoding and a shared
generation cap (512 new tokens by default). Use `--modes direct contrastive`
to select a subset. Every condition predicts the full published order.

| Mode | Prompt |
| --- | --- |
| direct | Return the order as JSON. |
| cot | Briefly explain the sequence and give the final order. |
| evidence | Identify per-panel evidence, cross-panel links and ambiguous directions. |
| contrastive | Add two distinct candidates and compare a pair on which they disagree. |

## MangaZero v2, Scheme A

Run from the repository root. The dataset supplies the original shuffled
composite, four matching numbered crops, prompt.txt and local split answers.
Use `--limit 3` for a validation smoke test. Use a new run ID for each run.

```bash
python -m experiment.RQ_4.rq4_prompting \
  --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 \
  --adapter Solver/checkpoints/qwen_vl_7b_chapter_context_crops/checkpoint-752 \
  --split validation --load-in-4bit --local-files-only \
  --run-root experiments/rq4 --run-id scheme_a_752
```

Omit `--adapter` to evaluate the base Qwen2.5-VL-7B-Instruct model.
Use the no_context_4panel_distill_v2 directory for the matched synopsis ablation.
The saved adapter processor determines image resizing. For a base model set
`--max-image-tokens` (default 512 per image). Use `--device cuda:0` to select
a GPU. Development defaults to validation. Test requires the complete test split.

## RQ2 manifest

Use a full-order RQ2 checkpoint, matching its model, LoRA settings and panel count.
For the six-panel example in the RQ2 guide run

```bash
python -m experiment.RQ_4.rq4_prompting \
  --manifest experiments/manifests/rq2_seed42.jsonl --split val --panel-count 6 \
  --checkpoint experiments/rq2/mixed_seed42/checkpoints/best.pt \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct --model-revision MODEL_COMMIT \
  --run-root experiments/rq4 --run-id mixed_seed42 --load-in-4bit --device-map auto
```

## Results

`metrics.jsonl` contains responses, parsed permutations, validity, errors and
format diagnostics. `rq4_results.json` contains scores by condition. Model IDs
run from 1 to N. Scheme A logs use these IDs, manifest logs use zero-based slots.
A standalone JSON order or array also counts when the model skips the requested
explanation. Both RQ4 runners accept Markdown headings, bold labels, fenced
JSON, decimal string IDs and complete comma, hyphen or arrow sequences after
`FINAL ORDER:`. A single terminal order object on its own line can follow
plain prose without candidate labels or earlier lists. Known bracket mistakes
such as `["order":[1,2,3,4]]` are normalized before permutation validation.
Validity measures recoverable orders, not strict JSON compliance.
Invalid answers score zero. An intermediate candidate alone cannot score.

Scheme A also reports mean generated tokens, wall time per example (image
loading through decoding), fraction reaching the cap, evidence and relation
headings, distinct legal candidates, final selection from those candidates,
and a comparison heading. These format rates measure visible compliance only.

## Permutation consistency (MangaZero Scheme A)

Add `--permutation-consistency --limit 30 --seed 42 --modes direct cot` to the
Scheme A command with a fresh run ID. Repeat without the adapter using a
different run ID. In this mode the limit samples validation puzzles by seed
from sorted IDs. Each has eight layouts (four rotations of a seeded shuffle
and their reversals). The 1212px MangaZero composite keeps its headers while
panel pixels, OCR, crop paths and targets move together. No dataset files change.

Group predictions by condition and puzzle_id. layout_index identifies the view.
display_to_original maps displayed labels to original shuffled IDs (one-based).
original_prediction and original_target use those stable IDs. permutation_consistency
averages within-puzzle exact agreement over valid pairs, excluding puzzles with
fewer than two valid predictions. Check valid_pairs and puzzles_without_pairs.
input_order_rate_valid counts copies of the displayed order among valid answers.
EM and pairwise accuracy still include invalid predictions as zeros. Treat each
source puzzle as a cluster, not each layout as an independent sample.

## Experiment B: presentation controls (Table 4.7)

### Matched perturbations on all 100 validation puzzles

Run from the repository root. Keep the original Scheme A composite, crops,
prompt and ground truth for the control. Reuse the previous Direct responses
with the matching adapter, or omit `--control-run` to regenerate the control.
Reused rows retain their original timing and are rescored from raw text.

```bash
python -m experiment.RQ_4.rq4_prompting \
  --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 \
  --matched-repeats 5 --split validation --seed 42 --modes direct \
  --load-in-4bit --local-files-only --max-image-tokens 512 --max-new-tokens 512 \
  --control-run experiments/rq4/scheme_no_adapter \
  --run-root experiments/rq4 --run-id matched_base_100_r5

python -m experiment.RQ_4.rq4_prompting \
  --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 \
  --adapter Solver/checkpoints/qwen_vl_7b_chapter_context_crops/checkpoint-752 \
  --matched-repeats 5 --split validation --seed 42 --modes direct \
  --load-in-4bit --local-files-only --max-image-tokens 512 --max-new-tokens 512 \
  --control-run experiments/rq4/scheme_a_752 \
  --run-root experiments/rq4 --run-id matched_sft752_100_r5
```

The deterministic schedule is reproduced in [matched_validation_seed42.csv](matched_validation_seed42.csv).
Each digit is a one-based source panel ID in ascending label, left-to-right
column or crop sequence order. Images are assembled in memory from the v2
files. Repeat 0 is the original puzzle. Repeats 1–5 sample distinct
non-identity orders per puzzle. Each repeat applies the same order separately
to each cue. The secondary independent condition assigns three distinct orders
to create a conflict and is excluded from the matched single-factor comparison.

Read `direct.by_factor` in `rq4_results.json`. Control has 100 rows and each
other factor has 500. Use puzzle IDs for paired analysis of repeated measures.
`vs_control.change_rate` compares valid predictions in original panel IDs.
`reversed_cue_pairs` considers only pairs reversed by the manipulated cue with
valid predictions on both inputs. `flip_rate` counts either direction of change.
`follow_rate` requires agreement with the cue both before and after the change.
All three factors have 1,524 reversed pairs before validity filtering.

### Legacy 30-puzzle pilot

Use the Scheme A dataset and Direct prompt. Run from the repository root.

```bash
python -m experiment.RQ_4.rq4_prompting \
  --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 \
  --presentation-controls --split validation --limit 30 --seed 42 --modes direct \
  --load-in-4bit --local-files-only --max-image-tokens 512 --max-new-tokens 512 \
  --run-root experiments/rq4 --run-id factors_base_30
```

Repeat with `--run-id factors_sft752_30` and add
`--adapter Solver/checkpoints/qwen_vl_7b_chapter_context_crops/checkpoint-752`.
Do not combine with `--permutation-consistency`. Control uses layout 0 of
experiment A. Each puzzle receives three distinct non-control permutations
for numeric order, composite position and crop order. Apply each separately,
then combine all three in the independent condition. OCR travels with artwork.
Labels in the composite and crop prompt always identify the same panels.

Use `rq4_results.json` under `direct.by_factor` for the five rows, in fractions.
Invalid responses score zero for EM, PA and directed adjacency F1.
`copy_rate_valid` tracks complete matches to each cue among valid predictions.
`cue_comparisons` counts matches only where the two cues disagree. The remaining
eligible predictions match neither. `vs_control.changed` compares valid pairs
in original panel identities, while corrections and regressions use all puzzles.
Each row in `metrics.jsonl` includes the mapping, cue orders, prediction and target.
