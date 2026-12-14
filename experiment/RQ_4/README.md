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
explanation. For a response with prose the parser requires a terminal
`FINAL ORDER:` followed by JSON. It accepts fenced JSON and decimal string IDs.
Invalid answers score zero. An intermediate candidate alone cannot score.

Scheme A also reports mean generated tokens, wall time per example (image
loading through decoding), fraction reaching the cap, evidence and relation
headings, distinct legal candidates, final selection from those candidates,
and a comparison heading. These format rates measure visible compliance only.
