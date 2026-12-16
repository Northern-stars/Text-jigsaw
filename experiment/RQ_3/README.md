# RQ3: Evidence Modalities

## MangaZero v2 four-panel test

From the repository root, run `python -m experiment.RQ_3.build_mangazero_test`.
This reads the existing v2 test split, `pairwise_assets.jsonl` and its raw crops,
the matching v2 OCR work cache and raw page annotations. It writes
`Mangazero/output/rq3_4panel_test_v2/` without changing the source dataset.

| Public ZIP | Per-puzzle input |
| --- | --- |
| `visual_only.zip` | Four separate crops with text masked, no OCR |
| `text_only.zip` | Four OCR strings in display order, no images |
| `visual_text.zip` | Four separate crops with embedded text plus the same OCR |

Each ZIP contains its own guide, prompt, questions and ten batches. Use one
condition per run. Keep array positions as labels 1–4, including empty strings.
All packs preserve the original shuffled slots of MZE0001–MZE0100. None includes
the chapter synopsis, composite, page layout, source IDs or reference answers.
Do not compare a pack directly with the earlier chapter-context composite as a
single-factor ablation.

Both image conditions suppress small marginal numbers and their fragments.
The transcription excludes those numbers. The visual-only condition additionally
whites out annotated dialogue and OCR line boxes with a three-pixel margin
and a short list of reviewed corrections. Lettering in artwork may survive.
Rectangles can obscure artwork, particularly in sound-effect panels.
The OCR is automatic. MZE0083 has four empty strings. Retain it in the full
score and report the 99 puzzles with some OCR separately across all conditions.

Keep `local/` private. It contains the one-based `test_answers.jsonl`, mask
and OCR audit, summary statistics, and three zero-based manifests for the
RQ3 checkpoint runner below. Use `local/visual_only.jsonl`, `local/text_only.jsonl`
and `local/visual_text.jsonl` in that order with `--panel-count 4 --split test`.
Keep the unpacked sibling folders alongside `local/`. The blank pixel file is
only for the tensor loader. The model receives no image in text-only mode.
The runner applies another seeded shuffle shared across conditions. Use the
public packs directly to replicate the exact MZE display order.

## Generic RQ2 manifests

`rq3_evidence_modalities.py` evaluates the same held-out puzzles under
`visual_only`, `text_only`, and `visual_text`. The runner presents every panel in the same
reproducibly shuffled order and disables layout features. Generate the
visual-only manifest from the [RQ2 manifest](../RQ_2/README.md#build-the-manifest).
The masking utility covers the annotated dialogue boxes, so mask coverage
depends on the source annotations.

```powershell
python -m experiment.RQ_3.make_masked_manifest `
  --manifest experiments/manifests/rq2_seed42.jsonl `
  --output-dir experiments/manifests/rq3_visual_masked_data `
  --output-manifest experiments/manifests/rq3_visual_masked.jsonl
```

Use the original manifest for both text and multimodal input. The runner
selects the permitted modalities for each condition and requires identical
sequence IDs across all three inputs. Use a full-order RQ2 checkpoint.

```powershell
python -m experiment.RQ_3.rq3_evidence_modalities `
  --visual-manifest experiments/manifests/rq3_visual_masked.jsonl `
  --text-manifest experiments/manifests/rq2_seed42.jsonl `
  --multimodal-manifest experiments/manifests/rq2_seed42.jsonl `
  --checkpoint experiments/rq2/mixed_seed42/checkpoints/best.pt --panel-count 6 `
  --model-name Qwen/Qwen2.5-VL-7B-Instruct --model-revision MODEL_COMMIT `
  --run-root experiments/rq3 --run-id mixed_seed42 --load-in-4bit --device-map auto
```

Use the matching base model, revision and LoRA settings for the example RQ2
checkpoint. Every prediction is written to `metrics.jsonl`. Aggregate
metrics and parse failures are written to `rq3_results.json`.
