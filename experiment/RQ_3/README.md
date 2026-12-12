# RQ3: Evidence Modalities

`rq3_evidence_modalities.py` evaluates the same held-out puzzles under
`visual_only`, `text_only`, and `visual_text`. In each condition the first
and last panels are fixed. The runner presents the middle panels in the same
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
sequence IDs across all three inputs. Use an RQ2 checkpoint or a generative
`qwen_vl` checkpoint trained by the unified endpoint CLI.

```powershell
python -m experiment.RQ_3.rq3_evidence_modalities `
  --visual-manifest experiments/manifests/rq3_visual_masked.jsonl `
  --text-manifest experiments/manifests/rq2_seed42.jsonl `
  --multimodal-manifest experiments/manifests/rq2_seed42.jsonl `
  --checkpoint experiments/rq2/mixed_seed42/checkpoints/best.pt `
  --model-name Qwen/Qwen2.5-VL-7B-Instruct --model-revision MODEL_COMMIT `
  --run-root experiments/rq3 --run-id mixed_seed42 --load-in-4bit --device-map auto
```

Use the matching base model, revision and LoRA settings for the example RQ2
checkpoint. Every prediction is written to `metrics.jsonl`. Aggregate
metrics and parse failures are written to `rq3_results.json`.
