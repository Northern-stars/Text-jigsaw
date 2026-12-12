# RQ4: Prompting Strategies

This runner keeps the trained Qwen2.5-VL adapter, puzzle display order,
image and dialogue inputs, and decoding settings fixed. It gives the model
the first and last panels and scores its middle-panel permutation. The
`direct` condition requests the order. The `cot` condition asks the model to
think through the sequence and return a `FINAL ORDER:` line. The
`structured` condition requests visible evidence and an `ORDER:` line.
The parser reads the format associated with each prompt. Scoring uses the
permutation.

Use an [RQ2 checkpoint](../RQ_2/README.md#train-and-evaluate) or a generative
`qwen_vl` checkpoint from the unified endpoint CLI. Match the base model,
revision and LoRA settings when using an RQ2 checkpoint.

```powershell
python -m experiment.RQ_4.rq4_prompting `
  --manifest experiments/manifests/rq2_seed42.jsonl --split test `
  --checkpoint experiments/rq2/mixed_seed42/checkpoints/best.pt `
  --model-name Qwen/Qwen2.5-VL-7B-Instruct --model-revision MODEL_COMMIT `
  --run-root experiments/rq4 --run-id mixed_seed42 --load-in-4bit --device-map auto
```

`metrics.jsonl` stores raw responses, parsed permutations, validity, and error
categories. The boundary error checks the first and last positions, which
are fixed in valid endpoint predictions. Aggregate results are in
`rq4_results.json`.
