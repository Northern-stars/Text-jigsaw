# RQ1: Model Interfaces and Scaling

`model_adapters.py` exposes these model families through the shared
`Solver.agent.vlm_ordering_solver.VLMOrderingSolver` protocol.

| Family | Adapter | Repository workflow |
|---|---|---|
| `qwen2.5-vl` | `QwenVLOrderingSolver` with `use_lora=False` for RQ1 | zero-shot here, LoRA training in RQ2 |
| `internvl2.5` | Native `AutoModel.chat` adapter | zero-shot inference |
| `llama3.2-vision` | Transformers `MllamaForConditionalGeneration` adapter | zero-shot inference |
| `openai` | OpenAI-compatible multimodal API | closed-source zero-shot reference |
| `gemini` | `google-genai` multimodal API | closed-source zero-shot reference |
| `claude` | Anthropic multimodal API | closed-source zero-shot reference |

Made2Order, Qwen permutation classification, and Qwen autoregressive pointer
baselines run through the [unified solver CLI](../../Solver/README.md#train-and-test).

Run a zero-shot model comparison with a
[work-level manifest](../RQ_2/README.md#build-the-manifest). The input fixes
both endpoints and shuffles the middle panels reproducibly per sample. The
runner supplies panel images and dialogue with layout features disabled.

```powershell
python -m experiment.RQ_1.rq1_model_comparison `
  --manifest experiments/manifests/rq2_seed42.jsonl --split test `
  --model-family qwen2.5-vl --model-name Qwen/Qwen2.5-VL-7B-Instruct `
  --run-root experiments/rq1 --run-id qwen25vl_7b_seed42 --device-map auto
```

Set `--model-family` and `--model-name` for each adapter and use a distinct
`--run-id` for each run. API adapters read `OPENAI_API_KEY`,
`GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` from the environment. Per-puzzle
responses, parsed orders, metrics and latency go to `metrics.jsonl`.
`rq1_results.json` contains aggregate metrics and failure counts.

Training-data scaling is a planned experiment. The RQ2 runner accepts a
single training budget per run. A nested-subset sweep needs a separate
experiment schedule.
