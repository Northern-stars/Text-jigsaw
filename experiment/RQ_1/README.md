# RQ1: Model Interfaces and Scaling

## MangaZero 四格 Order SFT 规模实验

从仓库根目录执行。3k 直接使用 `Mangazero/output/chapter_context_4panel_distill_v2`。6k、9k、12k 的清单和共享增量保存在 `experiments/rq1/mangazero`。清单以相对路径引用原图和裁剪，移动时须保留目录结构。

### 先预览原 3k 恢复命令

以下命令只核对数据和断点，打印命令，不加载模型。可在其他规模尚未生成时运行。

```sh
PY=/media/north/Elements/torch/bin/python
"$PY" -m experiment.RQ_1.scaling train --sizes 3000
```

首次从 `Solver/checkpoints/qwen_vl_7b_chapter_context_crops/checkpoint-1128` 续训到 1,880 步，保留已有最佳 checkpoint-752。新输出写入 `Solver/checkpoints/rq1_order/3000`，后续优先使用新目录中最新的完整断点。如果最新断点缺状态文件则报错，不会静默重训。原目录和前六轮验证预测保持不变。

### 生成增量数据

1. 使用原始目录 `Data/Mangazero/raw`。建议先用 `--exclude-spreads FILE` 指定旧 benchmark 的来源和证据页，每行一个 manifest 的 image_path。可重复传入 `--exclude-work 作品名` 排除预留作品。不提供旧清单时仅保证已知的 v2 隔离，仍需核对旧基准。计划按固定种子抽取，排除原有全部章节、重复页标识和与保留章节图片内容相同的章节。每五个双页保留一个作摘要证据。
2. 以下命令会写入新数据目录。OCR 使用项目 .venv，摘要使用本地 Hugging Face 文本模型。默认 Qwen3-8B 在本次核查的缓存中未找到，须指定已准备的本地模型路径或导入同格式的审核摘要。不会自动下载模型。

```sh
.venv/bin/python -m experiment.RQ_1.build_scaling plan --exclude-spreads "$EXCLUSION_FILE"
.venv/bin/python -m experiment.RQ_1.build_scaling ocr
"$PY" -m experiment.RQ_1.build_scaling summarize --summary-model "$LOCAL_SUMMARY_MODEL" --through 6000
```

3. 核对 `work/synopses_auto.jsonl` 中的 chapter_id 和 story_context，摘要需为 18–90 个英文单词，且不能带题号。仅使用证据页，OCR 为空时尝试证据页 caption。无可用证据时需人工补齐。确认后再渲染。

```sh
.venv/bin/python -m experiment.RQ_1.build_scaling build --through 6000
"$PY" -m experiment.RQ_1.build_scaling verify --through 6000
```

计划和 OCR 覆盖全部新增章节，OCR 可按章节续跑。将后三步的 6000 替换为 9000 或 12000 可继续扩容，省略则默认 12000。已有增量不重复渲染。配置或已渲染摘要变更时使用新的 --root。核验检查题量、文件、嵌套关系、跨页比例、排列分布及章节和页面交集。

### 训练、测试与汇总

```sh
"$PY" -m experiment.RQ_1.scaling train
"$PY" -m experiment.RQ_1.scaling test
"$PY" -m experiment.RQ_1.scaling report
```

train 和 test 默认预览，只有显式追加 `--execute` 才会执行。可用 `--sizes 6000 9000` 选档。每组总轮数 10，验证 EM 选模。test 只读取训练完成后的 best_adapter，在冻结的测试集上生成独立结果。report 待读取各组测试结果后向标准输出写 CSV，指标为 0–1。测试与训练均使用单 GPU，训练脚本会按轮保存并保留最佳和最新 checkpoint。

## Zero-shot model comparison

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
[work-level manifest](../RQ_2/README.md#build-the-manifest). The input shuffles all panels reproducibly per sample. The runner supplies panel images and dialogue with layout features disabled.

```powershell
python -m experiment.RQ_1.rq1_model_comparison `
  --manifest experiments/manifests/rq2_seed42.jsonl --split test `
  --model-family qwen2.5-vl --panel-count 6 --model-name Qwen/Qwen2.5-VL-7B-Instruct `
  --run-root experiments/rq1 --run-id qwen25vl_7b_seed42 --device-map auto
```

Set `--model-family` and `--model-name` for each adapter and use a distinct
`--run-id` for each run. API adapters read `OPENAI_API_KEY`,
`GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` from the environment. Per-puzzle
responses, parsed orders, metrics and latency go to `metrics.jsonl`.
`rq1_results.json` contains aggregate metrics and failure counts.
