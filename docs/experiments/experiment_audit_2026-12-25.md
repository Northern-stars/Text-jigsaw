# Text-jigsaw 远端实验核对记录

2026-12-25，远端根目录 /media/north/Elements/Text-jigsaw，HEAD 84a0d2d。以下路径相对该目录。只读检查文件、清单、权重存在性及预测，未重新训练或加载模型。数值均为百分比。未找到的项目只代表本次核对范围内缺少证据。

## 四格主线

### RQ2 先导实验已核实

数据取自 Mangazero/output/chapter_context_4panel_distill_v2 和 experiments/rq2/scheme_a。三个训练清单各有 3,000 个唯一题号，Mixed 含两个来源各 1,500，均能在对应单来源训练清单中找到。三份验证答案各 200 条并与 Mixed 一致。Solver/checkpoints 下三个模型均存在 checkpoint-752/adapter_model.safetensors。

重评目录 experiments/rq2/reeval_752_20261220_214304。按 puzzle_id 匹配 validation_predictions.jsonl 与 mixed/local/validation_answers.jsonl。各组 200 个唯一 ID，当前解析器与存储 order 全部一致。PA 按每题 6 对相对次序统计。

| 子目录 | MangaZero EM / PA | COMIX EM / PA |
|---|---:|---:|
| qwen_vl_7b_chapter_context_crops | 19 / 57.67 | 15 / 58.00 |
| rq2_scheme_a_mixed | 10 / 57.33 | 31 / 71.00 |
| rq2_scheme_a_comics_only | 6 / 52.67 | 35 / 74.67 |

Solver/checkpoints/rq2_scheme_a_mixed/eval_predictions_step_752.jsonl 为训练时记录，MangaZero 为 8 / 57.33，COMIX 为 31 / 71.50。与独立重评比，MangaZero 19 道输出不同，MZV0010、MZV0036 从错到对。COMIX 8 道输出不同，CXV0069 从错到对，CXV0098 从对到错。统一解析后差异仍在，无法凭文件判定推理差异的根因。报告表 4.5 使用独立重评。Mixed 和 COMIX 的 trainer_state 最佳步分别为 376 和 564，复现实验需明确使用 752。

### RQ3 部分核实

experiments/rq3/reeval_20261220_220601 各 100 题。逐题重算 EM / PA 得 composite_1128_context 7 / 49.50，scheme_a_1128_context 14 / 59.67，scheme_a_752_context 19 / 57.67，scheme_a_752_no_context 13 / 55.83。无背景重评预测与 Solver/checkpoints/qwen_vl_7b_no_context_eval752/validation_predictions.jsonl 相同。权重路径缺少独立运行记录佐证。另有 no_context_crops 独立训练至 1,880 步，最佳 564 步 EM 13%，不要混用。Astra 仍依赖报告记录。

### RQ4 核心结果核实

读取 experiments/rq4 各子目录 metrics.jsonl 中 prediction 行的 raw_output，用 experiment/RQ_4/rq4_prompting.py 的 parse_rq4_order 和 experiment/full_order.py 的校验函数重评，按 target 比较。scheme_no_adapter 和 scheme_a_752 各 400 条。旧 rq4_results.json 没有反映统一解析后的结果。

| 模式 | Base EM / PA / 有效率 | SFT EM / PA / 有效率 |
|---|---:|---:|
| Direct | 5 / 52.17 / 100 | 19 / 57.67 / 100 |
| CoT | 4 / 49.67 / 99 | 10 / 50.50 / 98 |
| Evidence | 6 / 49.17 / 95 | 9 / 48.67 / 87 |
| Contrastive | 4 / 33.17 / 69 | 8 / 45.67 / 80 |

permutation_base_30 和 permutation_sft752_30 各 480 条。Direct、CoT 分别答对 15、9 和 34、25 题，各分母 240。matched_base_100_r5 和 matched_sft752_100_r5 各 2,100 条，含 100 条复用对照。对照、编号、整图位置、裁剪顺序、三项独立扰动的 EM 分别为 Base 5 / 3.8 / 4.6 / 6.2 / 2.2，SFT 19 / 14.6 / 13 / 13.8 / 12。未重算所有 bootstrap 区间和一致性指标。

## 新增与辅助实验

- Solver/checkpoints/llava_7b_chapter_context_crops 已跑 10 轮，最后 1,880 步。基模 100 条均为代码围栏包裹的回答，旧 order 全空，统一解析后 100 条合法、5 条正确。按 188 步间隔的 10 轮 EM 为 6、5、2、4、5、4、4、4、8、8。第 1,692 步被选为最佳，权重存在。仅有验证结果。
- experiments/rq1/scaling/llava7b_mixed_5k_seed42 已跑 3 轮，1,875 步。六格完整排序，训练各 2,500 题。测试 23/2,917，EM 0.79，PA 56.30。MangaZero 2,260 题 EM 0.13，COMIX 657 题 EM 3.04。experiments/manifests/rq2_seed42.jsonl 作品按 canonical_work_id 检查，训练、验证、测试两两交集为空，作品数分别 60、7、10。只有一个规模和一种混合条件。
- experiments/rq1/qwen25vl_7b_seed42 为旧六格给定首尾任务，1,000 条预测，EM 3.3，有效率 63.7。无法与上项直接比较。
- Solver/checkpoints_made2order_mangazero_v2/test.json 记录 100 题测试 EM 5、PA 56.67。experiments/first_panel_classifier 的独立首格任务测试准确率 24.7。
- Solver/checkpoints 下 qwen_vl_7b_pairwise_chapter_context 三轮 EM 为 6、5、4，qwen_vl_7b_pairwise_text_sft 为 5、5、5。qwen_vl_7b_binary_warmstart 的 600 对准确率从 51.17 升至 57.17，相对原序列模型纠正 70 对、新错 75 对。

后续实验与优先级统一维护在[研究任务清单](../research_todo.md)。

## 四格 Qwen 3k 续训核查

远端 Solver/checkpoints/qwen_vl_7b_chapter_context_crops 的启动记录指定 10 轮、1,880 步。完整 10 轮尚未跑完，checkpoint-1128 的 trainer_state.json 记录第 6 轮结束，119 条历史记录，每 10 步的 loss 无缺口。六份验证预测各 100 条。训练、验证、测试分别为 3,000、100、100 题，清单及整图、裁剪文件存在性检查通过。

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Step | 188 | 376 | 564 | 752 | 940 | 1,128 |
| 训练期验证 EM | 6% | 11% | 14% | 17% | 14% | 14% |

训练期最佳为第 4 轮 17%，独立重评为 19%。续训保留 Trainer 记录的 17% 作为已有最佳值。checkpoint-752 与 checkpoint-1128 的 optimizer.pt、scheduler.pt、rng_state.pth、training_args.bin 均通过 ZIP CRC 检查，adapter 张量偏移末端与文件长度一致。训练环境中存在对应基模 revision 的五个权重分片。未加载模型、反序列化优化器或启动训练。

从项目根目录使用 [RQ1 入口](../../experiment/RQ_1/README.md)恢复。原始目录保留不动，后四轮输出到新目录。第 752 步可能仍是全程最优，训练完成前须保留该目录供 Trainer 回载。
