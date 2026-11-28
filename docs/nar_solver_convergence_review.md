# NAR solver 收敛复查（2026-11-17）

后续实现更新：正式 solver 的行 loss 已加入训练期 GT 前缀 mask，列权重仍为 1.0。下文“当前/旧方案”及实测数值保留检查时的未屏蔽基线含义；新实现的六 panel 均匀 loss 为 2.180808。合成脚本显式保留历史未屏蔽目标，便于复现下文对照。

当前方案存在首尾条件传递不完整、位置表示退化和打分饱和的风险，与参考实现也存在重要的训练目标差异。未发现 target 逆排列、endpoint loss 截取或 gradient accumulation 的明显实现错误。不能把本次结果归结为“非自回归天然不能训练”：新初始化的同款 decoder 可以拟合合成数据。

本次只新增诊断脚本和报告，没有修改正式 solver、训练配置或 checkpoint。旧的 OCR 后置信息不可见问题已经修复，不再列作当前缺陷。

## 检查范围和证据边界

- 检查 `Solver/agent/mangazero_qwen_vl_nonautoregressive.py`、`Solver/solvers/pointer.py`、`Solver/runtime.py`、`Solver/puzzle.py` 和 registry/CLI 的实际训练路径。
- 对照 `third_party/nonautoregressive-sentence-ordering-main/transformers_step/` 的实现。
- 重跑本地 `Solver/checkpoints/qwen_vl_nonautoregressive/last.pt` 的结构和拟合探针。它仍是 epoch 17 的旧 checkpoint，启动记录为 2026-11-15；不能把它当成 OCR 修复后新训练的 checkpoint。
- 新做 3 种合成任务 × 7 种 decoder/目标变体的对照：CPU、float32、seed 42、维度 32、1 层 encoder、1 层 decoder、dropout 0、AdamW lr 1e-3、clip 1、300 次更新、每次 32 个新 puzzle，固定 128 个独立 puzzle 评估。无需 Qwen 基础权重或漫画数据。
- 合成特征有显式 rank 信号；这些结果用于定位结构问题，不代表真实漫画准确率，也没有验证真实 Qwen 特征是否足够。

## 1. 首尾角色只在 prompt 中提供，decoder 本身不能区分首尾

位置：NAR 模块的 `NonAutoregressivePointerDecoder.forward`。

`set_encoder(memory)` 不加入角色编码，decoder cross-attention 把所有 panel 当作集合；排除首尾候选只发生在 loss/输出选择阶段。固定中间向量、交换首尾向量，当前 decoder 的中间 logits 不变，数值差约 1e-7。这是结构的置换性质，不是某个 checkpoint 恰好没学好。

完整 Qwen 管线仍可能从 panel 标签、prompt 和因果上下文中编码出隐式角色，因此不能断言整个模型完全不知道首尾。但排序头本身依赖 backbone 把角色信息可靠地压入 pooled image vectors。

新合成任务让首尾决定按 rank 正序还是倒序，结果如下。指标均为给定首尾后，中间 4 个 panel 全部正确的 exact match。

| 对照 | 300 步后 exact match | 当前未屏蔽的行列 CE |
| --- | ---: | ---: |
| 当前 decoder | 28.1% | 1.4504 |
| 只加 START/MIDDLE/END embedding | 100% | 0.0813 |
| 角色 + 固定输出位置编码 | 100% | 0.0900 |
| 角色 + 固定位置 + 归一化加性打分 | 100% | 0.1018 |

**建议优先修正：** 给 memory 注入 START/MIDDLE/END 编码，或分别抽取 start/end 条件向量。所有中间 panel 使用同一 MIDDLE 角色，不能注入 GT 中间顺序。单独改变 loss 无法恢复 decoder 从输入中丢掉的首尾角色区分。

## 2. 位置 query 退化和 tanh 饱和有实测证据

位置：NAR 模块的 `position_queries`、`position_decoder`、`query_projection` 和 `score_projection`。

当前 query 初始化标准差 0.02，经过共享 self-attention、cross-attention 和前馈分支后再打分。小幅不同的输入 query 不保证输出仍可区分。打分形式是 `v^T tanh(Wq q + Wk k)`；只有 decoded query 做了投影前归一化，投影后的 query/key 没有幅值控制。

旧 checkpoint 在 16 个合成、归一化 memory 上重测：

| 指标 | 新初始化 | 旧 checkpoint |
| --- | ---: | ---: |
| 投影后中间 query 平均余弦相似度 | 0.92656 | 0.99977 |
| query 平均 L2 norm | 9.13 | 72.73 |
| `abs(query + key) > 3` 比例 | 0.034% | 85.14% |
| tanh 平均导数 | 0.6808 | 0.0240 |

原始可学习 query 参数并没有全部相同；退化主要发生在 decoder 输出及投影之后。仅检查 `position_queries` 参数余弦相似度会漏掉这个问题。

相同 16 个 memory、相同非均匀排列标签、100 步训练、重新创建 optimizer：新 decoder 的 loss 到 0.00313、exact match 100%；旧 decoder 到 1.88285、exact match 12.5%。说明旧参数状态显著更难优化，但并非数学上永远无法恢复。

**建议：** 对照固定输出位置编码、投影后的 query/key 归一化、缩放点积打分，记录有效位置与 panel 的交互量。单独加固定位置编码没有在本次任务中显示出必然优势，不能承诺它单独解决收敛。

在另一种带强公共特征分量的合成设置中，当前 decoder 的 exact match 为 0%，角色+固定位置仍为 0%，再加入投影后归一化达到 64.8%。这是单 seed、固定训练预算下的敏感性证据；真实 Qwen 特征是否有同样的问题仍需实测。该任务保留了 rank 信号，但用公共分量和 LayerNorm 压低了可区分信号的相对幅度。

## 3. 当前 loss 与参考实现不等价；退化处可能失去共享方向的梯度

位置：NAR 模块的 `nonautoregressive_ordering_loss`；参考 `modeling_bert.py` 的 `forward`。

| 部分 | 当前实现 | 参考实现 |
| --- | --- | --- |
| 输出位置 | 可学习小幅随机 query | 固定正弦位置编码，经 `pol` 线性层 |
| 行 loss 候选 | 每一行都包含全部中间 panel | 训练时排除 GT 前缀中已经出现的 panel |
| 列 loss 相对权重 | 默认与平均行 CE 等权 | 已平均的列 loss 还额外除以 `num_sen - 1` |
| Transformer norm | pre-norm，位置 decoder 后最终 norm | 每个残差子层后 post-norm |

当前行列 CE 的排列方向本身正确，但不能称作参考实现的等价复现。

考虑所有输出位置共享同一 panel 偏好向量的退化情况。合法排列恰好把每个候选使用一次，因此共享偏好均匀时，当前行 loss 的梯度相互抵消；列 loss 也无法区分完全相同的位置。

对合法目标 `[0, 3, 1, 4, 2, 5]`，探针得到：

- 当前 loss：`2.77258873 = 2 ln(4)`，对共享偏好参数的梯度范数为 0。
- 加入训练期 GT 前缀 mask：对共享偏好的梯度范数非零，中间 4 项约为 `[-0.10417, 0.27083, -0.18750, 0.02083]`。
- 独立行 logits 在当前均匀 loss 下仍有非零梯度。因此不是“loss 在均匀预测时对任何参数都没有梯度”，而是位置趋同后，经共享表示相加的某些方向会抵消。

这支持把 prefix mask 作为目标函数消融，但不能证明它一定治愈实际退化。新合成对照中，prefix mask 对弱区分信号有部分帮助，却不能弥补没有首尾角色的问题。

**建议：** 将训练期 prefix mask 和列权重分开消融。mask 只用于监督 loss，不能在测试时读取 GT；测试仍然并行产生 logits，再按预测排除已选候选。若切换目标函数，新的均匀 loss 基线会变化，不能继续用 2.772589 判断是否随机。

诊断脚本的 prefix 变体保留当前平均归约及列权重 1，只隔离 prefix mask；它不是完整复刻参考 loss 的缩放方式。JSON 的 `loss` 始终报告当前未屏蔽行列 CE，`training_objective` 才是各变体实际使用的目标，避免跨目标直接比较数值。

## 4. 默认 LoRA 同时修改视觉塔和语言模型

位置：NAR 构造函数的 `lora_target_modules` 和 `get_peft_model`。

模块名列表包含 `gate_proj/up_proj/down_proj`，PEFT 会匹配整棵模型中同名的模块，不只匹配语言层。旧 checkpoint 的 348 组 LoRA B 中，252 组位于语言模型、96 组位于 `visual.blocks.*.mlp`；这些视觉 LoRA 权重也非零。

这不是 PEFT 的错误，也不能仅凭参数范围认定视觉特征已经损坏，但意味着当前训练并没有固定视觉表示。随机排序头、语言 LoRA 和视觉 LoRA 同时以固定学习率训练，增加了定位退化源头的难度。

**建议：** 先用 `--no-lora` 冻结整个 backbone，缓存同一组真实 puzzle 的原始 pooled hidden，训练新的 projection/decoder；随后分别对照仅语言 LoRA 与视觉+语言 LoRA。仅语言 LoRA 需要按完整模块路径限定目标，不能继续只靠这些后缀名。

## 5. readout 的因果不对称仍在

位置：NAR 模块的 `encode_panels` 和 `_pool_per_panel`。

虽然全部 OCR/任务文本已经前置，但早期 panel 的 image hidden 仍看不到后面的 panel，晚期 panel 则能看到前面的 panel。同一个 panel 每次随机换输入槽，其 pooled hidden 的上下文也随之变化。双向 set encoder 可以交换向量，却不能让原先图像 token 重新读取后续图像细节。

这属于表示设计风险，不是 loss 索引 bug。真实数据上应对照：当前联合输入的 image mean pool、独立 panel 编码再双向交互、所有图像之后的带 panel 标识的汇总 readout。缓存特征时必须固定并记录展示顺序；只在固定输入上记住 16 个样本不等于能处理重排后的输入。

## 6. 额外资源浪费，不能用来解释随机 loss

当前用 `Qwen2_5_VLForConditionalGeneration` 取得 hidden states。安装的 Transformers 4.57.6 默认仍对全部 token 计算 `lm_head` logits，形状为 `[B,L,vocab_size]`，但本 solver 完全不使用它们；`output_hidden_states=True` 也会返回所有语言层输出，而本 solver 只读最后一层。

可以在保持 PEFT 和多模态路径正确的前提下限制 logits 长度或直接调用多模态 base model，减少不必要的时间/显存。这不会自动修复 query 退化或损失停滞。

## 建议的修改和验证顺序

1. 从新 decoder 和新 optimizer 开始，加入显式首尾角色，冻结 backbone，在 16–32 个真实 puzzle 上先验证可拟合性；同时保存原始 pooled hidden 和 projection 后 memory。
2. 每次只改一项：投影后归一化/打分形式、固定输出位置、训练期 prefix mask、列 loss 权重。记录行列 loss、位置 query 相似度、交互 RMS、tanh 饱和、各模块梯度和重排后准确率。
3. 固定特征能拟合后再打开语言 LoRA，最后决定是否训练视觉 LoRA；同步对比 readout 的重排稳定性。学习率和 warmup 是对照项，目前没有证据证明 `1e-3` 单独就是根因。
4. 不优先换 Hungarian：它只能改推理匹配，无法让当前训练 loss 自动离开随机基线。也不把增大 batch 当作结构修复。

## 复现

```powershell
python -m unittest Solver.test_mangazero_qwen_vl_nonautoregressive Solver.test_unified_solver -q
python Solver/diagnose_nar_architecture.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt --output output/nar_recheck/architecture.json
python Solver/diagnose_nar_checkpoint.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt --output output/nar_recheck/checkpoint.json --steps 100
python Solver/diagnose_nar_convergence.py --steps 300 --seed 42 --output output/nar_recheck/convergence.json
```

本次 15 项已有单元测试通过，21 个合成学习对照完成。checkpoint 权重和 optimizer moments 均为有限值，已有更新计数为 17000；排除了“训练完全没更新”的解释，但没有实际重训 Qwen+漫画管线。
