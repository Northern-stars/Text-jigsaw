# NAR 收敛排查记录

2026 年 11 月 16–17 日的三次检查分别覆盖断点、输入管线和训练目标。以下按检查时间保留配置、证据和复现方法。各节中的“当前”指检查当时。

| 排查对象 | 解读 |
|---|---|
| 断点 | 已保存的参数与优化器状态未见非有限值，不能据此排除特征退化 |
| 输入 | 后置 OCR 无法影响图像 readout 的问题已通过调整输入顺序处理 |
| 目标函数 | 后续已在行损失中加入训练期 GT 前缀掩码。旧基线损失不能直接当作新目标的随机基准 |

其他结构建议保留为历史假设。现有模型说明见 [NAR 规格](legacy_solvers/qwen_vl_nonautoregressive_solver_spec.md)，训练入口见 [Solver](../../Solver/README.md)。

## NAR checkpoint 检查记录（2026-11-16）

检查对象：`Solver/checkpoints/qwen_vl_nonautoregressive/last.pt`，以及同目录的 `config.json`、`startup_config.json`、`metrics.jsonl` 和 `run.log`。

结论：文件和优化器状态没有发现非有限值；训练确实执行了更新。保存的 decoder 在合成输入下表现出明显的位置表示趋同和加性打分头 `tanh` 饱和，与日志中的随机水平性能一致。尚不能仅凭 checkpoint 确定最初触发退化的原因。

### 1. 实际训练配置与日志

- 保存于 epoch 17；backbone 和 head 的优化器状态均为 17,000 步。
- 6 个 panel，首尾已知，只排序中间 4 个。
- train/val/test：8,000 / 1,000 / 1,000。
- batch size 1，gradient accumulation 8，每轮 1,000 次 optimizer 更新。
- backbone 学习率 `1e-4`，decoder 学习率 `1e-3`，clip norm 1，weight decay 0。
- 默认 backbone 为 `Qwen/Qwen2.5-VL-3B-Instruct`，训练 LoRA；decoder 维度 256。

以下配置来自本次运行保存的配置，不能用当前仓库的默认训练配置替代。

| Epoch | Train loss | Val exact match |
| --- | ---: | ---: |
| 1 | 2.77265810 | 0.047 |
| 2 | 2.77258979 | 0.042 |
| 4 | 2.77261616 | 0.050 |
| 17 | 2.77258873 | 0.044 |

最后四轮验证结果完全相同：exact match `0.044`，position accuracy `0.24875`，pairwise accuracy `0.49466668`。停滞从最初几轮就存在，并非第 14 轮才开始。

当前 loss 为行、列两个交叉熵之和，列权重为 1。中间 4 个 panel 均匀预测的基线为：

`loss = 2 × ln(4) = 2.772588722`；exact match `1/24 ≈ 0.04167`；position accuracy `0.25`；pairwise accuracy `0.5`。

### 2. 权重与优化器完整性

- 751 个保存的权重张量全部有限，没有 NaN/Inf。
- 两组优化器的一阶、二阶矩全部有限，每个参数状态都记录了 17,000 步。
- 348 个 `lora_B` 张量全部非零，与标准零初始化相比发生过更新。
- backbone/head 的一阶矩合并 L2 范数分别约为 `8.75e-7` / `3.74e-7`，说明保存时更新信号已很小。这是 Adam 一阶矩，不能等同于最后一个 batch 的实际梯度。
- 原始中间位置 query 参数仍有差异，余弦相似度均值约 `0.129`。趋同主要出现在后续 decoder 和 query 投影输出中，不能描述为位置参数本身全部相同。

优化器步数和非零 LoRA 排除了“完全没有执行更新”这一解释，但不能证明训练数据、标签和真实特征均正确。

### 3. 不依赖数据的 decoder 对照

使用 CPU，仅重建保存的 projection、LayerNorm 和 decoder，不加载 Qwen。对新初始化 decoder 和 checkpoint decoder 输入同一组 16 个随机 memory，每个样本 6 个 256 维向量；两个 decoder 都处于 eval 模式。输入使用同一份保存的 panel LayerNorm。中间 panel 向量余弦相似度均值为 `0.0105`，输入本身有明显差异。

| 指标 | 新初始化 decoder | Checkpoint decoder |
| --- | ---: | ---: |
| 中间位置 decoder 输出余弦相似度均值 | 0.930925 | 0.997573 |
| 中间位置投影后 query 余弦相似度均值 | 0.926562 | 0.999765 |
| Query 向量平均范数 | 9.13 | 72.73 |
| Key 向量平均范数 | 9.24 | 15.78 |
| 全部位置-panel 打分的 `abs(query + key) > 3` 比例 | 0.034% | 85.14% |
| 全部位置-panel 打分的平均 tanh 导数 | 0.681 | 0.024 |
| 中间位置-panel 分数交互 RMS | 0.01732 | 0.00291 |
| 中间 panel 行分布平均熵 | 1.37071 | 1.38567 |

4 类均匀分布的最大熵为 `ln(4) = 1.386294`。分数交互 RMS 是分数矩阵去掉行均值、列均值并加回全局均值后的 RMS，用于衡量真正依赖“哪个位置匹配哪个 panel”的部分。

Checkpoint 的一个中间分数矩阵为：

```text
[-3.960634, -4.029891, -4.029983, -3.981936]
[-3.960613, -4.029849, -4.029932, -3.981961]
[-3.960613, -4.029849, -4.029932, -3.981961]
[-3.953552, -4.027818, -4.026631, -3.976425]
```

不同位置的分数几乎相同，位置相关的区分能力很弱。高幅度且相近的 query 使加性头进入 tanh 饱和区，进一步削弱梯度和 panel 差异。这里展示的是合成输入上的现象；不能断言真实数据或任意输入都产生同样矩阵。打分层共同 bias 约为 `-3.757`，共同平移不影响 softmax/交叉熵，其负值本身不是异常原因。

额外将随机 2048 维 hidden 经保存的 projection/norm 输入 decoder，也出现高 query 相似度（约 `0.99922`）和饱和，但行熵约为 `1.23958`。因此不能把“所有输入都严格均匀输出”当作已确认事实。

### 4. 固定合成小样本拟合

对同一组 16 个 memory 和有效的随机中间排序标签训练 100 步。只训练 decoder，两组各自新建 AdamW（学习率 `1e-3`，clip norm 1），不复用 checkpoint 优化器；训练使用 dropout。下表 loss 为 train 模式记录，最终 exact match 为 eval 模式。

| 指标 | 新初始化 decoder | Checkpoint decoder |
| --- | ---: | ---: |
| Step 0 loss | 2.79627 | 2.77309 |
| Step 0 位置 query 梯度范数 | 0.56403 | 0.00269 |
| Step 50 loss | 0.01200 | 2.00566 |
| Step 100 loss | 0.00313 | 1.88285 |
| 最终 exact match | 100% | 12.5% |

新 decoder 可以拟合，说明当前 decoder/loss 在这些人工特征和标签上具有学习能力。保存的 decoder 初始 query 梯度小约 210 倍、拟合明显慢，但也能部分恢复，不能认定它已经不可恢复。此实验没有验证真实 Qwen 特征、真实标签或数据加载。

### 5. 后续验证建议

1. 优先冻结 backbone，重置 decoder 和优化器，用 16–32 个固定真实 puzzle 做过拟合检查，同时确认 panel/target 对齐和不同 panel 的 pooled feature 是否有差异。
2. 记录真实输入上的 query/key 范数、位置输出相似度、tanh 饱和比例、行列熵，以及 backbone/head 梯度。不要只记录总 loss。
3. 从新初始化开始对照较小 decoder 学习率（如 `1e-4`）与 warmup；当前 `1e-3` 可能放大表示趋同与饱和，但仅凭最终 checkpoint 尚不能确定学习率是唯一原因。
4. 如真实数据上复现退化，再对照 query/key 归一化、缩放点积打分、加强位置条件等方案，每次只改一个因素。

不建议直接沿用同一 checkpoint 和优化器继续长时间训练。此次检查没有修改模型架构、训练流程或原 checkpoint。

### 6. 复查方式

```powershell
python Solver/diagnose_nar_checkpoint.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt
```

默认在 checkpoint 同目录保存 `diagnosis.json`，包含完整参数统计、优化器统计、合成探针及训练历史；可以通过 `--output` 指定其他 JSON 路径，通过 `--steps` 调整合成拟合步数。脚本仅在内存中更新实验 decoder，不写回 checkpoint。

限制：本地没有实际数据集及 Qwen 基础权重，本次无法复现真实验证集推理，也无法从最终 checkpoint 恢复早期训练的因果过程。

## 标签初步核验后的 NAR 管线检查（2026-11-16）

前提：用户人工审查认为标签大体正确。以下记录排查时的特征和结构问题，不把少量人工检查视作整个数据集已被证明无误。checkpoint 未修改。

修复状态：问题 1 已修复。NAR 输入现为“任务说明及全部 OCR → Panel 0 标签及图片 → … → Panel K-1 标签及图片”，让所有被池化的图片位置都能读取任务和显式文字。下文问题 1 描述修复前状态；其余结构问题尚未在本次修复中调整。原 checkpoint 参数格式可加载，但输入条件已变化，新旧评测和训练结果需要分别记录。

### 1. 确认：后置任务文本和 OCR 没有进入图片 readout

`Solver/agent/mangazero_qwen_vl_nonautoregressive.py` 的 `prepare_inputs` 将所有图片放在前面，首尾说明和 OCR 放在后面。`encode_panels` 读取语言模型最后层 hidden states，`_pool_per_panel` 只平均池化 `<|image_pad|>` 对应位置。

Qwen 语言层的因果掩码阻止较早位置读取后续 token。因此显式提供的 OCR 和任务说明不影响当前提取的图片 hidden states。图片中嵌入的文字仍可能由视觉编码器识别，不能说模型完全没有文字线索。

用安装的 Transformers 4.57.6 的真实 `Qwen2_5_VLTextModel` 类，随机初始化一个 2 层、24 维的小模型，输入模拟图文 token 的 embeddings 验证：

| 改动或梯度检查 | 最大 hidden 差异 / 梯度范数 |
| --- | ---: |
| 改变后置文字，读取前面图片位置 | 0 |
| 改变前置文字，读取图片位置 | 0.02436 |
| 图片 readout 对后置文字 embeddings 的梯度 | 0 |
| 图片 readout 对前置文字 embeddings 的梯度 | 0.02291 |

这是因果可见性的验证，不是对预训练 Qwen 的理解能力测试；没有加载视觉塔、真实图片或基础权重。

改进方向：先把任务说明和对应 OCR 放到它们应影响的图片之前，并明确 panel 编号和角色；更完整的对照是在所有图文之后增加带 panel 标识的汇总 token，再读取这些位置。单纯在 prompt 结尾增加更多说明无法解决当前 readout 的可见性。

### 2. 确认：decoder 本身没有显式首尾角色条件

Set encoder 不含输入位置或角色 embedding；cross-attention 把所有 memory 当作集合。最后选择候选时虽排除输入 0 和 K-1，但“不能选择”不等于在推理表示中识别谁是起点、谁是终点。

保持中间 memory 不变，仅交换首尾 memory，比较中间 logits：

- 新初始化 decoder 最大差异：`3.43e-7`。
- 保存的 checkpoint decoder 最大差异：`2.38e-7`。

这符合不带角色条件的集合注意力的置换性质。它并不证明完整 Qwen 管线完全无法知道端点身份：Qwen 特征可能隐含输入位置和前缀上下文；但目前模型依赖这种隐含信号，后置首尾说明也无法影响图片 readout。

改进方向：增加 START / MIDDLE / END 角色编码，或分别从起点和终点生成条件向量。中间 panel 不应使用真实阅读位置作为输入。

### 3. 确认：当前实现与参考方案存在关键差异

对照 `third_party/nonautoregressive-sentence-ordering-main/transformers_step/modeling_bert.py` 和 `encoder.py`：

| 内容 | 参考实现 | 当前实现 |
| --- | --- | --- |
| 输出位置条件 | 固定正弦位置编码经 `pol` 线性变换 | 可学习 query，初始化标准差 0.02 |
| 行方向训练 | 屏蔽 GT 前缀中已出现的候选 | 所有中间候选同时竞争 |
| 列方向权重 | 额外除以样本的 `num_sen - 1` | 默认列 CE 与行 CE 等权 |
| Backbone/readout | BART 路径上的句子位置特征 | Qwen 因果语言层图片位置均值池化 |

这些是方案差异，并非每项都可直接归类为实现错误。尤其不能以“参考架构能训练”为由，认为当前版本理应具有相同优化表现。GT 前缀 mask 仅应在训练监督目标中使用，不能在测试时读取 GT。

Checkpoint 先前探针已发现 query 输出趋同和 tanh 饱和。本次独立合成 memory 探针中，新初始化的中间投影 query 余弦相似度约 `0.93915`，checkpoint 约 `0.99983`。精确数值随探针 memory 改变，但退化趋势一致。

改进方向：把固定位置条件、现有 query、稳定打分头分别做对照。若引入固定位置，也应施加于输出阅读位置，而不是把 GT 中间顺序注入输入。

### 4. 确认：趋同后有一个不依赖标签错误的停滞机制

考虑退化极限：所有输出位置共享相同的 panel 偏好向量。每个有效排列包含每个中间 panel 恰好一次，因此一个没有位置区分能力的打分器，无法通过全局偏好某个 panel 改善排序。行 CE 在均匀偏好处最小，列 CE 因各位置相同也无法区分位置。

脚本使用一条合法且非平凡的 GT 排列验证：

- 行列 loss：`2.7725887298583984`。
- 理论基线：`2 × ln(4) = 2.772588722239781`。
- 对共享 panel 偏好参数的梯度范数：`0`。

这解释了为什么标签正确也可能停在该数值。它没有证明真实 decoder 的所有梯度严格为零，也没有证明完整模型无法从退化处逃离；位置独立参数仍可能提供打破对称性的方向。此前 checkpoint 合成拟合确实能部分恢复。

### 5. 确认：当前 panel 特征的上下文不对称

同一小型 Qwen 因果模型中，改变后面的模拟图片 B，对前面图片 A 的 hidden 影响为 0；改变 A，对 B 的影响约 `0.00894`。因此当前同一条多图输入内，较早 panel 没有看到后面的 panel，较晚 panel 却可以看见前面的上下文。

训练每轮重排中间图片时，同一图片的上下文会随展示位置变化。后续双向 set encoder 可以补充交互，但不能把进入它的向量当作与展示顺序无关的纯视觉描述。

尚需真实特征验证：这种上下文变化是否强于图片内容信号，以及 2048→256 投影与均值池化是否进一步损失线索。不要仅凭高余弦相似度认定特征无用，应同时测中心化特征、同图跨重排稳定性和可学习的小任务。

### 6. 后续实验优先级

1. **先修正信息传递再做短跑**：文字前置、显式首尾角色、输出位置条件保持可区分，逐项消融；不要用当前 last.pt 和旧优化器直接验证新结构。
2. **固定 16–32 个真实 puzzle**：冻结 backbone，缓存原始 pooled hidden，从新初始化训练 projection/decoder。记录训练是否能接近完全拟合，独立报告新重排输入上的结果；固定输入记忆能力不能代替重排鲁棒性。
3. **区分表示与排序头**：同一缓存特征比较简单拼接 MLP、当前 NAR 和稳定打分头，检查 projection 前后信息；仅仅某个头未拟合不能证明特征完全无用。
4. **验证真实特征**：改变 OCR 内容、移除 OCR、交换首尾、重排中间 panel、移除真实端点内容但保留角色，检查中间特征和预测的响应。人工 benchmark 同样需要与模型对齐图片分辨率、文字辅助及指标。
5. **优化对照**：固定 backbone 后比较 decoder lr `1e-4` / `1e-3`、warmup 和 query/key 归一化。记录行列 loss、tanh 饱和比例、梯度及参数更新，确认何时首次发生趋同。

当前 gradient accumulation 的样本归一化和 endpoint loss 截取未发现明显错误。Greedy matching 可能影响推理精度，但无法解释训练 loss 本身长期等于随机基线，优先级较低。

### 复查

```powershell
python Solver/diagnose_nar_architecture.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt
```

默认输出 `output/nar_architecture_diagnosis.json`。脚本只在 CPU 上执行结构探针，不下载模型，不修改原 checkpoint。省略 `--checkpoint` 可仅检查新 decoder 和因果可见性。

本地尚无本次 MangaZero 训练数据和预训练 Qwen 基础权重。真实特征能否分辨内容、LoRA 是否让特征退化、分辨率是否足够，仍待服务器实验；不应把这些假设写成已确认结论。

## NAR solver 收敛复查（2026-11-17）

后续实现更新：正式 solver 的行 loss 已加入训练期 GT 前缀 mask，列权重仍为 1.0。下文“当前/旧方案”及实测数值保留检查时的未屏蔽基线含义；新实现的六 panel 均匀 loss 为 2.180808。合成脚本显式保留历史未屏蔽目标，便于复现下文对照。

当前方案存在首尾条件传递不完整、位置表示退化和打分饱和的风险，与参考实现也存在重要的训练目标差异。未发现 target 逆排列、endpoint loss 截取或 gradient accumulation 的明显实现错误。不能把本次结果归结为“非自回归天然不能训练”：新初始化的同款 decoder 可以拟合合成数据。

本次只新增诊断脚本和报告，没有修改正式 solver、训练配置或 checkpoint。旧的 OCR 后置信息不可见问题已经修复，不再列作当前缺陷。

### 检查范围和证据边界

- 检查 `Solver/agent/mangazero_qwen_vl_nonautoregressive.py`、`Solver/solvers/pointer.py`、`Solver/runtime.py`、`Solver/puzzle.py` 和 registry/CLI 的实际训练路径。
- 对照 `third_party/nonautoregressive-sentence-ordering-main/transformers_step/` 的实现。
- 重跑本地 `Solver/checkpoints/qwen_vl_nonautoregressive/last.pt` 的结构和拟合探针。它仍是 epoch 17 的旧 checkpoint，启动记录为 2026-11-15；不能把它当成 OCR 修复后新训练的 checkpoint。
- 新做 3 种合成任务 × 7 种 decoder/目标变体的对照：CPU、float32、seed 42、维度 32、1 层 encoder、1 层 decoder、dropout 0、AdamW lr 1e-3、clip 1、300 次更新、每次 32 个新 puzzle，固定 128 个独立 puzzle 评估。无需 Qwen 基础权重或漫画数据。
- 合成特征有显式 rank 信号；这些结果用于定位结构问题，不代表真实漫画准确率，也没有验证真实 Qwen 特征是否足够。

### 1. 首尾角色只在 prompt 中提供，decoder 本身不能区分首尾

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

### 2. 位置 query 退化和 tanh 饱和有实测证据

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

### 3. 当前 loss 与参考实现不等价；退化处可能失去共享方向的梯度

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

### 4. 默认 LoRA 同时修改视觉塔和语言模型

位置：NAR 构造函数的 `lora_target_modules` 和 `get_peft_model`。

模块名列表包含 `gate_proj/up_proj/down_proj`，PEFT 会匹配整棵模型中同名的模块，不只匹配语言层。旧 checkpoint 的 348 组 LoRA B 中，252 组位于语言模型、96 组位于 `visual.blocks.*.mlp`；这些视觉 LoRA 权重也非零。

这不是 PEFT 的错误，也不能仅凭参数范围认定视觉特征已经损坏，但意味着当前训练并没有固定视觉表示。随机排序头、语言 LoRA 和视觉 LoRA 同时以固定学习率训练，增加了定位退化源头的难度。

**建议：** 先用 `--no-lora` 冻结整个 backbone，缓存同一组真实 puzzle 的原始 pooled hidden，训练新的 projection/decoder；随后分别对照仅语言 LoRA 与视觉+语言 LoRA。仅语言 LoRA 需要按完整模块路径限定目标，不能继续只靠这些后缀名。

### 5. readout 的因果不对称仍在

位置：NAR 模块的 `encode_panels` 和 `_pool_per_panel`。

虽然全部 OCR/任务文本已经前置，但早期 panel 的 image hidden 仍看不到后面的 panel，晚期 panel 则能看到前面的 panel。同一个 panel 每次随机换输入槽，其 pooled hidden 的上下文也随之变化。双向 set encoder 可以交换向量，却不能让原先图像 token 重新读取后续图像细节。

这属于表示设计风险，不是 loss 索引 bug。真实数据上应对照：当前联合输入的 image mean pool、独立 panel 编码再双向交互、所有图像之后的带 panel 标识的汇总 readout。缓存特征时必须固定并记录展示顺序；只在固定输入上记住 16 个样本不等于能处理重排后的输入。

### 6. 额外资源浪费，不能用来解释随机 loss

当前用 `Qwen2_5_VLForConditionalGeneration` 取得 hidden states。安装的 Transformers 4.57.6 默认仍对全部 token 计算 `lm_head` logits，形状为 `[B,L,vocab_size]`，但本 solver 完全不使用它们；`output_hidden_states=True` 也会返回所有语言层输出，而本 solver 只读最后一层。

可以在保持 PEFT 和多模态路径正确的前提下限制 logits 长度或直接调用多模态 base model，减少不必要的时间/显存。这不会自动修复 query 退化或损失停滞。

### 建议的修改和验证顺序

1. 从新 decoder 和新 optimizer 开始，加入显式首尾角色，冻结 backbone，在 16–32 个真实 puzzle 上先验证可拟合性；同时保存原始 pooled hidden 和 projection 后 memory。
2. 每次只改一项：投影后归一化/打分形式、固定输出位置、训练期 prefix mask、列 loss 权重。记录行列 loss、位置 query 相似度、交互 RMS、tanh 饱和、各模块梯度和重排后准确率。
3. 固定特征能拟合后再打开语言 LoRA，最后决定是否训练视觉 LoRA；同步对比 readout 的重排稳定性。学习率和 warmup 是对照项，目前没有证据证明 `1e-3` 单独就是根因。
4. 不优先换 Hungarian：它只能改推理匹配，无法让当前训练 loss 自动离开随机基线。也不把增大 batch 当作结构修复。

### 复现

```powershell
python -m unittest Solver.test_mangazero_qwen_vl_nonautoregressive Solver.test_unified_solver -q
python Solver/diagnose_nar_architecture.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt --output output/nar_recheck/architecture.json
python Solver/diagnose_nar_checkpoint.py --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/last.pt --output output/nar_recheck/checkpoint.json --steps 100
python Solver/diagnose_nar_convergence.py --steps 300 --seed 42 --output output/nar_recheck/convergence.json
```

本次 15 项已有单元测试通过，21 个合成学习对照完成。checkpoint 权重和 optimizer moments 均为有限值，已有更新计数为 17000；排除了“训练完全没更新”的解释，但没有实际重训 Qwen+漫画管线。
