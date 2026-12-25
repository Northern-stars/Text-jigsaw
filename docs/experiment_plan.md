# LVLM Panel Reordering 四项研究问题的代码实验方案

2026-12-25 更新。进度及优先级见[研究任务清单](research_todo.md)，已跑实验见[核查记录](experiments/experiment_audit_2026-12-25.md)。当前主任务恢复全部画格的阅读顺序。早期给定首尾的六格实验单独保留。

## 1. 当前入口

| 用途 | 代码 | 使用范围 |
|---|---|---|
| 统一排序、分类、指针与 Made2Order | [Solver 说明](../Solver/README.md) | 使用 `Solver/train.py` 和 `Solver/test.py` |
| 四格 Qwen 或 LLaVA 整序列训练 | [章节上下文训练](../Solver/train_qwen_vl_chapter_context.py) | 固定题号、整图与裁剪输入、有效 batch 和更新预算 |
| 四格 RQ2 先导 | [Scheme A](../Solver/train_scheme_a_style.py) | 已有三组参照，半量控制组仍需构造 |
| 模型比较与作品级训练 | [模型比较](../experiment/RQ_1/README.md)、[风格训练](../experiment/RQ_2/README.md) | RQ_1 目录负责基线比较和四格规模曲线，RQ_2 入口可按条件和样本量训练 |
| 模态、提示与呈现扰动 | [RQ3](../experiment/RQ_3/README.md)、[RQ4](../experiment/RQ_4/README.md) | 使用各自兼容的数据格式和权重 |

四格章节上下文数据与六格作品级 manifest 分开建表。复用权重前核对模型、输入、题号、标签、解析规则和 checkpoint 格式。

## 2. 按实验选择数据划分

| 实验 | 留出单位 | 允许比较的范围 |
|---|---|---|
| RQ1 四格与 RQ2 四格先导 | 沿用各自原始清单，MangaZero 按章节留出 | 同一批题上的规模或风格变化 |
| RQ2 正式泛化 | 按作品划分，跨来源别名归一 | 同风格未见作品及跨风格迁移分别报告 |
| RQ3 与 RQ4 | 继承所选权重和评测清单的划分 | 同题、同排列、同解码下的配对差异 |

数据来源、去重和作品清单见[数据流程](data/dataset_pipeline.md)。核对[编号与字段](data/dataset_schema.md)，不得混用四格一基编号和普通排序零基槽位。

保存模型及 processor 版本、manifest 哈希、训练作品与题号、种子、样本数、实际更新步数、图像与文本预算、LoRA 参数及 checkpoint 路径。评估保存逐题原始输出、解析结果、合法性和指标。测试集不参与选模。固定步数对照与验证集最佳 checkpoint 分开报告。

## 3. 四项 RQ 的实验实现

### RQ1：训练数据规模

研究问题为在相同训练轮数上限下，扩大 MangaZero 四格训练集如何影响排序表现。此方案取代[中期报告第六章](interim%20report/body/06_future.tex)的 RQ1 固定步数设计。样本增加时总计算量也增加。

| 唯一训练窗口 | 同页 | 跨页 | 10 轮预计更新数（单卡有效 batch 16） |
|---:|---:|---:|---:|
| 3,000 | 2,250 | 750 | 1,880 |
| 6,000 | 4,500 | 1,500 | 3,750 |
| 9,000 | 6,750 | 2,250 | 5,630 |
| 12,000 | 9,000 | 3,000 | 7,500 |

1. **数据准备**。优先保留 v2 原 3k 数据。冻结验证、测试章节和摘要证据页，排除旧 benchmark 来源。先划定 RQ2 预留作品，再从允许训练的多部漫画中按固定种子增量抽取。每增加 3k，加入 2,250 个同页窗口和 750 个连续跨页窗口。按来源页及四个画格身份验证嵌套与互斥，不能把同一窗口的不同排列计为新增题。记录各档作品、章节、独立页、独立画格数及 OCR 覆盖率，不强制各作品比例相同。
2. **生成依赖**。[增量构建器](../experiment/RQ_1/build_scaling.py)从 Data/Mangazero/raw 和现有 v2 数据读取原始页、出处及章节，跳过 v2 全部已用章节。新建独立工作目录，按证据页做 OCR 并生成摘要，复核后构建。无需从另一台机器复制旧 work。另行恢复或重建旧基准排除清单。未核实前不声明完成全部泄漏检查。
3. **训练**。[规模实验入口](../experiment/RQ_1/scaling.py)使用 Qwen2.5-VL-7B-Instruct、4-bit QLoRA、整图加四张裁剪、OCR 与摘要，直接监督 order JSON，关闭 Sinkhorn。固定 LoRA rank 16、学习率 1e-4、有效 batch 16、种子 42。每档总步数为 10 × ceil(N / 16)，不设置 752 步停止条件。3k 从原 10 轮调度的 checkpoint-1128 恢复，保留前 6 轮历史，另需 752 步到 1,880。其余三档独立从基模开始。操作步骤见[运行说明](../experiment/RQ_1/README.md)。
4. **选模与评测**。每轮记录验证 EM、PA、合法率和预测。按最高验证 EM 选模，建议并列时取较早轮。保存最佳 adapter 与对应轮次，选定后统一在冻结测试集评测。报告实际步数、GPU 时长、三段相邻 EM 和 PA 增量。零样本单列。解释结果时说明作品构成可能变化，当前验证与测试仅覆盖《20 世纪少年》的留出章节。

### RQ2：预算匹配的风格平衡训练

四格半量控制从 Mixed 原清单分别取出 1,500 题，以 752 步在两套原验证题上与三组先导比较。这个预算仅用于复现先导条件。

作品级泛化实验采用以下约定。

1. 在 train works 构造三组：manga-only、comics-only、manga:comics = 1:1。COMICS 与 COMIX 都可标为 comics 风格，但数据集来源仍保留，结果需分别分层；若其标注/图像处理差异太大，先做 Manga109/MangaZero vs COMIX，再把旧版 COMICS 作为敏感性结果。
2. 三组使用完全匹配的训练 puzzle/window 数、有效训练 token 数（按目标输出 token 及 OCR 输入 token 计）、optimizer steps、batch/gradient accumulation、epoch 或步数定义、图像尺寸、LoRA 配置和随机种子。混合组按 style、再按 work 均衡抽样。避免为了补齐样本而重复单个 puzzle；不足时将三组统一降到共同可用预算。
3. 主测试是相同 style、不同 work 的 within-style held-out 测试。额外的 cross-style 测试单独命名为 unseen-style transfer，避免与 held-out works 混称。test work IDs 在训练前固定且未用于选参。
4. 在同一 Qwen2.5-VL 生成式 LoRA 训练与评测 runner 下跑三组；3 个 seed 起步。Made2Order 可作为纯视觉补充组，但其输入模态和训练 compute 定义不同，应单独呈现，不用于 Qwen 混合训练的直接预算匹配结论。

实现入口为 [rq2_style_balance.py](../experiment/RQ_2/rq2_style_balance.py)。六格已有 LLaVA Mixed 5k 单次运行。若缩小总量，三组均采用新预算。上述多种子和 token 匹配为目标，尚需逐项验证。

### RQ3：layout-blind 证据模态消融

[RQ3 评测入口](../experiment/RQ_3/README.md)支持遮字图、纯 OCR、原图加 OCR 三组。对同一权重固定题号、展示排列和解码配置。只提供独立画格和允许的文本，不传原始页面、坐标或阅读顺序元数据。详见[遮字与 OCR 验收](data/masking_and_ocr.md)。

补原图无 OCR、遮字图加 OCR 后，可在有图条件下分别估计画内文字和外部转录的贡献。章节背景另做正确摘要、等长错章摘要、无摘要对照，检查合成图内有无残留摘要。纯视觉基线单列。

### RQ4：固定 checkpoint 的 prompt 策略

**目的：**分离提示策略本身对排序准确率、格式有效率和错误分布的影响。

1. [四提示入口](../experiment/RQ_4/rq4_prompting.py)已覆盖 Direct、CoT、Evidence 和 Contrastive。分别固定基模及第 752 步 adapter，复用同一批 100 道验证题，贪心解码，上限 512 个新 token。
2. 复核时读取 `metrics.jsonl` 的 `raw_output` 并统一调用 `parse_rq4_order`，对齐编号后与目标比较。保留无效回答和失败分母。旧 `rq4_results.json` 含早期评分。
3. 重排与呈现扰动按同一题配对分析，复用的对照不能重复计入独立观测。报告 EM、PA、合法率、实际生成量和耗时。
4. 错误画像仍待人工盲审。记录局部倒置、首尾和转场、角色或动作连续性、文本误用、遗漏重复与格式问题。抽取一部分双人标注并报告一致性。

## 4. 汇总与复现

- EM 为整题排列完全正确的比例。PA 为正确的两两先后关系占比，四格每题 6 对，六格每题 15 对。另列合法率、无效回答处理和分母。统一注明百分数或 0–1 比例。
- 同题比较保留逐题差异。作品留出实验按作品汇总并按作品重采样，注明作品数。单作品章节留出不能估计跨作品置信区间。
- 逐次保存清单、配置、权重、预测和汇总表。原始结果路径与重评差异见[核查记录](experiments/experiment_audit_2026-12-25.md)，完成后更新[任务清单](research_todo.md)。
