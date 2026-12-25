# 漫画理解与多模态模型调研 | 2026-12-13

> 原图、标注和模型输出链接指向未随 Git 分发的本地产物，需准备对应数据目录才能打开。

本次调研关注长篇漫画中的局部先后判断。 **当人和模型看到同一对分镜时，哪些证据足以恢复作者给出的先后关系？改变题面之后，哪些判断应该稳定，哪些可以合理改变？**

[可筛选文献表](comic_literature_2026.csv) · [MangaZero v2 重复分镜对审核表](../experiments/mangazero_pair_audit_pilot.csv) · [既有实验规划](../research_proposal.md)

## 1. 范围与证据

这是面向选题的范围调研。收录 30 篇学术工作和 1 个工程仓库，覆盖漫画排序、叙事理解、评估方法和与本项目直接相关的上游技术，也收录认知研究和通用视觉时序研究。数量仅代表本次纳入范围，其中有传统视觉与人类实验。漫画生成、风格化和通用 VLM 推理不作穷举。

- 检索 ACL Anthology、CVF、NeurIPS、arXiv、项目主页与作者仓库。检索词组合包括 comic / manga / comic strip、panel sorting / reordering / sequencing、temporal narrative / reconstruction、next panel / cloze / pick-a-panel、ambiguity / agreement、grounding、漫画阅读顺序与 CCAC。用[领域综述作者维护的列表](https://github.com/emanuelevivoli/awesome-comics-understanding)补查传统工作。
- 优先使用会议版，预印本与会议版按一项计算。例如 StripCipher 的预印本标题和 EMNLP Findings 标题不同。核心工作的数值与方法按原文表、节核对，扩展条目按论文页面、摘要或作者信息核对。arXiv 表示本次引用的版本，不断言没有后续发表。出版信息可交叉核对 [Manga109 团队目录](https://manga109.github.io/manga109-project-website/en/publications.html) 与 [ComicsPAP 会议记录](https://portalrecerca.uab.cat/ca/publications/comicspap-understanding-comic-strips-by-picking-the-correct-panel/)。
- 网页索引有覆盖和更新时间限制。未完整覆盖日中语言论文、付费全文及竞赛报告，未进行双人独立筛选。本次没查到相同设计只能用于提出候选研究空缺，投稿前需再次检索。

## 2. 最直接的对照

| 工作 | 可核对的设置与发现 | 对当前项目的约束 |
|---|---|---|
| [StripCipher，§6、表 5/7](https://aclanthology.org/2025.findings-emnlp.342.pdf) | 无对白漫画，890 个重排样本，平均 4.08 格。790 个训练故事各打乱四次，100 个留出。Qwen2-VL-7B 生成式指标从 6% 到 31%，选择式从 31% 到 38%。LLaVA-1.6-7B 生成式从 3% 到 2%。加故事含义提示也做过。 | 已覆盖无对白、多排列数据增强、7B 微调、语义提示。模型版本与本项目不同。没有隔离多排列增强的净效应。 |
| [CHROMIC，§3.3.2、表 5](https://aclanthology.org/2026.eacl-long.205.pdf) | 日漫与西方漫画。分镜任务选择至多四格的页面，打散拼接，预测完整排列。另有给定图像的描述重排和叙事问答。 | 完整排序及跨风格已有人做。图像输入可能仍含可读文字。表 8 的人类顺序结果属于描述重排。表 9 对描述重排做过纯文字和遮对白消融。 |
| [ComicVQA，表 2–5、图 4](https://aclanthology.org/2026.findings-acl.1268.pdf) | 四个候选排列中选一个，随机 25%，Qwen2.5-VL-7B 26.8%，人类 88%。已有局部交换、两格诊断和错题归因。在抽取的 100 个 Gemini-Flash-2.5 错误中，5% 归为歧义。 | 这个 5% 是特定模型错题中的比例。无法用于估计自由排序时全部题目的歧义率。新工作应覆盖答对题、独立盲标和同题干预。 |
| [PixelHumor，§5.5、表 8](https://aclanthology.org/2025.findings-emnlp.755.pdf) | 给网络漫画格随机编号，测视觉顺序和文本顺序。论文还分析模型对常规阅读方向和编号的依赖。 | 需把阅读原版面、编号映射、去掉版面后的顺序推断分开。 |
| [AI4VA-FG，§3、表 5](https://arxiv.org/pdf/2511.06490) | 其 Panel Reordering 是给缺格选位置，二选一。Qwen2.5-VL-7B 基线 50.00%，最终答案 SFT 47.02%，推理 SFT 49.21%，普通 RL 47.62%。对白排序用推理 SFT 从 54.76% 到 69.05%。 | 成绩说明该数据及设置下能力迁移有限。区域 RL 没有在这两项排序上评测。不能用它证明 7B 完整排序学不会。 |
| [MangaUB，Next Panel Inference](https://arxiv.org/pdf/2407.19034) | 选择完整的四格故事，给出前三格，在三个候选中选择下一格。作者明确提到随机抽取的连续格可能关联较弱。 | 构建一个控制文本量和场景边界的短篇与截取片段对照。 |
| [TempVS](https://aclanthology.org/2025.findings-acl.1248/) | 在通用视觉故事上同时测事件关系、句子与图像排序，以及相应的基础定位。 | 感知与排序分开测已有先例。可报告人物或动作识别正确时仍然排错多少。 |

还有一个[同基模工程仓库](https://github.com/SiyuanChenToDo/Reading-Between-the-Panels-Structured-Multimodal-Reasoning-for-Comic-Narrative-Understanding)。其 CCAC2025 验证集自报单图 LoRA 33.26%，完整方案 57.14%。完整方案含单格图、多项结构监督和对比学习。当前仅核实仓库说明，未独立复现或确认论文发表。

### 三个经常混淆的目标

1. **原作呈现顺序**。按原页的阅读规则，作者先让读者看到什么。标注组应查看原页，核对裁切、页序、对白归属和阅读方向。
2. **事件发生时间**。闪回、反应先行、悬念揭示会让两种顺序不同。以作者读序给事件时间打分会产生系统偏差。
3. **读者从题面能确定的顺序**。独立读者只看乱序题图，可能同时接受多个叙事解释。读者分歧是筛查信号，不能自动作为歧义真值。

## 3. 用项目已有数据预查

输入为 [MangaZero v2 来源记录](../../Mangazero/output/chapter_context_4panel_distill_v2/local/provenance.jsonl)、[原作参考序列](../../Mangazero/output/chapter_context_4panel_distill_v2/local/test_answers.jsonl) 和 [6.2astra 预测](../../Mangazero/output/mangazero_6.2astra_s_answers/closed_model_answers.json)。100 题中 79 题与原作标签一致，源于同一作品的 5 章、17 张拼接图。属于已看过结果的探索集。

将题面编号映射到原始 panel ID，按 GT 先后顺序形成 6 对，每对记录模型是否给出相同方向。600 次比较对应 433 个不同的原始分镜对，147 对在至少两道题出现。逐对等权统计如下。

| 重复对上的预测 | 对数 | 例子或处理 |
|---|---:|---|
| 所有窗口均与原作标签一致 | 131 | 正确样本也要抽查，识别模板与偶然猜中 |
| 所有窗口均与原作标签相反 | 6 | MZE0048 / MZE0055 都将 013 排在 012 之前。先查原页，再看人类能否接受两种解释 |
| 不同窗口给出相反判断 | 10 | MZE0003 / MZE0027 共享来源 617 的 012 与 000。检查新增线索、相对输入顺序和无关干扰 |

[审核表](../experiments/mangazero_pair_audit_pilot.csv)中每行是一对原始分镜。各题号、题面标签、模型是否吻合依次按竖线对应。标签 4>3 表示原作先出现的格在题面编号 4，后出现的格编号 3。最后一列标记该对的输入相对位置是否曾反转。含答案及模型结果，**只供研究者复核，不可发给盲标者**。

137/147 的一致包含六对稳定的反向判断。考虑到强模型本来就有很高的单次准确率，还需要比较同一题重复调用的波动和按题目难度匹配的参照。当前多个因素同时变化，不能归因于上下文，也不能据此确认 21 道错题都是歧义。COMIX 的旧测试包、MangaZero 的旧版本和新版本不能混算，参见[历史标签审计](../../Mangazero/output/cross_page_label_audit.md)。

[早期分镜对实验建议与投稿计划](../archive/early_experiment_plans/pair_pilot.md)已归档。

## 4. 扩展阅读地图

下方按问题归类。可筛选的 CSV 另附每篇工作的项目启示，适合按实验方案交叉查找。

### 分镜排序

- [StripCipher · Beyond Single Frames: Can LMMs Comprehend Implicit Narratives in Comic Strip?](https://aclanthology.org/2025.findings-emnlp.342/)（Findings of EMNLP 2025）。无对白漫画，890 条重排样本。含生成式、选择式、分镜预测和隐含语义理解。
- [CHROMIC: Chronological Reasoning Across Multi-Panel Comics](https://aclanthology.org/2026.eacl-long.205/)（EACL 2026）。日漫和西方漫画，分镜乱序拼图、描述重排与叙事选择问答。分镜任务筛选最多四格的页面。
- [ComicVQA: A Benchmark for Visual Reasoning in Multimodal LLMs](https://aclanthology.org/2026.findings-acl.1268/)（Findings of ACL 2026）。缺格预测、四格顺序四选一、两格和四格局部交换、人工错误归因。
- [PixelHumor · Humor in Pixels: Benchmarking Large Multimodal Models Understanding of Online Comics](https://aclanthology.org/2025.findings-emnlp.755/)（Findings of EMNLP 2025）。全库 2,800 条网络漫画，含幽默理解。第 5.5 节随机给格子编号，评估读序和对白顺序。

### 局部顺序

- [AI4VA-FG · Zooming into Comics: Region-Aware RL Improves Fine-Grained Comic Understanding in Vision-Language Models](https://arxiv.org/abs/2511.06490)（arXiv 2025）。分镜任务是给缺格选插入位置，另有对白顺序、动作、人物识别。
- [COMICS · The Amazing Mysteries of the Gutter: Drawing Inferences Between Panels in Comic Book Narratives](https://arxiv.org/abs/1611.05118)（CVPR 2017）。跨格推断经典工作，图像、文本完形与说话者关联。
- [MangaUB: A Manga Understanding Benchmark for Large Multimodal Models](https://arxiv.org/abs/2407.19034)（IEEE MultiMedia 2025）。人工筛选四格短篇。给前三格，从三项中选下一格，另有单格理解与定位。
- [ComicsPAP: Understanding Comic Strips by Picking the Correct Panel](https://arxiv.org/abs/2503.08561)（ICDAR 2025）。十万级样本，五种补格任务，包含小模型适配。

### 诊断与推理

- [TempVS · Burn After Reading: Do Multimodal Large Language Models Truly Capture Order of Events in Image Sequences?](https://aclanthology.org/2025.findings-acl.1248/)（Findings of ACL 2025）。通用视觉叙事。时间关系、文本排序、图像排序，配套基础定位测试。
- [MangaVQA and MangaLMM: A Benchmark and Specialized Model for Multimodal Manga Understanding](https://aclanthology.org/2026.findings-eacl.284/)（Findings of EACL 2026）。MangaOCR、526 条人工问答及 Qwen2.5-VL 专项模型。
- [Re:Verse – Can Your VLM Read a Manga?](https://arxiv.org/abs/2508.08508)（ICCV Workshop 2025）。从连续漫画和叙事文本考察跨格因果、角色连贯与故事理解。
- [Towards Faithful Reasoning in Comics for Small MLLMs](https://arxiv.org/abs/2601.02991)（arXiv 2026）。小模型漫画问答，模块化推理和结构化奖励的 GRPO。
- [Semantic Similarity is a Spurious Measure of Comic Understanding](https://arxiv.org/abs/2603.01950)（arXiv 2026）。分析生成式漫画解读的幻觉和语义相似度评分问题。
- [Thinking with Comics: Enhancing Multimodal Reasoning through Structured Visual Storytelling](https://arxiv.org/abs/2602.02453)（arXiv 2026）。将漫画作为表达其他推理任务的中间媒介。
- [YesBut · Cracking the Code of Juxtaposition: Can AI Models Understand the Humorous Contradictions](https://arxiv.org/abs/2405.19088)（arXiv 2024）。两格画面通过并置产生幽默矛盾。

### 数据与解析

- [CoMix: A Comprehensive Benchmark for Multi-Task Comic Understanding](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fe79898dcf078ec54b6feeea10ebb751-Abstract-Datasets_and_Benchmarks_Track.html)（NeurIPS Datasets and Benchmarks 2024）。多风格、面向元素定位、人物辨认与对话关联的综合评测。
- [The Manga Whisperer: Automatically Generating Transcriptions for Comics](https://openaccess.thecvf.com/content/CVPR2024/papers/Sachdeva_The_Manga_Whisperer_Automatically_Generating_Transcriptions_for_Comics_CVPR_2024_paper.pdf)（CVPR 2024）。Magi，分镜、人物、文本与读序转录。
- [From Panels to Prose: Generating Literary Narratives from Comics](https://openaccess.thecvf.com/content/ICCV2025/papers/Sachdeva_From_Panels_to_Prose_Generating_Literary_Narratives_from_Comics_ICCV_2025_paper.pdf)（ICCV 2025）。Magi v3，从漫画解析到跨格故事文本。
- [Manga109Dialog: A Large-scale Dialogue Dataset for Comics Speaker Detection](https://doi.org/10.1109/ICME57554.2024.10687709)（ICME 2024）。关联角色和台词。
- [Zero-shot character identification and speaker prediction in comics via iterative multimodal fusion](https://doi.org/10.1145/3664647.3681659)（ACM MM 2024）。迭代多模态融合，判断人物身份和说话者。
- [Manga109-v2026: Revisiting Manga109 Annotations for Modern Manga Understanding](https://arxiv.org/abs/2605.21182)（arXiv 2026）。纠正约 2.9 万条对白标注，涉及漏标、转写和分割。
- [ComicScene154: A Scene Dataset for Comic Analysis](https://arxiv.org/abs/2508.16190)（arXiv 2025）。漫画场景层级标注。
- [Manga Page Parser: Comprehensive Visual Parsing through Local Story Understanding](https://arxiv.org/abs/2611.34006)（arXiv 2026）。联合局部故事解析、人物聚类、说话者及角色绑定，用于后续故事问答。

### 其他应用

- [ComiCap: A VLMs pipeline for dense captioning of Comic Panels](https://arxiv.org/abs/2409.16159)（arXiv 2024）。对单格生成细粒度描述并评估属性保留。
- [Context-Informed Machine Translation of Manga using Multimodal Large Language Models](https://aclanthology.org/2025.coling-main.232/)（COLING 2025）。多模态上下文用于漫画翻译。
- [M2C: Towards Automatic Multimodal Manga Complement](https://arxiv.org/abs/2310.17130)（arXiv 2023）。结合图文补全缺失漫画文本，覆盖两种语言。
- [COMSET · Multimodal Persona Based Generation of Comic Dialogs](https://aclanthology.org/2023.acl-long.791/)（ACL 2023）。结合角色人设和视觉内容生成对白，覆盖 13 部网络漫画的约 5.4 万则条漫。

### 基础研究

- [One missing piece in Vision and Language: A Survey on Comics Understanding](https://arxiv.org/abs/2409.09502)（arXiv 2024）。综述多层级漫画理解任务。
- [You’re a Good Structure, Charlie Brown: The Distribution of Narrative Categories in Comic Strips](https://pmc.ncbi.nlm.nih.gov/articles/PMC4159446/)（Cognitive Science 2014）。让人类重排、删除分镜，研究不同叙事角色对片段结构的影响。
- [The architecture of visual narrative comprehension: the interaction of narrative structure and page layout in understanding comics](https://pmc.ncbi.nlm.nih.gov/articles/PMC4076615/)（Frontiers in Psychology 2014）。区分叙事结构和页面布局。

### 工程参考

- [Reading Between the Panels: Structured Multimodal Reasoning for Comic Narrative Understanding](https://github.com/SiyuanChenToDo/Reading-Between-the-Panels-Structured-Multimodal-Reasoning-for-Comic-Narrative-Understanding)（作者仓库，论文发表未核实）。CCAC2025 验证集，拼图与单格、多项顺序监督、对比学习。
