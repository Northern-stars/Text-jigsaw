# 漫画理解与多模态模型调研 | 2026-12-13

本项目面向长篇漫画截取窗口的原作读序恢复。建议将研究问题收窄为 **当人和模型看到同一对分镜时，哪些证据足以恢复作者给出的先后关系？改变题面之后，哪些判断应该稳定，哪些可以合理改变？**

[可筛选文献表](comic_literature_2026.csv) · [MangaZero v2 重复分镜对审核表](mangazero_pair_audit_pilot.csv) · [既有实验规划](lvlm_panel_reordering_intervention_proposal.md)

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

输入为 [MangaZero v2 来源记录](../Mangazero/output/chapter_context_4panel_distill_v2/local/provenance.jsonl)、[原作参考序列](../Mangazero/output/chapter_context_4panel_distill_v2/local/test_answers.jsonl) 和 [Astra 6.2 S 预测](../Mangazero/output/mangazero_6.2astra_s_answers/closed_model_answers.json)。100 题中 79 题与原作标签一致，源于同一作品的 5 章、17 张拼接图。属于已看过结果的探索集。

将题面编号映射到原始 panel ID，按 GT 先后顺序形成 6 对，每对记录模型是否给出相同方向。600 次比较对应 433 个不同的原始分镜对，147 对在至少两道题出现。逐对等权统计如下。

| 重复对上的预测 | 对数 | 例子或处理 |
|---|---:|---|
| 所有窗口均与原作标签一致 | 131 | 正确样本也要抽查，识别模板与偶然猜中 |
| 所有窗口均与原作标签相反 | 6 | MZE0048 / MZE0055 都将 013 排在 012 之前。先查原页，再看人类能否接受两种解释 |
| 不同窗口给出相反判断 | 10 | MZE0003 / MZE0027 共享来源 617 的 012 与 000。检查新增线索、相对输入顺序和无关干扰 |

[审核表](mangazero_pair_audit_pilot.csv)中每行是一对原始分镜。各题号、题面标签、模型是否吻合依次按竖线对应。标签 4>3 表示原作先出现的格在题面编号 4，后出现的格编号 3。最后一列标记该对的输入相对位置是否曾反转。含答案及模型结果，**只供研究者复核，不可发给盲标者**。

137/147 的一致包含六对稳定的反向判断。考虑到强模型本来就有很高的单次准确率，还需要比较同一题重复调用的波动和按题目难度匹配的参照。当前多个因素同时变化，不能归因于上下文，也不能据此确认 21 道错题都是歧义。COMIX 的旧测试包、MangaZero 的旧版本和新版本不能混算，参见[历史标签审计](../Mangazero/output/cross_page_label_audit.md)。

## 4. 推荐实验 | 相同分镜在不同证据下的顺序判断

**标题草案** When Is Comic Panel Order Recoverable? Human Agreement and Context Sensitivity in Multimodal Narrative Reasoning

**单位** 先抽来源故事，再从中取连续五格 A B C D E，锚定中间 B、C 或 C、D。每个锚点至少有 ABCD 与 BCDE 两道等长题。只移动窗口时，目标对的原作方向固定。对两个窗口把目标对放在相同输入槽位，保留共享三格的题面位置，第四个槽位更换一格。这样可以把上下文替换和输入打乱分开。长篇截取的题目不需要具备独立的起承转合。

| 操作 | 控制条件 | 观察量 |
|---|---|---|
| 同一输入重跑 | 完全相同的输入，独立会话，保留解码配置 | 测非确定性，给后续翻转率提供参照 |
| 交换展示位置 | 内容固定，用原始 ID 还原预测，平衡数字与位置 | 测输入排列稳定性。另做只改标签的子集，分离数字绑定 |
| 替换窗口边缘 | 共享三格，固定编号，保持长度与章节摘要 | 测 B、C 的方向是否随证据变化 |
| 补充上下文 | 固定四格目标和输出，另附一格前文、后文或同章无关图，明确附图不参与排序 | 验证相关证据能否消除歧义，用无关图控制额外图像量 |
| 去掉一种模态 | 完整图文、仅对白、遮字画面。章节摘要在主对照都去除，另设单独加回条件 | 检查定位、动作和对话子集差异。遮字须覆盖格内文字和格下 OCR，抽查遮挡损伤 |

**先做哪部分** 先完成前三行，再选第四行或第五行中的一项。自然窗口中的替换可能改变很多线索，不能单凭模型改判断言它利用了因果信息。

### 人类标注

- 原页组双人核对原作顺序、裁切和页序，歧义版面另列。作答组看模型同款乱序题，不能看原图、模型结果或参考答案。先自由排序，再问目标对是否可以交换、理由及置信度。相同内容的不同版本分配给不同人，记录语言能力和漫画熟悉度。
- 每条件每题试行 5 位读者。4/5、5/5 分别做敏感性分析。人类若高度一致却与原作相反，单列作为叙事偏好或参考键复核对象。将歧义候选以匿名、顺序随机的替代排列交给另一组人独立判定可接受性。
- 先从新作品随机取 60 组五格片段，每组两种窗口，每窗口 5 人，合计 600 次整题判断。用试点估计分歧率、每题成本和作品内相关性，再定正式规模。旧错题适合调试，不用它们估计总体歧义率。

### 分数与统计

- 保留原作 Exact、6 对先后准确率和 3 条有向邻接 F1。输出无效单独报比例，同时给全量与合法输出子集分数。未校准的单个 7B、跨集合的强弱模型差距都不足以推出参数规模效应。
- 逐对计算同向读者占比 p。模型选正向得 p，选反向得 1−p。该分数是与随机读者的期望一致率，不能代表整条排列可接受。人类自身基准用留一法。单独报告经过复核的整序列替代答案接受率。
- 同一内容只改输入顺序时统计方向翻转率。换窗口时报告两次都对、两次都错、错转对、对转错。对上下文改变的主分析，按读者在两种条件下共识稳定、共识增强、共识减弱或分歧持续分组。比较模型改判与读者分布变化是否同向。可先由一组读者定分组，再用独立组评估，减少循环论证。
- 样本单位是作品、章节和来源片段。同一来源的所有窗口与置换留在同一划分。使用配对差、按作品聚类的 bootstrap 区间及单作品结果。作品少时仅作探索。新测试集冻结后统一题面、提示、输入限制和解码，按题独立会话，不让同批重叠题互相提示。

### 可证伪的结果

| 发现 | 合理的结论与下一步 |
|---|---|
| 读者在不同窗口都高度一致，模型却频繁翻转 | 先排除输入重排不稳定与格式问题，再定位具体动作、对白或转场线索 |
| 读者碰到多解，补充真实上下文后与原作更一致，模型没有改善 | 验证视觉或语言证据整合是否受限 |
| 模型与人高度一致但偏离原作 | 测量单参考键对可接受排列的误罚，保留还原原作这个独立目标 |
| 强模型和人类都稳定且准确 | 诚实报告当前条件下接近饱和。研究需要多少证据就足以达到该水平，避免按强模型错误反向筛题 |

### 训练预算可选项

若保留一个小模型实验，固定相同的训练窗口与总曝光次数，一组对每个窗口重复展示同一排列四次，另一组展示四个不同排列。两组统一基模、步数、图像预算和评测集，至少复核多个种子及未见作品。若只改善编号稳定性却未改善内容排序，也是一条可解释的发现。这个实验比把 StripCipher 的整体增益解释为打乱增强的效果更严谨。

## 5. 截稿倒排与发布

按项目 2027 年 4 月交稿目标规划。[2027 官网](https://2027.acmmm.org/)在本次检索可见页面尚未列出完整 Dataset Track 细则。参考 [2026 Dataset Track](https://2026.acmmm.org/site/call-datasets.html) 的开放、许可、可复现性和评审时访问要求，勿直接套用其日期与篇幅。

- **12 月** 核对每一数据源的训练、外部模型调用和再分发条件，完成两组标注指南与可发布样例。特别注意 [Manga109 数据条款](https://huggingface.co/datasets/hal-utokyo/Manga109) 限制向第三方转发数据，学术使用不等于授权公开发布裁图。优先建立有明确许可的公开核心集。受限来源另行核实可否公开索引、标注与重建脚本，勿预设这能满足赛道要求。
- **1 月** 完成盲标试点，冻结主要指标和正式测试作品。若几乎没有读者分歧，把主问题收窄为输入稳定性和条件鲁棒性。若原页错误较多，先修数据。
- **2 月** 同一测试集运行至少两个模型系列，含同系列不同规模和强模型，完成条件干预与无关上下文对照。授权不允许外发的素材只跑允许的评测。
- **3 月** 复核人类及模型分歧、聚类区间和复现包，完成论文。训练仅作补充。4 月预留投稿检查时间。

## 6. 扩展阅读地图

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
