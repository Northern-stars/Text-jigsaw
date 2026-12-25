# 漫画分镜排序研究

当前任务是从打乱的分镜恢复全部画格的原作阅读顺序。**先看[研究进度](research_todo.md)，再按[实验协议](experiment_plan.md)选择数据、权重和评测口径。** 当前优先完成四格 Qwen 的训练规模曲线。

| 想了解什么 | 从哪里开始 | 维护方式 |
|---|---|---|
| 为什么做这四项研究 | [研究问题与假设](research_proposal.md) · [正式提案](FYP_Research_proposal.pdf) | 研究问题改变时修订说明，保留原提案 |
| 如何设计对照 | [实验协议](experiment_plan.md) | 记录划分、预算、选模与统计方法 |
| 接下来做什么 | [研究任务清单](research_todo.md) | 在此更新优先级、进度和验收项 |
| 哪些结果有原始证据 | [2026-12-25 远端核查](experiments/experiment_audit_2026-12-25.md) | 复核后按日期追加记录，注明训练期或独立重评 |
| 如何执行 | [RQ1 规模](../experiment/RQ_1/README.md) · [RQ2 风格](../experiment/RQ_2/README.md) · [RQ3 模态](../experiment/RQ_3/README.md) · [RQ4 提示](../experiment/RQ_4/README.md) | 命令及依赖随代码维护 |

## 数据与复核

- 构建前阅读[数据流程](data/dataset_pipeline.md)、[字段和编号](data/dataset_schema.md)、[阅读顺序与标签版本](data/reading_order.md)及[遮字与 OCR](data/masking_and_ocr.md)。
- 核对结果时区分[旧版 GT 审计](experiments/reading_order_gt_audit.md)、[Astra 三套测试包](experiments/astra_6_2_comic_benchmark_difficulty.md)和当前 MangaZero v2。部分图像链接依赖本地数据目录。
- 查看[同题重排](experiments/rq4_permutation_30/README.md)、[多标签转场初标](experiments/mangazero_transitions/README.md)、[整图背景消融](interim%20report/astra_context_audit.html)及[输入扰动案例](interim%20report/MZV0015_controls.html)。含答案的复核材料不能直接用于盲审。

## 写作和扩展研究

[文献综述](literature/comic_narrative_literature_review.md)和[文献表](literature/comic_literature_2026.csv)用于研究背景。[Fast–Slow](extensions/fast_slow_rgot.md)和 [RCoT](extensions/RCoT.md) 是扩展方案。

[中期报告](interim%20report/thesis.pdf)与[历史周计划](interim%20report/interim_report_week_plan.md)记录当时的设计。第六章的固定步数方案已由当前 RQ1 协议替代。报告的[编译说明](interim%20report/README.md)和[历史设计索引](archive/README.md)分别列出可复现入口。
