# 历史设计索引

旧文档中的参数、路径和待办保留当时含义。复现实验前先核对[现行协议](../experiment_plan.md)和[模型入口](../../Solver/README.md)。四格 Order SFT 的生成目标见 [RQ1](../../experiment/RQ_1/README.md)。

| 主题 | 可查内容 |
|---|---|
| 早期拼图 | [3×3 DQN 流程、Agent 与边界条件](rl_jigsaw/RL_PIPELINE.md) · [自监督拼图调研](rl_jigsaw/self_supervised_jigsaw_solver.md) |
| 排序模型 | [排列分类](legacy_solvers/qwen_vl_solver_spec.md) · [自回归排序头](legacy_solvers/qwen_vl_autoregressive_solver_spec.md) · [并行排序头](legacy_solvers/qwen_vl_nonautoregressive_solver_spec.md) |
| 结构与调试 | [NAR 收敛排查](nar_convergence_analysis.md) · [向量专家](legacy_solvers/vector_expert_system_design.md) · [VLM 接口](legacy_solvers/vlm_ordering_solver_interface.md) |
| 早期方案 | [MangaZero 构建](early_experiment_plans/mangazero_panel_ordering_plan.md) · [OCR 翻译](early_experiment_plans/manga_ocr_translation_pipeline_design.md) · [遮罩接口](early_experiment_plans/mask_design.md) · [分镜对实验与投稿计划](early_experiment_plans/pair_pilot.md) |
