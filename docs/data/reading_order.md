# 阅读顺序与参考标签

| 数据 | 参考顺序来源 | 复核重点 |
|---|---|---|
| MangaZero 四格 v2 | [章节构建器](../../Mangazero/build_chapter_context_distill.py)记录 `physical_pages_xy_cut`，版本 2 | 先拆分物理页，再按日漫方向阅读。检查跨页窗口是否连续、有无重复页 |
| Manga109 | [MangaWhisper / Magi v1](manga109_manga_whisper_order.md)，版本 3 | XML 提供分镜框，阅读顺序由算法估计。旧版几何排序结果单列 |
| COMIX | [HF 构建器](../../comix/comix_pipeline.py)默认按几何顺序从左到右，支持切换方向或保留检测顺序 | 保存实际参数，抽查不规则版面 |
| COMICS | [本地构建器](../../comix/create_panel_ordering_dataset.py)采用官方画格编号 | 保留来源编号和 OCR CSV 对应关系 |

[早期 GT 审计](../experiments/reading_order_gt_audit.md)记录了问题、修复和验证边界。[Astra 难度分析](../experiments/astra_6_2_comic_benchmark_difficulty.md)中 MangaZero 第一版含已核实的参考键问题，不能代替 v2 结果。

## 复核顺序

1. 从原页核对阅读方向、页缝、物理页顺序与窗口成员。检查跨页窗口两侧是否确实相邻。
2. 依据[编号说明](dataset_schema.md)把答案映射回展示画格，确认图像、文本和目标排列一致。评测人类与模型时使用同一 GT 版本和展示条件。
3. 仅修正答案映射时可从保留的逐题输出重评。若窗口成员发生变化，应重建数据并重新评测，保留旧版文件与变更记录。
