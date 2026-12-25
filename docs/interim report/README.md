# COMP3050 中期报告

[正式报告](thesis.pdf) · [任务书](2627-FYP-Interim_Report_Issue_Sheet.pdf) · [评分标准](FYP-Interim-Report-Rubric.pdf) · [历史周计划](interim_report_week_plan.md)

第六章记录当时的后续设想。现在按[实验协议](../experiment_plan.md)执行，进度见[任务清单](../research_todo.md)。

## 编译

在本目录运行下列命令，输出到独立目录以保留原提交文件。需要 TeX Live、latexmk 和 BibTeX。

```sh
latexmk -pdf -outdir=build thesis.tex chapters_preview.tex literature_review.tex
```

- `thesis.tex` 生成完整报告，`chapters_preview.tex` 预览正文与附录，`literature_review.tex` 单独编译第二章并附示例图。
- 三个入口共用 `thesis.preamble.tex`、`body/` 和 `bibliography/bibliography.bib`。历史预览 PDF 保留原样，最新预览请取编译输出。
- `images/` 包含图表、绘图代码和输入。转场图读取[多标签复核表](../experiments/mangazero_transitions/unique_pairs_multi.csv)。
