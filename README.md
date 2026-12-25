# Text-jigsaw

Text-jigsaw 是研究文本拼图和漫画分镜阅读顺序的 Python 项目，包含数据构建、模型训练和评估脚本。原始数据、生成的数据集和模型权重需要自行获取或构建。以下命令从仓库根目录运行。

[研究文档导航](docs/README.md) · [当前进度](docs/research_todo.md) · [实验协议](docs/experiment_plan.md)

## 任务与入口

| 任务 | 输入与目标 | 入口 |
| --- | --- | --- |
| 统一漫画分镜排序 | 从乱序输入恢复全部分镜的阅读顺序。图像、对白和版面特征由所选模型使用。 | [训练](Solver/train.py)、[评估](Solver/test.py)、[求解器文档](Solver/README.md) |
| 章节上下文四格排序 | 根据章节摘要、四格图像及可用对白恢复全部四格的顺序。 | [章节上下文 SFT](Solver/README.md#mangazero-chapter-context-sft)、[Pairwise](Solver/README.md#mangazero-pairwise-order-and-adjacency)、[Fast–Slow](Solver/fast_slow/README.md) |
| 3×3 文本拼图 | 固定中心块，由 DQN 交换外围图块来恢复页面。 | [训练](Solver/train_rl.py)、[RL 流程](docs/archive/rl_jigsaw/RL_PIPELINE.md) |

[实验目录](experiment/README.md) 包含模型对比、画风配比、输入模态、提示策略和首格分类。分镜标注可以通过[离线审阅工具](Solver/README.md#inspect-ordering-labels)检查，也可以运行[人工评测](Solver/README.md#human-benchmark)。

## 数据构建

| 数据 | 入口 |
| --- | --- |
| MangaZero | [下载页图与标注](Mangazero/download_raw.py)、[从本地原始数据构建](Mangazero/build_dataset.py)、[下载与构建一体化](Mangazero/main.py) |
| Manga109 | [从图像和 XML 构建排序数据](Manga109/create_ordering.py)、[阅读顺序算法与标签说明](docs/data/manga109_manga_whisper_order.md) |
| COMIX（Hugging Face） | [下载](comix/download_raw.py)、[离线构建](comix/build_ordering_dataset.py)、[一体化入口](comix/stream_comix.py) |
| COMICS（原始分镜与 OCR CSV） | [从本地官方数据构建](comix/create_panel_ordering_dataset.py) |
| Comic strips（短条漫） | [下载、裁剪与排序数据构建](strip/README.md) |
| 3×3 文本拼图 | [从文本与字体合成](Data/DataGenerator.py)、[下载历史报纸与 ALTO OCR](newspaper_navigator/create_ocr_dataset.py)、[切分报纸页面](newspaper_navigator/create_jigsaw_ocr_dataset.py) |

普通分镜排序构建器生成 `sample.json`、分镜图片和 JSONL 清单。共享加载器从 `train.jsonl`、`val.jsonl`、`test.jsonl` 或带 `split` 字段的合并清单读取。每个样本的 `target_order` 按阅读顺序列出输入槽位。训练时同步打乱所有分镜和对应特征，评测时使用数据集保存的展示顺序。不同构建器的划分粒度各有差异，可以用[划分泄漏检查脚本](scripts/check_split_leakage.py)核对。见[字段说明](docs/data/dataset_schema.md)。

章节上下文四格数据使用自己的图片、提示词和清单。数据生成阶段、版本和答案文件见[章节上下文数据说明](Data/README_chapter_context.md)。

分开运行 MangaZero 的下载和构建时，给两条命令传入同一个原始数据目录。下面的路径也供章节上下文构建器读取。

```sh
python -m Mangazero.download_raw --raw-dir Mangazero/raw --max-pages 100
python -m Mangazero.build_dataset --raw-dir Mangazero/raw --output-dir Mangazero/ordering_dataset --panel-count 6 --disable-ocr
```

COMICS 构建器需要官方原始分镜、OCR CSV 和广告页清单。将文件放到示例位置，或将相应参数改为实际路径。

```sh
python -m comix.create_panel_ordering_dataset --panels-dir third_party/comics/data/raw_panel_images --ocr-csv third_party/comics/data/COMICS_ocr_file.csv --ad-pages third_party/comics/data/predadpages.txt --output-dir Data/comics/6panel-ordering --panel-count 6 --puzzle-num 500
```

## 从本地 COMIX 数据训练

如果尚未准备本地 COMIX 原始页图和标注，先运行下载命令。构建命令显式指定六格和输出目录，以便与训练和评估命令配套。

```sh
python -m comix.download_raw --max-pages 100 --raw-dir Data/comix/raw
python -m comix.build_ordering_dataset --raw-dir Data/comix/raw --output-dir Data/comix/6panel-ordering --panel-count 6 --puzzle-num 500 --disable-ocr
python -m Solver.train --dataset-dir Data/comix/6panel-ordering
python -m Solver.test --dataset-dir Data/comix/6panel-ordering --checkpoint Solver/checkpoints/qwen_vl_nonautoregressive/best.pt --split test
```

下载和构建数量是示例上限，实际样本量取决于可用页图和窗口。构建完成后查看输出目录中的 `meta.json`，确认各划分实际产出的数量。`--disable-ocr` 可以跳过 PaddleOCR。已有原始数据时可以直接构建。

训练读取 [train.json](config/Solver/train.json)，当前默认使用 `qwen_vl_nonautoregressive`、六格、10 个 epoch、batch size 4 和 8 步梯度累积。测试从 checkpoint 恢复模型架构和图像尺寸。[CLI 配置规则](config/README.md)和[模型选项](Solver/README.md#train-and-test)提供覆盖参数、恢复训练和回归测试示例。

## 依赖

- 分镜数据构建主要使用 Pillow、NumPy 和 NetworkX。从 Hugging Face 下载时使用 `datasets`，启用 OCR 时安装 PaddleOCR。Manga109 的排序依赖见 [requirements-ordering.txt](Manga109/requirements-ordering.txt)。
- 求解器主要使用 PyTorch、torchvision 和 Pillow。Qwen-VL 路线还依赖 Transformers，LoRA 和 4-bit 量化分别依赖 PEFT 和 bitsandbytes。Made2Order 另需本地上游代码及 `einops`，安装位置见[求解器说明](Solver/README.md#available-solvers)。
- 合成文本拼图还使用 OpenCV 和 PyEnchant。按所用入口安装依赖，并用 `--help` 查看参数。
