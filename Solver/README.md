# Comic panel ordering solvers

Comic ordering now has two entry points: `Solver/train.py` and `Solver/test.py`.
Select the model with `--solver`; the puzzle and epoch runner do not select
model-specific losses or decoding algorithms.

## Structure

- `puzzle.py`: shared endpoint task, synchronized shuffling, dispatch and metrics.
- `data/panel_ordering_dataset.py`: shared dataset reader, split manifests and collate.
- `solvers/`: registry and solver-owned `training_loss`, `predict`, training
  augmentation and checkpoint policies; `agent/` contains the model architectures.
- `runtime.py`: one gradient-accumulation loop, evaluation and checkpoint IO.
- `cli.py`, `train.py`, `test.py`: shared command-line configuration and entry points.
- `utils.py`: compatibility helpers used by research experiments.

The separate `train_rl.py` implements the spatial text-jigsaw DQN task.
Files named `test_*` are regression tests. The chapter-context SFT, Pairwise,
and [Fast–Slow](fast_slow/README.md) four-panel experiments have their own
entry points and order all four panels by default.

## MangaZero Chapter-Context SFT

`train_qwen_vl_chapter_context.py` fine-tunes Qwen2.5-VL-7B-Instruct on
`train.jsonl` and `validation.jsonl`. The default path is
`Mangazero/output/chapter_context_4panel_distill`. Pass `--dataset-dir` to
train on v2. See the [dataset build instructions](../Data/README_chapter_context.md#mangazero-v2).
The PNG and the dataset's `prompt.txt` make up the user turn. Qwen generates
`{"order":[4,1,3,2]}` with all four displayed labels. SFT computes the loss on
the assistant JSON and its end token.

Run from the repository root with one visible CUDA GPU. The default uses
4-bit NF4 QLoRA, an image budget of 512 visual tokens, and gradient accumulation
over eight examples. The runner was smoke-tested with Transformers 4.57.6,
PEFT 0.19.1, Accelerate 1.14.0, and bitsandbytes 0.50.2. Use
`--model-name PATH --local-files-only` for a downloaded base model.

```sh
python -m Solver.train_qwen_vl_chapter_context --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 --eval-before-training
```

The command evaluates the base model, trains for three epochs, and evaluates
generated answers after each epoch. It writes raw predictions, metric history,
resumable checkpoints and `best_adapter/` to
`Solver/checkpoints/qwen_vl_7b_chapter_context/`. Validation reports exact
match, pairwise accuracy, position accuracy and the valid-order rate.
Invalid answers score zero. The highest validation exact match selects the
exported adapter.

```sh
python -m Solver.train_qwen_vl_chapter_context --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 --max-steps 1 --grad-accum-steps 1 --train-limit 2 --validation-limit 2 --save-dir Solver/checkpoints/qwen_vl_7b_chapter_context_smoke
python -m Solver.train_qwen_vl_chapter_context --dataset-dir Mangazero/output/chapter_context_4panel_distill_v2 --eval-only --adapter Solver/checkpoints/qwen_vl_7b_chapter_context/best_adapter --save-dir Solver/checkpoints/qwen_vl_7b_chapter_context_eval
```

To resume, pass `--resume-from-checkpoint` with a `checkpoint-*` directory
from the training run and reuse its data and training settings. The validation
answer file is used only for local scoring.

### Numbered panel crops and Sinkhorn ablation

Use `--panel-crops` to append four individually numbered panel images to the
existing composite, using the matching rows and panel paths in
`pairwise_assets.jsonl`. The same train and validation manifests supply the
puzzles and the JSON targets. The image budget `--max-image-tokens` applies to
each image, including the composite. Prepare the sidecar with
`python -m Solver.prepare_qwen_vl_pairwise_data` if it is missing.

With `--panel-crops --sinkhorn-loss-weight 0.01`, a shared linear head maps
each crop's mean final decoder state to four position scores. The auxiliary
cross-entropy uses a 4×4 log-Sinkhorn assignment and the reference positions
of the displayed panels. Trainer logs the unweighted `sinkhorn_loss` separately.
To compare the two arms, keep the data and training arguments identical and
use `--sinkhorn-loss-weight 0` for the crop-only arm. Both score the same
generated JSON at validation time. Pass `--panel-crops` when evaluating
either saved adapter with `--eval-only`.

## Binary Pairwise pilot with the five Scheme A images

Run from the repository root in the same Qwen2.5-VL environment. Use the same
v2 manifest, composite and four numbered panel files as the crop SFT above.
The chapter text and OCR are printed on the composite. The target pair is
marked X/Y on the crop labels and repeated in the question. The model
learns only which target comes first (answer token and EOS, no adjacency head).

```sh
python -m Solver.train_qwen_vl_pairwise_binary \
  --out Solver/checkpoints/qwen_vl_7b_binary_crops \
  --baseline-predictions Solver/checkpoints/qwen_vl_7b_chapter_context_crops/eval_predictions_step_752.jsonl \
  --epochs 4 --batch-size 1 --accum 16 --lr 1e-4 --max-image-tokens 512 --seed 42
```

For a warm start, add `--init-adapter Solver/checkpoints/qwen_vl_7b_chapter_context_crops/checkpoint-752`
and `--eval-before-training` to a new binary run. The adapter supplies the base
model identity, LoRA rank and trainable weights. The processor comes from the
base model with the requested image budget. The optimizer, schedule and step
counter start fresh. Step zero measures direct transfer to X/Y and is excluded
from best-checkpoint selection. Keep the original Scheme A checkpoint.

Use a fresh output directory. The default split has 3000 training puzzles.
Each puzzle supplies one pair per epoch, shuffled without replacement in
six-epoch cycles with randomized X/Y assignment. A quick pipeline check can
use `--train-limit 2 --validation-limit 1 --epochs 1 --accum 2`.
Each epoch scores all six pairs of every validation puzzle using X/Y next-token
logits. The optional baseline file must contain one valid order per validation
ID, even when a validation limit is used. It only stratifies metrics and is
never supplied to the model. Use the same baseline across all epochs.

`metrics.jsonl` records pair_accuracy, Brier score, X rate and ties.
With the baseline, fast_wrong_accuracy and fast_correct_accuracy are
conditional on the baseline's decision for that **pair**. fixed_pairs and
broken_pairs count potential changes before global decoding. See
`pair_predictions_step_*.jsonl` for each probability and target.
`adapter/` exports the best validation pair_accuracy. Recheck it with reversed
X/Y assignments and averaged, sign-aligned log odds using a separate output:

```sh
python -m Solver.train_qwen_vl_pairwise_binary --eval-only --bidirectional \
  --adapter Solver/checkpoints/qwen_vl_7b_binary_crops/adapter \
  --baseline-predictions Solver/checkpoints/qwen_vl_7b_chapter_context_crops/eval_predictions_step_752.jsonl \
  --out Solver/checkpoints/qwen_vl_7b_binary_crops_swap
```

This pilot measures full-context precedence. The [Fast–Slow experiment](fast_slow/README.md)
uses separate training roles and two/three-image local questions. Do not reuse
an adapter trained on all 3000 puzzles to generate held-out policy labels.

## MangaZero Pairwise Order and Adjacency

`prepare_qwen_vl_pairwise_data.py` reads the existing chapter-context v2 split,
MangaZero annotations and OCR cache. The default dataset is
`Mangazero/output/chapter_context_4panel_distill_v2`. It exports four individual panel crops and
one row of OCR and image paths per puzzle in `pairwise_assets.jsonl`. Train
references come from `train.jsonl`. Validation and test references come from
`local/` for scoring.

Every Qwen query receives an English prompt with the chapter synopsis, four
individual panel images, and each panel's OCR grouped by speech balloon where
annotations are available. Each of the six queries asks about one panel pair.
The prompt marks the queried panels X and Y beside their images. Qwen's native
language model predicts one assistant token. The GT reading order determines
the supervised answer for each pair.

| Answer | Meaning |
| --- | --- |
| A | X immediately precedes Y |
| B | Y immediately precedes X |
| C | X precedes Y with at least one intervening panel |
| D | Y precedes X with at least one intervening panel |

SFT uses full-vocabulary next-token cross entropy at the assistant answer
position. Inference constrains that one text token to A/B/C/D and exports the
letter and its four-way distribution per pair. The decoder scores each of the
24 orders by summing the six implied answers' log probabilities. Validation
selects the epoch by exact match, then pairwise accuracy. This format requires
a freshly trained text-SFT adapter.

Run from the repository root with one visible CUDA GPU. Prepare the panel
crops and OCR sidecar once per dataset before training.

```sh
python -m Solver.prepare_qwen_vl_pairwise_data
python -m Solver.train_qwen_vl_pairwise
```

The defaults use 4-bit NF4 QLoRA, a 128-token image budget per panel, one
pairwise question per microbatch and gradient accumulation over eight
questions. Each epoch scores validation and writes a text-SFT adapter under
`Solver/checkpoints/qwen_vl_7b_pairwise_text_sft/`. For a short
pipeline run, pass `--train-limit 2 --validation-limit 2 --epochs 1` and a
separate `--save-dir`. For local model weights, pass
`--model-name /path/to/Qwen2.5-VL-7B-Instruct --local-files-only`.

Evaluate the selected adapter on the held-out test split:

```sh
python -m Solver.infer_qwen_vl_pairwise --adapter Solver/checkpoints/qwen_vl_7b_pairwise_text_sft/best/adapter --split test
```

The prediction JSONL and metrics are saved beside the adapter. Use `--no-labels`
to predict from `test.jsonl`, `pairwise_assets.jsonl`, and the panel crops alone.
For a task with a supplied opening panel, `--given-start LABEL` constrains the
decoder to that label. Pass `--model-name` if the saved base model path has moved.

## Puzzle contract

The GT opening panel is placed in input slot **0**, and the GT ending panel in
slot **K-1**. Only the **K-2 middle panels** are shuffled and predicted. All
modalities move together, including dialogue, layout features and provenance.
`target_order` is a sequence of input slots in reading order, not a vector of
per-slot ranks. Full target/prediction permutations retain both endpoints.

`panel_count` includes both given panels and must be at least 3. Images for all
panels remain available as context. Pointer and rank losses omit both endpoint
rows/columns; classifiers enumerate `(K-2)!` orders. Text generation emits only
middle panel IDs. Exact match, position and pairwise accuracy score only middle
panels; a single middle panel is a trivial puzzle with accuracy 1.

No dataset regeneration is needed: `load_panel_ordering_splits` enables endpoint
conditioning by default. The raw dataset reader still defaults to the original
indices, for first-panel studies. Pass `given_endpoints=True` when constructing
it directly for ordering. `data/given_start.py` retains compatibility imports for
first-only studies. The standard human benchmark and the RQ ordering code use
the same endpoint contract.

## Human benchmark

```sh
python -m Solver.human_benchmark --dataset-dir Data/comix/6panel-ordering --split test --num-questions 20 --output-dir output/human_benchmark --results-path output/human_benchmark/results.jsonl
```

Enter the displayed IDs of the middle panels in reading order. For six
panels, an example answer is `3 2 5 4`. The numbered endpoints are 1 and 6.
The JSONL uses task `order_middle_given_first_last` and records these fixed
IDs in `given_display_order`. Its `answer` and `reference_display_order`
contain the middle IDs.

Pass `--chapter-context-questions PATH` to run the four-panel variant.
Each question row needs `sequence_id`, `chapter_id`, `chapter_summary`, and
`displayed_input_indices` (a permutation of `0..3`). The IDs must match
four-panel samples in the selected dataset split. The participant orders all
four displayed panels, and the output task is `order_all_given_chapter_context`.

## Inspect ordering labels

Export an offline HTML review of the data/label pipeline (no model or GPU needed):

```sh
python Solver/audit_ordering_dataset.py --dataset-dir Data/comix/6panel-ordering --split train --num-samples 20 --seed 42 --output-dir output/comix_audit
```

Open `output/comix_audit/audit.html` in a browser. Each question shows the
given START/END, shuffled input and GT reading order, with dialogue, original
text, translations and descriptions when present. The images are exported from
the actual dataset tensors, at the same 224×224 default used by training.
Use `--image-width` / `--image-height` to match a different training run.
Each panel can also show its original padded image for checking lost detail;
`--no-original-images` omits these to reduce file size. All images are embedded,
so the HTML can be copied from a server and viewed offline.

Choose correct/incorrect/uncertain, optionally enter a corrected full order and
notes, then **export the review JSONL**. The page supports importing those
reviews to continue later; browser local storage is only a convenience. Panel
IDs and corrected orders use **zero-based input slots**, including both given
endpoints. A suggested correction may change the endpoints if their labels are
wrong. `solver dialog_text` is the field supplied by the shared loader;
other text fields are shown for auditing and may not be consumed by a solver.

The tool reuses the training loader, endpoint transform and synchronized
middle-panel shuffle. It draws questions without replacement from the requested
split and assigns a reproducible per-question shuffle seed (`seed + split index`);
this reproduces the transformation, not an exact batch from a past training run.
Use `--sample-indices 0 5 12` to inspect specific split indices, or
`--shuffle-mode dataset` to keep the endpoint-conditioned dataset order without
the extra training shuffle. `--manifest-path` accepts experiment manifests.

The output also contains `audit_samples.json` with original labels, index
mapping, panel metadata and text, plus `startup_config.json` with the launch
parameters. Defaults live in `config/Solver/audit_ordering_dataset.json`.
For label review, check the GT sequence for narrative consistency, the endpoints
for correctness, and whether text and original-source indices follow their
images through shuffling.

## Available solvers

| `--solver` | Architecture |
| --- | --- |
| `set2seq` | visual/text/multimodal Transformer pointer |
| `permutation` | visual/text/multimodal permutation classifier |
| `jigsaw` | CNN and bounded permutation classifier |
| `made2order` | upstream Made2Order rank prediction |
| `qwen_vl_autoregressive` | Qwen2.5-VL + LoRA and autoregressive pointer |
| `qwen_vl_nonautoregressive` | Qwen2.5-VL + LoRA, set encoder, parallel pointer and row/column loss |
| `qwen_vl_classifier` | Qwen2.5-VL + LoRA permutation classifier |
| `qwen_vl` | Qwen2.5-VL generates middle ordering as text |
| `qwen_vl_vector_expert` | vector-conditioned experts on an endpoint-trained Qwen pointer checkpoint |

Made2Order loads `third_party/made2order/model.py` at runtime. Set up the
upstream checkout and install `einops` before selecting this solver.

```sh
git clone https://github.com/charigyang/made2order.git third_party/made2order
python -m pip install einops
python -m Solver.smoke_made2order --dataset-dir Mangazero/ordering_dataset --max-samples 16 --steps 2 --device cpu
```

## Train and test

The entry points automatically load
[`config/Solver/train.json`](../config/Solver/train.json) and
[`config/Solver/test.json`](../config/Solver/test.json). Paths in the configs
are resolved from the working directory; run the commands from the repository
root. CLI arguments override JSON defaults. Use `--config path/to/config.json`
to select a different config file.

| Setting | Training default | Test default |
| --- | --- | --- |
| `solver` | `qwen_vl_nonautoregressive` | restored from checkpoint |
| `panel_count` | 6, including both given endpoints | restored from checkpoint |
| `dataset_dir` | required via CLI or config | required via CLI or config |
| `checkpoint` | use `resume` to continue training | required via CLI or config |
| `epochs` / `grad_accum_steps` | 10 / 8 | not applicable |
| `batch_size` / `num_workers` | 4 / 0 | 1 / 0 |
| `image_width` / `image_height` | 224 / 224 | restored from checkpoint |
| `lr_backbone` / `lr_decoder` | 0.0001 / 0.001 | not applicable |
| `grad_clip_norm` / `weight_decay` | 1.0 / 0.0 | not applicable |
| `device` / `seed` | auto CUDA/CPU / 42 | auto CUDA/CPU / 42 |
| `save_dir` / `save_every` | `Solver/checkpoints/<solver>` / every 10 epochs | not applicable |
| `split` / `output_json` | final test after validation selection | `test` / no output file |

Supply required paths such as `dataset_dir` and `checkpoint` in the config or
on the CLI. Model fields set to `null` leave the selected solver's constructor
defaults in effect, and `model_options` defaults to `{}`. For the default NAR solver,
constructor defaults are Qwen2.5-VL-3B-Instruct with LoRA, bfloat16, decoder
dimension 256, 2 set-encoder layers, 1 parallel decoder layer, 8 attention
heads, dropout 0.1 and column loss weight 1.0. Quantization is disabled.

The NAR row loss excludes panels already selected in the GT prefix during
training; column loss uses unmasked scores. Inference uses predicted choices
only. For six panels with given endpoints, uniform loss is now **2.180808**
(previously 2.772589). Use a new save directory when comparing the objectives.

Start with the default non-autoregressive solver using only the dataset path:

```sh
python Solver/train.py --dataset-dir Data/comix/6panel-ordering
```

Train the non-autoregressive solver from the repository root:

```sh
python Solver/train.py --solver qwen_vl_nonautoregressive --dataset-dir Data/comix/6panel-ordering --panel-count 6 --epochs 3 --batch-size 1 --grad-accum-steps 8 --save-dir Solver/checkpoints/qwen_nar
```

Use `--no-lora` for a frozen backbone feasibility run. Use
`--load-in-4bit --device-map auto` for QLoRA on a compatible CUDA/bitsandbytes installation.
Model constructor settings beyond the common CLI flags go into `--model-options`
as a JSON object (or a JSON object under `model_options` in `--config`). For
example, a lightweight text-only baseline:

```sh
python -m Solver.train --solver set2seq --dataset-dir Data/comix/6panel-ordering --panel-count 6 --model-options '{"solver_type":"text","use_layout":false,"d_model":64,"text_feature_dim":64,"encoder_layers":1,"decoder_layers":1,"num_heads":4}'
```

The same JSON mechanism accepts each architecture's constructor options: e.g.
`max_permutations`/`permutation_seed` for Jigsaw, `patch_size`/`dim`/`heads` for
Made2Order, `column_loss_weight` for NAR, or `base_checkpoint` for vector experts.
Unsupported constructor keys fail explicitly. CLI values override JSON defaults.
Common flags include `--model-name`, `--decoder-dim`, `--decoder-layers`,
`--encoder-layers`, `--num-heads`, `--torch-dtype`, `--use-layout`,
`--lr-backbone` and `--lr-decoder` (`--lr` alias).

For NAR-specific settings, copy `config/Solver/train.json` to a custom file
and edit its defaults, for example:

```json
{
  "defaults": {
    "solver": "qwen_vl_nonautoregressive",
    "dataset_dir": "Data/comix/6panel-ordering",
    "panel_count": 6,
    "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
    "epochs": 5,
    "model_options": {
      "encoder_layers": 2,
      "decoder_layers": 1,
      "decoder_dim": 256,
      "num_heads": 8,
      "column_loss_weight": 1.0,
      "max_pixels": 401408
    }
  }
}
```

```sh
python Solver/train.py --config config/Solver/train_nar_local.json --epochs 10
```

This example assumes the custom JSON was saved as `train_nar_local.json`.
Top-level model flags take precedence over matching keys in `model_options`.
For testing, leave architecture fields such as `model_name`, `decoder_dim`,
`encoder_layers`, `use_lora` and `use_layout` as `null`, and `model_options` as
`{}`; they are restored from the checkpoint. `torch_dtype`, `device_map` and
`load_in_4bit` may be overridden for evaluation. The image dimensions shown in
the shared test config are replaced by the checkpoint's training dimensions.

Evaluate a checkpoint; architecture and image dimensions are restored from it:

```sh
python Solver/test.py --solver qwen_vl_nonautoregressive --dataset-dir Data/comix/6panel-ordering --checkpoint Solver/checkpoints/qwen_nar/best.pt --split test --output-json Solver/checkpoints/qwen_nar/eval.json
```

Resume with the same settings and an increased total epoch count:

```sh
python Solver/train.py --solver qwen_vl_nonautoregressive --dataset-dir Data/comix/6panel-ordering --panel-count 6 --epochs 10 --batch-size 1 --grad-accum-steps 8 --resume Solver/checkpoints/qwen_nar/last.pt
```

Each run stores immutable `config.json`, `startup_config.json`, `run.log`,
`metrics.jsonl`, `best.pt`, `last.pt`, periodic epoch checkpoints and `test.json`.
Validation selects `best.pt`; test runs once after training using that selected
checkpoint. Without validation, the last checkpoint is evaluated. Checkpoints
store constructor options, task/schema, optimizer, best validation score and
Python/NumPy/Torch/CUDA random states. Gradient accumulation normalizes by the
actual number of samples, including partial final windows.

Earlier full-order or first-only checkpoints have different task semantics and
are rejected by the new entry points; retrain them for comparable endpoint
results. Vector experts require a new endpoint-trained stage-one checkpoint.

## Regression checks

The full Solver test discovery includes the Made2Order round trip. Install
`einops` and the [local Made2Order checkout](#available-solvers) for that test.
To check the split loader and human benchmark in a PyTorch environment:

```sh
python -m unittest Solver.test_panel_ordering_dataset_splits Solver.test_human_benchmark
```

```sh
python -m unittest discover -s Solver -p "test*.py"
python -m unittest discover -s experiment -p "test*.py"
```

Tests include full train/test/resume round trips on small models and the real
NAR projection/decoder with a substituted Qwen backbone. They do not download
or validate full GPU VLM weights.
