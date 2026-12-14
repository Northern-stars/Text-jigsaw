# RQ2: Style-Balanced Training

Compare `manga_only`, `comics_only`, and `mixed` Qwen2.5-VL LoRA runs under
the same number of unique puzzles, epochs, optimizer settings, model revision,
and seed. Training reshuffles all panels and their dialogue together. The best validation
exact match selects the checkpoint for the final test.

## Build the manifest

Use built ordering datasets with a `manifest.jsonl` and its referenced sample
files. Use the same panel count across datasets.

```powershell
python -m experiment.RQ_2.build_rq2_manifest `
  --source manga:manga109:Data/Manga109/ordering_output `
  --source comics:comix:Data/comix/6panel-ordering `
  --output experiments/manifests/rq2_seed42.jsonl --seed 42
```

The new manifest assigns works to splits within each style and records
absolute source paths. The builder identifies works by style, source and work
ID, so supply a single source for each work that appears in multiple datasets.
Each style needs enough distinct works to populate all three splits.

## Train and evaluate

Run one condition, then repeat with the other conditions and the same
settings. Repeat across seeds for the study.

```powershell
python -m experiment.RQ_2.rq2_style_balance --manifest experiments/manifests/rq2_seed42.jsonl `
  --condition mixed --panel-count 6 --run-id mixed_seed42 --seed 42 --train-puzzles 20000 --epochs 3 `
  --model-name Qwen/Qwen2.5-VL-7B-Instruct --model-revision MODEL_COMMIT --load-in-4bit --device-map auto
```

Replace `MODEL_COMMIT` with the base model revision used for the comparison.
The explicit 20,000-puzzle budget is an example. The common default is the
smaller of the two style pools. The mixed condition divides the budget as
evenly as possible between styles and rotates across works.

Each run stores `config.json`, `run.log`, `metrics.jsonl`, and
`checkpoints/{latest,best,epoch_*,final}.pt` under `experiments/rq2/<run-id>`.
Prediction records, including per-style metrics in the aggregate, are logged
to `metrics.jsonl`. Resume at an epoch boundary by repeating the original
settings and adding `--resume experiments/rq2/<run-id>/checkpoints/latest.pt`.
