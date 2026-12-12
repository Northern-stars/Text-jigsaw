# Comic strips ordering dataset

Download `bghira/comicstrips-gpt4o-blip3` to `Data/strip/raw`, then build
ordering puzzles from the local images and annotations. The second command can
run offline.

```bash
python strip/download_raw.py --max-strips 100
python strip/build_ordering_dataset.py --panel-count 4 --puzzle-num 500
```

The builder writes `sample.json`, padded panel images, `train.jsonl`,
`val.jsonl`, `test.jsonl`, `manifest.jsonl`, and `meta.json` under
`Data/strip/ordering`. The manifest format is the same one consumed by
`Solver/data/panel_ordering_dataset.py`, so the existing ordering solvers can
use this directory directly.

The builder visits strips in strip-ID order. It assigns each source strip to
the active split and stops writing windows from that strip when its quota is
full. This keeps the generated windows from a strip in a single split. The
default target split budget is 80/10/10. Set `--train-puzzles`,
`--val-puzzles`, and `--test-puzzles` for explicit quotas. `meta.json`
reports both target and actual counts.

If the downloaded records contain panel images or bounding boxes, those are
used. Otherwise the builder treats each strip image as a regular grid. For
datasets with a known layout, set both `--grid-rows` and `--grid-cols`, for
example `--grid-rows 1 --grid-cols 4`.

The default four-panel dataset can be passed to the
[unified solver](../Solver/README.md#train-and-test) with
`--dataset-dir Data/strip/ordering --panel-count 4`. That task gives the
solver the first and last panels and scores the two middle panels.
