"""RQ4 B: vary label assignment, composite placement and crop sequence separately."""
from dataclasses import replace
from io import BytesIO
from itertools import combinations, permutations
import random
from statistics import mean

from PIL import Image

from experiment.RQ_4.permutation import layouts, panel_top


FACTORS = ("control", "numbering", "composite", "crop_order", "independent")
CUES = ("number", "composite", "crop")


def assignments(pid, seed):
    # Each list maps positions in a cue to stable, one-based source IDs.
    base = next(layouts(pid, seed))
    alternatives = [list(p) for p in permutations(base) if list(p) != base]
    labels, columns, crops = random.Random(f"factors:{seed}:{pid}").sample(alternatives, 3)
    yield "control", base, base, base
    yield "numbering", labels, base, base
    yield "composite", base, columns, base
    yield "crop_order", base, base, crops
    yield "independent", labels, columns, crops


def presentation_variants(puzzles, seed):
    for source in puzzles:
        with Image.open(source.image_path) as im:
            image = im.convert("RGB")
        top = panel_top(image)
        # Reuse the original label glyphs. Keep the synopsis and move OCR with artwork.
        xs = (12, 312, 612, 912)
        headers = [image.crop((x, top - 20, x + 300, top)) for x in xs]
        panels = [image.crop((x, top, x + 300, image.height)) for x in xs]
        for factor, labels, columns, crops in assignments(source.puzzle_id, seed):
            to_label = {pid: i for i, pid in enumerate(labels, 1)}
            canvas = image.copy()
            for x, pid in zip(xs, columns):
                canvas.paste(headers[to_label[pid] - 1], (x, top - 20))
                canvas.paste(panels[pid - 1], (x, top))
            with BytesIO() as stream:
                canvas.save(stream, format="PNG", compress_level=1)
                stream.seek(0)
                puzzle = replace(source, image_path=stream,
                                 panel_paths=tuple(source.panel_paths[i - 1] for i in crops),
                                 reference_order=[to_label[i] for i in source.reference_order])
                yield puzzle, dict(factor=factor, display_to_original=labels,
                                   composite_labels=[to_label[i] for i in columns],
                                   crop_labels=[to_label[i] for i in crops],
                                   cue_orders=dict(zip(CUES, (labels, columns, crops))),
                                   original_target=source.reference_order)


def summarize_factors(groups):
    result = {}
    for factor in FACTORS:
        rows = [group[factor] for group in groups.values()]
        valid = [r for r in rows if r["original_prediction"] is not None]
        stats = {key: mean(r["metrics"][key] for r in rows) for key in
                 ("exact_match", "pairwise_accuracy", "adjacency_f1", "valid_output")}
        stats.update(count=len(rows), valid_count=len(valid))
        def follows(row, cue):
            return row["original_prediction"] == row["cue_orders"][cue]
        stats["copy_rate_valid"] = {
            cue: mean(follows(r, cue) for r in valid) if valid else None for cue in CUES}
        stats["cue_comparisons"] = {}
        for a, b in combinations(CUES, 2):
            subset = [r for r in valid if r["cue_orders"][a] != r["cue_orders"][b]]
            stats["cue_comparisons"][f"{a}_vs_{b}"] = {
                "eligible": len(subset), a: sum(follows(r, a) for r in subset),
                b: sum(follows(r, b) for r in subset)}
        pairs = [(group["control"], group[factor]) for group in groups.values()]
        usable = [(a, b) for a, b in pairs if a["original_prediction"] and b["original_prediction"]]
        stats["vs_control"] = dict(
            valid_pairs=len(usable),
            changed=sum(a["original_prediction"] != b["original_prediction"] for a, b in usable),
            corrected=sum(a["metrics"]["exact_match"] < b["metrics"]["exact_match"] for a, b in pairs),
            regressed=sum(a["metrics"]["exact_match"] > b["metrics"]["exact_match"] for a, b in pairs))
        result[factor] = stats
    return result
