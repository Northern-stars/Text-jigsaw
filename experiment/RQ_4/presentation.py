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


def matched_assignments(pid, seed, repeats):
    """Cue orders are source panel IDs in ascending label, column or crop order."""
    if not 1 <= repeats <= 23:
        raise ValueError("Expected 1 to 23 distinct non-identity permutations")
    base = [1, 2, 3, 4]
    yield 0, "control", base, base, base
    rng = random.Random(f"matched-v1:{seed}:{pid}")
    choices = [list(p) for p in permutations(base) if list(p) != base]
    for i, order in enumerate(rng.sample(choices, repeats), 1):
        yield i, "numbering", order, base, base
        yield i, "composite", base, order, base
        yield i, "crop_order", base, base, order
        # Secondary conflict diagnostic. The three cues must disagree.
        columns, crops = rng.sample([p for p in choices if p != order], 2)
        yield i, "independent", order, columns, crops


def presentation_variants(puzzles, seed, repeats=None):
    for source in puzzles:
        with Image.open(source.image_path) as im:
            image = im.convert("RGB")
        top = panel_top(image)
        # Reuse the original label glyphs. Keep the synopsis and move OCR with artwork.
        xs = (12, 312, 612, 912)
        headers = [image.crop((x, top - 20, x + 300, top)) for x in xs]
        panels = [image.crop((x, top, x + 300, image.height)) for x in xs]
        plan = (matched_assignments(source.puzzle_id, seed, repeats) if repeats else
                ((0, *row) for row in assignments(source.puzzle_id, seed)))
        for repeat, factor, labels, columns, crops in plan:
            to_label = {pid: i for i, pid in enumerate(labels, 1)}
            info = dict(factor=factor, display_to_original=labels,
                        composite_labels=[to_label[i] for i in columns],
                        crop_labels=[to_label[i] for i in crops],
                        cue_orders=dict(zip(CUES, (labels, columns, crops))),
                        original_target=source.reference_order)
            if repeats:
                info["repeat"] = repeat
                if factor == "control":
                    yield source, info
                    continue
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
                yield puzzle, info


def summarize_factors(groups, repeats=None):
    result = {}
    for factor in FACTORS:
        keys = ([(factor, i) for i in range(1, repeats + 1)] if repeats and factor != "control"
                else [factor])
        pairs = [(group["control"], group[key]) for group in groups.values() for key in keys]
        rows = [row for _, row in pairs]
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
        usable = [(a, b) for a, b in pairs if a["original_prediction"] and b["original_prediction"]]
        stats["vs_control"] = dict(
            valid_pairs=len(usable),
            changed=sum(a["original_prediction"] != b["original_prediction"] for a, b in usable),
            corrected=sum(a["metrics"]["exact_match"] < b["metrics"]["exact_match"] for a, b in pairs),
            regressed=sum(a["metrics"]["exact_match"] > b["metrics"]["exact_match"] for a, b in pairs))
        if repeats:
            vs = stats["vs_control"]
            vs["change_rate"] = vs["changed"] / len(usable) if usable else None
            stats["puzzles"] = len(groups)
            if factor in FACTORS[1:4]:
                cue = CUES[FACTORS.index(factor) - 1]
                eligible = flipped = followed = 0
                for a, b in usable:
                    before, after = a["original_prediction"], b["original_prediction"]
                    new = b["cue_orders"][cue]
                    for x, y in combinations(a["cue_orders"][cue], 2):
                        if new.index(x) > new.index(y):
                            eligible += 1
                            old_dir = before.index(x) < before.index(y)
                            new_dir = after.index(x) < after.index(y)
                            flipped += old_dir != new_dir
                            followed += old_dir and not new_dir
                stats["reversed_cue_pairs"] = dict(
                    eligible=eligible, flipped=flipped, followed_both=followed,
                    flip_rate=flipped / eligible if eligible else None,
                    follow_rate=followed / eligible if eligible else None)
        result[factor] = stats
    return result
