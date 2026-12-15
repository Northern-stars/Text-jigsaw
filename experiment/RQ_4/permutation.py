"""Balanced presentation changes for MangaZero four-panel Scheme A puzzles."""
import random
from dataclasses import replace
from io import BytesIO
from itertools import combinations
from statistics import mean

from PIL import Image


def layouts(puzzle_id, seed):
    ids = [1, 2, 3, 4]
    random.Random(f"{seed}:{puzzle_id}").shuffle(ids)
    for row in (ids, ids[::-1]):
        for i in range(4):
            yield row[i:] + row[:i]


def panel_top(image):
    # Geometry from Mangazero/build_chapter_context_distill.py:render.
    # Keep the original header, slot labels, fonts and varying OCR line heights.
    if image.width != 1212:
        raise ValueError(f"Unexpected composite dimensions {image.size}")
    bg = (232, 232, 232)
    for y in [54, *range(105, image.height - 287, 23)]:
        if y + 288 > image.height:
            continue
        if image.crop((0, y - 1, image.width, y)).getcolors() != [(image.width, bg)]:
            continue
        if all(sum(image.getpixel((x + dx, y)) != bg for dx in range(0, 288, 4)) > 48
               for x in (12, 312, 612, 912)):
            return y
    raise ValueError("Cannot identify the MangaZero panel row; check the renderer version")


def variants(puzzles, seed):
    for original in puzzles:
        with Image.open(original.image_path) as source:
            image = source.convert("RGB")
        top = panel_top(image)
        # Include OCR up to the next column, leaving the numbered headers fixed.
        columns = [image.crop((x, top, x + 300, image.height)) for x in (12, 312, 612, 912)]
        for index, ids in enumerate(layouts(original.puzzle_id, seed)):
            canvas = image.copy()
            for slot, old in enumerate(ids):
                canvas.paste(columns[old - 1], (12 + 300 * slot, top))
            with BytesIO() as stream:
                canvas.save(stream, format="PNG", compress_level=1)
                stream.seek(0)
                puzzle = replace(original, image_path=stream,
                                 panel_paths=tuple(original.panel_paths[i - 1] for i in ids),
                                 reference_order=[ids.index(i) + 1 for i in original.reference_order])
                yield puzzle, dict(layout_index=index, display_to_original=ids,
                                   original_target=original.reference_order)


def summarize(groups):
    scores = []
    pairs = valid = repeated = 0
    for predictions in groups.values():
        if len(predictions) != 8:
            raise ValueError("Incomplete permutation group")
        present = [p for p in predictions if p is not None]
        valid += len(present)
        repeated += sum(p == ids for p, ids in present)
        matches = [a[0] == b[0] for a, b in combinations(present, 2)]
        pairs += len(matches)
        if matches:
            scores.append(mean(matches))
    return dict(puzzles=len(groups), valid_predictions=valid, valid_pairs=pairs,
                puzzles_without_pairs=len(groups) - len(scores),
                permutation_consistency=mean(scores) if scores else None,
                input_order_rate_valid=repeated / valid if valid else None)
