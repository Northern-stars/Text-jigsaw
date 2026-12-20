"""Regenerate the three Methods figures from the local MangaZero v2 evaluation."""
from pathlib import Path
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / "Mangazero/output/rq3_4panel_test_v2"
ID = "MZE0001"
navy, teal, ochre = "#193D5B", "#086A67", "#8A460C"
blue, mint, sand = "#EAF2F9", "#E4F4F0", "#FFF2DC"
ink, grey = "#142E40", "#486578"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def canvas(h):
    fig = plt.figure(figsize=(6.3, h / 100))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 630), ylim=(h, 0))
    ax.axis("off")
    return ax


def label(ax, x, y, s, c=ink, bold=False, size=9, **kw):
    ax.text(x, y, s, va="center", ha="center", color=c,
            weight="bold" if bold else "normal", fontsize=size, **kw)


def box(ax, x, y, w, h, bg, s="", c=ink, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=bg, edgecolor="none"))
    if s:
        label(ax, x+w/2, y+h/2, s, c, bold)


def arrow(ax, x, y, u, v, c=grey):
    ax.annotate("", xy=(u, v), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1,
                                shrinkA=0, shrinkB=0))


def save(ax, name):
    ax.figure.savefig(OUT / (name + ".pdf"))
    plt.close(ax.figure)


SOURCE = DATA.parent / "chapter_context_4panel_distill_v2"


def record(path):
    with path.open(encoding="utf8") as stream:
        return next(r for r in map(json.loads, stream) if r["puzzle_id"] == ID)


puzzle = record(SOURCE / "test.jsonl")
assets = record(SOURCE / "pairwise_assets.jsonl")
truth = record(SOURCE / "local/test_answers.jsonl")["reference_order"]


def picture(ax, path, x, y, width, height):
    with Image.open(path) as im:
        scale = min(width/im.width, height/im.height)
        w, h = im.width*scale, im.height*scale
        ax.imshow(im, extent=(x-w/2, x+w/2, y+h/2, y-h/2),
                  interpolation="none", aspect="auto", zorder=2)


def pipeline():
    ax = canvas(454)
    label(ax, 315, 14, "Dataset construction pipeline", navy, True, 11)
    for x, c, bg, title, stages in [
        (2, navy, blue, "Panel images",
         ["Extract panels in reading order\nand select four consecutive panels",
          "Panel OCR → optional translation\nwith Sugoi v4",
          "Shuffle panels with their transcripts"]),
        (328, teal, mint, "Chapter context",
         ["Chapter OCR → optional translation\nwith Sugoi v4",
          "Group text by chapter and draft\na synopsis with Qwen3-8B",
          "Review and match by chapter"])
    ]:
        box(ax, x, 35, 300, 28, c, title, "white", True)
        for y, h, s in zip([63, 121, 179], [43, 43, 32], stages):
            box(ax, x, y, 300, h, bg, s)
        for y in (107, 165, 212):
            arrow(ax, x+150, y, x+150, y+12, c)
    box(ax, 2, 226, 626, 226, "#F1F5F8")
    label(ax, 315, 240, "Example puzzle   /   "+ID, navy, True)
    label(ax, 315, 276, textwrap.fill(puzzle["story_context"], 103), size=8)
    for i, path in enumerate(assets["panel_files"]):
        x = 81 + 156*i
        label(ax, x, 315, f"Panel {i+1}", navy, True, 8)
        picture(ax, SOURCE/path, x, 371, 144, 88)
        s = assets["panel_ocr"][i].replace("！", "!")
        label(ax, x, 433, textwrap.fill(s, 20) or "(empty)", size=8)
    save(ax, "dataset_pipeline")


def modalities():
    ax = canvas(371)
    cols = [137, 225, 313, 401]
    box(ax, 0, 0, 630, 43, navy)
    label(ax, 46, 21, "Evidence", "white", True, 8.5)
    for i, x in enumerate(cols, 1):
        label(ax, x, 21, f"Panel {i}", "white", True, 8.5)
    label(ax, 487, 21, "Model\noutput", "white", True, 8.5)
    label(ax, 580, 21, "Ground truth\norder", "white", True, 8.5)
    for mode, title, y, h, bg in [
        ("visual_only", "Masked\nartwork", 47, 94, blue),
        ("text_only", "OCR only", 145, 76, "#F2F4F6"),
        ("visual_text", "Original\nartwork\n+ OCR", 225, 145, mint)
    ]:
        root = DATA / mode
        q = record(root/"questions.jsonl")
        results = json.loads((root/"6.2astra_answers/closed_model_answers.json").read_text(encoding="utf8"))
        order = next(r["order"] for r in results["answers"] if r["puzzle_id"] == ID)
        box(ax, 0, y, 630, h, bg)
        label(ax, 46, y+h/2, title, navy, True, 8.5)
        label(ax, 487, y+h/2, " ".join(map(str, order)), ink, True)
        label(ax, 580, y+h/2, " ".join(map(str, truth)), teal, True)
        for i, x in enumerate(cols):
            if "panel_files" in q:
                picture(ax, root/q["panel_files"][i], x, y+45, 80, 80)
            if "panel_ocr" in q:
                s = q["panel_ocr"][i].replace("！", "!")
                label(ax, x, y+(116 if mode=="visual_text" else 38),
                      textwrap.fill(s, 11) if s else "(empty)", ink if s else grey,
                      size=7.7, style="normal" if s else "italic")
    save(ax, "modality_example")


def supervision():
    from itertools import combinations

    ax = canvas(394)
    label(ax, 315, 13, f"{ID}    /    Published order   " + " → ".join(map(str, truth)), navy, True, 10)
    for y, c, bg, title, out in [
        (35, navy, blue, "Pairwise input   ·   Six queries", "Target per query"),
        (221, teal, mint, "Sequence input   ·   One query", "Sequence target")
    ]:
        box(ax, 1, y, 395, 29, c, title, "white", True)
        box(ax, 428, y, 201, 29, c, out, "white", True)
        box(ax, 1, y+29, 395, 142, bg)
        box(ax, 428, y+29, 201, 142, bg)
        arrow(ax, 398, y+97, 425, y+97, c)
    label(ax, 198, 79, "Synopsis + four crops with OCR", navy, True)
    for i, path in enumerate(assets["panel_files"]):
        x = 54+96*i
        if i in (1, 2):
            box(ax, x-45, 94, 90, 82, sand)
        picture(ax, SOURCE/path, x, 125, 78, 57)
        label(ax, x, 166, ["1", "2  (X)", "3  (Y)", "4"][i],
              ochre if i in (1, 2) else navy, True, 8.5)
        picture(ax, SOURCE/path, 214+51*i, 318, 47, 57)
        label(ax, 214+51*i, 354, str(i+1), teal, True, 8)
    label(ax, 198, 190, "Example query   ·   How does X relate to Y?", navy)
    pairs = list(combinations(range(1, 5), 2))
    for i, (x, y) in enumerate(pairs):
        d = truth.index(y)-truth.index(x)
        token = {1:"A", -1:"B"}.get(d, "C" if d>0 else "D")
        u, v = 479+98*(i//3), 84+25*(i%3)
        if (x,y)==(2,3):
            box(ax, u-46, v-11, 92, 22, sand)
        label(ax, u, v, f"({x},{y}) → {token}", ochre if (x,y)==(2,3) else navy, True, 8.5)
    label(ax, 528, 176, "A means panel 2 comes\nimmediately before 3\nin this query.", ochre, size=8.5)
    label(ax, 198, 267, "Scheme A   ·   Composite + four crops", teal, True)
    picture(ax, SOURCE/puzzle["image_file"], 88, 321, 160, 78)
    label(ax, 198, 378, "Which order recovers the published sequence?", teal)
    label(ax, 528, 308, '{"order":[' + ",".join(map(str,truth)) + ']}', teal, True, 8.4,
          family="DejaVu Sans Mono")
    label(ax, 528, 349, "One response contains\nall four labels.", teal, size=8.5)
    save(ax, "supervision")


if __name__ == "__main__":
    pipeline()
    modalities()
    supervision()

