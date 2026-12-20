"""Plot annotated source excerpts and test how often baseline boxes intersect."""
import json
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

out = Path(__file__).resolve().parent
repo = out.parents[2]
raw = repo / "Data/Manga109"
title = "YumeiroCooking"
xml = ET.parse(raw / "annotations" / (title + ".xml"))
samples = [(19, "00080b7f", "00080b94"), (80, "0008195b", "0008195c")]
navy, orange, blue = "#193D5B", "#A34100", "#006A91"


def intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


manifest = repo / "Manga109/output/closed_model_4panel_100_local_answers.jsonl"
records = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
assert len({r["puzzle_id"] for r in records}) == 100
pairs = [p for r in records for p in combinations(r["selected_source_panel_bboxes"], 2)]
print("Overlapping pairs:", sum(intersection(*p)>0 for p in pairs), "/", len(pairs))

mpl.rcParams["pdf.fonttype"] = 42
fig = plt.figure(figsize=(6.3, 4.75))
for x, label, color in [(0.22, "Source excerpt", navy), (.553, "Crop A", orange), (.836, "Crop B", blue)]:
    fig.text(x, .96, label, ha="center", color=color, weight="bold", size=10)
for row, (n, aid, bid) in enumerate(samples):
    page = xml.find(f".//page[@index='{n}']")
    a, b = [[int(page.find(f"frame[@id='{key}']").get(k))
             for k in ("xmin", "ymin", "xmax", "ymax")] for key in (aid, bid)]
    ratio = intersection(a,b)/min(area(a),area(b))
    print(n, a, b, ratio)
    im = Image.open(raw/"images"/title/f"{n:03}.jpg")
    assert im.size == (int(page.get("width")), int(page.get("height")))
    region = (max(0,min(a[0],b[0])-45),max(0,min(a[1],b[1])-20),
              max(a[2],b[2])+45,max(a[3],b[3])+20)
    y = .545 - row*.465
    for i, (rect, left, width) in enumerate([(region,.038,.365),(a,.42,.266),(b,.695,.282)]):
        ax = fig.add_axes([left,y,width,.376])
        ax.imshow(im.crop(rect), cmap="gray", interpolation="none", vmin=0, vmax=255)
        if i == 0:
            for box, color, ls in [(a, orange, "-"), (b, blue, "--")]:
                ax.add_patch(Rectangle((box[0]-rect[0],box[1]-rect[1]),
                    box[2]-box[0],box[3]-box[1], ec=color, lw=1.5, ls=ls, fill=False))
        for s in ax.spines.values():
            s.set_color(["#CDD6DC",orange,blue][i])
            s.set_linewidth([.6,1,1][i])
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(.5,y-.039,f"({chr(97+row)})   Scan {n:03}     /     Shared area as a fraction of crop A: {ratio:.1%}",
             ha="center",color=navy,size=9)
fig.savefig(out/"manga109_crops.pdf")

