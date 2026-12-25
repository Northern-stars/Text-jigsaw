from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = Path(__file__).resolve().parents[2] / "experiments/mangazero_transitions/unique_pairs_multi.csv"
with source.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r["key"] for r in rows})
labels = [
    ("S", "Shift in visual focus"),
    ("C", "Dialogue continuation"),
    ("A", "Action progression"),
    ("M", "Moment-to-moment"),
    ("T", "Change in time or place"),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.29, 1.84))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 453), ylim=(5.5, -.85))
ax.axis("off")
for x, title, align in [(2, "Transition", "left"), (315, "Positive", "center"), (414, "Uncertain", "center")]:
    ax.text(x, -.35, title, color="#1A354A", ha=align, va="center", fontsize=9, weight="bold")
for y in (.15, 5.2):
    ax.axhline(y, color="#98ABB9", lw=.65)
for i, (code, label) in enumerate(labels):
    y = i+.68
    n = sum(r[code]=="1" for r in rows)
    u = sum(r[code]=="?" for r in rows)
    ax.text(2, y, label, fontsize=9, va="center", color="#182B3A")
    ax.barh(y, 153, left=120, height=.49, color="#E6EEF3")
    ax.barh(y, 153*n/len(rows), left=120, height=.49, color="#146F70")
    ax.text(315, y, f"{n} ({n/len(rows):.1%})", fontsize=9, ha="center", va="center", color="#204A70")
    ax.text(414, y, str(u), fontsize=9, ha="center", va="center", color="#865017")
for ext in ("pdf", "png"):
    fig.savefig(Path(__file__).with_name("transition_labels."+ext), dpi=300)
