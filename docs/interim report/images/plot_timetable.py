from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Columns are planning periods, not equal numbers of calendar days.
periods = ["Winter break", "February 2027", "March 2027"]
tasks = [
    ("Proposal experiments", 0, 2, "First priority", "#204A70"),
    ("Expand checked summaries", 1, 2, "Second priority", "#146F70"),
    ("New inference trials", 0, 2, "Optional", "#865017"),
    ("Writing and revision", 2, 3, "Reserved", "#204A70"),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.29, 2.05))
ax = fig.add_axes([0, 0, 1, 1], xlim=(-1.78, 3.03), ylim=(4.08, -0.93))
ax.axis("off")
for i, period in enumerate(periods):
    ax.text(i + .5, -.48, period, ha="center", va="center", fontsize=9,
            color="#1A354A", weight="bold")
for x in range(4):
    ax.plot([x, x], [0, 4], color="#C6D1DA", lw=.65, zorder=0)
for y, (title, start, end, priority, color) in enumerate(tasks):
    ax.text(-1.76, y + .5, title, va="center", fontsize=9, color="#182B3A")
    optional = priority == "Optional"
    ax.add_patch(Rectangle((start+.035, y+.17), end-start-.07, .66,
                           facecolor="#FFF5E3" if optional else color,
                           edgecolor=color, lw=.9, ls="--" if optional else "-"))
    ax.text((start+end)/2, y+.5, priority, fontsize=8.5, va="center",
            ha="center", color=color if optional else "white", weight="bold")
for y in (0, 4):
    ax.plot([-1.76, 3], [y, y], color="#98ABB9", lw=.75)
for suffix in (".pdf", ".png"):
    fig.savefig(Path(__file__).with_name("revised_timetable" + suffix), dpi=300)
