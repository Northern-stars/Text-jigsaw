from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match the type and colours of revised_timetable. Spacing is chronological.
milestones = [
    ("Mid-Oct. to early Nov.", "Task definition",
     "Shifted from spatial jigsaws to comic panel ordering\nand defined the reconstruction task."),
    ("Early to mid-Nov.", "Dataset preparation",
     "Prepared three comic collections and checked sampled\nsequences against the published pages."),
    ("28 Nov.", "Baseline evaluation",
     "Ran the first evaluation with a closed model."),
    ("11–13 Dec.", "Training experiments",
     "Investigated weak pairwise results. The sequence model\nusing the composite and crops reached step 752 on 13 Dec."),
    ("18–19 Dec.", "Training mixture pilot",
     "Saved the mixed and COMIX-only checkpoints at step 752,\ncompleting the three training runs for the pilot."),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.29, 3.30))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 453), ylim=(238, 0))
ax.axis("off")
positions = [10, 60, 110, 148, 198]
ax.plot([117, 117], [positions[0], positions[-1]], lw=1.4, color="#98ABB9")
for y, (date, title, detail) in zip(positions, milestones):
    ax.plot(117, y, "o", ms=8, color="#146F70", mec="white", mew=1.2)
    ax.text(106, y, date, ha="right", va="center", fontsize=9, color="#204A70")
    ax.text(129, y, title, va="center", fontsize=10, weight="bold", color="#1A354A")
    ax.text(129, y+8, detail, va="top", fontsize=9.4, linespacing=1.28, color="#182B3A")

for suffix in (".pdf", ".png"):
    fig.savefig(Path(__file__).with_name("autumn_milestones" + suffix), dpi=300)
