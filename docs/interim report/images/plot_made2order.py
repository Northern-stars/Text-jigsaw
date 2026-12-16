"""Plot the 100 training epochs from checkpoints_made2order_mangazero_v2/metrics.jsonl."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent
epoch, loss, em, pa, _ = np.loadtxt(root / "made2order_metrics.csv", delimiter=",", skiprows=1).T
assert np.array_equal(epoch, np.arange(1, 101))
best = em.argmax()
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#929ba3"})
fig = plt.figure(figsize=(6.3, 2.34))
grid = fig.add_gridspec(2, 2, left=.085, right=.983, bottom=.19, top=.845, wspace=.33, hspace=.26)
train, pair, exact = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
for ax in (train, pair, exact):
    ax.set_xlim(1, 100)
    ax.set_xticks([1, 25, 50, 75, 100])
    ax.tick_params(length=2, labelsize=8)
    ax.axvline(epoch[best], color="#a0aab3", lw=.85, ls=":")
    if ax is not pair:
        ax.set_xlabel("Epoch", labelpad=1)
pair.tick_params(labelbottom=False)
train.set_title("(a) Training loss", loc="left", fontsize=10)
pair.set_title("(b) Validation accuracy", loc="left", fontsize=10)
train.set_yscale("log")
train.set_ylim(.005, 2)
train.set_yticks([.01, .1, 1], ["0.01", "0.1", "1"])
train.minorticks_off()
train.plot(epoch, loss, color="#183e61", lw=1.65)
train.annotate("0.0067", (100, loss[-1]), xytext=(72, .024), fontsize=8,
               arrowprops=dict(arrowstyle="-", color="#183e61"))
for ax, values, chance, color, ticks, label in [
    (pair, pa, 50, "#08796e", [50, 55], "PA (%)"),
    (exact, em, 100/24, "#ae4c19", [0, 5, 10], "EM (%)")]:
    ax.set_ylabel(label, fontsize=8)
    ax.set_yticks(ticks)
    ax.set_ylim(chance-5.3, chance+7.8)
    ax.axhline(chance, color="#444", ls="--", lw=.8)
    ax.plot(epoch, values*100, color=color, lw=1)
    ax.scatter(epoch[best], values[best]*100, s=15, color=color, zorder=4)
exact.annotate("9% at epoch 16", (16, 9), (30, 8.6), fontsize=8,
               arrowprops=dict(arrowstyle="-", lw=.7))
fig.savefig(root / "made2order_curves.pdf")

