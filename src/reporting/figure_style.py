"""Shared styling for the publication figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]


DATA = ROOT / "reports" / "data"


FIG = ROOT / "reports" / "figures"


CM = 1 / 2.54


WIDTH = 14 * CM


MODEL_C = {"SAM": "#2a78d6", "SAM2.1": "#eb6834", "SAM3": "#1baf7a"}


MODEL_M = {"SAM": "o", "SAM2.1": "s", "SAM3": "D"}


MODELS = ["SAM", "SAM2.1", "SAM3"]


SITES = ["prompt_tok", "L1.norm1", "L1.norm2", "L1.norm3", "L1.norm4", "L2.norm1", "L2.norm2", "L2.norm3",
         "L2.norm4", "final_norm", "hyper"]


DS = ["COCO", "Berkeley", "GrabCut", "DAVIS", "PASCAL", "ADE20K", "TETRIS", "ACDC", "BUID", "MedScribble"]


DS_RU = {"COCO": "COCO", "PASCAL": "PASCAL", "MedScribble": "MedScr."}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlesize": 8,
    "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "legend.fontsize": 7, "savefig.dpi": 300, "figure.dpi": 100, "axes.unicode_minus": True,
})


def clean_axes(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def comma_axis(ax, axis="y", nd=2):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ",").replace("-", "−"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)
