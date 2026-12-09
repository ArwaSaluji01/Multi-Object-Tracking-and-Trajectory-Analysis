from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RED = "#D91D11"
BLUE = "#A5C5D9"
CREAM = "#FFFEDB"
CHARCOAL = "#1D1D1D"

PALETTE = [RED, BLUE, CREAM, CHARCOAL]

OCCUPANCY_CMAP = LinearSegmentedColormap.from_list(
    "project_occupancy",
    [CREAM, BLUE, RED, CHARCOAL],
)


def apply_theme():
    plt.rcParams.update({
        "figure.facecolor": CREAM,
        "axes.facecolor": CREAM,
        "savefig.facecolor": CREAM,
        "text.color": CHARCOAL,
        "axes.labelcolor": CHARCOAL,
        "axes.edgecolor": CHARCOAL,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": BLUE,
        "grid.alpha": 0.35,
        "grid.linewidth": 0.7,
    })


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, output_path, dpi=220):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor=CREAM,
    )

    plt.close(fig)
    print(f"Saved visualization: {output_path}")