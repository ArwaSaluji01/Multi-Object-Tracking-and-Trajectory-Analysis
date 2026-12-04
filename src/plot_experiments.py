import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "outputs" / "benchmark" / "experiments.csv"
)

metrics = [
    "track_ids",
    "short_tracks",
    "gap_events"
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, metric in zip(axes, metrics):
    ax.bar(df["configuration"], df[metric])
    ax.set_title(metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=25)

plt.tight_layout()

(ROOT / "assets").mkdir(exist_ok=True)

plt.savefig(
    ROOT / "assets" / "tracker_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()