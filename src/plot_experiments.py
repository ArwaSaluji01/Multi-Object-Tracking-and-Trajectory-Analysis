import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "experiments" / "experiment_summary.csv"
OUTPUT = ROOT / "assets" / "tracker_comparison.png"


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Experiment results not found: {INPUT}. "
            "Run src.run_experiments first."
        )

    df = pd.read_csv(INPUT)

    required = [
        "experiment",
        "processing_fps",
        "unique_track_ids",
        "short_tracks_le_10_frames",
        "detection_gap_events",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Experiment results missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Experiment results are empty.")

    metrics = [
        ("processing_fps", "Processing Throughput", "FPS"),
        ("unique_track_ids", "Unique Track IDs", "Count"),
        (
            "short_tracks_le_10_frames",
            "Short Tracks (≤10 Frames)",
            "Count",
        ),
        (
            "detection_gap_events",
            "Within-Track Observation Gaps",
            "Count",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    try:
        for ax, (column, title, ylabel) in zip(axes, metrics):
            bars = ax.bar(
                df["experiment"],
                df[column],
                width=0.55,
            )

            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)

            ax.bar_label(bars, padding=3, fmt="%.2f")

        fig.suptitle(
            "ByteTrack Configuration Comparison",
            fontsize=16,
            fontweight="bold",
        )

        fig.tight_layout()

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")

    finally:
        plt.close(fig)

    print(f"Visualization saved: {OUTPUT}")


if __name__ == "__main__":
    main()