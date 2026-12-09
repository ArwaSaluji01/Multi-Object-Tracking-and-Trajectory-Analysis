from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.plot_style import (
    RED,
    BLUE,
    CREAM,
    CHARCOAL,
    apply_theme,
    style_axis,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "experiments" / "experiment_summary.csv"
OUTPUT = ROOT / "assets" / "tracker_comparison.png"


def main():
    apply_theme()

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Experiment results not found: {INPUT}"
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
            values = df[column].astype(float)

            bars = ax.bar(
                df["experiment"],
                values,
                color=[
                    RED if value == values.min() else BLUE
                    for value in values
                ],
                edgecolor=CHARCOAL,
                linewidth=0.5,
                width=0.58,
            )

            ax.bar_label(
                bars,
                padding=3,
                fmt="%.2f" if column == "processing_fps" else "%.0f",
                fontsize=9,
                color=CHARCOAL,
            )

            ax.set_title(title)
            ax.set_ylabel(ylabel)
            style_axis(ax)

        fig.suptitle(
            "ByteTrack Configuration Comparison",
            fontsize=16,
            fontweight="bold",
            color=CHARCOAL,
        )

        fig.tight_layout(rect=[0, 0, 1, 0.96])

        save_figure(fig, OUTPUT)

    except Exception:
        plt.close(fig)
        raise


if __name__ == "__main__":
    main()