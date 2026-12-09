from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.io_validation import read_validated_csv
from src.plot_style import (
    RED,
    BLUE,
    CREAM,
    CHARCOAL,
    PALETTE,
    apply_theme,
    style_axis,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs" / "trajectories"
CSV_PATH = DATA_PATH / "tracks.csv"
SUMMARY_PATH = DATA_PATH / "track_summary.csv"
OUTPUT_PATH = ROOT / "assets"


def main():
    apply_theme()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    tracks = read_validated_csv(
        CSV_PATH,
        required_columns=[
            "frame", "track_id", "class_name", "center_x", "center_y"
        ],
        numeric_columns=["frame", "track_id", "center_x", "center_y"],
        integer_columns=("frame", "track_id"),
        unique_by=("track_id", "frame"),
        description="Tracking CSV",
    )

    summary = read_validated_csv(
        SUMMARY_PATH,
        required_columns=[
            "track_id", "duration_seconds", "path_length_pixels"
        ],
        numeric_columns=[
            "track_id", "duration_seconds", "path_length_pixels"
        ],
        integer_columns=("track_id",),
        unique_by=("track_id",),
        description="Track summary CSV",
    )

    # 1. Unique track IDs by object class
    counts = (
        tracks.groupby("class_name")["track_id"]
        .nunique()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [
        RED if index >= len(counts) - 3 else BLUE
        for index in range(len(counts))
    ]

    bars = ax.barh(
        counts.index,
        counts.values,
        color=colors,
        edgecolor=CHARCOAL,
        linewidth=0.35,
    )

    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xlabel("Unique track IDs")
    ax.set_ylabel("Object class")
    ax.set_title("Tracked IDs by Object Class")
    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, OUTPUT_PATH / "class_counts.png")

    # 2. Track duration distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        summary["duration_seconds"],
        bins=30,
        color=BLUE,
        edgecolor=CHARCOAL,
        linewidth=0.7,
    )

    ax.set_xlabel("Observed duration (seconds)")
    ax.set_ylabel("Number of tracks")
    ax.set_title("Track Duration Distribution")
    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, OUTPUT_PATH / "track_durations.png")

    # 3. Trajectory path length distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        summary["path_length_pixels"],
        bins=30,
        color=BLUE,
        edgecolor=CHARCOAL,
        linewidth=0.7,
    )

    ax.set_xlabel("Path length (pixels)")
    ax.set_ylabel("Number of tracks")
    ax.set_title("Trajectory Path Length Distribution")
    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, OUTPUT_PATH / "path_lengths.png")

    # 4. Fifteen most frequently observed trajectories
    top_ids = (
        tracks.groupby("track_id")["frame"]
        .count()
        .nlargest(15)
        .index
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    for index, track_id in enumerate(top_ids):
        track = tracks[
            tracks["track_id"] == track_id
        ].sort_values("frame")

        ax.plot(
            track["center_x"],
            track["center_y"],
            linewidth=1.5,
            alpha=0.85,
            color=PALETTE[index % len(PALETTE)],
            label=f"ID {track_id}",
        )

    ax.invert_yaxis()
    ax.set_xlabel("Image X (pixels)")
    ax.set_ylabel("Image Y (pixels)")
    ax.set_title("Trajectories of 15 Most Frequently Observed Tracks")
    ax.legend(
        fontsize=7,
        ncol=3,
        frameon=True,
        facecolor=CREAM,
        edgecolor=BLUE,
    )

    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUTPUT_PATH / "top_trajectories.png")

    print("\nTracking visualizations generated successfully.")


if __name__ == "__main__":
    main()