# Multi-Object Tracking & Trajectory Analysis

[![Project CI](https://github.com/ArwaSaluji01/Multi-Object-Tracking-and-Trajectory-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/ArwaSaluji01/Multi-Object-Tracking-and-Trajectory-Analysis/actions/workflows/ci.yml)

An end-to-end computer vision pipeline for multi-object detection and tracking, trajectory reconstruction, movement analytics, tracker configuration experiments, and ground-truth-based MOT evaluation.

## Overview

Object detection identifies objects in individual video frames. Multi-object tracking extends this by associating detections across frames to maintain object identities over time.

This project combines **YOLO11n** and **ByteTrack** to process video, assign persistent track IDs, record object observations, reconstruct trajectories, and calculate movement statistics. It also compares three ByteTrack configurations and evaluates tracking predictions against a sequence from the MOT17 benchmark using TrackEval.

The implementation includes input validation, structured experiment outputs, atomic file handling, automated tests, and continuous integration.

## Key Features

- **Object detection:** YOLO11n detects objects across video frames.
- **Multi-object tracking:** ByteTrack associates detections and assigns track IDs.
- **Annotated video:** Exports video with detection boxes, object labels, track IDs, and trajectory trails.
- **Track analytics:** Calculates track duration, observed frames, displacement, path length, and confidence statistics.
- **Trajectory analysis:** Measures path length, net displacement, observation gaps, missing frames, pixel speed, and trajectory straightness.
- **Movement visualization:** Generates class distribution, track duration, path length, trajectory, speed, straightness, and occupancy plots.
- **Tracker experiments:** Compares default, balanced, and persistent ByteTrack configurations on the same input video.
- **MOT17 evaluation:** Exports predictions and evaluates one MOT17 training sequence using TrackEval.
- **Data validation:** Checks tracking CSV and MOT-format data for malformed values, invalid ranges, and duplicate observations.
- **Engineering reliability:** Uses atomic output handling, automated tests, and GitHub Actions CI.

## Pipeline Architecture

```text
                         Input Video
                              |
                              v
                       YOLO11n Detection
                              |
                              v
                      ByteTrack Association
                              |
                 +------------+------------+
                 |                         |
                 v                         v
           Annotated Video           Tracking CSV
                                           |
                                           v
                                     Data Validation
                                           |
                              +------------+------------+
                              |                         |
                              v                         v
                       Track Analytics          Trajectory Analysis
                              |                         |
                              v                         v
                       Track Summary             Movement Metrics
                              |                         |
                              +------------+------------+
                                           |
                                           v
                                     Visualizations

                  MOT17 Ground Truth + Predictions
                              |
                              v
                           TrackEval
                              |
                              v
                     HOTA / CLEAR / Identity
```

## Visual Results

### Multi-Object Tracking

![Annotated Tracking Frame](assets/tracking_demo_frame.png)

The annotated output illustrates object detections, assigned track IDs, confidence scores, and recent movement trails.

### Object Distribution

![Tracked IDs by Class](assets/class_counts.png)

Unique track IDs grouped by predicted object class.

### Track-Level Analytics

| Track duration | Path length |
|---|---|
| ![Track Duration Distribution](assets/track_durations.png) | ![Path Length Distribution](assets/path_lengths.png) |

### Trajectory Reconstruction

![Top Object Trajectories](assets/top_trajectories.png)

Trajectories of the 15 most frequently observed tracks, reconstructed from bounding-box center coordinates.

### Movement Analytics

| Occupancy map | Speed distribution |
|---|---|
| ![Occupancy Map](assets/occupancy_map.png) | ![Speed Distribution](assets/speed_distribution.png) |

![Trajectory Straightness](assets/trajectory_straightness.png)

### ByteTrack Configuration Comparison

![Tracker Configuration Comparison](assets/tracker_comparison.png)

The comparison reports processing throughput, unique track IDs, short tracks, and within-track observation gaps for the three configurations.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Object detection | Ultralytics YOLO11n |
| Multi-object tracking | ByteTrack |
| Video processing | OpenCV |
| Data analysis | Pandas, NumPy |
| Numerical analysis | SciPy |
| Visualization | Matplotlib |
| Benchmark evaluation | TrackEval, MOTChallenge format |
| Testing | pytest |
| CI | GitHub Actions |

## Repository Structure

```text
multi-object-tracking/
├── .github/
│   └── workflows/
│       └── ci.yml
├── assets/
│   ├── tracking_demo_frame.png
│   ├── class_counts.png
│   ├── track_durations.png
│   ├── path_lengths.png
│   ├── top_trajectories.png
│   ├── tracker_comparison.png
│   ├── occupancy_map.png
│   ├── speed_distribution.png
│   └── trajectory_straightness.png
├── configs/
│   ├── bytetrack_balanced.yaml
│   └── bytetrack_persistent.yaml
├── data/
│   └── input/
├── patches/
│   ├── trackeval-12c8791-compat.patch
│   └── trackeval-revision.txt
├── src/
│   ├── track_video.py
│   ├── run_experiments.py
│   ├── analyze_tracks.py
│   ├── analyze_trajectories.py
│   ├── visualize_tracks.py
│   ├── plot_experiments.py
│   ├── plot_style.py
│   ├── evaluate_mot17.py
│   ├── io_validation.py
│   └── pipeline_utils.py
├── tests/
├── outputs/
├── requirements.txt
└── README.md
```

Dataset files, model weights, virtual environments, and generated intermediate outputs are managed locally and are not necessarily included in the repository.

## Getting Started

### Prerequisites

- Python 3.11
- Git
- A video file for tracking
- Dependencies listed in `requirements.txt`

CPU inference is supported. A compatible NVIDIA GPU may improve inference throughput.

### 1. Clone the repository

```bash
git clone https://github.com/ArwaSaluji01/Multi-Object-Tracking-and-Trajectory-Analysis.git
cd Multi-Object-Tracking-and-Trajectory-Analysis
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The first inference run may download YOLO model weights if they are not already available locally.

## Usage

Run commands from the repository root with the virtual environment activated. The scripts use configured paths and settings in the source files.

### Run object tracking

```bash
python -m src.track_video
```

Processes the configured video and exports an annotated video and tracking observations.

### Analyze tracks

```bash
python -m src.analyze_tracks
```

Generates track-level statistics, including observed frames, duration, displacement, path length, and confidence.

### Analyze trajectories

```bash
python -m src.analyze_trajectories
```

Calculates trajectory metrics and generates movement-analysis visualizations.

### Generate tracking visualizations

```bash
python -m src.visualize_tracks
```

Generates class counts, track duration, path length, and top-trajectory plots.

### Compare tracker configurations

```bash
python -m src.run_experiments
python -m src.plot_experiments
```

Runs the default, balanced, and persistent ByteTrack configurations on the same input video and generates a comparison plot.

### Evaluate on MOT17

```bash
python -m src.evaluate_mot17
```

Runs the configured evaluation for `MOT17-02-FRCNN`. The MOT17 dataset and compatible TrackEval checkout must be available locally.

## Results

### Sample-video tracking

The sample-video analysis produced:

| Measurement | Result |
|---|---:|
| Frames processed | 1,762 |
| Tracking observations | 35,369 |
| Unique track IDs | 514 |
| Person track IDs | 307 |
| Car track IDs | 153 |
| Truck track IDs | 23 |
| Bus track IDs | 13 |

Class-specific values represent unique track IDs grouped by predicted class. They do not necessarily represent unique physical objects: an object may receive a new ID if tracking continuity is lost and later re-established.

### ByteTrack configuration experiments

The following results were recorded during the latest experiment run on the same sample video.

| Configuration | Track IDs | Short tracks (≤10 frames) | Within-track observation gaps | Processing FPS |
|---|---:|---:|---:|---:|
| Default | 514 | 171 | 290 | 10.50 |
| Balanced | 449 | 129 | 217 | 8.62 |
| Persistent | 501 | 168 | 319 | 7.44 |

The balanced configuration produced fewer short tracks and fewer within-track observation gaps in this run, while also producing fewer total track IDs.

These are descriptive tracker-output statistics, not direct measures of tracking accuracy. A lower number of track IDs or observation gaps does not independently establish better identity preservation. Ground-truth metrics are needed for a more complete comparison.

Processing FPS is environment-dependent and should be interpreted in the context of the hardware and software used for the run.

### MOT17 evaluation

The pipeline was evaluated on **one sequence: `MOT17-02-FRCNN` from the MOT17 training split**.

| Metric | Result |
|---|---:|
| HOTA | 25.147 |
| Detection Accuracy (DetA) | 19.928 |
| Association Accuracy (AssA) | 32.041 |
| MOTA | 19.396 |
| MOTP | 79.458 |
| IDF1 | 27.452 |
| Identity switches | 59 |
| Ground-truth detections | 18,581 |
| Predicted detections | 5,585 |
| Ground-truth identities | 62 |
| Predicted identities | 106 |

These results are a baseline for the specified sequence and tracker configuration. They are **not full MOT17 benchmark results** and are not presented as state-of-the-art performance.

The evaluation manifest records the sequence, tracker, model, configuration, software versions, and relevant input paths.

## Metric Definitions

| Metric | Interpretation |
|---|---|
| Track duration | Time span between the first and last observed frames of a track |
| Path length | Sum of distances between consecutive observed positions, in pixels |
| Net displacement | Distance between the first and last observed positions, in pixels |
| Mean speed | Mean displacement per observed frame interval, in pixels/frame |
| Straightness | Ratio of net displacement to path length, bounded between 0 and 1 |
| Fragmentation gaps | Number of intervals where consecutive observations are separated by more than one frame |
| Missing frames | Total number of unobserved frames between consecutive observations of a track |
| HOTA | Combined detection and association tracking accuracy |
| MOTA | CLEAR MOT accuracy measure |
| IDF1 | Identity-based F1 score |

Pixel-based movement metrics are image-space measurements. They are not calibrated real-world distances or speeds.

## Testing and Code Quality

Run automated tests:

```bash
python -m pytest tests/ -v
```

Run compilation checks:

```bash
python -m compileall -q src tests
```

Check dependency consistency:

```bash
python -m pip check
```

Check whitespace errors:

```bash
git diff --check
```

The test suite covers trajectory metrics, input validation, atomic output handling, experiment configuration, and MOT-format data validation. GitHub Actions runs automated checks on pushes and pull requests.

## Engineering Considerations

- Tracking observations and MOT-format data are validated before analysis and evaluation.
- Invalid numeric values, duplicate observations, malformed rows, and invalid bounding boxes are checked.
- Atomic output handling helps preserve previous completed outputs when an operation fails.
- Experiment results include tracker configuration information and timing metadata.
- TrackEval compatibility changes are maintained through a patch and revision record.
- Experiment comparisons use the same input video to keep the comparison conditions consistent.

## Limitations

- Track identity can fragment during occlusion, missed detections, and crowded scenes.
- Image-space movement metrics are measured in pixels, not physical units.
- Tracking quality depends on detection confidence, video conditions, tracker settings, and hardware.
- Configuration experiments use one sample video and do not establish general performance guarantees.
- MOT17 evaluation covers one training sequence, not the full benchmark.
- The pipeline does not currently claim calibrated physical speed estimation, future trajectory prediction, or production deployment readiness.

## Future Work

- Evaluate additional MOT17 sequences and compare configurations across a broader benchmark.
- Investigate identity fragmentation and occlusion-related failures.
- Tune detection and association parameters using a consistent validation protocol.
- Add camera calibration for real-world movement estimation.
- Explore trajectory clustering and scene-zone analytics.

## References

- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [ByteTrack Paper and Implementation](https://github.com/FoundationVision/ByteTrack)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- [MOTChallenge](https://motchallenge.net/)
