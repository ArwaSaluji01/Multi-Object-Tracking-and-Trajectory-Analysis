import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT / "outputs" / "videos" / "tracked.mp4"
OUTPUT_PATH = ROOT / "assets" / "tracking_demo_frame.png"


def main():
    if not VIDEO_PATH.is_file() or VIDEO_PATH.stat().st_size == 0:
        raise FileNotFoundError(
            f"Tracked video not found or empty: {VIDEO_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open tracked video: {VIDEO_PATH}"
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise RuntimeError("Tracked video contains no readable frames.")

        frame_number = min(
            int(total_frames * 0.175),
            total_frames - 1,
        )

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        success, frame = cap.read()

        if not success or frame is None:
            raise RuntimeError(
                f"Could not extract frame {frame_number}."
            )

        if not cv2.imwrite(str(OUTPUT_PATH), frame):
            raise RuntimeError(
                f"Could not save demo frame: {OUTPUT_PATH}"
            )

    finally:
        cap.release()

    print(f"Demo frame saved: {OUTPUT_PATH}")
    print(f"Extracted frame: {frame_number + 1}/{total_frames}")


if __name__ == "__main__":
    main()