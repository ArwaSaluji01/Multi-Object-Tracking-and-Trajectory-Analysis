import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

video_path = ROOT / "outputs/videos/tracked.mp4"
output_path = ROOT / "assets/tracking_demo_frame.png"

output_path.parent.mkdir(exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open tracked video")

frame_number = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.175
)

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

success, frame = cap.read()

cap.release()

if not success:
    raise RuntimeError("Could not extract frame")

cv2.imwrite(str(output_path), frame)

print("Saved:", output_path)