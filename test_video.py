
import cv2
from pathlib import Path
from ultralytics import YOLO

# File paths
BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "videos" / "video1.mp4"
VEHICLE_MODEL_PATH = BASE_DIR / "models" / "UVH-26-MV-YOLOv11-S.pt"
SIREN_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "siren"
    / "train" / "weights" / "best.pt"
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "traffic_emergency_annotated.mp4"

# Check that the files exist
for path in [VIDEO_PATH, VEHICLE_MODEL_PATH, SIREN_MODEL_PATH]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

print("Loading vehicle detector...")
vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))

print("Loading siren detector...")
siren_model = YOLO(str(SIREN_MODEL_PATH))

# Open the input video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Video resolution:", width, "x", height)
print("Video FPS:", fps)
print("Total frames:", total_frames)

# Process every third frame to reduce CPU workload
FRAME_SKIP = 3
output_fps = fps / FRAME_SKIP if fps > 0 else 10

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(OUTPUT_PATH), fourcc, output_fps, (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create the output video.")

frame_number = 0
processed_frames = 0

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        # Skip frames to make CPU processing faster
        if (frame_number - 1) % FRAME_SKIP != 0:
            continue

        # Detect vehicles
        vehicle_results = vehicle_model.predict(
            source=frame,
            imgsz=640,
            conf=0.25,
            device="cpu",
            verbose=False
        )

        # Draw vehicle detections
        annotated_frame = vehicle_results[0].plot()

        # Detect siren/light-bar regions on the same frame
        siren_results = siren_model.predict(
            source=frame,
            imgsz=640,
            conf=0.25,
            device="cpu",
            verbose=False
        )

        # Draw siren detections on top of the vehicle annotations
        for box in siren_results[0].boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )
            confidence = float(box.conf[0])

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                2
            )

            label = "SIREN " + str(round(confidence, 2))
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2
            )

        # Display progress
        processed_frames += 1

        cv2.putText(
            annotated_frame,
            "Processed frame: " + str(frame_number),
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        writer.write(annotated_frame)

        if processed_frames % 10 == 0:
            print(
                "Processed", processed_frames,
                "frames out of approximately",
                (total_frames + FRAME_SKIP - 1) // FRAME_SKIP
            )

finally:
    cap.release()
    writer.release()

print("Video processing completed.")
print("Processed frames:", processed_frames)
print("Output saved to:", OUTPUT_PATH)