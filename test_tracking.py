import os
import json

import cv2

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = r"C:\Users\shrad\Documents\TraffiSense"

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "videos",
    "video1.mp4"
)

VEHICLE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "UVH-26-MV-YOLOv11-S.pt"
)

SIREN_MODEL_PATH = os.path.join(
    BASE_DIR,
    "runs",
    "detect",
    "runs",
    "siren",
    "train",
    "weights",
    "best.pt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "traffic_tracking_annotated.mp4"
)

DATA_FILE = os.path.join(
    BASE_DIR,
    "traffic_data.json"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =========================================================
# SETTINGS
# =========================================================

VEHICLE_CONF = 0.25
SIREN_CONF = 0.25

FRAME_SKIP = 2


# =========================================================
# LOAD MODELS
# =========================================================

print("Loading vehicle model...")

vehicle_model = YOLO(
    VEHICLE_MODEL_PATH
)

print("Loading siren model...")

siren_model = YOLO(
    SIREN_MODEL_PATH
)


# =========================================================
# INITIALIZE DEEPSORT
# =========================================================

tracker = DeepSort(
    max_age=20,
    n_init=2,
    max_iou_distance=0.7,
    embedder="mobilenet",
    half=False,
    embedder_gpu=False
)


# =========================================================
# OPEN INPUT VIDEO
# =========================================================

cap = cv2.VideoCapture(
    VIDEO_PATH
)

if not cap.isOpened():
    raise RuntimeError(
        "Could not open input video: " + VIDEO_PATH
    )


original_fps = cap.get(
    cv2.CAP_PROP_FPS
)

width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)


if original_fps <= 0:
    original_fps = 30.0


output_fps = original_fps / FRAME_SKIP


# =========================================================
# OUTPUT VIDEO
# =========================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    output_fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()

    raise RuntimeError(
        "Could not create output video."
    )


# =========================================================
# TRAFFIC STATISTICS
# =========================================================

frame_number = 0

processed_frames = 0

total_vehicles_detected = 0

max_tracked_vehicles = 0

total_siren_detections = 0

emergency_vehicle_ids = set()


# =========================================================
# INITIAL TRAFFIC DATA FILE
# =========================================================

initial_data = {
    "vehicles_detected": 0,
    "tracked_vehicles": 0,
    "emergency_detected": False,
    "emergency_vehicles": 0,
    "siren_detections": 0,
    "processed_frames": 0
}

with open(
    DATA_FILE,
    "w"
) as file:

    json.dump(
        initial_data,
        file,
        indent=4
    )


# =========================================================
# PROCESS VIDEO
# =========================================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1


        # -------------------------------------------------
        # PROCESS EVERY SECOND FRAME
        # -------------------------------------------------

        if (frame_number - 1) % FRAME_SKIP != 0:
            continue


        # =================================================
        # 1. DETECT VEHICLES
        # =================================================

        vehicle_results = vehicle_model.predict(
            frame,
            conf=VEHICLE_CONF,
            device="cpu",
            verbose=False
        )


        detections = []


        for box in vehicle_results[0].boxes:

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            confidence = float(
                box.conf[0]
            )

            class_id = int(
                box.cls[0]
            )

            class_name = vehicle_model.names[
                class_id
            ]


            # DeepSORT format:
            # ([left, top, width, height],
            #  confidence,
            #  class_name)

            detections.append(
                (
                    [
                        x1,
                        y1,
                        x2 - x1,
                        y2 - y1
                    ],
                    confidence,
                    str(class_name)
                )
            )


        # Count vehicle detections
        total_vehicles_detected += len(
            detections
        )


        # =================================================
        # 2. UPDATE DEEPSORT TRACKS
        # =================================================

        tracks = tracker.update_tracks(
            detections,
            frame=frame
        )


        # =================================================
        # 3. DETECT SIREN LIGHT BARS
        # =================================================

        siren_results = siren_model.predict(
            frame,
            conf=SIREN_CONF,
            device="cpu",
            verbose=False
        )


        siren_boxes = []


        for box in siren_results[0].boxes:

            sx1, sy1, sx2, sy2 = box.xyxy[0].tolist()

            confidence = float(
                box.conf[0]
            )

            siren_boxes.append(
                (
                    sx1,
                    sy1,
                    sx2,
                    sy2,
                    confidence
                )
            )


        # Count siren detections
        total_siren_detections += len(
            siren_boxes
        )


        # =================================================
        # 4. COUNT CURRENT TRACKED VEHICLES
        # =================================================

        current_tracked_vehicles = 0


        for track in tracks:

            if not track.is_confirmed():
                continue

            if track.time_since_update > 1:
                continue

            current_tracked_vehicles += 1


        if current_tracked_vehicles > max_tracked_vehicles:

            max_tracked_vehicles = (
                current_tracked_vehicles
            )


        # =================================================
        # 5. ASSOCIATE SIREN WITH VEHICLE TRACK
        # =================================================

        for track in tracks:

            if not track.is_confirmed():
                continue

            if track.time_since_update > 1:
                continue


            tx1, ty1, tx2, ty2 = track.to_ltrb()

            track_id = track.track_id


            # A siren detection is associated
            # when its center falls inside
            # the vehicle track box.

            emergency_candidate = False


            for (
                sx1,
                sy1,
                sx2,
                sy2,
                siren_conf
            ) in siren_boxes:

                center_x = (
                    sx1 + sx2
                ) / 2

                center_y = (
                    sy1 + sy2
                ) / 2


                if (
                    tx1 <= center_x <= tx2
                    and
                    ty1 <= center_y <= ty2
                ):

                    emergency_candidate = True

                    break


            # -------------------------------------------------
            # SAVE EMERGENCY VEHICLE ID
            # -------------------------------------------------

            if emergency_candidate:

                emergency_vehicle_ids.add(
                    track_id
                )

                color = (
                    0,
                    0,
                    255
                )

                label = (
                    "Emergency Candidate ID "
                    + str(track_id)
                )

            else:

                color = (
                    0,
                    255,
                    0
                )

                label = (
                    "Vehicle ID "
                    + str(track_id)
                )


            # =================================================
            # DRAW VEHICLE BOX
            # =================================================

            x1 = max(
                0,
                int(tx1)
            )

            y1 = max(
                0,
                int(ty1)
            )

            x2 = min(
                width - 1,
                int(tx2)
            )

            y2 = min(
                height - 1,
                int(ty2)
            )


            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )


            cv2.putText(
                frame,
                label,
                (
                    x1,
                    max(
                        25,
                        y1 - 8
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )


        # =================================================
        # 6. DRAW SIREN DETECTIONS
        # =================================================

        for (
            sx1,
            sy1,
            sx2,
            sy2,
            confidence
        ) in siren_boxes:

            cv2.rectangle(
                frame,
                (
                    int(sx1),
                    int(sy1)
                ),
                (
                    int(sx2),
                    int(sy2)
                ),
                (
                    255,
                    0,
                    255
                ),
                2
            )


            cv2.putText(
                frame,
                "SIREN "
                + str(
                    round(
                        confidence,
                        2
                    )
                ),
                (
                    int(sx1),
                    max(
                        20,
                        int(sy1) - 6
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (
                    255,
                    0,
                    255
                ),
                2
            )


        # =================================================
        # 7. UPDATE FRAME COUNTER
        # =================================================

        processed_frames += 1


        # =================================================
        # 8. CREATE DASHBOARD DATA
        # =================================================

        traffic_data = {
            "vehicles_detected": total_vehicles_detected,

            "tracked_vehicles": current_tracked_vehicles,

            "emergency_detected": (
                len(emergency_vehicle_ids) > 0
            ),

            "emergency_vehicles": (
                len(emergency_vehicle_ids)
            ),

            "siren_detections": (
                total_siren_detections
            ),

            "processed_frames": processed_frames
        }


        # =================================================
        # 9. SAVE DASHBOARD DATA
        # =================================================

        with open(
            DATA_FILE,
            "w"
        ) as file:

            json.dump(
                traffic_data,
                file,
                indent=4
            )


        # =================================================
        # 10. DISPLAY PROCESSED FRAME COUNT
        # =================================================

        cv2.putText(
            frame,
            "Processed: "
            + str(processed_frames),
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (
                255,
                255,
                255
            ),
            2
        )


        # =================================================
        # 11. WRITE OUTPUT VIDEO
        # =================================================

        writer.write(
            frame
        )


        # =================================================
        # 12. PROGRESS MESSAGE
        # =================================================

        if processed_frames % 20 == 0:

            print(
                "Processed",
                processed_frames,
                "frames out of approximately",
                (
                    total_frames
                    + FRAME_SKIP
                    - 1
                ) // FRAME_SKIP
            )


# =========================================================
# RELEASE RESOURCES
# =========================================================

finally:

    cap.release()

    writer.release()

    cv2.destroyAllWindows()


# =========================================================
# FINAL DATA UPDATE
# =========================================================

final_data = {
    "vehicles_detected": total_vehicles_detected,

    "tracked_vehicles": current_tracked_vehicles,

    "emergency_detected": (
        len(emergency_vehicle_ids) > 0
    ),

    "emergency_vehicles": (
        len(emergency_vehicle_ids)
    ),

    "siren_detections": total_siren_detections,

    "processed_frames": processed_frames
}


with open(
    DATA_FILE,
    "w"
) as file:

    json.dump(
        final_data,
        file,
        indent=4
    )


# =========================================================
# FINAL OUTPUT
# =========================================================

print()
print("======================================")
print("Tracking completed.")
print("======================================")

print(
    "Output video:",
    OUTPUT_PATH
)

print(
    "Dashboard data:",
    DATA_FILE
)

print(
    "Total vehicle detections:",
    total_vehicles_detected
)

print(
    "Maximum tracked vehicles:",
    max_tracked_vehicles
)

print(
    "Total siren detections:",
    total_siren_detections
)

print(
    "Emergency vehicles detected:",
    len(emergency_vehicle_ids)
)

print(
    "Processed frames:",
    processed_frames
)

print("======================================")