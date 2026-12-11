"""Four-lane traffic analysis: detection, tracking, ambulance detection and adaptive signal timing."""
import json
import os
import subprocess
import threading
from collections import deque

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

from signal_logic import SignalController

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VEHICLE_MODEL_PATH = os.path.join(BASE_DIR, "runs", "four_lane", "intersection_vehicles", "weights", "best.pt")
AMBULANCE_MODEL_PATH = os.path.join(BASE_DIR, "runs", "four_lane", "ambulance", "weights", "best.pt")

VEHICLE_CONF = 0.30
AMBULANCE_CONF = 0.70
# The ambulance training boxes are huge close-ups, so the model fires with a box covering a whole
# lane on ordinary traffic; real ambulances in a lane view are far smaller.
MAX_AMBULANCE_LANE_FRACTION = 0.30
IMG_SIZE = 960
TARGET_ANALYSIS_FPS = 6      # frames analysed per second of video
MAX_OUTPUT_WIDTH = 1280
AMBULANCE_HOLD_SECONDS = 3.0  # keep the flag after the last sighting
AMBULANCE_WINDOW = 5
AMBULANCE_MIN_HITS = 4        # sightings needed within the last AMBULANCE_WINDOW frames
SMOOTHING_WINDOW = 5

# Classes of the vehicle model that are not road vehicles.
IGNORED_CLASSES = {"pedestrian"}

DEVICE = 0 if torch.cuda.is_available() else "cpu"

_models = {}
_model_lock = threading.Lock()


def get_models():
    with _model_lock:
        if not _models:
            _models["vehicle"] = YOLO(VEHICLE_MODEL_PATH)
            _models["ambulance"] = YOLO(AMBULANCE_MODEL_PATH)
        return _models["vehicle"], _models["ambulance"]


# ---------------------------------------------------------------------------
# Lane layouts (normalised polygons)
# ---------------------------------------------------------------------------

LAYOUTS = {
    # Four camera views tiled 2x2 in one video.
    "grid": [
        [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)],
        [(0.5, 0), (1, 0), (1, 0.5), (0.5, 0.5)],
        [(0, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)],
        [(0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)],
    ],
    # One camera over a four-way junction: North, East, South, West arms.
    "cross": [
        [(0, 0), (1, 0), (0.5, 0.5)],
        [(1, 0), (1, 1), (0.5, 0.5)],
        [(1, 1), (0, 1), (0.5, 0.5)],
        [(0, 1), (0, 0), (0.5, 0.5)],
    ],
}

SIGNAL_BGR = {"green": (80, 200, 60), "yellow": (0, 200, 240), "red": (60, 60, 230)}


def lane_polygons(layout, width, height):
    return [
        np.array([(int(x * width), int(y * height)) for x, y in poly], dtype=np.int32)
        for poly in LAYOUTS[layout]
    ]


def lane_of_point(polys, x, y):
    for i, poly in enumerate(polys):
        if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
            return i
    return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_overlay(frame, polys, snap):
    overlay = frame.copy()
    for poly, lane in zip(polys, snap["lanes"]):
        cv2.fillPoly(overlay, [poly], SIGNAL_BGR[lane["signal"]])
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)

    for poly, lane in zip(polys, snap["lanes"]):
        color = SIGNAL_BGR[lane["signal"]]
        cv2.polylines(frame, [poly], True, color, 3)
        x, y = int(poly[:, 0].min()) + 10, int(poly[:, 1].min()) + 34
        if lane["signal"] == "red":
            text = f"LANE {lane['lane']}  RED"
        else:
            text = f"LANE {lane['lane']}  {lane['signal'].upper()} {lane['remaining']:.0f}s"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (x - 6, y - th - 8), (x + tw + 6, y + 8), (20, 20, 20), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if lane["ambulance"]:
            cv2.putText(frame, "AMBULANCE PRIORITY", (x, y + 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def _even(v):
    return v - (v % 2)


def process_video(video_path, out_dir, layout="grid", progress=None):
    """Runs the full pipeline. Returns the timeline dict that is also saved as timeline.json."""
    os.makedirs(out_dir, exist_ok=True)
    vehicle_model, ambulance_model = get_models()
    vehicle_model.predictor = None  # fresh tracker state for every video

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(1.0, MAX_OUTPUT_WIDTH / src_w)
    width, height = _even(int(src_w * scale)), _even(int(src_h * scale))
    stride = max(1, round(fps / TARGET_ANALYSIS_FPS))
    out_fps = fps / stride

    polys = lane_polygons(layout, width, height)
    controller = SignalController(4)

    video_out = os.path.join(out_dir, "annotated.mp4")
    ffmpeg = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{out_fps:.3f}",
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", video_out,
        ],
        stdin=subprocess.PIPE,
    )

    count_history = [deque(maxlen=SMOOTHING_WINDOW) for _ in range(4)]
    amb_hits = [deque(maxlen=AMBULANCE_WINDOW) for _ in range(4)]
    amb_last_seen = [-1e9] * 4
    seen_ids = [set() for _ in range(4)]
    timeline = []
    max_amb_lane_frames = [0] * 4

    frame_idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % stride:
                continue
            t = frame_idx / fps
            if scale != 1.0:
                frame = cv2.resize(frame, (width, height))

            # --- vehicles (tracked) ---
            counts = [0] * 4
            res = vehicle_model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=VEHICLE_CONF,
                imgsz=IMG_SIZE, device=DEVICE, verbose=False,
            )[0]
            vehicle_boxes = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(cls)
                for (x1, y1, x2, y2), c, tid in zip(xyxy, cls, ids):
                    name = vehicle_model.names[int(c)]
                    if name in IGNORED_CLASSES:
                        continue
                    lane = lane_of_point(polys, (x1 + x2) / 2, y2 - (y2 - y1) * 0.25)
                    if lane is None:
                        continue
                    counts[lane] += 1
                    if tid is not None:
                        seen_ids[lane].add(int(tid))
                    vehicle_boxes.append((int(x1), int(y1), int(x2), int(y2), name, tid))

            # --- ambulance ---
            amb_res = ambulance_model.predict(
                frame, conf=AMBULANCE_CONF, imgsz=IMG_SIZE, device=DEVICE, verbose=False
            )[0]
            amb_boxes = []
            seen_now = [False] * 4
            if amb_res.boxes is not None:
                for b in amb_res.boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    lane = lane_of_point(polys, (x1 + x2) / 2, (y1 + y2) / 2)
                    if lane is None:
                        continue
                    if (x2 - x1) * (y2 - y1) > MAX_AMBULANCE_LANE_FRACTION * cv2.contourArea(polys[lane]):
                        continue
                    seen_now[lane] = True
                    amb_boxes.append((x1, y1, x2, y2, float(b.conf[0])))

            lane_states = []
            for i in range(4):
                amb_hits[i].append(seen_now[i])
                if sum(amb_hits[i]) >= AMBULANCE_MIN_HITS:
                    amb_last_seen[i] = t
                ambulance = t - amb_last_seen[i] <= AMBULANCE_HOLD_SECONDS
                count_history[i].append(counts[i])
                smoothed = int(round(float(np.median(count_history[i]))))
                lane_states.append({
                    "index": i,
                    "count": smoothed,
                    "load": smoothed,
                    "ambulance": ambulance,
                    "total_passed": len(seen_ids[i]),
                })
                if ambulance:
                    max_amb_lane_frames[i] += 1

            controller.update(t, lane_states)
            snap = controller.snapshot(t, lane_states)
            timeline.append(snap)

            # --- draw ---
            for x1, y1, x2, y2, name, tid in vehicle_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 200, 60), 2)
                label = name if tid is None else f"{name} #{tid}"
                cv2.putText(frame, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 200, 60), 1)
            for x1, y1, x2, y2, conf in amb_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"AMBULANCE {conf:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            draw_overlay(frame, polys, snap)

            ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
            if progress:
                progress(min(0.99, frame_idx / total))
    finally:
        cap.release()
        ffmpeg.stdin.close()
        ffmpeg.wait()

    result = {
        "layout": layout,
        "fps": out_fps,
        "duration": total / fps,
        "lane_names": ["Lane 1", "Lane 2", "Lane 3", "Lane 4"],
        "timeline": timeline,
        "summary": {
            "frames_analysed": len(timeline),
            "vehicles_seen_per_lane": [len(s) for s in seen_ids],
            "ambulance_lanes": [i + 1 for i, n in enumerate(max_amb_lane_frames) if n],
            "device": "GPU" if DEVICE == 0 else "CPU",
        },
    }
    with open(os.path.join(out_dir, "timeline.json"), "w") as f:
        json.dump(result, f)
    if progress:
        progress(1.0)
    return result
