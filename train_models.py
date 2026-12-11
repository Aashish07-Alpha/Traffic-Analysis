"""Trains the two detectors used by the four-lane system.

    python train_models.py vehicles
    python train_models.py ambulance
"""
import os
import sys

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

JOBS = {
    "vehicles": dict(
        data=os.path.join(BASE_DIR, "datasets", "Intersection_Vehicles", "data.yaml"),
        name="intersection_vehicles",
        epochs=int(os.environ.get("VEHICLE_EPOCHS", 8)),
        fraction=float(os.environ.get("VEHICLE_FRACTION", 0.35)),
    ),
    "ambulance": dict(
        data=os.path.join(BASE_DIR, "datasets", "Ambulance_Combined", "data.yaml"),
        name="ambulance",
        epochs=int(os.environ.get("AMBULANCE_EPOCHS", 15)),
        fraction=float(os.environ.get("AMBULANCE_FRACTION", 0.5)),
    ),
}

if __name__ == "__main__":
    job = JOBS[sys.argv[1]]
    model = YOLO(os.environ.get("INIT_WEIGHTS") or os.path.join(BASE_DIR, "yolo11n.pt"))
    model.train(
        data=job["data"],
        epochs=job["epochs"],
        fraction=job["fraction"],
        imgsz=640,
        batch=8,  # 16 spills past the 4 GB GPU and is ~4x slower
        device=0,
        workers=2,
        project=os.path.join(BASE_DIR, "runs", "four_lane"),
        name=job["name"],
        exist_ok=True,
        patience=5,
        plots=True,
    )
