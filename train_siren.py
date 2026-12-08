
from ultralytics import YOLO

# Load a small pretrained YOLO model.
model = YOLO("yolo11n.pt")

# Train the siren detector
model.train(
    data="C:/Users/shrad/Documents/TraffiSense/datasets/Siren_Combined/data.yaml",
    epochs=30,
    imgsz=640,
    batch=2,
    device="cpu",
    workers=0,
    cache=False,
    patience=8,
    project="runs/siren",
    name="train"
)

print("Siren model training finished.")
