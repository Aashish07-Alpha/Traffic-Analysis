from ultralytics import YOLO

model = YOLO("models/UVH-26-MV-YOLOv11-S.pt")

results = model.predict(
    source="traffic2.jpg",
    save=True,
    conf=0.25
)

print("Detection completed!")