
from ultralytics import YOLO

# Load your trained siren detection model
model = YOLO(
    r"C:\Users\shrad\Documents\TraffiSense\runs\detect\runs\siren\train\weights\best.pt"
)

# Enter the path of an emergency vehicle image
image_path = r"C:\Users\shrad\Documents\TraffiSense\test_images\ambulance2.jpg"

# Detect siren/light-bar regions
results = model.predict(
    source=image_path,
    conf=0.25,
    imgsz=640,
    device="cpu",
    save=True
)

# Display detection results
for result in results:
    print("Detected siren instances:", len(result.boxes))
    print("Output image:", result.save_dir)