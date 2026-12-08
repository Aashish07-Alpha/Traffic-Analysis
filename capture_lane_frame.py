
import cv2
import os

video_path = r"C:\Users\shrad\Documents\TraffiSense\videos\video1.mp4"

output_dir = r"C:\Users\shrad\Documents\TraffiSense\outputs"
output_path = os.path.join(output_dir, "lane_reference.jpg")

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
else:
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_number = int(fps * 10)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if success:
        cv2.imwrite(output_path, frame)
        print("Reference image saved to:")
        print(output_path)
    else:
        print("Could not read the video frame.")

    cap.release()