# TraffiSense AI

AI-based adaptive traffic management system. The project detects and tracks vehicles in traffic video, detects emergency-vehicle siren/light bars with a custom-trained model, and shows the results on a Flask web dashboard.

> Status: vehicle detection, tracking, emergency (siren) detection and the dashboard are working. Lane density, adaptive signal control and emergency signal priority are not built yet.

---

## 0. Four-lane adaptive signal system (current main flow)

Upload a four-lane video in the dashboard. The app detects and tracks vehicles per lane, detects ambulances, and replays a signal plan next to the annotated video: ambulance lane first, then the busiest lane, with a suggested green time per lane (8 s + 1.5 s x vehicles, capped at 40 s; ambulance green 12-45 s).

```
.\.venv\Scripts\python.exe app.py      # then open http://127.0.0.1:5000
```

| File | Purpose |
|------|---------|
| `app.py` | Flask server: `/api/upload`, `/api/jobs/<id>`, `/api/jobs/<id>/timeline`, `/jobs/<id>/video` |
| `lane_pipeline.py` | Vehicle model + ByteTrack, ambulance model, lane assignment, annotated H.264 video, `timeline.json` |
| `signal_logic.py` | Priority and timing controller (ambulance pre-emption, fair rotation, anti-starvation) |
| `prepare_datasets.py` | Converts the two Roboflow OBB datasets to YOLO boxes (ambulance set gets 2,200 junction images as negatives) |
| `train_models.py` | `python train_models.py ambulance` / `vehicles` (YOLO11n, GPU, batch 8) |

Lane layouts: **2x2 grid** (Lane 1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right) or **single junction** (1 North, 2 East, 3 South, 4 West).

Models are saved in `runs/four_lane/{ambulance,intersection_vehicles}/weights/best.pt`.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| Ambulance (stage 3: 5,500 background images added, best epoch 5) | 0.81 | 0.82 | 0.79 | 0.65 |
| Intersection vehicles (8 epochs) | 0.74 | 0.66 | 0.69 | 0.43 |

Vehicle classes (identified from samples, the dataset has no names): van, car, motorcycle, pedestrian, truck. Pedestrians are not counted.

Ambulance detection uses confidence 0.70, ignores boxes covering more than 30% of a lane, and needs 4 hits in 5 analysed frames; without these the model flagged ordinary vans, pickups and whole-lane boxes on junction footage. A brief false alarm can still occur on large white/green minibuses. Accuracy on real CCTV junction video is lower than the validation numbers because the ambulance images are mostly close-ups.

---

## 1. What has been done so far

| # | Module | Status |
|---|--------|--------|
| 1 | Vehicle detection (YOLO11-S, UVH-26 weights) | Done |
| 2 | Multi-object vehicle tracking (DeepSORT) | Done |
| 3 | Siren / light-bar dataset preparation (2 Roboflow datasets merged) | Done |
| 4 | Custom siren detector training (YOLO11n, 30 epochs, CPU) | Done |
| 5 | Siren-to-vehicle association (emergency candidate detection) | Done |
| 6 | Annotated output video + web-compatible re-encoding | Done |
| 7 | Live statistics exported to `traffic_data.json` | Done |
| 8 | Flask backend + HTML/CSS/JS dashboard | Done |
| 9 | Lane reference frame capture | Done (helper only) |
| 10 | Lane density analysis | Pending |
| 11 | Adaptive signal timing | Pending |
| 12 | Emergency priority signal logic | Pending |

---

## 2. Pipeline overview

```mermaid
flowchart LR
    A[videos/video1.mp4] --> B[Vehicle model<br/>UVH-26-MV-YOLOv11-S]
    A --> C[Siren model<br/>custom YOLO11n best.pt]
    B --> D[DeepSORT tracker]
    D --> E[Associate siren with vehicle track]
    C --> E
    E --> F[Annotated video<br/>outputs/traffic_tracking_annotated.mp4]
    E --> G[traffic_data.json]
    F --> H[convert_video.py<br/>H.264 web MP4]
    H --> I[Flask app.py]
    G --> I
    I --> J[Dashboard in browser]
```

### Step by step

1. **Vehicle detection** - `models/UVH-26-MV-YOLOv11-S.pt` (a YOLO11-S model trained on the UVH-26 Indian traffic dataset) detects vehicles in every processed frame (confidence 0.25).
2. **Tracking** - Detections are passed to DeepSORT (`deep_sort_realtime`, MobileNet embedder, `max_age=20`, `n_init=2`, `max_iou_distance=0.7`) so each vehicle keeps a persistent ID.
3. **Siren detection** - A separately trained single-class YOLO model (`siren`) finds siren / emergency light-bar regions in the same frame.
4. **Emergency association** - If the center of a siren box falls inside a confirmed vehicle track box, that track is flagged as an *Emergency Candidate* (drawn in red). Normal vehicles are drawn in green, siren boxes in magenta.
5. **Frame skipping** - Every 2nd frame is processed (`FRAME_SKIP = 2`) to keep CPU inference manageable.
6. **Output** - Annotated frames are written to a video, and live counters are written to `traffic_data.json` after every processed frame.
7. **Web playback** - The OpenCV `mp4v` output is re-encoded to H.264 (`convert_video.py`) so browsers can play it.
8. **Dashboard** - Flask serves the video and an `/api/status` endpoint; the front end reads it and updates the cards.

---

## 3. Project structure

```
TraffiSense-AI-main/
├── app.py                     # Flask server (dashboard, /video, /api/status)
├── test_tracking.py           # MAIN pipeline: detection + DeepSORT + siren + JSON stats + video
├── test_video.py              # Earlier version: detection + siren on video (no tracking)
├── test_detection.py          # Vehicle detection on a single image
├── test_siren.py              # Siren model test on a single image
├── train_siren.py             # Trains the siren detector
├── combine_siren_datasets.py  # Merges two Roboflow datasets into Siren_Combined
├── convert_video.py           # Re-encodes output video to browser-friendly H.264
├── capture_lane_frame.py      # Saves a reference frame (at 10 s) for future lane marking
├── traffic_data.json          # Latest statistics produced by the pipeline
├── yolo11n.pt                 # Pretrained base model used for siren training
├── models/
│   └── UVH-26-MV-YOLOv11-S.pt # Vehicle detection weights
├── datasets/
│   ├── Martin_Siren/          # Roboflow dataset, 213 images
│   ├── UKNAU_Siren/           # Roboflow dataset, 2581 images
│   └── Siren_Combined/        # Merged dataset (YOLO format, 1 class: siren)
├── runs/detect/runs/siren/train/   # Siren training output (weights/best.pt, results.csv, plots)
├── videos/video1.mp4          # Input traffic video
├── outputs/                   # Annotated videos and lane_reference.jpg
├── test_images/               # Sample images for testing
├── templates/dashboard.html   # Dashboard page
└── static/
    ├── css/style.css          # Dashboard styling
    └── js/dashboard.js        # Fetches /api/status and updates UI
```

---

## 4. Siren detection model

### Dataset preparation (`combine_siren_datasets.py`)
- Combines **Martin_Siren** (213 images) and **UKNAU_Siren** (2581 images), both exported from Roboflow in YOLO format.
- Copies image/label pairs into `datasets/Siren_Combined/{images,labels}/{train,valid,test}`.
- Prefixes filenames (`martin_`, `uknau_`) to avoid name collisions.
- Skips images without a label file and handles `val` vs `valid` folder naming.
- Writes `data.yaml` with a single class: `siren`.

### Training (`train_siren.py`)
- Base model: `yolo11n.pt`
- Epochs: 30 (early-stopping patience 8), image size 640, batch 2
- CPU only (`device="cpu"`, `workers=0`)
- Output: `runs/detect/runs/siren/train/weights/best.pt`

### Training results (from `results.csv`)

| Metric | Epoch 1 | Epoch 30 |
|--------|---------|----------|
| Precision | 0.294 | 0.525 |
| Recall | 0.238 | 0.498 |
| mAP@50 | 0.201 | 0.541 |
| mAP@50-95 | 0.075 | 0.255 |

Training loss decreased steadily (box 2.16 -> 1.63, cls 4.25 -> 1.48) and mAP was still improving at epoch 30, so more epochs, more data, or a GPU would likely improve the model.

---

## 5. Latest results (`traffic_data.json`)

From the last processed run of `video1.mp4`:

| Field | Value |
|-------|-------|
| `vehicles_detected` (cumulative detections) | 3665 |
| `tracked_vehicles` (currently tracked) | 4 |
| `emergency_detected` | true |
| `emergency_vehicles` (unique emergency track IDs) | 47 |
| `siren_detections` | 237 |
| `processed_frames` | 585 |

Note: `emergency_vehicles` is high because DeepSORT can assign new IDs to the same vehicle across occlusions, and the siren model has modest precision. Treat it as "emergency candidates", not confirmed vehicles.

---

## 6. Web dashboard

Run by `app.py` (Flask).

**Routes**
- `/` - dashboard page
- `/video` - serves `outputs/traffic_tracking_web.mp4`
- `/api/status` - returns `traffic_data.json` plus module status flags

**Dashboard sections**
- **Sidebar** - Dashboard, Video Analysis, Traffic Analytics, Emergency Monitoring, Settings
- **Video Analysis** - plays the AI-annotated video
- **Metric cards** - Vehicles Detected, Tracked Vehicles, Emergency Status, Processing Status (live from the API)
- **Traffic Analysis by Lane** - UI for 4 lanes with count, density bar and signal light (currently placeholder values: density "Pending")
- **Emergency Monitoring** - shows emergency state, detection method (siren / light bar) and tracker; priority logic marked "Pending"
- **System Modules** - Working: YOLO Detection, DeepSORT Tracking, Emergency Detection. Pending: Lane Density, Adaptive Signal, Emergency Priority.

---

## 7. Setup and usage

### Requirements
Python 3.9+ and the following packages (no `requirements.txt` exists yet):

```
pip install ultralytics opencv-python deep-sort-realtime flask imageio-ffmpeg
```

### Run order

1. **(Optional) Rebuild the siren dataset and retrain**
   ```
   python combine_siren_datasets.py
   python train_siren.py
   ```
2. **Quick tests**
   ```
   python test_detection.py     # vehicle detection on an image
   python test_siren.py         # siren detection on an image
   python test_video.py         # detection + siren on video (no tracking)
   ```
3. **Run the full pipeline** (produces `outputs/traffic_tracking_annotated.mp4` and `traffic_data.json`)
   ```
   python test_tracking.py
   ```
4. **Convert the video for the browser**
   ```
   python convert_video.py
   ```
5. **Start the dashboard**
   ```
   python app.py
   ```
   Open http://127.0.0.1:5000

### Path configuration
Several scripts contain hard-coded paths from the original machine (`C:\Users\shrad\Documents\TraffiSense\...`):
`train_siren.py`, `test_siren.py`, `test_tracking.py`, `capture_lane_frame.py`, and `datasets/Siren_Combined/data.yaml`. Update them to this project's location before running. `test_video.py` and `app.py` already use paths relative to the script.

---

## 8. Known limitations

- Runs on CPU only; processing and training are slow (30 epochs took about 5.8 hours).
- Siren model accuracy is moderate (mAP@50 about 0.54).
- Emergency detection relies only on the siren/light bar being visible and inside a vehicle box.
- Dashboard shows results from a pre-processed video, not a live stream; the "PROCESSING" label and lane values are static.
- The dashboard lists "YOLO11n" as the detection model, but vehicle detection uses the YOLO11-S UVH-26 weights (YOLO11n is the siren model's base).
- Hard-coded absolute paths in several scripts (see section 7).
- Lane counts, signal states and density bars in the UI are placeholders.

---

## 9. Next steps

1. **Lane density** - Use `capture_lane_frame.py` to get a reference frame, define 4 lane regions, and count tracked vehicles per lane.
2. **Adaptive signal timing** - Compute green time per lane from density.
3. **Emergency priority** - Give the lane containing an emergency vehicle immediate green.
4. **Dashboard integration** - Feed lane counts and signal states into `traffic_data.json` and the lane panel.
5. **Model improvement** - Train the siren model longer / on GPU, add more data, and add temporal confirmation (e.g. siren seen in N consecutive frames) to reduce false positives.
6. **Housekeeping** - Add `requirements.txt`, replace hard-coded paths with relative ones, and support live/RTSP input.
