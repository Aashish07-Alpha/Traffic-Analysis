from flask import Flask, render_template, send_from_directory, jsonify
import os
import json


app = Flask(__name__)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "outputs"
)

DATA_FILE = os.path.join(
    BASE_DIR,
    "traffic_data.json"
)


# =========================================================
# VIDEO FILE
# =========================================================

VIDEO_FILE = "traffic_tracking_web.mp4"


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def dashboard():

    return render_template(
        "dashboard.html"
    )


# =========================================================
# VIDEO
# =========================================================

@app.route("/video")
def video():

    return send_from_directory(
        OUTPUT_FOLDER,
        VIDEO_FILE,
        mimetype="video/mp4"
    )


# =========================================================
# AI STATUS API
# =========================================================

@app.route("/api/status")
def status():

    # Default values
    traffic_data = {
        "vehicles_detected": 0,
        "tracked_vehicles": 0,
        "emergency_detected": False,
        "emergency_vehicles": 0,
        "siren_detections": 0,
        "processed_frames": 0
    }


    # Read traffic_data.json
    if os.path.exists(DATA_FILE):

        try:

            with open(
                DATA_FILE,
                "r"
            ) as file:

                traffic_data = json.load(
                    file
                )

        except Exception as error:

            print(
                "Error reading traffic_data.json:",
                error
            )


    # Add system/module status
    traffic_data["system"] = "TraffiSense"

    traffic_data["vehicle_detection"] = "Working"

    traffic_data["deep_sort_tracking"] = "Working"

    traffic_data["emergency_detection"] = "Working"

    traffic_data["lane_density"] = "Pending"

    traffic_data["adaptive_signal"] = "Pending"

    traffic_data["emergency_priority"] = "Pending"


    return jsonify(
        traffic_data
    )


# =========================================================
# RUN FLASK
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )