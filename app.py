import json
import os
import re
import threading
import uuid

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "outputs", "jobs")
os.makedirs(JOBS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")

jobs = {}  # job_id -> {"status", "progress", "error"} for jobs started in this process
gpu_lock = threading.Lock()


def job_dir(job_id):
    if not JOB_ID_RE.match(job_id):
        abort(404)
    return os.path.join(JOBS_DIR, job_id)


def run_job(job_id, video_path, layout):
    from lane_pipeline import process_video  # lazy import so the server starts fast

    job = jobs[job_id]
    with gpu_lock:
        job["status"] = "processing"
        try:
            process_video(
                video_path,
                os.path.join(JOBS_DIR, job_id),
                layout=layout,
                progress=lambda p: job.update(progress=round(p, 3)),
            )
            job["status"] = "done"
        except Exception as error:  # surfaced to the UI
            job["status"] = "error"
            job["error"] = str(error)


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    file = request.files.get("video")
    layout = request.form.get("layout", "grid")
    if file is None or not file.filename:
        return jsonify(error="No video selected."), 400
    if layout not in ("grid", "cross"):
        return jsonify(error="Unknown lane layout."), 400
    ext = os.path.splitext(secure_filename(file.filename))[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(error="Unsupported video type."), 400

    job_id = uuid.uuid4().hex
    folder = os.path.join(JOBS_DIR, job_id)
    os.makedirs(folder)
    video_path = os.path.join(folder, "input" + ext)
    file.save(video_path)

    jobs[job_id] = {"status": "queued", "progress": 0.0}
    threading.Thread(target=run_job, args=(job_id, video_path, layout), daemon=True).start()
    return jsonify(job_id=job_id)


@app.route("/api/jobs/<job_id>")
def status(job_id):
    folder = job_dir(job_id)
    if job_id in jobs:
        return jsonify(jobs[job_id])
    if os.path.exists(os.path.join(folder, "timeline.json")):
        return jsonify(status="done", progress=1.0)
    abort(404)


@app.route("/api/jobs/<job_id>/timeline")
def timeline(job_id):
    path = os.path.join(job_dir(job_id), "timeline.json")
    if not os.path.exists(path):
        abort(404)
    with open(path) as f:
        return jsonify(json.load(f))


@app.route("/jobs/<job_id>/video")
def video(job_id):
    return send_from_directory(job_dir(job_id), "annotated.mp4", mimetype="video/mp4", conditional=True)


@app.route("/api/latest")
def latest():
    done = [
        (os.path.getmtime(os.path.join(JOBS_DIR, d, "timeline.json")), d)
        for d in os.listdir(JOBS_DIR)
        if JOB_ID_RE.match(d) and os.path.exists(os.path.join(JOBS_DIR, d, "timeline.json"))
    ]
    return jsonify(job_id=max(done)[1] if done else None)


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
