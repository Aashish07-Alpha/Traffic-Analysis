const video = document.getElementById("trafficVideo");
const laneGrid = document.getElementById("laneGrid");
const planBody = document.getElementById("planBody");

let timeline = [];

// ---------------------------------------------------------------- helpers
const $ = (id) => document.getElementById(id);

function snapshotAt(t) {
    // Last snapshot whose time is <= t (timeline is sorted by t).
    let lo = 0, hi = timeline.length - 1, best = 0;
    while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (timeline[mid].t <= t) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    return timeline[best];
}

function lightHtml(state) {
    return `<div class="light ${state}"><i></i><i></i><i></i></div>`;
}

// ---------------------------------------------------------------- render
function buildLaneCards() {
    laneGrid.innerHTML = [1, 2, 3, 4].map((n) => `
        <div class="lane-card" id="lane${n}">
            <div class="lane-head"><h3>Lane ${n}</h3><span class="rank" id="rank${n}">#-</span></div>
            <div class="lane-body">
                <div id="light${n}">${lightHtml("red")}</div>
                <div class="timer red" id="timer${n}">RED<small>waiting</small></div>
            </div>
            <div class="density-bar"><div class="density-fill" id="bar${n}"></div></div>
            <div class="lane-meta"><span>Vehicles: <b id="count${n}">0</b></span><span>Suggested: <b id="sugg${n}">--</b></span></div>
            <div class="amb-badge hidden" id="amb${n}">AMBULANCE DETECTED</div>
        </div>`).join("");
}

function render(snap) {
    if (!snap) return;
    const maxLoad = Math.max(12, ...snap.lanes.map((l) => l.load));
    let total = 0;

    snap.lanes.forEach((lane) => {
        const n = lane.lane;
        total += lane.count;
        const card = $(`lane${n}`);
        card.className = `lane-card ${lane.signal === "red" ? "" : lane.signal} ${lane.ambulance ? "has-ambulance" : ""}`;
        $(`light${n}`).innerHTML = lightHtml(lane.signal);

        const timer = $(`timer${n}`);
        timer.className = `timer ${lane.signal}`;
        timer.innerHTML = lane.signal === "red"
            ? `RED<small>wait for turn</small>`
            : `${Math.ceil(lane.remaining)}s<small>${lane.signal === "green" ? "green remaining" : "clearing"}</small>`;

        $(`rank${n}`).textContent = `Priority #${lane.rank}`;
        $(`rank${n}`).className = `rank ${lane.rank === 1 ? "first" : ""}`;
        $(`count${n}`).textContent = lane.count;
        $(`sugg${n}`).textContent = `${lane.suggested_green}s`;
        $(`bar${n}`).style.width = `${Math.min(100, (lane.load / maxLoad) * 100)}%`;
        $(`amb${n}`).classList.toggle("hidden", !lane.ambulance);
    });

    $("activeLane").textContent = snap.active_lane ? `Lane ${snap.active_lane}` : "--";
    $("phaseName").textContent = snap.emergency && snap.phase === "green" ? "EMERGENCY GREEN" : snap.phase.toUpperCase();
    $("totalVehicles").textContent = total;
    $("nextLane").textContent = snap.next_lane ? `Lane ${snap.next_lane}` : "--";

    const ambLanes = snap.lanes.filter((l) => l.ambulance).map((l) => l.lane);
    $("emergencyBanner").classList.toggle("hidden", ambLanes.length === 0);
    if (ambLanes.length) {
        $("emergencyText").textContent =
            `Ambulance in Lane ${ambLanes.join(", ")} - priority green given`;
    }

    const rows = [...snap.lanes].sort((a, b) => a.rank - b.rank);
    planBody.innerHTML = rows.map((l) => `
        <tr>
            <td><b>#${l.rank}</b></td>
            <td>Lane ${l.lane}</td>
            <td>${l.count}</td>
            <td>${l.ambulance ? '<span class="pill amb">YES</span>' : "No"}</td>
            <td><b>${l.suggested_green} s</b></td>
            <td><span class="pill ${l.signal}">${l.signal === "red" ? "RED" : l.signal.toUpperCase() + " " + Math.ceil(l.remaining) + "s"}</span></td>
        </tr>`).join("");
}

function tick() {
    if (timeline.length) render(snapshotAt(video.currentTime));
    requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- loading results
async function showJob(jobId) {
    const res = await fetch(`/api/jobs/${jobId}/timeline`);
    const data = await res.json();
    timeline = data.timeline;
    $("deviceTag").textContent = `Analysed on ${data.summary.device}`;
    $("videoPlaceholder").classList.add("hidden");
    video.src = `/jobs/${jobId}/video`;
    video.load();
    render(timeline[0]);
    video.play().catch(() => {});
}

async function pollJob(jobId) {
    $("progressBox").classList.remove("hidden");
    while (true) {
        const res = await fetch(`/api/jobs/${jobId}`);
        const job = await res.json();
        const pct = Math.round((job.progress || 0) * 100);
        $("progressFill").style.width = `${pct}%`;
        $("progressPct").textContent = `${pct}%`;
        $("progressLabel").textContent =
            job.status === "queued" ? "Queued..." : "Detecting vehicles, ambulances and computing signal timing...";
        if (job.status === "done") break;
        if (job.status === "error") throw new Error(job.error || "Processing failed");
        await new Promise((r) => setTimeout(r, 1000));
    }
    $("progressBox").classList.add("hidden");
    await showJob(jobId);
}

$("videoInput").addEventListener("change", (e) => {
    $("fileName").textContent = e.target.files[0] ? e.target.files[0].name : "Choose four-lane video";
});

$("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("videoInput").files[0];
    if (!file) return;
    const btn = $("analyseBtn");
    btn.disabled = true;

    const body = new FormData();
    body.append("video", file);
    body.append("layout", $("layoutSelect").value);

    try {
        $("progressBox").classList.remove("hidden");
        $("progressLabel").textContent = "Uploading...";
        const res = await fetch("/api/upload", { method: "POST", body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Upload failed");
        await pollJob(data.job_id);
    } catch (err) {
        $("progressLabel").textContent = `Error: ${err.message}`;
    } finally {
        btn.disabled = false;
    }
});

// ---------------------------------------------------------------- init
buildLaneCards();
requestAnimationFrame(tick);
fetch("/api/latest").then((r) => r.json()).then((d) => { if (d.job_id) showJob(d.job_id); });
