"""Regenerates the two 2x2 test videos in outputs/:

  test_no_ambulance.mp4   four junction CCTV runs, no ambulance
  test_one_ambulance.mp4  real ambulance footage (video1.mp4) in Lane 1, junction CCTV in Lanes 2-4

The CCTV tiles replay consecutive frames from the vehicle dataset with cross-fades; Roboflow keeps
three augmented copies per frame, so the copy closest to the previous shown frame is used.
"""
import os
import re

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE, "datasets", "Intersection_Vehicles", "images", "train")
OUT_DIR = os.path.join(BASE, "outputs")
AMBULANCE_SRC = next(
    p for p in (os.path.join(BASE, "videos", "video1.mp4"), os.path.join(OUT_DIR, "video1.mp4")) if os.path.exists(p)
)
FPS = 30
SECONDS = 30
TILE_W, TILE_H = 640, 360
T = SECONDS * FPS

by_prefix = {}
for name in os.listdir(IMG_DIR):
    m = re.match(r"(.+)-(\d+)_jpg\.rf\.", name)
    if m:
        by_prefix.setdefault(m.group(1), {}).setdefault(int(m.group(2)), []).append(name)


def densest_start(frames, exclude=()):
    ns = np.array(sorted(frames))
    best, best_n = None, -1
    for n0 in ns:
        if any(abs(n0 - e) < T for e in exclude):
            continue
        cnt = int(((ns >= n0) & (ns < n0 + T)).sum())
        if cnt > best_n:
            best, best_n = int(n0), cnt
    return best


def load(name):
    img = cv2.imread(os.path.join(IMG_DIR, name))
    y = (img.shape[0] - TILE_H) // 2
    return img[y:y + TILE_H, :TILE_W]


def build_tile(frames, n0):
    ns = [n for n in sorted(frames) if n0 <= n < n0 + T]
    picks, prev = [], None
    for n in ns:
        cands = [load(c) for c in frames[n]]
        if prev is None:
            pick = cands[0]
        else:
            pick = min(cands, key=lambda c: np.abs(c.astype(np.int16)[::8, ::8] - prev.astype(np.int16)[::8, ::8]).mean())
        picks.append(pick)
        prev = pick

    out = []
    for k in range(T):
        pos = n0 + k
        i = max(0, int(np.searchsorted(ns, pos, side="right")) - 1)
        j = min(i + 1, len(ns) - 1)
        span = max(1, ns[j] - ns[i])
        a = min(1.0, max(0.0, (pos - ns[i]) / span)) if j != i else 0.0
        out.append(cv2.addWeighted(picks[i], 1 - a, picks[j], a, 0))
    return out


def write(path, tiles):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (TILE_W * 2, TILE_H * 2))
    for k in range(T):
        w.write(np.vstack([np.hstack([tiles[0][k], tiles[1][k]]), np.hstack([tiles[2][k], tiles[3][k]])]))
    w.release()
    print("wrote", path)


def ambulance_tile():
    cap = cv2.VideoCapture(AMBULANCE_SRC)
    out = []
    for _ in range(T):
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
        out.append(cv2.resize(f, (TILE_W, TILE_H)))
    cap.release()
    return out


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    starts = [
        ("file_mp4", densest_start(by_prefix["file_mp4"])),
        ("2023_0329_084806_090A_MP4", densest_start(by_prefix["2023_0329_084806_090A_MP4"])),
        ("2023_0330_084313_024A_MP4", densest_start(by_prefix["2023_0330_084313_024A_MP4"])),
    ]
    starts.append(("file_mp4", densest_start(by_prefix["file_mp4"], exclude=[starts[0][1]])))
    cctv = [build_tile(by_prefix[p], n0) for p, n0 in starts]

    write(os.path.join(OUT_DIR, "test_no_ambulance.mp4"), cctv)
    write(os.path.join(OUT_DIR, "test_one_ambulance.mp4"), [ambulance_tile(), cctv[1], cctv[2], cctv[3]])
