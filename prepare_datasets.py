"""Converts the two Roboflow OBB datasets to plain YOLO detection datasets.

- Intersection vehicles: 5 classes (names inferred from sample images, see CLASS_NAMES).
- Ambulance: both source classes are ambulances, merged into a single class.

Roboflow exports several augmented copies per source frame; copies are kept
together so the train/val split has no leakage.
"""
import os
import random
import shutil
import sys

DOWNLOADS = r"C:\Users\Aashish.Suryawanshi\Downloads"
TRAFFIC_SRC = os.path.join(DOWNLOADS, "Traffic Intersection Vehicle Detection.v11i.yolov8-obb")
AMBULANCE_SRC = os.path.join(DOWNLOADS, "Ambulance.v1i.yolov8-obb")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAFFIC_OUT = os.path.join(BASE_DIR, "datasets", "Intersection_Vehicles")
AMBULANCE_OUT = os.path.join(BASE_DIR, "datasets", "Ambulance_Combined")

# Dataset ships no names; these were identified by viewing sample crops of each class id.
TRAFFIC_CLASS_NAMES = ["van", "car", "motorcycle", "pedestrian", "truck"]

random.seed(42)


def polygon_to_bbox(parts):
    xs = [float(v) for v in parts[1::2]]
    ys = [float(v) for v in parts[2::2]]
    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def convert_label(path, class_map):
    lines = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 9:
                continue
            cls = class_map.get(int(parts[0]))
            if cls is None:
                continue
            cx, cy, w, h = polygon_to_bbox(parts[:9])
            if w <= 0.002 or h <= 0.002:
                continue
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def group_key(name):
    return name.split("_jpg.rf.")[0]


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(src_splits, out_dir, class_map, names, val_ratio):
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split))
        os.makedirs(os.path.join(out_dir, "labels", split))

    items = []
    for split_dir, force_val in src_splits:
        img_dir = os.path.join(split_dir, "images")
        lbl_dir = os.path.join(split_dir, "labels")
        if not os.path.isdir(img_dir):
            continue
        for img in os.listdir(img_dir):
            lbl = os.path.join(lbl_dir, os.path.splitext(img)[0] + ".txt")
            if os.path.isfile(lbl):
                items.append((os.path.join(img_dir, img), lbl, force_val))

    groups = sorted({group_key(os.path.basename(i[0])) for i in items})
    random.shuffle(groups)
    val_groups = set(groups[: max(1, int(len(groups) * val_ratio))])

    counts = {"train": 0, "val": 0}
    for img, lbl, force_val in items:
        split = "val" if force_val or group_key(os.path.basename(img)) in val_groups else "train"
        lines = convert_label(lbl, class_map)
        if not lines:
            continue
        name = os.path.basename(img)
        link_or_copy(img, os.path.join(out_dir, "images", split, name))
        with open(os.path.join(out_dir, "labels", split, os.path.splitext(name)[0] + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        counts[split] += 1

    with open(os.path.join(out_dir, "data.yaml"), "w") as f:
        f.write(f"path: {out_dir.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\n\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    print(out_dir, counts)


def add_negatives(out_dir, src_dir, train_count, val_count, per_group=1):
    """Adds junction images with no ambulance (empty labels). The ambulance set has no
    background images, so without these the model flags every vehicle as an ambulance."""
    img_dir = os.path.join(src_dir, "images")
    by_group = {}
    for img in sorted(os.listdir(img_dir)):
        by_group.setdefault(group_key(img), []).append(img)
    existing = set(os.listdir(os.path.join(out_dir, "images", "train"))) | set(
        os.listdir(os.path.join(out_dir, "images", "val"))
    )
    picks = [img for imgs in by_group.values() for img in imgs[:per_group] if "neg_" + img not in existing]
    random.shuffle(picks)
    for split, subset in ("val", picks[:val_count]), ("train", picks[val_count:val_count + train_count]):
        for img in subset:
            name = "neg_" + img
            link_or_copy(os.path.join(img_dir, img), os.path.join(out_dir, "images", split, name))
            open(os.path.join(out_dir, "labels", split, os.path.splitext(name)[0] + ".txt"), "w").close()
    print("negatives added:", train_count, val_count)


if __name__ == "__main__":
    build(
        [(os.path.join(TRAFFIC_SRC, "train"), False)],
        TRAFFIC_OUT,
        {i: i for i in range(len(TRAFFIC_CLASS_NAMES))},
        TRAFFIC_CLASS_NAMES,
        val_ratio=0.05,
    )
    build(
        [(os.path.join(AMBULANCE_SRC, "train"), False), (os.path.join(AMBULANCE_SRC, "test"), True)],
        AMBULANCE_OUT,
        {0: 0, 1: 0},
        ["ambulance"],
        val_ratio=0.1,
    )
    add_negatives(AMBULANCE_OUT, os.path.join(TRAFFIC_SRC, "train"), 5000, 200, per_group=3)
    sys.exit(0)
