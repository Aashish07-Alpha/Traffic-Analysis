
from pathlib import Path
import shutil

# Main project folder
BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"

# Original datasets and their filename prefixes
SOURCES = [
    ("Martin_Siren", "martin"),
    ("UKNAU_Siren", "uknau")
]

# New combined dataset
OUTPUT_DIR = DATASETS_DIR / "Siren_Combined"

# Create output folders
for split in ["train", "valid", "test"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

image_extensions = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
]

total_copied = 0
missing_labels = 0

for dataset_name, prefix in SOURCES:

    dataset_dir = DATASETS_DIR / dataset_name

    for split in ["train", "valid", "test"]:

        source_split = dataset_dir / split

        # Support datasets using "val" instead of "valid"
        if not source_split.exists() and split == "valid":
            source_split = dataset_dir / "val"

        images_dir = source_split / "images"
        labels_dir = source_split / "labels"

        if not images_dir.exists() or not labels_dir.exists():
            print("Folder missing:", source_split)
            continue

        for image_file in images_dir.iterdir():

            if image_file.suffix.lower() not in image_extensions:
                continue

            label_file = labels_dir / (
                image_file.stem + ".txt"
            )

            # Only copy images with corresponding labels
            if not label_file.exists():
                print("Missing label:", image_file.name)
                missing_labels += 1
                continue

            new_image_name = prefix + "_" + image_file.name
            new_label_name = prefix + "_" + image_file.stem + ".txt"

            shutil.copy2(
                image_file,
                OUTPUT_DIR / "images" / split / new_image_name
            )

            shutil.copy2(
                label_file,
                OUTPUT_DIR / "labels" / split / new_label_name
            )

            total_copied += 1

# Write the YOLO dataset configuration
yaml_text = """path: .
train: images/train
val: images/valid
test: images/test

nc: 1
names: ['siren']
"""

with open(OUTPUT_DIR / "data.yaml", "w", encoding="utf-8") as file:
    file.write(yaml_text)

print("\nDataset preparation finished.")
print("Image-label pairs copied:", total_copied)
print("Images skipped due to missing labels:", missing_labels)
print("Output folder:", OUTPUT_DIR)