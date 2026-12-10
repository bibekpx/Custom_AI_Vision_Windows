"""
Simple manual annotation tool for YOLO object detection.

Workflows:
1. Put images into raw_images/person, raw_images/mobile_phone,
   raw_images/laptop, or raw_images/headphones.
2. Run this file (recommended from project root with venv activated).
3. For each image, draw a rectangle around every visible object
   belonging to that image's folder class.
4. Press ENTER or SPACE to accept each rectangle.
5. Press C to finish/skip the current image.
6. Press Q to quit.

Note: This simple workflow assumes each image is placed in the folder
matching the class you are annotating. If an image contains multiple
target classes, make a separate copy in each relevant class folder and
annotate the matching class in each copy.

Required packages (pre-installed with project dependencies):
- opencv-python (cv2)
- PyYAML (yaml)
- ultralytics
- numpy
"""

from pathlib import Path
import sys
import os

# Ensure project root is in path for package resolution
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import required packages (pre-installed for 4GB RAM CPU-only YOLO)
try:
    import cv2
except ImportError:
    raise ImportError(
        "opencv-python is required. Install with: pip install opencv-python"
    )

try:
    import yaml
except ImportError:
    raise ImportError(
        "PyYAML is required. Install with: pip install PyYAML"
    )

import shutil
import random

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_images"
DATASET_DIR = BASE_DIR / "dataset"
CLASS_NAMES = ["person", "mobile_phone", "laptop", "headphones"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def ensure_folders():
    for split in ["train", "valid", "test"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

def yolo_line(class_id, x1, y1, x2, y2, width, height):
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"

def main():
    ensure_folders()
    annotated = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        class_folder = RAW_DIR / class_name
        class_folder.mkdir(parents=True, exist_ok=True)
        images = sorted(
            p for p in class_folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not images:
            print(f"No images found in: {class_folder}")
            continue

        print(f"\nAnnotating {class_name}: {len(images)} image(s)")

        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable image: {image_path.name}")
                continue

            height, width = image.shape[:2]
            boxes = []

            while True:
                preview = image.copy()
                cv2.putText(
                    preview,
                    f"Class: {class_name} | Draw box, ENTER=accept, C=finish, Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2
                )
                cv2.imshow("Custom YOLO Annotation", preview)
                roi = cv2.selectROI(
                    "Custom YOLO Annotation", image,
                    showCrosshair=True, fromCenter=False
                )
                x, y, w, h = map(int, roi)

                if w == 0 or h == 0:
                    break

                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(width, x + w), min(height, y + h)
                if x2 > x1 and y2 > y1:
                    boxes.append(yolo_line(
                        class_id, x1, y1, x2, y2, width, height
                    ))

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cv2.destroyAllWindows()
                    print("Annotation stopped by user.")
                    return

            if boxes:
                annotated.append((image_path, class_id, boxes))
                print(f"Annotated: {image_path.name} ({len(boxes)} box(es))")
            else:
                print(f"No boxes saved for: {image_path.name}")

    cv2.destroyAllWindows()

    if not annotated:
        print("\nNo annotations were created. Add images and annotate them first.")
        return

    random.seed(42)
    random.shuffle(annotated)

    total = len(annotated)
    train_end = max(1, int(total * 0.70))
    valid_end = train_end + (int(total * 0.20) if total >= 5 else 0)

    splits = {
        "train": annotated[:train_end],
        "valid": annotated[train_end:valid_end],
        "test": annotated[valid_end:],
    }

    # For very small datasets, keep at least one validation image if possible.
    if total >= 2 and not splits["valid"]:
        splits["valid"] = [splits["train"].pop()]

    # Clear previous generated dataset files.
    for split in ["train", "valid", "test"]:
        for folder_type in ["images", "labels"]:
            folder = DATASET_DIR / folder_type / split
            folder.mkdir(parents=True, exist_ok=True)
            for old_file in folder.iterdir():
                if old_file.is_file():
                    old_file.unlink()

    for split, records in splits.items():
        for index, (source, class_id, boxes) in enumerate(records):
            unique_name = f"{source.parent.name}_{source.stem}_{index}{source.suffix.lower()}"
            image_dest = DATASET_DIR / "images" / split / unique_name
            label_dest = DATASET_DIR / "labels" / split / f"{Path(unique_name).stem}.txt"
            shutil.copy2(source, image_dest)
            label_dest.write_text("\n".join(boxes) + "\n", encoding="utf-8")

    yaml_data = {
        "path": str(DATASET_DIR.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    (DATASET_DIR / "data.yaml").write_text(
        yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8"
    )

    print("\nDataset created successfully!")
    for split, records in splits.items():
        print(f"{split}: {len(records)} image(s)")
    print(f"Dataset YAML: {DATASET_DIR / 'data.yaml'}")
    print("\nNext step: run python train.py")

if __name__ == "__main__":
    main()
