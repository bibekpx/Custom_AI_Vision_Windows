"""
Dataset preparation script for YOLO object detection.

Inspects raw_images/, validates images, and prepares the dataset
in YOLO format with 80/10/10 train/valid/test splitting.
"""

from pathlib import Path
import shutil
import sys
import cv2
import yaml
import random

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_images"
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["headphones", "laptop", "mobile_phone", "person"]


def is_valid_image(path: Path) -> bool:
    """Check if an image file is valid and not corrupted."""
    try:
        img = cv2.imread(str(path))
        if img is None:
            return False
        # Check that image has valid dimensions
        if len(img.shape) != 3 or img.shape[0] < 1 or img.shape[1] < 1:
            return False
        return True
    except Exception:
        return False


def detect_image_files(folder: Path) -> list[Path]:
    """Detect and return valid image files in a folder."""
    images = []
    if not folder.exists():
        return images
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            if is_valid_image(p):
                images.append(p)
            else:
                print(f"  WARNING: Corrupted or invalid image: {p.name}")
    return images


def main():
    print("=" * 60)
    print("DATASET PREPARATION TOOL")
    print("=" * 60)

    # Check raw_images directory
    if not RAW_DIR.exists():
        print(f"\nERROR: raw_images/ directory not found at: {RAW_DIR}")
        print("Please create raw_images/ with class subfolders:")
        print("  raw_images/headphones/")
        print("  raw_images/laptop/")
        print("  raw_images/mobile_phone/")
        print("  raw_images/person/")
        sys.exit(1)

    # Class folders we expect
    class_folders = ["headphones", "laptop", "mobile_phone", "person"]

    # Inspect each class folder
    all_images = {}
    for class_name in class_folders:
        class_folder = RAW_DIR / class_name
        images = detect_image_files(class_folder)
        all_images[class_name] = images
        if images:
            print(f"Found {len(images)} valid image(s) in raw_images/{class_name}/")
        else:
            print(f"No valid images found in raw_images/{class_name}/")

    total_images = sum(len(v) for v in all_images.values())
    if total_images == 0:
        print("\nNO VALID IMAGES FOUND.")
        print("Add images to raw_images/<class_folder> directories.")
        print("Supported formats: .jpg, .jpeg, .png, .bmp, .webp")
        sys.exit(1)

    # Shuffle with reproducible seed
    random.seed(42)

    # Prepare output folders: 80% train, 10% valid, 10% test
    shuffled = {}
    for class_name in class_folders:
        images = all_images[class_name]
        if not images:
            # No images in this class - create empty split records
            shuffled[class_name] = {
                "train": [],
                "valid": [],
                "test": [],
            }
            continue
        random.shuffle(images)
        n = len(images)
        train_end = max(1, int(n * 0.80))
        valid_end = train_end + int((n - train_end) * 0.5)  # remaining 50/50 = 10% each

        shuffled[class_name] = {
            "train": images[:train_end],
            "valid": images[train_end:valid_end],
            "test": images[valid_end:],
        }

    # Count images per split
    split_counts = {"train": 0, "valid": 0, "test": 0}
    for class_name in class_folders:
        for split in ["train", "valid", "test"]:
            split_counts[split] += len(shuffled[class_name][split])

    print(f"\nDataset split:")
    print(f"  Train: {split_counts['train']} images ({split_counts['train']/total_images*100:.1f}%)")
    print(f"  Valid: {split_counts['valid']} images ({split_counts['valid']/total_images*100:.1f}%)")
    print(f"  Test:  {split_counts['test']} images ({split_counts['test']/total_images*100:.1f}%)")
    print(f"  Total: {total_images} images")

    # Create dataset directory structure
    for split in ["train", "valid", "test"]:
        for folder_type in ["images", "labels"]:
            (DATASET_DIR / folder_type / split).mkdir(parents=True, exist_ok=True)

    # Clear any previous label files to prevent duplicates
    for split in ["train", "valid", "test"]:
        label_folder = DATASET_DIR / "labels" / split
        if label_folder.exists():
            for f in label_folder.iterdir():
                if f.is_file():
                    f.unlink()

    # Copy images and create empty label files (no annotations yet)
    for class_name in class_folders:
        class_images = shuffled[class_name]
        for split in ["train", "valid", "test"]:
            for img_path in class_images[split]:
                # Use class folder name + original filename for uniqueness
                unique_name = f"{class_name}_{img_path.stem}{img_path.suffix.lower()}"
                img_dest = DATASET_DIR / "images" / split / unique_name
                label_dest = DATASET_DIR / "labels" / split / f"{Path(unique_name).stem}.txt"
                shutil.copy2(img_path, img_dest)
                # Create empty label file (no boxes = not yet annotated)
                label_dest.write_text("", encoding="utf-8")

    # Generate data.yaml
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

    print(f"\nDataset YAML: {DATASET_DIR / 'data.yaml'}")
    print("\nDataset preparation complete!")
    print(f"  Images copied to dataset/images/<split>/")
    print(f"  Label files created (empty - annotate using annotate.py)")
    print(f"  For each image, run: python annotate.py")
    print(f"  Then run: python train.py")

    # Report any missing annotations
    print("\n--- Annotation Status ---")
    for split in ["train", "valid", "test"]:
        label_folder = DATASET_DIR / "labels" / split
        if label_folder.exists():
            label_files = list(label_folder.glob("*.txt"))
            empty_labels = sum(
                1 for f in label_files
                if f.read_text(encoding="utf-8").strip() == ""
            )
            print(f"  {split}: {len(label_files)} label files, {empty_labels} empty (not yet annotated)")


if __name__ == "__main__":
    main()