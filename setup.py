from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_images"
CLASSES = ["person", "mobile_phone", "laptop", "headphones"]

for class_name in CLASSES:
    folder = RAW_DIR / class_name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Ready: {folder}")

for folder in [
    BASE_DIR / "dataset" / "images",
    BASE_DIR / "dataset" / "labels",
    BASE_DIR / "runs",
    BASE_DIR / "detected_images",
]:
    folder.mkdir(parents=True, exist_ok=True)

print("\nProject folders are ready!")
print("Put each picture into the matching raw_images subfolder.")
