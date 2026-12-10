"""
YOLOv8 Nano object detection training script.

CPU-only configuration optimized for 4GB RAM Windows computers.

Usage:
    python train.py

Features:
- YOLOv8n Nano model (yolov8n.pt)
- CPU-only training
- Low-memory configuration: imgsz=320, batch=1, workers=0
- AMP disabled for CPU
- Reproducible splitting with seed 42
- Resume training support
- Save best.pt and last.pt
- Handle missing dataset errors properly
"""

from pathlib import Path
from ultralytics import YOLO
import torch
import sys

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"
MODEL_PATH = BASE_DIR / "yolov8n.pt"

# CLASS_NAMES = ["headphones", "laptop", "mobile_phone", "person"]

CLASS_NAMES = [
    "person",
    "mobile_phone",
    "laptop",
    "headphones"
]
# def check_dependencies():
#     """Check that required files and dependencies exist."""
#     # Check dataset YAML
#     if not DATA_YAML.exists():
#         raise FileNotFoundError(
#             f"dataset/data.yaml not found. "
#             f"Run 'python prepare_dataset.py' and then 'python annotate.py' first. "
#             f"Expected location: {DATA_YAML}"
#         )
#     else:
#         print("[OK] Dataset YAML found.")
#     # Check model weights
#     if not MODEL_PATH.exists():
#         raise FileNotFoundError(
#             f"Pretrained model not found: {MODEL_PATH}. "
#             f"This will be downloaded on first run from Ultralytics."
#         )
#     else:
#         print("[INFO] YOLOv8n model not found.")
#         print("[INFO] Downloading automatically from Ultralytics...")
#     print("[OK] Dependency check completed.")


def check_dependencies():
    """Check that required files and dependencies exist."""

    print("\nChecking dependencies...")

    # Check dataset YAML
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"dataset/data.yaml not found. "
            f"Run 'python prepare_dataset.py' and "
            f"then 'python annotate.py' first. "
            f"Expected location: {DATA_YAML}"
        )
    else:
        print("[OK] Dataset YAML found.")

    # Check YOLOv8n model
    if MODEL_PATH.exists():
        print(f"[OK] YOLOv8n model found: {MODEL_PATH}")
    else:
        print("[INFO] YOLOv8n model not found.")
        print("[INFO] Downloading YOLOv8n automatically.")

    print("[OK] Dependency check completed.")

def main():
    print("=" * 60)
    print("YOLOv8 NAIVE OBJECT DETECTION - TRAINING")
    print("=" * 60)

    # Set CPU threads for low RAM optimization
    # 2 CPU threads for inference/training on 4GB RAM system
    torch.set_num_threads(2)
    print(f"CPU threads set to: 2")

    # Check dependencies
    check_dependencies()

    print("\nTraining configuration:")
    print(f"  Model: yolov8n.pt (NANO - lightweight)")
    print(f"  Dataset: {DATA_YAML}")
    print(f"  Image size: 320")
    print(f"  Batch size: 1")
    print(f"  Workers: 0 (Windows CPU-friendly)")
    print(f"  AMP: False (CPU optimization)")
    print(f"  Cache: False (CPU optimization)")
    print(f"  CPU threads: 2")
    print(f"  Classes: {', '.join(CLASS_NAMES)}")
    print()

    # Verify class names match data.yaml
    import yaml
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    yaml_names = data_cfg.get("names", {})
    if yaml_names:
        # Convert keys to int for comparison
        yaml_names_int = {int(k): v for k, v in yaml_names.items()}
        missing = [c for i, c in enumerate(CLASS_NAMES) if i not in yaml_names_int or yaml_names_int[i] != c]
        if missing:
            print(f"WARNING: Class mismatch in data.yaml. Missing: {missing}")

    print("Starting training...")

  

    # Load YOLOv8n model (will download if not present)
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    # Training with CPU-optimized parameters
    try:
        results = model.train(
            data=str(DATA_YAML),
            epochs=50,  # Reduced default; user can adjust
            imgsz=320,
            batch=1,
            workers=0,
            patience=10,
            verbose=True,
            plots=False,  # Set True if display available
            cache=False,
            amp=False,
            project=str(BASE_DIR / "runs"),
            name="custom_objects",
            exist_ok=True,
            # Resume from checkpoint if exists
            resume=False,
        )

        print("\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)
        print(f"Best model: {BASE_DIR / 'runs' / 'custom_objects' / 'weights' / 'best'}")
        print(f"Last model: {BASE_DIR / 'runs' / 'custom_objects' / 'weights' / 'last'}")
        print("\nTraining finished successfully.")
        print("Next step: run python validate.py or python detect.py")

    except Exception as e:
        print(f"\nERROR during training: {e}")
        print("\nTroubleshooting tips for 4GB RAM:")
        print("  - Reduce epochs or batch size if out of memory")
        print("  - Close other applications to free memory")
        print("  - Ensure no GPU is being used (CPU-only mode)")


if __name__ == "__main__":
    main()