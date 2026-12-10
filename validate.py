
"""
YOLOv8 Nano Object Detection Validation Script.

Features:
- Load trained best.pt model
- Calculate mAP50 and mAP50-95
- Calculate Precision and Recall
- Per-class validation metrics
- CPU-only operation
- Save validation report
"""

from pathlib import Path
import yaml
import torch
import numpy as np
from ultralytics import YOLO

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "custom_objects" /
    "weights" / "best.pt"
)

DATA_YAML = BASE_DIR / "dataset" / "data.yaml"

REPORT_PATH = BASE_DIR / "runs" / "validation_report.txt"


# ==========================================
# CHECK FILES
# ==========================================

def check_files():

    print("\nChecking files...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run train.py first."
        )

    print("[OK] Trained model found.")

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_YAML}"
        )

    print("[OK] Dataset YAML found.")


# ==========================================
# LOAD CLASS NAMES
# ==========================================

def load_class_names():

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    names = data_cfg.get("names", {})

    if isinstance(names, dict):
        names = {
            int(k): v for k, v in names.items()
        }
        class_names = [
            names[k] for k in sorted(names)
        ]
    else:
        class_names = list(names)

    return class_names


# ==========================================
# SAFE METRIC CONVERSION
# ==========================================

def safe_mean(value):

    if value is None:
        return 0.0

    arr = np.asarray(value, dtype=float)

    if arr.size == 0:
        return 0.0

    return float(np.mean(arr))


# ==========================================
# MAIN VALIDATION
# ==========================================

def main():

    print("=" * 60)
    print("YOLOv8n OBJECT DETECTION - VALIDATION")
    print("=" * 60)

    # CPU configuration
    torch.set_num_threads(2)

    check_files()

    class_names = load_class_names()

    print(f"\nModel: {MODEL_PATH}")
    print(f"Dataset: {DATA_YAML}")

    print("\nLoading YOLOv8n model...")

    model = YOLO(str(MODEL_PATH))

    print("[OK] Model loaded successfully.")

    # ======================================
    # RUN VALIDATION
    # ======================================

    print("\nRunning validation (CPU mode, imgsz=320)...")

    try:

        metrics = model.val(
            data=str(DATA_YAML),
            imgsz=320,
            batch=1,
            workers=0,
            device="cpu",
            conf=0.001,
            plots=False,
            verbose=False,
            save_json=False
        )

        # ==================================
        # EXTRACT METRICS
        # ==================================

        map50 = float(metrics.box.map50)

        map50_95 = float(metrics.box.map)

        precision_array = metrics.box.p

        recall_array = metrics.box.r

        class_map50 = metrics.box.maps

        precision = safe_mean(precision_array)

        recall = safe_mean(recall_array)

        # ==================================
        # DISPLAY RESULTS
        # ==================================

        print("\n" + "=" * 60)
        print("VALIDATION RESULTS")
        print("=" * 60)

        print(f"mAP50:       {map50:.4f}")
        print(f"mAP50-95:    {map50_95:.4f}")
        print(f"Precision:   {precision:.4f}")
        print(f"Recall:      {recall:.4f}")

        # ==================================
        # PER CLASS RESULTS
        # ==================================

        print("\n" + "=" * 60)
        print("PER-CLASS VALIDATION RESULTS")
        print("=" * 60)

        per_class_precision = np.asarray(
            precision_array, dtype=float
        ).reshape(-1)

        per_class_recall = np.asarray(
            recall_array, dtype=float
        ).reshape(-1)

        class_map50 = np.asarray(
            class_map50, dtype=float
        ).reshape(-1)

        report_lines = [
            "YOLOv8n VALIDATION REPORT",
            "=" * 50,
            f"mAP50: {map50:.4f}",
            f"mAP50-95: {map50_95:.4f}",
            f"Precision: {precision:.4f}",
            f"Recall: {recall:.4f}",
            "",
            "PER-CLASS RESULTS"
        ]

        for i, name in enumerate(class_names):

            p = (
                float(per_class_precision[i])
                if i < len(per_class_precision)
                else 0.0
            )

            r = (
                float(per_class_recall[i])
                if i < len(per_class_recall)
                else 0.0
            )

            ap = (
                float(class_map50[i])
                if i < len(class_map50)
                else 0.0
            )

            line = (
                f"{name}: "
                f"Precision={p:.4f}, "
                f"Recall={r:.4f}, "
                f"mAP50={ap:.4f}"
            )

            print(line)
            report_lines.append(line)

        # ==================================
        # SUMMARY
        # ==================================

        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)

        if map50 >= 0.5:
            print("Good detection performance.")

        elif map50 >= 0.3:
            print("Moderate detection performance.")

        else:
            print("Low detection performance.")
            print("Check dataset annotations and image quantity.")

        # ==================================
        # SAVE REPORT
        # ==================================

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            REPORT_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            f.write("\n".join(report_lines))

        print(f"\nValidation report saved:")
        print(REPORT_PATH)

        print("\nValidation completed successfully.")

    except Exception as error:

        print("\nERROR during validation:")
        print(error)

        import traceback
        traceback.print_exc()

        raise


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
