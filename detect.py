
"""
YOLOv8 Nano Object Detection Script.

Features:
- Detect objects from single images
- Detect objects from folders
- Webcam real-time detection
- Display class names and confidence scores
- Save detected images inside detected_images/
- CPU-only inference
- Custom confidence threshold
- Automatic output folder creation

Usage:

Single image:
    python detect.py --source "raw_images/mobile_phone/Front.jpeg"

Folder:
    python detect.py --source "dataset/images/valid" --folder

Webcam:
    python detect.py --webcam

Custom confidence:
    python detect.py --source "dataset/images/valid" --folder --confidence 0.40
"""

import argparse
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "custom_objects"
    / "weights"
    / "best.pt"
)

DETECTED_DIR = BASE_DIR / "detected_images"

CLASS_NAMES = [
    "person",
    "mobile_phone",
    "laptop",
    "headphones"
]

DEFAULT_CONF = 0.25

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ==================================================
# CHECK DEPENDENCIES
# ==================================================

def check_dependencies():

    print("\nChecking dependencies...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_PATH}\n"
            "Please run train.py first."
        )

    print("[OK] YOLOv8n best.pt found.")

    DETECTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("[OK] Output folder ready.")


# ==================================================
# LOAD MODEL
# ==================================================

def load_model():

    print("\nLoading YOLOv8n model:")
    print(MODEL_PATH)

    torch.set_num_threads(2)

    model = YOLO(str(MODEL_PATH))

    print("[OK] YOLOv8n model loaded successfully.")

    print("\nAvailable classes:")

    for class_id, class_name in model.names.items():
        print(f"  {class_id}: {class_name}")

    return model


# ==================================================
# DETECT SINGLE IMAGE
# ==================================================

def detect_image(
    model,
    image_path: Path,
    conf_threshold: float,
    show_view: bool = True
):

    image_path = Path(image_path)

    print(f"\nProcessing image: {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    # CPU inference
    results = model.predict(
        source=image,
        conf=conf_threshold,
        imgsz=320,
        device="cpu",
        verbose=False,
        augment=False
    )[0]

    # Draw bounding boxes
    annotated = results.plot()

    # Detection information
    counts = {}

    if results.boxes is not None and len(results.boxes) > 0:

        print(f"\nDetections in {image_path.name}:")

        for box in results.boxes:

            class_id = int(box.cls[0].item())

            confidence = float(box.conf[0].item())

            class_name = model.names[class_id]

            counts[class_name] = (
                counts.get(class_name, 0) + 1
            )

            print(
                f"  {class_name}: "
                f"{confidence * 100:.2f}% confidence"
            )

        print("\nObject counts:")

        for name, count in counts.items():
            print(f"  {name}: {count}")

    else:

        print(
            f"No objects detected "
            f"(confidence threshold: {conf_threshold})"
        )

    # Save image
    DETECTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = (
        DETECTED_DIR
        / f"{image_path.stem}_detected.jpg"
    )

    success = cv2.imwrite(
        str(save_path),
        annotated
    )

    if success:
        print(f"\n[OK] Result saved: {save_path}")
    else:
        print("[ERROR] Could not save detection image.")

    # Display image
    if show_view:

        cv2.imshow(
            f"YOLOv8n Detection: {image_path.name}",
            annotated
        )

        print("\nPress any key to close the image window.")

        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ==================================================
# DETECT FROM FOLDER
# ==================================================

def detect_from_folder(
    model,
    folder_path: Path,
    conf_threshold: float
):

    folder_path = Path(folder_path)

    if not folder_path.exists():

        print(f"[ERROR] Folder not found: {folder_path}")
        return

    if not folder_path.is_dir():

        print(f"[ERROR] Not a folder: {folder_path}")
        return

    image_files = sorted([
        p for p in folder_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_files:

        print(f"No images found in: {folder_path}")
        return

    print("\n" + "=" * 60)
    print("YOLOv8n FOLDER DETECTION")
    print("=" * 60)

    print(f"Folder: {folder_path}")
    print(f"Total images: {len(image_files)}")

    for index, image_path in enumerate(image_files, start=1):

        print("\n" + "-" * 50)

        print(
            f"Image {index}/{len(image_files)}: "
            f"{image_path.name}"
        )

        # Do not open a separate window for every image
        detect_image(
            model,
            image_path,
            conf_threshold,
            show_view=False
        )

    print("\n" + "=" * 60)
    print("FOLDER DETECTION COMPLETED")
    print("=" * 60)

    print(f"Results saved in: {DETECTED_DIR}")


# ==================================================
# WEBCAM DETECTION
# ==================================================

def detect_from_webcam(
    model,
    conf_threshold: float,
    camera_idx: int = 0
):

    print("\nStarting YOLOv8n webcam detection...")

    print("Press Q or ESC to exit.")

    cap = cv2.VideoCapture(camera_idx)

    if not cap.isOpened():

        print("[ERROR] Could not open webcam.")

        return

    try:

        while True:

            ret, frame = cap.read()

            if not ret:

                print("[ERROR] Could not read webcam frame.")

                break

            results = model.predict(
                source=frame,
                conf=conf_threshold,
                imgsz=320,
                device="cpu",
                verbose=False
            )[0]

            annotated = results.plot()

            # Display detection counts
            counts = {}

            if results.boxes is not None:

                for box in results.boxes:

                    class_id = int(box.cls[0].item())

                    name = model.names[class_id]

                    counts[name] = counts.get(name, 0) + 1

            cv2.imshow(
                "YOLOv8n Real-Time Detection",
                annotated
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        cap.release()

        cv2.destroyAllWindows()

    print("\nWebcam detection stopped.")


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    print("=" * 60)
    print("       CUSTOM AI VISION SYSTEM")
    print("       YOLOv8n OBJECT DETECTION")
    print("=" * 60)

    parser = argparse.ArgumentParser(
        description="YOLOv8n Object Detection System"
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Image file or folder path"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONF,
        help="Confidence threshold between 0 and 1"
    )

    parser.add_argument(
        "--folder",
        action="store_true",
        help="Enable folder detection"
    )

    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Enable webcam detection"
    )

    args = parser.parse_args()

    # Validate confidence
    if not 0 < args.confidence <= 1:

        print("[ERROR] Confidence must be between 0 and 1.")

        sys.exit(1)

    # Validate source selection
    if args.webcam and args.source:

        parser.error("Use either --webcam or --source, not both.")

    if not args.webcam and not args.source:

        parser.error(
            "Please specify --source or --webcam."
        )

    # Check files and folders
    check_dependencies()

    # Load YOLOv8n
    model = load_model()

    source = args.source

    # ==========================================
    # DETECTION MODE
    # ==========================================

    if args.webcam:

        detect_from_webcam(
            model,
            args.confidence,
            camera_idx=0
        )

    elif source:

        image_path = Path(source)

        if not image_path.is_absolute():
            image_path = BASE_DIR / image_path

        if image_path.is_file():

            detect_image(
                model,
                image_path,
                args.confidence
            )

        elif image_path.is_dir():

            detect_from_folder(
                model,
                image_path,
                args.confidence
            )

        else:

            print(
                f"[ERROR] File or folder not found: {image_path}"
            )

            sys.exit(1)

    print("\n" + "=" * 60)
    print("DETECTION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Output folder: {DETECTED_DIR}")


# ==================================================
# RUN
# ==================================================

if __name__ == "__main__":
    main()
