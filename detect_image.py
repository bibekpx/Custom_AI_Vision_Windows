import cv2
import sys
from pathlib import Path

# =====================================
# YOLO AI VISION - IMAGE DETECTION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = BASE_DIR / "yolov8n.pt"

OUTPUT_DIR.mkdir(exist_ok=True)

# Reduce CPU workload
cv2.setNumThreads(1)


def main():

    print("=" * 50)
    print("       CUSTOM AI VISION SYSTEM")
    print("=" * 50)

    # Check model
    if not MODEL_PATH.exists():
        print("ERROR: yolov8n.pt model not found!")
        return

    # Check input folder
    if not INPUT_DIR.exists():
        print("ERROR: input_images folder not found!")
        return

    images = []

    for extension in ["*.jpg", "*.jpeg", "*.png"]:
        images.extend(INPUT_DIR.glob(extension))

    if not images:
        print("No images found in input_images!")
        return

    # Import YOLO only after checking files
    try:
        from ultralytics import YOLO

        print("\nLoading YOLO model...")
        model = YOLO(str(MODEL_PATH))

    except Exception as error:
        print("\nMODEL LOADING FAILED!")
        print(error)
        return

    # Process images individually
    for image_path in images:

        print("\nProcessing:", image_path.name)

        try:
            results = model.predict(
                source=str(image_path),
                imgsz=320,
                conf=0.40,
                device="cpu",
                half=False,
                verbose=False
            )

            for result in results:

                annotated = result.plot()

                output_path = OUTPUT_DIR / (
                    image_path.stem + "_detected.jpg"
                )

                cv2.imwrite(str(output_path), annotated)

                print("Saved:", output_path)

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = result.names[class_id]

                    print(
                        f"Detected: {class_name} "
                        f"| Confidence: {confidence:.2f}"
                    )

        except Exception as error:
            print("Detection failed:", error)

    print("\n" + "=" * 50)
    print("DETECTION COMPLETED!")
    print("Check your output folder.")
    print("=" * 50)


if __name__ == "__main__":
    main()