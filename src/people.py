import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "weights" / "best.pt"


def load_model():
    model_path = str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt"
    print(f"Model loaded: {model_path}")
    return YOLO(model_path)


def detect_image(image_path: str):
    path = Path(image_path)
    if not path.exists():
        print(f"Image not found: {path}")
        return

    model = load_model()
    results = model(str(path), classes=[0], conf=0.5, verbose=False)
    annotated = results[0].plot()
    count = len(results[0].boxes)

    output_path = path.with_name(f"{path.stem}_detected{path.suffix}")
    cv2.imwrite(str(output_path), annotated)
    print(f"Found {count} person(s)")
    print(f"Saved: {output_path}")


def detect_camera(source: str = "0"):
    model = load_model()
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Camera running, press 'q' to quit")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0], conf=0.5, verbose=False)
        annotated = results[0].plot()
        count = len(results[0].boxes)
        cv2.putText(
            annotated,
            f"Persons: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.imshow("YOLOv8 Pedestrian Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) <= 1:
        print("Usage:")
        print("  python src/people.py <image_path>")
        print("  python src/people.py camera")
    elif sys.argv[1] == "camera":
        detect_camera()
    else:
        detect_image(sys.argv[1])
