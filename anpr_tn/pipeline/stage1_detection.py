"""Stage 1: Detect license plates using the trained YOLO model."""

from pathlib import Path

import cv2
from ultralytics import YOLO

from ..config import DETECTION_CONFIDENCE, DETECTION_PADDING, YOLO_MODEL_PATH


class PlateDetector:
    def __init__(self, model_path=YOLO_MODEL_PATH):
        self.model_path = str(model_path)
        self.model = YOLO(self.model_path)
        print(f"Model loaded from {self.model_path}")

    def detect(self, image_path):
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Cannot read image {image_path}")
            return None, None, 0.0

        results = self.model(image, conf=DETECTION_CONFIDENCE)
        if len(results[0].boxes) == 0:
            return None, image, 0.0

        box = max(results[0].boxes, key=lambda candidate: float(candidate.conf[0]))
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1 = max(0, x1 - DETECTION_PADDING)
        y1 = max(0, y1 - DETECTION_PADDING)
        x2 = min(image.shape[1], x2 + DETECTION_PADDING)
        y2 = min(image.shape[0], y2 + DETECTION_PADDING)

        plate_crop = image[y1:y2, x1:x2]

        annotated = image.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"{confidence:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
        return plate_crop, annotated, confidence
