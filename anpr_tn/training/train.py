"""Train the YOLO detector for the Tamil Nadu ANPR pipeline."""

import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

if __package__ in (None, ""):
    PACKAGE_DIR = Path(__file__).resolve().parents[1]
    PARENT_DIR = PACKAGE_DIR.parent
    if str(PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(PARENT_DIR))

    from anpr_tn.config import (
        MODELS_DIR,
        TRAIN_AUGMENT,
        TRAIN_BATCH_SIZE,
        TRAIN_DEVICE,
        TRAIN_EPOCHS,
        TRAIN_IMAGE_SIZE,
        TRAIN_PATIENCE,
        TRAIN_WORKERS,
        TRAINING_DATA_CONFIG_PATH,
        TRAINING_DIR,
        YOLO_BASE_MODEL_PATH,
        YOLO_MODEL_PATH,
    )
else:
    from ..config import (
        MODELS_DIR,
        TRAIN_AUGMENT,
        TRAIN_BATCH_SIZE,
        TRAIN_DEVICE,
        TRAIN_EPOCHS,
        TRAIN_IMAGE_SIZE,
        TRAIN_PATIENCE,
        TRAIN_WORKERS,
        TRAINING_DATA_CONFIG_PATH,
        TRAINING_DIR,
        YOLO_BASE_MODEL_PATH,
        YOLO_MODEL_PATH,
    )


def train_yolo_detector():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    training_project_dir = TRAINING_DIR / "runs"

    print("=" * 50)
    print("Starting YOLO Training...")
    print("=" * 50)

    model = YOLO(str(YOLO_BASE_MODEL_PATH))
    results = model.train(
        data=str(TRAINING_DATA_CONFIG_PATH),
        epochs=TRAIN_EPOCHS,
        imgsz=TRAIN_IMAGE_SIZE,
        batch=TRAIN_BATCH_SIZE,
        patience=TRAIN_PATIENCE,
        device=TRAIN_DEVICE,
        workers=TRAIN_WORKERS,
        augment=TRAIN_AUGMENT,
        verbose=True,
        project=str(TRAINING_DIR),
        name="runs",
    )

    best_model_path = training_project_dir / "weights" / "best.pt"
    if best_model_path.exists():
        shutil.copy2(best_model_path, YOLO_MODEL_PATH)
        print(f"\nBest model saved to: {YOLO_MODEL_PATH}")
    else:
        print(f"\nBest model not found at {best_model_path}")

    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    return results


if __name__ == "__main__":
    train_yolo_detector()
