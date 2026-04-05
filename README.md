# Tamil Nadu ANPR Pipeline

This project is now organized as a single `anpr_tn/` package for a 3-stage Automatic Number Plate Recognition pipeline focused on Tamil Nadu license plates.

## Architecture

1. **Detection**: YOLO locates the plate region.
2. **Enhancement**: OpenCV-based preprocessing generates multiple OCR-friendly candidates.
3. **OCR**: PaddleOCR reads the plate text and applies Tamil Nadu format cleanup.

Support modules:

- `config.py` centralizes paths and thresholds.
- `main.py` contains the evaluation flow, output writing, and single-image mode.

## Project Structure

```text
anpr_tn/
├── config.py
├── main.py
├── pipeline/
│   ├── __init__.py
│   ├── stage1_detection.py
│   ├── stage2_enhancement.py
│   └── stage3_ocr.py
├── training/
│   ├── __init__.py
│   ├── data.yaml
│   └── train.py
├── models/
├── datasets/
├── metadata/
├── results/
└── requirements.txt
```

## Setup

```bash
pip install -r anpr_tn/requirements.txt
python -c "import cv2, ultralytics, paddleocr; print('All imports OK')"
```

## Usage

Run the full evaluation set:

```bash
python -m anpr_tn.main
```

Run a single image:

```bash
python -m anpr_tn.main --image anpr_tn/metadata/tamil_nadu_eval/img_new.jpg
```

Train the detector:

```bash
python -m anpr_tn.training.train
```

## Data Layout

- Training data lives under `anpr_tn/datasets/indian_lpr_yolo/`
- Evaluation images live under `anpr_tn/metadata/tamil_nadu_eval/`
- Ground truth labels live in `anpr_tn/metadata/ground_truth.csv`
- Generated outputs are written to `anpr_tn/results/`

## Tamil Nadu Plate Format

```text
TN##XX####
```
