# Tamil Nadu ANPR Project Context

## 1. Project Identity

This repository is a packaged, end-to-end Automatic Number Plate Recognition (ANPR) system focused on Tamil Nadu vehicle registration plates.

As of April 5, 2026, the project is organized around a single Python package, `anpr_tn`, and is currently configured to use:

- YOLO for license plate detection
- OpenCV for plate enhancement and preprocessing
- PaddleOCR for text recognition
- a Tamil Nadu-specific post-processing layer for format correction and evaluation

This is no longer a mixed OCR project. The current production path is PaddleOCR-only.

The project is functional end to end:

- training assets exist
- inference runs successfully
- single-image mode works
- full-evaluation mode works
- outputs are written to persistent result folders

## 2. Current Repository State

Top-level workspace contents:

- `README.md`: short user-facing overview
- `PROJECT_CONTEXT.md`: this detailed technical context file
- `anpr_tn/`: the actual project package
- `%temp%/`: workspace scratch/temp folder, not part of the core runtime architecture

Core package contents inside `anpr_tn/`:

- `config.py`
- `main.py`
- `requirements.txt`
- `pipeline/`
- `training/`
- `models/`
- `datasets/`
- `metadata/`
- `results/`

The package is intentionally compact. Most project behavior is driven by:

- `anpr_tn/config.py`
- `anpr_tn/main.py`
- `anpr_tn/pipeline/stage1_detection.py`
- `anpr_tn/pipeline/stage2_enhancement.py`
- `anpr_tn/pipeline/stage3_ocr.py`
- `anpr_tn/training/train.py`

## 3. High-Level Purpose

The system takes an image, detects the most likely license plate region, generates multiple enhanced versions of the crop, runs OCR on the enhanced candidates, normalizes the OCR output toward Tamil Nadu plate conventions, and evaluates the prediction against ground truth when labels are available.

This project supports two practical workflows:

1. Inference and evaluation
2. Detector retraining

## 4. Current Working Architecture

The runtime architecture is a 3-stage sequential pipeline:

1. Stage 1: Detection
2. Stage 2: Enhancement
3. Stage 3: OCR and Tamil Nadu-specific cleanup

### 4.1 Stage 1: Detection

Implemented in `anpr_tn/pipeline/stage1_detection.py`.

Responsibilities:

- load the trained YOLO checkpoint from `anpr_tn/models/yolo_best.pt`
- run YOLO inference on a full input image
- discard images with zero detections above the configured confidence threshold
- select the highest-confidence detected plate region
- expand the selected box using fixed padding
- crop the plate
- generate an annotated detection image
- return the crop, annotated image, and detection confidence

Important implementation details:

- the detector uses `ultralytics.YOLO`
- detection threshold is set through `DETECTION_CONFIDENCE`
- current threshold is `0.15`
- crop padding is set through `DETECTION_PADDING`
- current padding is `15` pixels
- when multiple candidate boxes exist, the code uses the highest-confidence box, not the first box

Current behavior:

- if no detections survive the threshold, the function returns `None` for the crop and a confidence of `0.0`
- if detection succeeds, the rest of the pipeline proceeds on exactly one crop

### 4.2 Stage 2: Enhancement

Implemented in `anpr_tn/pipeline/stage2_enhancement.py`.

Responsibilities:

- generate multiple OCR-oriented enhanced versions of the plate crop
- score each enhancement candidate using sharpness
- return the candidates in descending score order
- provide a fallback enhancement when candidate generation fails

Enhancement strategy summary:

- `strategy_a`
  - upscale by 3x using bicubic interpolation
  - bilateral filtering
  - grayscale conversion
  - CLAHE with tile size `(8, 8)`
  - Gaussian blur
  - weighted sharpening

- `strategy_b`
  - upscale by 3x using bicubic interpolation
  - median blur
  - grayscale conversion
  - CLAHE with tile size `(4, 4)`
  - morphological close
  - sharpen with a 3x3 kernel

- `strategy_c`
  - upscale by 3x using bicubic interpolation
  - LAB conversion
  - use the lightness channel only
  - non-local means denoising
  - CLAHE
  - Gaussian blur
  - weighted sharpening

Candidate ranking:

- the enhancer scores each processed image using Laplacian variance
- higher score means sharper image
- candidates are sorted highest-to-lowest

Fallback path:

- if all enhancement strategies fail, the enhancer converts the original crop to grayscale and upsamples it by 3x

### 4.3 Stage 3: OCR

Implemented in `anpr_tn/pipeline/stage3_ocr.py`.

Responsibilities:

- initialize PaddleOCR
- run OCR on each enhanced plate candidate
- combine or rank OCR text fragments
- clean OCR noise
- validate against a Tamil Nadu plate pattern
- correct common OCR character confusions

Current OCR backend:

- PaddleOCR only
- current code rejects any backend name other than `paddleocr`
- PaddleOCR is initialized with:
  - `lang="en"`
  - `enable_mkldnn=False`
  - `device="cpu"`

Important operational note:

- even though the machine has an NVIDIA GPU available to PyTorch, the installed Paddle runtime is currently CPU-only
- the project therefore runs PaddleOCR on CPU
- the code path is stable in this mode

### 4.4 OCR Data Flow

PaddleOCR input handling:

- each enhanced candidate is written to a temporary `.jpg`
- PaddleOCR reads from that temp file
- temporary files are deleted in a `finally` block

OCR candidate logic:

- PaddleOCR returns `rec_texts` and `rec_scores`
- the code builds:
  - `full_text`: concatenation of all recognized segments
  - `single_text`: the highest-score single recognized segment
- both are cleaned and scored
- the code keeps whichever candidate has the higher Tamil Nadu score

### 4.5 Tamil Nadu-Specific Post-Processing

Current TN regex:

```text
^TN\d{2}[A-Z]{2}\d{4}$
```

This expects:

- `TN`
- two digits for district/series prefix
- two letters
- four trailing digits

OCR cleanup rules:

- strip non-alphanumeric characters
- convert text to uppercase
- remove `IND` prefix if present
- convert `IN...` to `TN...` in some cases
- clip long text toward the first visible `TN`

OCR mistake correction rules include mappings such as:

- `O`, `Q`, `D`, `C` -> `0`
- `I`, `L`, `J` -> `1`
- `S` -> `5`
- `B` -> `8`
- `G` -> `6`

Positional correction rules are also applied:

- force the first character toward `T`
- force the second character toward `N`
- force positions `2` and `3` toward digits
- force positions `4` and `5` toward letters when possible
- force trailing characters toward digits

## 5. Execution Flow

The full runtime is controlled by `anpr_tn/main.py`.

### 5.1 Entry Modes

Supported execution modes:

- full evaluation over the metadata folder
- single-image inference

Example commands:

```bash
python -m anpr_tn.main
python -m anpr_tn.main --image anpr_tn/metadata/tamil_nadu_eval/img_new.jpg
```

`main.py` also supports direct execution thanks to package bootstrapping logic:

- if run without package context, it adds the parent directory to `sys.path`
- then imports from `anpr_tn...`

### 5.2 Full Evaluation Flow

`evaluate_all_images()` performs the following steps:

1. Print a pipeline header
2. Ensure output directories exist
3. Initialize:
   - `PlateDetector`
   - `PlateEnhancer`
   - `PlateOCR`
4. Load ground truth from `metadata/ground_truth.csv`
5. Iterate over all supported images in `metadata/tamil_nadu_eval/`
6. For each image:
   - detect plate
   - generate enhancement candidates
   - run OCR on each candidate
   - select the best OCR result using TN-specific scoring
   - attach evaluation metrics
   - save output artifacts
   - print progress
7. Write `results/logs.csv`
8. Print a final summary

### 5.3 Single-Image Flow

`run_single_image()` follows the same stage sequence but only processes one file and prints a focused result block.

### 5.4 Output Directories

Created and maintained by `ensure_directories()`:

- `anpr_tn/results/detections/`
- `anpr_tn/results/crops/`
- `anpr_tn/results/enhanced/`
- `anpr_tn/results/logs.csv`

## 6. Core File Responsibilities

### 6.1 `anpr_tn/config.py`

Centralizes:

- core paths
- model paths
- result paths
- evaluation paths
- detection thresholds
- OCR defaults
- fuzzy match threshold
- training hyperparameters

Current notable values:

- `YOLO_MODEL_PATH = models/yolo_best.pt`
- `YOLO_BASE_MODEL_PATH = models/yolov8n.pt`
- `GROUND_TRUTH_CSV_PATH = metadata/ground_truth.csv`
- `EVAL_IMAGE_DIR = metadata/tamil_nadu_eval`
- `DETECTION_CONFIDENCE = 0.15`
- `DETECTION_PADDING = 15`
- `OCR_BACKEND = "paddleocr"`
- `FUZZY_MATCH_THRESHOLD = 0.70`
- `TRAIN_EPOCHS = 40`
- `TRAIN_IMAGE_SIZE = 640`
- `TRAIN_BATCH_SIZE = 8`
- `TRAIN_PATIENCE = 10`
- `TRAIN_WORKERS = 4`
- `TRAIN_AUGMENT = True`
- `TRAIN_DEVICE = 0`

Also important:

- `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK` is set to `True` by default in order to suppress model-source connectivity checks

### 6.2 `anpr_tn/main.py`

This is the orchestration layer.

It contains:

- filesystem preparation
- image iteration
- ground-truth loading
- metric attachment
- result CSV writing
- summary reporting
- single-image execution
- full-dataset execution
- OCR-candidate scoring across enhancement strategies

This file is effectively the project controller.

### 6.3 `anpr_tn/pipeline/__init__.py`

This file provides lazy exports for:

- `PlateDetector`
- `PlateEnhancer`
- `PlateOCR`

This matters because:

- it prevents eager import of all stage modules at package import time
- it reduces coupling and avoids unnecessary backend initialization

### 6.4 `anpr_tn/training/train.py`

This file fine-tunes YOLO using the packaged dataset and then copies the resulting `best.pt` into the production model location.

Training flow:

1. load base model from `anpr_tn/models/yolov8n.pt`
2. train on `anpr_tn/training/data.yaml`
3. save training outputs under `anpr_tn/training/runs`
4. copy `weights/best.pt` to `anpr_tn/models/yolo_best.pt`

### 6.5 `anpr_tn/training/data.yaml`

Current detector training config:

- dataset root: `../datasets/indian_lpr_yolo`
- train split: `images/train`
- val split: `images/val`
- number of classes: `1`
- class name: `license_plate`

### 6.6 `anpr_tn/requirements.txt`

Current pinned dependencies:

- `opencv-python==4.8.1.78`
- `ultralytics==8.0.225`
- `paddleocr==3.4.0`
- `paddlepaddle==3.3.1`
- `scikit-image==0.21.0`
- `pandas==2.1.4`
- `Pillow==10.1.0`
- `numpy==1.24.3`

## 7. Data and Asset Inventory

### 7.1 Detection Training Dataset

Location:

- `anpr_tn/datasets/indian_lpr_yolo/`

Observed counts:

- training images: `361`
- training labels: `361`
- validation images: `36`
- validation labels: `36`

Interpretation:

- training and label counts match for both train and validation splits
- detector dataset appears internally consistent at the file-count level

### 7.2 Evaluation Dataset

Location:

- `anpr_tn/metadata/tamil_nadu_eval/`

Ground truth:

- `anpr_tn/metadata/ground_truth.csv`

Current evaluation set size:

- `25` images
- `25` labeled rows

Ground truth schema:

- `filename`
- `ground_truth`
- `vehicle_type`
- `blur_level`

Current metadata quality:

- `vehicle_type` is currently `unknown` for all rows
- `blur_level` is currently `unknown` for all rows
- filename-to-label alignment is complete

### 7.3 Model Assets

Location:

- `anpr_tn/models/`

Files:

- `yolo_best.pt`: current production detector checkpoint
- `yolov8n.pt`: base YOLO weights used for training bootstrap

### 7.4 Output Assets

Location:

- `anpr_tn/results/`

Contents produced by the pipeline:

- `detections/`: full images with detection boxes and confidence overlays
- `crops/`: cropped plate regions
- `enhanced/`: the selected OCR-ready enhanced image
- `logs.csv`: evaluation record for every processed image

## 8. Evaluation Methodology

Evaluation is attached in `main.py` using `attach_metrics()`.

Per-image metrics:

- `detected`
- `det_confidence`
- `predicted`
- `predicted_valid`
- `match`
- `exact_match`
- `processing_time_ms`

Definitions:

- `detected = 1` means YOLO found a box above threshold
- `predicted_valid = 1` means the OCR output matches the current TN regex after correction
- `exact_match = 1` means prediction equals ground truth exactly
- `match = 1` means similarity ratio is above the fuzzy threshold

Fuzzy scoring:

- uses `difflib.SequenceMatcher`
- threshold is currently `0.70`

Important caveat:

- `predicted_valid` is not a perfect correctness indicator in this project
- the current regex only supports `TN##AA####`
- the evaluation set contains multiple single-letter series plates such as:
  - `TN52B3037`
  - `TN01G5772`
  - `TN19F0816`
  - `TN76V1978`
- because of this, exact predictions can still show `predicted_valid = 0`

Observed mismatch count:

- `8` of the `25` ground-truth labels do not match the current regex

This means:

- exact-match accuracy is more trustworthy than `predicted_valid`
- the TN-format validator is narrower than the real dataset

## 9. Current Benchmark Snapshot

This snapshot is based on the latest full PaddleOCR evaluation stored in `anpr_tn/results/logs.csv`.

### 9.1 Aggregate Results

- total images: `25`
- plates detected: `25/25`
- detection rate: `100.0%`
- exact matches: `20/25`
- exact-match accuracy: `80.0%`
- fuzzy matches: `23/25`
- fuzzy-match accuracy: `92.0%`
- average processing time: `39571.46 ms/image`
- median processing time: `20883.88 ms/image`
- average processing time excluding the extreme outlier over `120000 ms`: `23264.46 ms/image`
- average detection confidence: `0.5897`

### 9.2 Current Interpretation

Detection is currently very strong on the evaluation set:

- every image produced a detection
- the bottleneck is no longer finding the plate region

Recognition quality is also much stronger than the earlier EasyOCR-based behavior:

- PaddleOCR now achieves exact recognition on most of the 25-image benchmark

However, performance is slow:

- average latency is high
- one image had an extreme processing-time spike
- CPU PaddleOCR is the main runtime bottleneck

### 9.3 Per-Image Benchmark Table

| Image | Ground Truth | Predicted | Status | Det Conf | Time ms |
|---|---|---|---|---:|---:|
| 14251290530_a9e41823ac_b.jpg | TN52B3037 | TN52B3037 | EXACT | 0.496 | 16176 |
| 512031-1.jpg | TN23DZ0005 | TN23DZ0009 | MATCH | 0.378 | 430939 |
| 52605751_1985171818444624_8073042665270149120_n.jpg | TN48AK6591 | TN48AK6591 | EXACT | 0.582 | 26943 |
| 754239_1767869831067.jpg | TN48AR2995 | TN48AR2995 | EXACT | 0.669 | 11135 |
| an-autorickshaw-in-madurai-tamilnadu-B5XBWY.jpg | TN59F0576 | TN15OF0011 | MISS | 0.515 | 34659 |
| hsrp_web_Benefits.jpg | TN45AS2657 | TN45AS2657 | EXACT | 0.402 | 59463 |
| image (1).jpg | TN45K4199 | TN45K4199 | EXACT | 0.666 | 23367 |
| image (2).jpg | TN04BH4444 | TN04BH4444 | EXACT | 0.637 | 25346 |
| image (3).jpg | TN05BH0073 | TN05BH0073 | EXACT | 0.254 | 15887 |
| image.jpg | TN57CY8223 | TN57CY8223 | EXACT | 0.621 | 42400 |
| img_new.jpg | TN37BW7061 | TN37BW7061 | EXACT | 0.590 | 20884 |
| TN1.jpg | TN63BY7954 | TN63BV7954 | MATCH | 0.634 | 8657 |
| TN10.jpg | TN69AJ4455 | TN69AJ4455 | EXACT | 0.634 | 10694 |
| TN2.jpg | TN76V1978 | TN76V1978 | EXACT | 0.617 | 8465 |
| TN3.jpg | TN62AU9295 | TN62AU9295 | EXACT | 0.658 | 10186 |
| TN4.jpg | TN10AR0131 | TN10AR0131 | EXACT | 0.600 | 9350 |
| TN5.jpg | TN47T4464 | (empty) | MISS | 0.329 | 32277 |
| TN6.jpg | TN19F0816 | TN19F0816 | EXACT | 0.697 | 10351 |
| TN7.jpg | TN07BT5778 | TN07BT5778 | EXACT | 0.607 | 10044 |
| TN8.jpg | TN07AP0659 | TN07AP0659 | EXACT | 0.711 | 12113 |
| TN9.jpg | TN19Q0835 | TN19O0835 | MATCH | 0.815 | 9893 |
| tn_car_01.jpg | TN01G5772 | TN01G5772 | EXACT | 0.806 | 59168 |
| tn_taxi_01.jpg | TN59AQ1515 | TN59AQ1515 | EXACT | 0.661 | 53716 |
| tn_taxi_02.jpg | TN22BM0919 | TN22BM0919 | EXACT | 0.731 | 26182 |
| tn_van_01.jpg | TN22BR8583 | TN22BR8583 | EXACT | 0.431 | 20993 |

### 9.4 Current Failure Cases

The five non-exact cases are:

- `512031-1.jpg`
  - predicted `TN23DZ0009`
  - ground truth `TN23DZ0005`
  - close numeric tail error

- `an-autorickshaw-in-madurai-tamilnadu-B5XBWY.jpg`
  - predicted `TN15OF0011`
  - ground truth `TN59F0576`
  - strong OCR miss

- `TN1.jpg`
  - predicted `TN63BV7954`
  - ground truth `TN63BY7954`
  - one-character confusion

- `TN5.jpg`
  - predicted empty string
  - ground truth `TN47T4464`
  - OCR failed to recover text

- `TN9.jpg`
  - predicted `TN19O0835`
  - ground truth `TN19Q0835`
  - one-character confusion

### 9.5 Performance Caveat

The single largest runtime outlier is:

- `512031-1.jpg`
  - `430939 ms`

This massively inflates the mean latency.

Practical interpretation:

- the average runtime number is real, but it is not representative of typical per-image latency
- the median is a better everyday indicator
- the OCR backend is the dominant source of runtime cost

## 10. Training Architecture

Detector training is handled by `anpr_tn/training/train.py`.

Current training behavior:

- load `yolov8n.pt`
- fine-tune on the packaged plate dataset
- use one class: `license_plate`
- write training artifacts under `anpr_tn/training/runs`
- promote the best checkpoint to `anpr_tn/models/yolo_best.pt`

Training hyperparameters currently encoded in `config.py`:

- epochs: `40`
- image size: `640`
- batch size: `8`
- patience: `10`
- workers: `4`
- augment: `True`
- device: `0`

Interpretation:

- the training pipeline assumes GPU index `0` for YOLO training when available
- inference does not depend on training outputs once `yolo_best.pt` exists

## 11. Runtime Environment Observed in This Workspace

Observed working environment:

- Python: `3.12.10`
- PaddlePaddle: `3.3.1`
- Paddle CUDA support: `False`
- Paddle active device: `cpu`
- PyTorch CUDA availability: `True`
- visible GPU through PyTorch: `NVIDIA GeForce RTX 3050 Laptop GPU`

Important environment reality:

- the machine itself has a GPU
- the current installed Paddle build does not use it
- therefore PaddleOCR currently runs on CPU

This is the stable configuration that currently works for the project.

## 12. Strengths of the Current Project

- clear 3-stage architecture
- good separation between detection, enhancement, and OCR
- packaged project layout
- reproducible output directories
- strong evaluation-time detection performance
- solid exact recognition accuracy on the 25-image benchmark
- explicit result logging in CSV
- training flow is packaged rather than ad hoc

## 13. Current Weaknesses and Technical Caveats

### 13.1 OCR Latency is Very High

The project is accurate enough to be useful, but slow.

Main reason:

- PaddleOCR on CPU is expensive

### 13.2 TN Validation Pattern is Too Narrow

Current regex assumes only the `TN##AA####` structure.

But the evaluation set includes several single-letter series plates such as:

- `TN52B3037`
- `TN01G5772`
- `TN19F0816`
- `TN76V1978`

This causes:

- exact predictions to sometimes appear invalid
- `predicted_valid` to understate correctness

### 13.3 OCR Configuration Residue

`config.py` still contains some OCR-related values that are no longer actively used by the Paddle-only path:

- `OCR_LANGUAGES`
- `OCR_ALLOWLIST`

This does not break the project, but it means the config file still reflects some older general OCR assumptions rather than a pure Paddle-only shape.

### 13.4 Detection Logic Chooses Only One Box

The pipeline always proceeds with one plate crop:

- the highest-confidence YOLO box

If the best OCR outcome would have come from the second-best detection, the current architecture will never try it.

### 13.5 Enhancement Search is Bounded

Only three enhancement strategies are tried.

That is reasonable and clean, but:

- it may miss harder low-light, angled, or motion-blurred cases

## 14. What is Currently Driving Accuracy

Current strong performance appears to come from the combination of:

- a trained YOLO detector checkpoint
- moderate detection thresholding
- 3-way enhancement candidate generation
- PaddleOCR replacing weaker OCR behavior
- Tamil Nadu-specific OCR cleanup rules

The biggest accuracy jump from earlier project states came from switching the practical OCR path to PaddleOCR.

## 15. What is Currently Driving Errors

Remaining errors mostly come from:

- OCR character confusions
- empty OCR output on hard crops
- legacy/variant plate formatting not fully captured by regex
- CPU OCR runtime behavior that is sometimes erratic or unusually slow on certain images

## 16. Operational Notes

### 16.1 Temporary Files

The OCR stage writes each enhanced image to a temporary `.jpg` before passing it to PaddleOCR.

This means:

- temporary file activity is expected during inference
- the code attempts to clean temp files immediately after prediction

### 16.2 Model Caching

PaddleOCR relies on cached official model files under the user profile.

That is why startup logs mention existing model caches such as:

- `PP-LCNet_x1_0_doc_ori`
- `UVDoc`
- `PP-LCNet_x1_0_textline_ori`
- `PP-OCRv5_server_det`
- `en_PP-OCRv5_mobile_rec`

### 16.3 Result Regeneration

Every full run updates:

- detection visualizations
- crops
- selected enhanced images
- the `logs.csv` summary

## 17. Recommended Next Improvements

### 17.1 Expand the Tamil Nadu Regex

High-priority improvement:

- support both one-letter and two-letter series patterns

Example improvement direction:

- accept both `TN##A####` and `TN##AA####`

This would make `predicted_valid` much more meaningful.

### 17.2 Add Better OCR Failure Diagnostics

For failed images, store:

- raw OCR text
- chosen enhancement strategy
- per-candidate OCR outputs
- per-candidate OCR scores

That would make root-cause analysis much easier.

### 17.3 Reduce CPU OCR Cost

Potential directions:

- simplify PaddleOCR model choice if possible
- reduce candidate count for obviously easy crops
- cache or bypass expensive preprocessing stages where unnecessary

### 17.4 Try Top-N Detection Boxes on Hard Cases

Instead of only one detection crop:

- test the top 2 or 3 YOLO boxes when confidence is low or OCR result is weak

### 17.5 Broaden Metadata Quality

Current metadata has placeholder values for:

- `vehicle_type`
- `blur_level`

Improving these fields would help more structured analysis later.

## 18. Practical Current Summary

If someone new opens this repo today, the most accurate short summary is:

- this is a packaged Tamil Nadu ANPR pipeline under `anpr_tn/`
- YOLO detection is strong and currently achieves full recall on the benchmark
- plate enhancement tries three OpenCV strategies and chooses the best OCR outcome
- OCR is handled only by PaddleOCR now
- the current benchmark is `20/25` exact and `23/25` fuzzy
- the main remaining problem is CPU OCR speed, not detector recall
- the current TN regex is too strict for all of the ground-truth formats in the dataset

## 19. Most Important Files to Read First

For fastest onboarding, read these in order:

1. `README.md`
2. `anpr_tn/config.py`
3. `anpr_tn/main.py`
4. `anpr_tn/pipeline/stage1_detection.py`
5. `anpr_tn/pipeline/stage2_enhancement.py`
6. `anpr_tn/pipeline/stage3_ocr.py`
7. `anpr_tn/training/train.py`
8. `anpr_tn/results/logs.csv`

## 20. Bottom Line

This is a working Tamil Nadu ANPR project with:

- a solid detector
- a multi-strategy enhancement stage
- a now PaddleOCR-only recognition stage
- a current benchmark showing strong accuracy but slow inference

Its most important unresolved engineering issues are:

- CPU-bound OCR latency
- an overly narrow TN validity regex
- remaining OCR confusion on a small number of hard images
