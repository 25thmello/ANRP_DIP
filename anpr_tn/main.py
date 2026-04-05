"""
Complete ANPR pipeline entrypoint.

Usage:
    python -m anpr_tn.main
    python -m anpr_tn.main --image anpr_tn/metadata/tamil_nadu_eval/img_new.jpg
"""

import argparse
import csv
import time
from difflib import SequenceMatcher
from pathlib import Path
import sys

import cv2

if __package__ in (None, ""):
    PACKAGE_DIR = Path(__file__).resolve().parent
    PARENT_DIR = PACKAGE_DIR.parent
    if str(PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(PARENT_DIR))

    from anpr_tn.config import (
        EVAL_IMAGE_DIR,
        FUZZY_MATCH_THRESHOLD,
        GROUND_TRUTH_CSV_PATH,
        RESULTS_CROPS_DIR,
        RESULTS_DETECTIONS_DIR,
        RESULTS_ENHANCED_DIR,
        RESULTS_LOG_CSV_PATH,
        RESULTS_DIR,
        OCR_BACKEND,
        SUPPORTED_IMAGE_SUFFIXES,
        YOLO_MODEL_PATH,
    )
    from anpr_tn.pipeline import PlateDetector, PlateEnhancer, PlateOCR
else:
    from .config import (
        EVAL_IMAGE_DIR,
        FUZZY_MATCH_THRESHOLD,
        GROUND_TRUTH_CSV_PATH,
        RESULTS_CROPS_DIR,
        RESULTS_DETECTIONS_DIR,
        RESULTS_ENHANCED_DIR,
        RESULTS_LOG_CSV_PATH,
        RESULTS_DIR,
        OCR_BACKEND,
        SUPPORTED_IMAGE_SUFFIXES,
        YOLO_MODEL_PATH,
    )
    from .pipeline import PlateDetector, PlateEnhancer, PlateOCR


RESULT_FIELDS = [
    "filename",
    "ground_truth",
    "detected",
    "det_confidence",
    "predicted",
    "predicted_valid",
    "match",
    "exact_match",
    "processing_time_ms",
]


def ensure_directories():
    for path in (RESULTS_DIR, RESULTS_DETECTIONS_DIR, RESULTS_CROPS_DIR, RESULTS_ENHANCED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def iter_image_files(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def load_ground_truth(csv_path=GROUND_TRUTH_CSV_PATH):
    csv_path = Path(csv_path)
    ground_truth = {}
    if not csv_path.exists():
        return ground_truth

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            filename = row.get("filename")
            if filename:
                ground_truth[filename] = row.get("ground_truth", "")
    return ground_truth


def build_output_paths(image_path):
    image_path = Path(image_path)
    return {
        "detection": RESULTS_DETECTIONS_DIR / image_path.name,
        "crop": RESULTS_CROPS_DIR / f"{image_path.stem}_crop.jpg",
        "enhanced": RESULTS_ENHANCED_DIR / f"{image_path.stem}_enhanced.jpg",
    }


def attach_metrics(result, ground_truth):
    result["ground_truth"] = ground_truth
    if result["detected"]:
        similarity = SequenceMatcher(None, result["predicted"], ground_truth).ratio()
        result["match"] = 1 if similarity > FUZZY_MATCH_THRESHOLD else 0
        result["exact_match"] = 1 if result["predicted"] == ground_truth else 0
    else:
        result["match"] = 0
        result["exact_match"] = 0
    return result


def write_results_csv(results, csv_path=RESULTS_LOG_CSV_PATH):
    csv_path = Path(csv_path)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field, "") for field in RESULT_FIELDS})


def summarize_results(results):
    total = len(results)
    if total == 0:
        return {"total": 0, "detected": 0, "exact": 0, "matched": 0, "avg_time_ms": 0.0}

    return {
        "total": total,
        "detected": sum(1 for row in results if row["detected"]),
        "exact": sum(1 for row in results if row["exact_match"]),
        "matched": sum(1 for row in results if row["match"]),
        "avg_time_ms": sum(row["processing_time_ms"] for row in results) / total,
    }


def print_progress(result):
    if result["exact_match"]:
        status = "EXACT"
    elif result["match"]:
        status = "MATCH"
    else:
        status = "MISS"

    print(
        f"{status:5s} {result['filename']:30s} -> {result['predicted']:15s} "
        f"(Ground: {result['ground_truth']})"
    )


def print_summary(summary, csv_path=RESULTS_LOG_CSV_PATH):
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total images: {summary['total']}")
    print(
        f"Plates detected: {summary['detected']}/{summary['total']} "
        f"({(summary['detected'] / summary['total'] * 100) if summary['total'] else 0:.1f}%)"
    )
    print(
        f"Exact matches: {summary['exact']}/{summary['total']} "
        f"({(summary['exact'] / summary['total'] * 100) if summary['total'] else 0:.1f}%)"
    )
    print(
        f"Fuzzy matches (>{FUZZY_MATCH_THRESHOLD:.2f}): {summary['matched']}/{summary['total']} "
        f"({(summary['matched'] / summary['total'] * 100) if summary['total'] else 0:.1f}%)"
    )
    print(f"Avg processing time: {summary['avg_time_ms']:.0f} ms/image")
    print(f"Results saved to: {csv_path}")
    print("=" * 60 + "\n")


def score_tn_candidate(text, is_valid):
    if not text:
        return -10

    score = 0
    if text.startswith("TN"):
        score += 5
    if 9 <= len(text) <= 10:
        score += 3
    elif 7 <= len(text) <= 12:
        score += 1
    if len(text) >= 4 and text[2:4].isdigit():
        score += 2
    if len(text) > 12:
        score -= 3
    if len(text) < 5:
        score -= 3
    if is_valid:
        score += 10
    return score


def process_image(image_path, detector, enhancer, ocr, save_outputs=True):
    start_time = time.time()
    plate_crop, annotated, det_conf = detector.detect(image_path)

    if plate_crop is None:
        return {
            "detected": 0,
            "det_confidence": 0.0,
            "predicted": "NO_PLATE",
            "predicted_valid": 0,
            "processing_time_ms": (time.time() - start_time) * 1000,
        }

    best_text = ""
    best_valid = False
    best_enhanced = None
    best_score = float("-inf")

    for _, enhanced, _ in enhancer.generate_candidates(plate_crop):
        raw_text = ocr.extract_text(enhanced)
        is_valid, fixed_text = ocr.validate_tamil_nadu_format(raw_text)
        score = score_tn_candidate(fixed_text, is_valid)
        if score > best_score:
            best_score = score
            best_text = fixed_text
            best_valid = is_valid
            best_enhanced = enhanced

    if best_enhanced is None:
        best_enhanced = enhancer.enhance(plate_crop)
        raw_text = ocr.extract_text(best_enhanced)
        best_valid, best_text = ocr.validate_tamil_nadu_format(raw_text)

    if save_outputs:
        paths = build_output_paths(image_path)
        cv2.imwrite(str(paths["detection"]), annotated)
        cv2.imwrite(str(paths["crop"]), plate_crop)
        cv2.imwrite(str(paths["enhanced"]), best_enhanced)

    return {
        "detected": 1,
        "det_confidence": det_conf,
        "predicted": best_text,
        "predicted_valid": 1 if best_valid else 0,
        "processing_time_ms": (time.time() - start_time) * 1000,
    }


def run_single_image(image_path, ground_truth_map=None, ocr_backend=OCR_BACKEND):
    image_path = Path(image_path)
    ground_truth_map = ground_truth_map or {}

    ensure_directories()
    detector = PlateDetector(YOLO_MODEL_PATH)
    enhancer = PlateEnhancer()
    ocr = PlateOCR(backend=ocr_backend)

    result = process_image(image_path, detector, enhancer, ocr, save_outputs=True)
    result["filename"] = image_path.name
    result = attach_metrics(result, ground_truth_map.get(image_path.name, "UNKNOWN"))

    print("\n" + "=" * 60)
    print("ANPR PIPELINE - SINGLE IMAGE")
    print("=" * 60)
    print(f"OCR backend: {ocr_backend}")
    print_progress(result)
    print(f"Detected: {bool(result['detected'])}")
    print(f"Prediction valid: {bool(result['predicted_valid'])}")
    print(f"Processing time: {result['processing_time_ms']:.0f} ms")
    print("=" * 60 + "\n")

    return result


def evaluate_all_images(test_folder=EVAL_IMAGE_DIR, ground_truth_csv=GROUND_TRUTH_CSV_PATH, ocr_backend=OCR_BACKEND):
    print("\n" + "=" * 60)
    print("ANPR PIPELINE - FULL EVALUATION")
    print("=" * 60 + "\n")

    ensure_directories()
    detector = PlateDetector(YOLO_MODEL_PATH)
    enhancer = PlateEnhancer()
    ocr = PlateOCR(backend=ocr_backend)
    ground_truth = load_ground_truth(ground_truth_csv)

    results = []
    print(f"OCR backend: {ocr_backend}\n")
    for image_path in iter_image_files(test_folder):
        result = process_image(image_path, detector, enhancer, ocr, save_outputs=True)
        result["filename"] = image_path.name
        result = attach_metrics(result, ground_truth.get(image_path.name, "UNKNOWN"))
        results.append(result)
        print_progress(result)

    write_results_csv(results)
    print_summary(summarize_results(results))
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Tamil Nadu ANPR pipeline")
    parser.add_argument(
        "--image",
        type=Path,
        help="Process a single image instead of evaluating the full metadata folder.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["paddleocr"],
        default=OCR_BACKEND,
        help="OCR backend to use for plate reading.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.image:
        run_single_image(args.image, load_ground_truth(), ocr_backend=args.ocr_backend)
    else:
        evaluate_all_images(ocr_backend=args.ocr_backend)
