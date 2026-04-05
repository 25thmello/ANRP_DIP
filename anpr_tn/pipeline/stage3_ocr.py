"""Stage 3: Extract text from enhanced license plate using PaddleOCR."""

import os
import re
import tempfile

import cv2
from paddleocr import PaddleOCR as PaddleEngine

from ..config import OCR_ALLOWLIST, OCR_BACKEND, TN_PLATE_PATTERN


class PlateOCR:
    def __init__(self, backend=OCR_BACKEND):
        if backend != "paddleocr":
            raise ValueError(f"Unsupported OCR backend: {backend}")

        self.backend = backend
        self.paddle_device = "cpu"
        self.paddle_reader = PaddleEngine(
            lang="en",
            enable_mkldnn=False,
            device=self.paddle_device,
        )
        print("PaddleOCR initialized on CPU")

    def extract_text(self, enhanced_image):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
                temp_path = temp_file.name
            cv2.imwrite(temp_path, enhanced_image)

            result = list(self.paddle_reader.predict(temp_path))[0]
            rec_texts = result.get("rec_texts", []) or []
            rec_scores = result.get("rec_scores", []) or []
            if not rec_texts:
                return ""

            full_text = re.sub(r"[^A-Z0-9]", "", "".join(rec_texts).upper())
            full_text = self.clean_raw_ocr(full_text)

            best_text = ""
            best_score = -1
            for text, score in zip(rec_texts, rec_scores):
                if score > best_score and len(text.strip()) >= 4:
                    best_score = score
                    best_text = text

            single_text = re.sub(r"[^A-Z0-9]", "", best_text.upper())
            single_text = self.clean_raw_ocr(single_text)

            return full_text if self._tn_score(full_text) >= self._tn_score(single_text) else single_text
        except Exception as exc:
            print(f"OCR Error: {exc}")
            return ""
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    @staticmethod
    def _tn_score(text):
        fixed = PlateOCR.fix_ocr_mistakes(text)
        score = 0
        if fixed.startswith("TN"):
            score += 4
        if len(fixed) >= 9:
            score += 2
        if len(fixed) <= 10:
            score += 1
        if len(fixed) >= 4 and fixed[2:4].isdigit():
            score += 2
        return score

    @staticmethod
    def validate_tamil_nadu_format(plate_text):
        if re.match(TN_PLATE_PATTERN, plate_text):
            return True, plate_text

        fixed = PlateOCR.fix_ocr_mistakes(plate_text)
        return re.match(TN_PLATE_PATTERN, fixed) is not None, fixed

    @staticmethod
    def clean_raw_ocr(text):
        if text.startswith("IND"):
            text = text[3:]
        if text.startswith("IN") and not text.startswith("IND"):
            text = "TN" + text[2:]
        if len(text) > 10 and not text.startswith("TN"):
            index = text.find("TN")
            if 0 < index <= 3:
                text = text[index:]
        return text

    @staticmethod
    def fix_ocr_mistakes(plate_text):
        if len(plate_text) < 7:
            return plate_text

        chars = list(plate_text[:10])
        letter_to_digit = {
            "O": "0", "Q": "0", "D": "0", "C": "0",
            "I": "1", "L": "1", "J": "1",
            "Z": "2", "E": "3", "A": "4", "H": "4",
            "S": "5", "G": "6", "T": "7", "B": "8",
            "P": "9", "R": "9",
            "N": "0", "M": "0", "U": "0", "V": "0", "W": "0",
            "X": "0", "Y": "0", "K": "0", "F": "0",
        }
        digit_to_letter = {"0": "O", "1": "I", "5": "S", "8": "B", "6": "G"}

        if chars[0] in ["I", "1", "L", "J"]:
            chars[0] = "T"
        if chars[1] in ["M", "H", "K", "0", "R", "U"]:
            chars[1] = "N"

        for index in [2, 3]:
            if index < len(chars) and chars[index] in letter_to_digit:
                chars[index] = letter_to_digit[chars[index]]

        for index in [4, 5]:
            if index < len(chars) and chars[index] in digit_to_letter:
                chars[index] = digit_to_letter[chars[index]]

        for index in range(max(0, len(chars) - 4), len(chars)):
            if chars[index].isalpha():
                chars[index] = letter_to_digit.get(chars[index], "0")

        return "".join(chars)
