"""Stage 2: Multi-strategy enhancement pipeline for license plates."""

import cv2
import numpy as np


class PlateEnhancer:
    @staticmethod
    def _score(img):
        return cv2.Laplacian(img, cv2.CV_64F).var()

    @staticmethod
    def _strategy_a(plate_bgr):
        img = cv2.resize(plate_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        img = cv2.bilateralFilter(img, 9, 75, 75)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        blurred = cv2.GaussianBlur(gray, (0, 0), 3)
        return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    @staticmethod
    def _strategy_b(plate_bgr):
        img = cv2.resize(plate_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        img = cv2.medianBlur(img, 3)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(gray, -1, sharpen_kernel)

    @staticmethod
    def _strategy_c(plate_bgr):
        img = cv2.resize(plate_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lightness = lab[:, :, 0]
        denoised = cv2.fastNlMeansDenoising(lightness, h=10, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 2)
        return cv2.addWeighted(enhanced, 1.3, blurred, -0.3, 0)

    def generate_candidates(self, plate_image):
        candidates = []
        for name, strategy in (
            ("strategy_a", self._strategy_a),
            ("strategy_b", self._strategy_b),
            ("strategy_c", self._strategy_c),
        ):
            try:
                result = strategy(plate_image)
                candidates.append((name, result, self._score(result)))
            except Exception:
                continue
        candidates.sort(key=lambda item: item[2], reverse=True)
        return candidates

    def enhance(self, plate_image):
        candidates = self.generate_candidates(plate_image)
        if not candidates:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            return cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        return candidates[0][1]

