"""Lazy exports for the ANPR pipeline stages."""

__all__ = ["PlateDetector", "PlateEnhancer", "PlateOCR"]


def __getattr__(name):
    if name == "PlateDetector":
        from .stage1_detection import PlateDetector

        return PlateDetector
    if name == "PlateEnhancer":
        from .stage2_enhancement import PlateEnhancer

        return PlateEnhancer
    if name == "PlateOCR":
        from .stage3_ocr import PlateOCR

        return PlateOCR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
