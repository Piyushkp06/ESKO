from __future__ import annotations

import os
import shutil
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image

from packguard.models import BBox, OCRWord

OCREngineName = Literal["auto", "paddle", "tesseract"]


class OCREngineError(RuntimeError):
    """Raised when an OCR backend is unavailable or returns invalid data."""


class OCRBackend(Protocol):
    def recognize(self, image_path: Path) -> list[OCRWord]: ...


class TesseractBackend:
    def __init__(self, *, command: str | None = None) -> None:
        self.command = (
            command or os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
        )
        if not self.command:
            windows_default = (
                Path(os.getenv("ProgramFiles", r"C:\Program Files"))
                / "Tesseract-OCR"
                / "tesseract.exe"
            )
            if windows_default.is_file():
                self.command = str(windows_default)
        if not self.command:
            raise OCREngineError(
                "Tesseract executable not found; install Tesseract or set TESSERACT_CMD"
            )
        try:
            import pytesseract
        except ImportError as exc:
            raise OCREngineError(
                "pytesseract is required for the Tesseract OCR backend"
            ) from exc
        self._pytesseract = pytesseract
        self._pytesseract.pytesseract.tesseract_cmd = self.command

    def recognize(self, image_path: Path) -> list[OCRWord]:
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image_width, image_height = image.size
                data: dict[str, list[Any]] = self._pytesseract.image_to_data(
                    image,
                    output_type=self._pytesseract.Output.DICT,
                    config="--psm 6",
                )
        except (OSError, self._pytesseract.TesseractNotFoundError) as exc:
            raise OCREngineError(f"Tesseract OCR failed for {image_path}: {exc}") from exc

        words: list[OCRWord] = []
        for index, raw_text in enumerate(data["text"]):
            text = str(raw_text).strip()
            try:
                confidence = float(data["conf"][index]) / 100
            except (TypeError, ValueError):
                continue
            if not text or confidence < 0:
                continue
            left = int(data["left"][index])
            top = int(data["top"][index])
            right = left + int(data["width"][index])
            bottom = top + int(data["height"][index])
            words.append(
                OCRWord(
                    text=text,
                    bbox=BBox(
                        page=1,
                        x0=max(0.0, left / image_width),
                        y0=max(0.0, top / image_height),
                        x1=min(1.0, right / image_width),
                        y1=min(1.0, bottom / image_height),
                    ),
                    confidence=min(1.0, confidence),
                )
            )
        return words


class PaddleOCRBackend:
    def __init__(
        self,
        *,
        detection_model_dir: str | None = None,
        recognition_model_dir: str | None = None,
    ) -> None:
        if not detection_model_dir or not recognition_model_dir:
            raise OCREngineError(
                "PaddleOCR requires local detection and recognition model directories"
            )
        try:
            paddle_ocr = import_module("paddleocr").PaddleOCR
        except ImportError as exc:
            raise OCREngineError(
                "paddleocr is required for the PaddleOCR backend"
            ) from exc
        self._engine = paddle_ocr(
            use_angle_cls=True,
            lang="en",
            show_log=False,
            det_model_dir=detection_model_dir,
            rec_model_dir=recognition_model_dir,
        )

    def recognize(self, image_path: Path) -> list[OCRWord]:
        result = self._engine.ocr(str(image_path), cls=True)
        words: list[OCRWord] = []
        if not result:
            return words
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        for page_result in result:
            if not page_result:
                continue
            for item in page_result:
                coordinates, text_and_confidence = item
                text, confidence = text_and_confidence
                xs = [float(point[0]) for point in coordinates]
                ys = [float(point[1]) for point in coordinates]
                words.append(
                    OCRWord(
                        text=str(text),
                        bbox=BBox(
                            page=1,
                            x0=max(0.0, min(xs) / image_width),
                            y0=max(0.0, min(ys) / image_height),
                            x1=min(1.0, max(xs) / image_width),
                            y1=min(1.0, max(ys) / image_height),
                        ),
                        confidence=max(0.0, min(1.0, float(confidence))),
                    )
                )
        return words


def create_ocr_backend(engine: OCREngineName = "auto") -> OCRBackend:
    if engine == "tesseract":
        return TesseractBackend()
    if engine == "paddle":
        return PaddleOCRBackend(
            detection_model_dir=os.getenv("PADDLEOCR_DET_MODEL_DIR"),
            recognition_model_dir=os.getenv("PADDLEOCR_REC_MODEL_DIR"),
        )
    if engine == "auto":
        detection_model_dir = os.getenv("PADDLEOCR_DET_MODEL_DIR")
        recognition_model_dir = os.getenv("PADDLEOCR_REC_MODEL_DIR")
        if detection_model_dir and recognition_model_dir:
            try:
                return PaddleOCRBackend(
                    detection_model_dir=detection_model_dir,
                    recognition_model_dir=recognition_model_dir,
                )
            except OCREngineError:
                if not (os.getenv("TESSERACT_CMD") or shutil.which("tesseract")):
                    raise
        if os.getenv("TESSERACT_CMD") or shutil.which("tesseract"):
            return TesseractBackend()
        raise OCREngineError(
            "No offline OCR backend is configured; install Tesseract or configure "
            "local PaddleOCR models"
        )
    raise ValueError(f"Unsupported OCR engine: {engine}")


def recognize_words(
    image_path: Path | str,
    *,
    engine: OCREngineName = "auto",
    backend: OCRBackend | None = None,
) -> list[OCRWord]:
    path = Path(image_path)
    recognizer = backend or create_ocr_backend(engine)
    return recognizer.recognize(path)
