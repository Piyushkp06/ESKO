from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv


def load_environment() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


load_environment()

LLMMode = Literal["live", "cache", "mock"]
OCREngine = Literal["auto", "paddle", "tesseract"]
DEFAULT_OCR_MIN_CONF = 0.85
DEFAULT_FAIL_CONFIDENCE_MIN = 0.85
INVALID_BARCODE_CONFIDENCE = 0.85


@dataclass(frozen=True)
class Settings:
    llm_mode: LLMMode
    llm_cache_dir: Path
    ocr_engine: OCREngine
    ocr_min_conf: float
    render_dpi: int

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.getenv("LLM_MODE", "cache")
        mode_values: dict[str, LLMMode] = {
            "live": "live",
            "cache": "cache",
            "mock": "mock",
        }
        if mode not in mode_values:
            raise ValueError(f"Unsupported LLM_MODE: {mode!r}")
        ocr_engine_name = os.getenv("OCR_ENGINE", "tesseract")
        ocr_engine_values: dict[str, OCREngine] = {
            "auto": "auto",
            "paddle": "paddle",
            "tesseract": "tesseract",
        }
        if ocr_engine_name not in ocr_engine_values:
            raise ValueError(f"Unsupported OCR_ENGINE: {ocr_engine_name!r}")
        return cls(
            llm_mode=mode_values[mode],
            llm_cache_dir=Path(os.getenv("LLM_CACHE_DIR", "runs/llm_cache")),
            ocr_engine=ocr_engine_values[ocr_engine_name],
            ocr_min_conf=float(
                os.getenv("OCR_MIN_CONF", str(DEFAULT_OCR_MIN_CONF))
            ),
            render_dpi=int(os.getenv("RENDER_DPI", "300")),
        )
