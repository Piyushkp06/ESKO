from __future__ import annotations

import re
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

from packguard.extract.ocr_engine import (
    OCREngineError,
    OCRBackend,
    recognize_words,
)
from packguard.llm.prompts import ABSENCE_VERIFICATION_PROMPT_TEMPLATE
from packguard.llm.provider import LLMProvider
from packguard.models import BBox, PageInfo


class VLMAbsenceResponse(BaseModel):
    present: bool | None
    bbox_norm: tuple[float, float, float, float] | None = None
    evidence_text: str | None = None
    confidence: float = Field(ge=0, le=1)


class AbsenceVerificationResult(BaseModel):
    status: Literal["present", "absent_verified", "unverified"]
    reason_codes: list[str] = Field(default_factory=list)
    evidence_bbox: BBox | None = None
    evidence_text: str | None = None
    ocr_found: bool | None = None
    vlm_found: bool | None = None


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _fuzzy_present(text: str, target_text: str) -> bool:
    target = _normalize(target_text)
    if not target:
        raise ValueError("target_text must contain letters or digits")
    candidate = _normalize(text)
    if target in candidate:
        return True
    target_is_numeric = target.isdigit()
    threshold = 0.78 if target_is_numeric else 0.84
    target_width = len(target)
    windows = (
        candidate[index : index + target_width + 2]
        for index in range(max(1, len(candidate) - target_width + 3))
    )
    return any(
        SequenceMatcher(None, target, window).ratio() >= threshold
        for window in windows
    )


def _upscaled_region(image_path: Path, panel_bbox: BBox | None, output: Path) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        if panel_bbox is not None:
            width, height = image.size
            image = image.crop(
                (
                    round(panel_bbox.x0 * width),
                    round(panel_bbox.y0 * height),
                    round(panel_bbox.x1 * width),
                    round(panel_bbox.y1 * height),
                )
            )
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Absence verification crop is empty")
        if max(image.width, image.height) < 3500:
            image = image.resize(
                (image.width * 2, image.height * 2), Image.Resampling.LANCZOS
            )
        image.save(output, format="PNG")


def verify_absence(
    page: PageInfo,
    element_description: str,
    target_text: str,
    provider: LLMProvider,
    *,
    cache_key: str,
    first_pass_present: bool = False,
    panel_bbox: BBox | None = None,
    engine: Literal["auto", "paddle", "tesseract"] = "auto",
    backend: OCRBackend | None = None,
) -> AbsenceVerificationResult:
    if first_pass_present:
        return AbsenceVerificationResult(
            status="present",
            reason_codes=["FIRST_PASS_PRESENT"],
        )

    image_path = Path(page.image_path)
    with tempfile.TemporaryDirectory(prefix="packguard_absence_") as temporary_dir:
        scaled_path = Path(temporary_dir) / "rescan_2x.png"
        _upscaled_region(image_path, panel_bbox, scaled_path)
        ocr_words = None
        ocr_unavailable = False
        try:
            ocr_words = recognize_words(scaled_path, engine=engine, backend=backend)
        except OCREngineError:
            ocr_unavailable = True
        ocr_text = " ".join(word.text for word in ocr_words or [])
        ocr_found = _fuzzy_present(ocr_text, target_text) if ocr_words is not None else None

        vlm_response = provider.generate_json(
            ABSENCE_VERIFICATION_PROMPT_TEMPLATE.format(
                element_description=element_description
            ),
            VLMAbsenceResponse,
            cache_key=cache_key,
            image_paths=[scaled_path],
        )

    evidence_bbox = None
    if vlm_response.bbox_norm is not None:
        x0, y0, x1, y1 = vlm_response.bbox_norm
        if panel_bbox is not None:
            panel_width = panel_bbox.x1 - panel_bbox.x0
            panel_height = panel_bbox.y1 - panel_bbox.y0
            x0, x1 = panel_bbox.x0 + x0 * panel_width, panel_bbox.x0 + x1 * panel_width
            y0, y1 = panel_bbox.y0 + y0 * panel_height, panel_bbox.y0 + y1 * panel_height
        evidence_bbox = BBox(
            page=1,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        )

    reason_codes: list[str] = []
    if ocr_unavailable:
        reason_codes.append("OCR_UNAVAILABLE")
    if ocr_found is not None and vlm_response.present is not None:
        if ocr_found == vlm_response.present and vlm_response.confidence >= 0.5:
            status = "present" if ocr_found else "absent_verified"
            reason_codes.append(
                "OCR_AND_VLM_AGREE_PRESENT"
                if ocr_found
                else "OCR_AND_VLM_AGREE_ABSENT"
            )
        else:
            status = "unverified"
            reason_codes.append("OCR_VLM_DISAGREE")
    else:
        status = "unverified"
        reason_codes.append("INSUFFICIENT_EVIDENCE")
    return AbsenceVerificationResult(
        status=status,
        reason_codes=reason_codes,
        evidence_bbox=evidence_bbox,
        evidence_text=vlm_response.evidence_text or (ocr_text if ocr_found else None),
        ocr_found=ocr_found,
        vlm_found=vlm_response.present,
    )
